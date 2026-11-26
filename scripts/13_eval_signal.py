"""team_plan 实验 1, training-free method: how well does SmolVLA's own sampling spread predict failure?

07 with SIGNAL_SAMPLES=K records, at every SmolVLA query, the spread of K extra action chunks sampled from the same
observation (07a's docstring). This script turns that into a risk curve and scores it with the same metrics as
12_train_predictors.py (it imports 12's functions):

  - risk at step t = the spread of the latest query at or before t (the signal changes only when SmolVLA is queried);
    the primary signal is spread_all (all 7 action dimensions); spread_pos / spread_rot / spread_grip are reported too;
  - labels and failure moments: a signal run must replay its reference run (same initial states, and every episode
    with the same success and step count; 07a restores the random state so this should hold). The failure category
    and t_fail of each episode are then taken from the reference run's failure_types.csv (08). The script stops if
    any episode differs.
  - threshold: the signal has no eVTA0 counterpart (eVTA0 was not collected with SmolVLA), so tau cannot be chosen
    on eVTA0 like the trained predictors' tau. It is chosen by 2-fold cross-validation inside each run: episodes
    with even index get the tau chosen on the successes of the odd ones (at most 10% of them alarmed) and vice
    versa. AUROC does not need a threshold.
  - cost: the extra sampling time per query recorded by 07a (on a GPU that may have been shared; see the run log).

    python scripts/13_eval_signal.py --pair outputs/smolvla_batch_sig8_<ts>=outputs/smolvla_batch_<ts> ... \
        --out outputs/exp1_signal
Also copies each run's recordings/<task>/signals.jsonl to <run>/signals.jsonl (recordings/ is not in git).
Writes metrics.json, metrics_by_run.csv, summary.md and episodes.csv to --out.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("p12", REPO / "scripts" / "12_train_predictors.py")
p12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p12)

SIGNALS = ["spread_all", "spread_pos", "spread_rot", "spread_grip"]


def load_pair(sig_run: Path, ref_run: Path) -> tuple[list[dict], dict]:
    sig_eps = {int(r["episode"]): r for r in csv.DictReader(open(sig_run / "batch_episodes.csv", encoding="utf-8"))}
    ref_eps = {int(r["episode"]): r for r in csv.DictReader(open(ref_run / "batch_episodes.csv", encoding="utf-8"))}
    if set(sig_eps) != set(ref_eps):
        raise SystemExit(f"{sig_run.name}: episodes differ from {ref_run.name}")
    diff = [k for k in sig_eps if (sig_eps[k]["seed"], sig_eps[k]["init_state_index"], sig_eps[k]["success"],
                                   sig_eps[k]["n_steps"]) != (ref_eps[k]["seed"], ref_eps[k]["init_state_index"],
                                                              ref_eps[k]["success"], ref_eps[k]["n_steps"])]
    if diff:
        raise SystemExit(f"{sig_run.name} does not replay {ref_run.name} in episodes {diff}; run 08 on it instead")
    ft = {int(r["episode"]): r for r in csv.DictReader(open(ref_run / "failure_types.csv", encoding="utf-8"))}
    task_dir = next(iter(sorted((sig_run / "recordings").glob("*_*")))) if (sig_run / "recordings").exists() else None
    src = task_dir / "signals.jsonl" if task_dir else sig_run / "signals.jsonl"
    if task_dir is not None:
        shutil.copyfile(src, sig_run / "signals.jsonl")
    queries: dict[int, list[dict]] = {}
    for line in open(src, encoding="utf-8"):
        q = json.loads(line)
        queries.setdefault(int(q["episode"]), []).append(q)
    eps = []
    for k in sorted(sig_eps):
        r = sig_eps[k]
        T = int(r["n_steps"])
        success = r["success"] == "True"
        row = None if success else ft.get(k)
        if not success and row is None:
            raise SystemExit(f"{ref_run.name} episode {k} failed but is not in failure_types.csv; run 08 first")
        tf, tsrc = p12.t_fail_for(row, T)
        qs = sorted(queries.get(k, []), key=lambda q: q["step"])
        if not qs or qs[0]["step"] != 0:
            raise SystemExit(f"{sig_run.name} episode {k}: no signal at step 0")
        curves = {}
        for s in SIGNALS:
            c = np.empty(T)
            for i, q in enumerate(qs):
                end = qs[i + 1]["step"] if i + 1 < len(qs) else T
                c[q["step"]:end] = q[s]
            curves[s] = c
        eps.append({"run": sig_run.name, "ref_run": ref_run.name, "episode": k, "T": T, "success": success,
                    "category": "" if success else row["final_category"], "t_fail": tf, "t_fail_source": tsrc,
                    "curves": curves, "n_queries": len(qs), "extra_s": sum(q["extra_s"] for q in qs),
                    "K": qs[0]["K"], "n_exec": qs[0]["n_exec"]})
    return eps, {"run": sig_run.name, "ref_run": ref_run.name, "n_episodes": len(eps)}


def cv_thresholds(eps: list[dict], sig: str) -> list[float]:
    """tau for each episode, chosen on the successes of the other parity (2-fold CV)."""
    taus = {}
    for parity in (0, 1):
        other = [e["curves"][sig].max() for e in eps if e["episode"] % 2 != parity and e["success"]]
        taus[parity] = p12.choose_tau(np.array(other))
    return [taus[e["episode"] % 2] for e in eps]


def score(eps: list[dict], sig: str) -> dict:
    curves = [e["curves"][sig] for e in eps]
    labels = np.array([not e["success"] for e in eps])
    taus = cv_thresholds(eps, sig)
    # threshold-free part from 12 (tau = +inf there, so its alarm counts are ignored)
    r = p12.evaluate(curves, labels, float("inf"))
    for k in ("tau", "tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "fpr", "recall_ci95", "fpr_ci95",
              "t_warn", "lead_to_end_median"):
        r.pop(k, None)
    t_warn = np.array([int(np.argmax(c > t)) if (c > t).any() else -1 for c, t in zip(curves, taus)])
    alarm = t_warn >= 0
    tp, fp = int((alarm & labels).sum()), int((alarm & ~labels).sum())
    fn, tn = int((~alarm & labels).sum()), int((~alarm & ~labels).sum())
    r.update({"taus_even_odd": sorted(set(taus)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "accuracy": (tp + tn) / len(labels),
              "precision": tp / (tp + fp) if tp + fp else float("nan"),
              "recall": tp / (tp + fn) if tp + fn else float("nan"),
              "fpr": fp / (fp + tn) if fp + tn else float("nan"),
              "recall_ci95": p12.wilson(tp, tp + fn), "fpr_ci95": p12.wilson(fp, fp + tn)})
    det = alarm & labels
    if det.any():
        dt = np.array([e["t_fail"] for e in eps])[det] - t_warn[det]
        T = np.array([e["T"] for e in eps])
        r.update({"lead_median": float(np.median(dt)), "lead_mean": float(dt.mean()),
                  "lead_frac_before_fail": float((dt > 0).mean()),
                  "t_warn_median_failures": float(np.median(t_warn[det])),
                  "lead_to_end_median": float(np.median(T[det] - t_warn[det]))})
    r["t_warn"] = t_warn.tolist()
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, metavar="SIGNAL_RUN=REFERENCE_RUN")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in a.pair:
        s, r = p.split("=")
        eps, meta = load_pair(Path(s), Path(r))
        runs.append((meta, eps))
    results, rows, ep_rows = {"runs": []}, [], []
    for meta, eps in runs + ([({"run": "all_runs"}, [e for _, es in runs for e in es])] if len(runs) > 1 else []):
        res = {"meta": meta, "K": eps[0]["K"], "n_exec": sorted({e["n_exec"] for e in eps}),
               "extra_s_per_query_mean": float(np.mean([e["extra_s"] / e["n_queries"] for e in eps])),
               "queries_per_episode_mean": float(np.mean([e["n_queries"] for e in eps])), "signals": {}}
        for sig in SIGNALS:
            res["signals"][sig] = score(eps, sig)
            r = res["signals"][sig]
            rows.append({"signal": sig, "run": meta["run"], "n": r["n"], "n_fail": r["n_fail"],
                         **{k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, ""))
                            for k in ("auroc", "accuracy", "precision", "recall", "fpr", "lead_median",
                                      "lead_frac_before_fail", "t_warn_median_failures", "lead_to_end_median")},
                         "auroc_ci95": "{:.3f}-{:.3f}".format(*r["auroc_ci95"]),
                         **{f"auroc@{t}": round(r["auroc_at_step"][t], 4) for t in p12.AUROC_STEPS},
                         "extra_ms_per_query": round(1000 * res["extra_s_per_query_mean"], 1)})
        if meta["run"] != "all_runs":
            for j, e in enumerate(eps):
                ep_rows.append({**{k: e[k] for k in ("run", "ref_run", "episode", "T", "success", "category", "t_fail",
                                                     "t_fail_source", "n_queries")},
                                **{f"t_warn_{s}": res["signals"][s]["t_warn"][j] for s in SIGNALS}})
        for s in SIGNALS:
            res["signals"][s].pop("t_warn")
        results["runs"].append(res)
    with open(a.out / "metrics_by_run.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ep_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ep_rows)
    (a.out / "metrics.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    head = ("| 信号 | 运行 | AUROC (95% CI) | 准确率 | 精确率 | 召回率 | 误报率 | Δt 中位数 | Δt>0 比例 | "
            + " | ".join(f"AUROC@{t}" for t in p12.AUROC_STEPS) + " | 每次查询额外耗时 ms |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    fmt = lambda v: "–" if v == "" or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"
    for r in rows:
        lines.append(f"| {r['signal']} | {r['run']} ({r['n_fail']}/{r['n']} 失败) | {fmt(r['auroc'])} ({r['auroc_ci95']}) "
                     f"| {fmt(r['accuracy'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['fpr'])} "
                     f"| {fmt(r['lead_median'])} | {fmt(r['lead_frac_before_fail'])} | "
                     + " | ".join(fmt(r[f'auroc@{t}']) for t in p12.AUROC_STEPS) + f" | {r['extra_ms_per_query']} |")
    lines.append("\n阈值用同一运行里另一半（奇偶编号）episode 的成功轨迹选（误报不超过 10%），见脚本说明。")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
