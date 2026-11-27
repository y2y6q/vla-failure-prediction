"""team_plan 实验 1, training-free method: how well does SmolVLA's own sampling spread predict failure?

07 with SIGNAL_SAMPLES=K records, at every SmolVLA query, the spread of K extra action chunks sampled from the same
observation (07a's docstring). This script turns that into a risk curve and scores it with the same metrics as
12_train_predictors.py (it imports 12's functions):

  - risk at step t = the spread of the latest query at or before t (the signal changes only when SmolVLA is queried);
    the primary signal is spread_all (all 7 action dimensions); spread_pos / spread_rot / spread_grip are reported too;
  - labels and failure moments come from the signal run itself: success from its batch_episodes.csv, failure
    category and t_fail from its own failure_types.csv (run 08 on it first; without a review CSV 08 gives the
    automatic state-rule category). The signal runs were meant to replay their reference runs exactly (07a restores
    the random state), but lerobot-eval sets torch.backends.cudnn.benchmark = True, so the convolution algorithm can
    differ between runs and small numerical differences can change an episode. 2026-11-26 the baseline replayed 50/50
    while the n_action_steps = 20 / 10 runs differed in 30 / 22 episodes (mostly a few steps more or less on a
    success). So nothing is borrowed from the reference run; with SIGNAL_RUN=REFERENCE_RUN the script only reports
    how many episodes replayed (same seed, initial state, success and step count) and which outcomes flipped. To
    compare with the trained predictors, evaluate them on the same signal runs (11 + 12 on these run folders).
  - threshold: the signal has no eVTA0 counterpart (eVTA0 was not collected with SmolVLA), so tau cannot be chosen
    on eVTA0 like the trained predictors' tau. It is chosen by 2-fold cross-validation inside each run: episodes
    with even index get the tau chosen on the successes of the odd ones (at most 10% of them alarmed) and vice
    versa. AUROC does not need a threshold.
  - cost: the extra sampling time per query recorded by 07a (on a GPU that may have been shared; see the run log).

    python scripts/13_eval_signal.py --run outputs/smolvla_batch_sig8_<ts>[=outputs/smolvla_batch_<ts>] ... \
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


def replay_stats(sig_eps: dict, ref_run: Path) -> dict:
    """Informational only: how many episodes of the signal run repeat the reference run."""
    ref_eps = {int(r["episode"]): r for r in csv.DictReader(open(ref_run / "batch_episodes.csv", encoding="utf-8"))}
    if set(sig_eps) != set(ref_eps) or any((sig_eps[k]["seed"], sig_eps[k]["init_state_index"])
                                           != (ref_eps[k]["seed"], ref_eps[k]["init_state_index"]) for k in sig_eps):
        raise SystemExit(f"{ref_run.name} did not use the same episodes, seeds and initial states")
    same = [k for k in sig_eps if (sig_eps[k]["success"], sig_eps[k]["n_steps"])
            == (ref_eps[k]["success"], ref_eps[k]["n_steps"])]
    return {"ref_run": ref_run.name, "n_replayed": len(same),
            "ref_successes": sum(ref_eps[k]["success"] == "True" for k in ref_eps),
            "ref_fail_now_success": [k for k in sig_eps if ref_eps[k]["success"] != "True" and sig_eps[k]["success"] == "True"],
            "ref_success_now_fail": [k for k in sig_eps if ref_eps[k]["success"] == "True" and sig_eps[k]["success"] != "True"]}


def load_run(sig_run: Path, ref_run: Path | None) -> tuple[list[dict], dict]:
    sig_eps = {int(r["episode"]): r for r in csv.DictReader(open(sig_run / "batch_episodes.csv", encoding="utf-8"))}
    if not (sig_run / "failure_types.csv").exists():
        raise SystemExit(f"{sig_run.name}: no failure_types.csv; run 08_smolvla_failure_types.py on it first")
    ft = {int(r["episode"]): r for r in csv.DictReader(open(sig_run / "failure_types.csv", encoding="utf-8"))}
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
            raise SystemExit(f"{sig_run.name} episode {k} failed but is not in failure_types.csv; run 08 first")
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
        eps.append({"run": sig_run.name, "episode": k, "T": T, "success": success,
                    "category": "" if success else row["final_category"], "t_fail": tf, "t_fail_source": tsrc,
                    "curves": curves, "n_queries": len(qs), "extra_s": sum(q["extra_s"] for q in qs),
                    "K": qs[0]["K"], "n_exec": qs[0]["n_exec"]})
    meta = {"run": sig_run.name, "n_episodes": len(eps), "n_fail": sum(not e["success"] for e in eps),
            "labels": "this run's failure_types.csv (final_category)"}
    if ref_run is not None:
        meta["replay"] = replay_stats(sig_eps, ref_run)
    return eps, meta


def score(eps: list[dict], sig: str, taus: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """12's evaluate() with 12's 2-fold CV thresholds (episode parity) inside the run; for the pooled rows pass the
    per-run thresholds (concatenated) instead, so pooling does not choose a new threshold."""
    curves = [e["curves"][sig] for e in eps]
    labels = np.array([not e["success"] for e in eps])
    if taus is None:
        taus = p12.cv_taus(curves, labels, [e["episode"] for e in eps])
    return p12.evaluate(curves, labels, taus, np.array([e["t_fail"] for e in eps])), taus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="SIGNAL_RUN[=REFERENCE_RUN]",
                    help="a run of 07 with SIGNAL_SAMPLES; the optional reference run is only used for replay counts")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in a.run:
        s, _, r = p.partition("=")
        eps, meta = load_run(Path(s), Path(r) if r else None)
        runs.append((meta, eps))
    results, rows, ep_rows = {"runs": []}, [], []
    tau_store = {}                       # (run, signal) -> per-episode CV thresholds
    for meta, eps in runs + ([({"run": "all_runs"}, [e for _, es in runs for e in es])] if len(runs) > 1 else []):
        res = {"meta": meta, "K": eps[0]["K"], "n_exec": sorted({e["n_exec"] for e in eps}),
               "extra_s_per_query_mean": float(np.mean([e["extra_s"] / e["n_queries"] for e in eps])),
               "queries_per_episode_mean": float(np.mean([e["n_queries"] for e in eps])), "signals": {}}
        for sig in SIGNALS:
            pooled = (np.concatenate([tau_store[(m["run"], sig)] for m, _ in runs]) if meta["run"] == "all_runs"
                      else None)
            res["signals"][sig], tau_store[(meta["run"], sig)] = score(eps, sig, pooled)
            r = res["signals"][sig]
            rows.append({"signal": sig, "run": meta["run"], "n": r["n"], "n_fail": r["n_fail"],
                         **{k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, ""))
                            for k in ("auroc", "accuracy", "precision", "recall", "fpr", "lead_median",
                                      "lead_frac_before_fail", "t_warn_median_failures", "lead_to_end_median")},
                         "auroc_ci95": "{:.3f}-{:.3f}".format(*r["auroc_ci95"]),
                         "auroc_early": round(float(np.mean([r["auroc_at_step"][t] for t in p12.EARLY_STEPS])), 4),
                         **{f"auroc@{t}": round(r["auroc_at_step"][t], 4) for t in p12.AUROC_STEPS},
                         "extra_ms_per_query": round(1000 * res["extra_s_per_query_mean"], 1)})
        if meta["run"] != "all_runs":
            for j, e in enumerate(eps):
                ep_rows.append({**{k: e[k] for k in ("run", "episode", "T", "success", "category", "t_fail",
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
    head = ("| 信号 | 运行 | AUROC (95% CI) | AUROC 第20–80步平均 | 准确率 | 精确率 | 召回率 | 误报率 | Δt 中位数 | Δt>0 比例 "
            "| 报警时刻中位数 | " + " | ".join(f"AUROC@{t}" for t in p12.AUROC_STEPS) + " | 每次查询额外耗时 ms |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    fmt = lambda v: "–" if v == "" or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"
    for r in rows:
        lines.append(f"| {r['signal']} | {r['run']} ({r['n_fail']}/{r['n']} 失败) | {fmt(r['auroc'])} ({r['auroc_ci95']}) "
                     f"| {fmt(r['auroc_early'])} | {fmt(r['accuracy'])} | {fmt(r['precision'])} | {fmt(r['recall'])} "
                     f"| {fmt(r['fpr'])} | {fmt(r['lead_median'])} | {fmt(r['lead_frac_before_fail'])} "
                     f"| {fmt(r['t_warn_median_failures'])} | "
                     + " | ".join(fmt(r[f'auroc@{t}']) for t in p12.AUROC_STEPS) + f" | {r['extra_ms_per_query']} |")
    lines.append("\n阈值用同一运行里另一半（奇偶编号）episode 的成功轨迹选（误报不超过 10%），见脚本说明。"
                 "成败和失败类型都来自信号运行自己（07 的 batch_episodes.csv 和 08 的 failure_types.csv）。")
    for meta, _ in runs:
        rp = meta.get("replay")
        if rp:
            lines.append(f"- {meta['run']}：和 {rp['ref_run']} 相比，{rp['n_replayed']}/{meta['n_episodes']} 条成败和步数都相同；"
                         f"成功 {meta['n_episodes'] - meta['n_fail']}（参考 {rp['ref_successes']}）；"
                         f"参考失败、这次成功：{rp['ref_fail_now_success']}；参考成功、这次失败：{rp['ref_success_now_fail']}")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
