"""Exp 1 add-on: HOW EARLY and HOW FAST is a failure predicted?

Added on 2026-12-07, after the class presentation (feedback: how early and how fast a failure can be predicted is
an important part of failure prediction). It is a POST-HOC description of results that already existed: it reads
only the tables written by 12_train_predictors.py and trains or runs nothing.

Input (--pred, default outputs/exp1_predictors_v2_tf):
  episodes.csv        label, failure category, t_fail and the first alarm step of every method and seed under both
                      threshold protocols of 12 ("cv": threshold from the successes of the other half of the same
                      SmolVLA run, at most 10% of them alarmed; "evta0": threshold carried over from eVTA0);
  step_scores.csv.gz  risk p_t of every method and seed at every step (stored with 4 decimals);
  metrics.json        per-step compute time.

What it reports:
  1. per threshold protocol, method and failure category: recall, the share of ALL failures of that category
     warned before t_fail, at least 10 and at least 20 steps before t_fail, the median and quartiles of the lead
     time t_fail - t_warn over the warned ones, and the false-alarm share on successes. Each seed is computed
     separately and the seeds are then averaged (as in 14). The alarm steps are the ones 12 stored: they are NOT
     re-derived from step_scores.csv.gz, because its 4-decimal rounding ties saturated risks with the threshold
     (re-deriving them changes 43 / 213 / 173 of 1000 episode-seed pairs for MLP / GRU / Transformer);
  2. detection over time ("cv" protocol): the share of failures already warned by step t, next to the share whose
     failure moment has already passed, and the share of successes falsely alarmed by step t;
  3. AUROC of the running-max risk at steps 1..80 for all failures, missed grasps only and wrong placements only
     (each against all successes), with a 95% scene-level bootstrap interval of the seed mean. Computed from the
     rounded scores (the stored whole-set AUROCs are reproduced to 0.00 for MLP / GRU and 0.01 for Transformer);
  4. the same numbers in seconds (LeRobot's LIBERO environment steps at 20 Hz) and the per-step compute time.

    python scripts/26_earliness.py --pred outputs/exp1_predictors_v2_tf --out outputs/exp1_earliness
Writes earliness.json, summary.md and curves.csv to --out.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SIM_HZ = 20                       # LeRobot's LIBERO env steps and records at 20 Hz (same constant as 21_demo_video.py)
AUROC_STEPS = [1, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80]
METHODS = ["time", "mlp", "gru", "tf"]
PROTOCOLS = ["cv", "evta0"]
CATS = ["Missed Grasp", "Wrong Placement"]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (same definition as 12); labels True = failure."""
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("outputs/exp1_predictors_v2_tf"))
    ap.add_argument("--out", type=Path, default=Path("outputs/exp1_earliness"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    eps = list(csv.DictReader(open(a.pred / "episodes.csv", encoding="utf-8")))
    keys = [(r["run"], int(r["episode"])) for r in eps]
    fail = np.array([r["success"] == "False" for r in eps])
    cat = np.array([r["category"] for r in eps])
    t_fail = np.array([int(r["t_fail"]) for r in eps])
    T = np.array([int(r["T"]) for r in eps])
    scene = np.array([k[1] for k in keys])          # episode k of every run starts from LIBERO initial state k
    sels = {"all failures": fail, **{c: fail & (cat == c) for c in CATS}}
    assert sum(int(s.sum()) for n, s in sels.items() if n != "all failures") == int(fail.sum()), "unexpected category"

    def seed_cols(proto: str, m: str) -> list[str]:
        return [c for c in eps[0] if c == f"t_warn_{proto}_{m}" or c.startswith(f"t_warn_{proto}_{m}_s")]

    # ---- 1. lead time by category, from the alarm steps stored by 12
    def cat_stats(tw: np.ndarray, sel: np.ndarray) -> dict:
        al = tw[sel] >= 0
        dt = (t_fail[sel] - tw[sel])[al]
        n = int(sel.sum())
        q = (lambda p: float(np.percentile(dt, p))) if len(dt) else (lambda p: float("nan"))
        return {"n": n, "recall": float(al.mean()), "before": float((dt > 0).sum() / n),
                "before10": float((dt >= 10).sum() / n), "before20": float((dt >= 20).sum() / n),
                "lead_median": q(50), "lead_q25": q(25), "lead_q75": q(75),
                "t_warn_median": float(np.median(tw[sel][al])) if al.any() else float("nan")}

    table, tw_cv = [], {}
    for proto in PROTOCOLS:
        for m in METHODS:
            per_seed = []
            for col in seed_cols(proto, m):
                tw = np.array([int(r[col]) for r in eps])
                if proto == "cv":
                    tw_cv.setdefault(m, []).append(tw)
                d = {name: cat_stats(tw, sel) for name, sel in sels.items()}
                d["fa"] = float((tw[~fail] >= 0).mean())
                per_seed.append(d)
            row = {"protocol": proto, "method": m, "seeds": len(per_seed),
                   "fa": float(np.mean([s["fa"] for s in per_seed]))}
            for name in sels:
                row[name] = {k: (per_seed[0][name][k] if k == "n" else
                                 float(np.nanmean([s[name][k] for s in per_seed]))) for k in per_seed[0][name]}
            table.append(row)

    # ---- 2. detection over time ("cv" protocol, mean over seeds)
    steps = np.arange(0, 281)
    curves_out = {"step": steps.tolist()}
    for name, sel in sels.items():
        curves_out[f"failed_by|{name}"] = [float((t_fail[sel] <= t).mean()) for t in steps]
    for m in METHODS:
        for name, sel in {**sels, "successes": ~fail}.items():
            cum = np.mean([[((tw[sel] >= 0) & (tw[sel] <= t)).mean() for t in steps] for tw in tw_cv[m]], axis=0)
            curves_out[f"warned_by|{m}|{name}"] = cum.tolist()

    # ---- 3. AUROC of the running-max risk at early steps, by failure category, scene bootstrap
    with gzip.open(a.pred / "step_scores.csv.gz", "rt", encoding="utf-8") as fh:
        rd = csv.reader(fh)
        cols = next(rd)[3:]
        buf = defaultdict(lambda: defaultdict(list))
        for row in rd:
            k = (row[0], int(row[1]))
            for c, v in zip(cols, row[3:]):
                buf[k][c].append(float(v))
    curves = {c: [np.array(buf[k][c]) for k in keys] for c in cols}
    assert all(len(curves[cols[0]][i]) == T[i] for i in range(len(keys))), "step count differs from episodes.csv"
    seeds = {m: ([m] if m == "time" else sorted(c for c in cols if c.startswith(m + "_s"))) for m in METHODS}
    rng = np.random.default_rng(0)
    by_scene = [np.where(scene == s)[0] for s in sorted(set(scene))]
    boots = [np.concatenate([by_scene[j] for j in rng.integers(0, len(by_scene), len(by_scene))])
             for _ in range(a.boot)]
    au = {}
    for m in METHODS:
        au[m] = {}
        run_max = {col: {t: np.array([c[:t].max() for c in curves[col]]) for t in AUROC_STEPS} for col in seeds[m]}
        for name, sel in sels.items():
            keep = sel | ~fail
            au[m][name] = {}
            for t in AUROC_STEPS:
                val = float(np.mean([auroc(run_max[col][t][keep], fail[keep]) for col in seeds[m]]))
                bs = []
                for idx in boots:
                    idx = idx[keep[idx]]
                    v = [auroc(run_max[col][t][idx], fail[idx]) for col in seeds[m]]
                    if not any(math.isnan(x) for x in v):
                        bs.append(float(np.mean(v)))
                au[m][name][t] = {"auroc": val, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}

    timing = json.load(open(a.pred / "metrics.json", encoding="utf-8")).get("timing", {})
    res = {"note": "post-hoc description added 2026-12-07; nothing was trained or run for it",
           "pred": str(a.pred).replace("\\", "/"), "sim_hz": SIM_HZ, "n_episodes": len(eps), "n_fail": int(fail.sum()),
           "t_fail_median": {name: float(np.median(t_fail[sel])) for name, sel in sels.items()},
           "t_fail_quartiles": {name: [float(np.percentile(t_fail[sel], p)) for p in (25, 75)] for name, sel in sels.items()},
           "success_length_median": float(np.median(T[~fail])),
           "by_category": table, "auroc_by_step": au, "timing": timing}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "earliness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(a.out / "curves.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(curves_out.keys())
        for i in range(len(steps)):
            w.writerow([curves_out["step"][i]] + [f"{curves_out[k][i]:.4f}" for k in list(curves_out)[1:]])

    L = ["# How early and how fast (post-hoc, 2026-12-07)", "",
         f"Source: `{res['pred']}` (200 SmolVLA test episodes, 53 failures). Nothing was trained or run for this.",
         f"One step = 1/{SIM_HZ} s. Median failure moment: missed grasp step "
         f"{res['t_fail_median']['Missed Grasp']:.0f}, wrong placement step {res['t_fail_median']['Wrong Placement']:.0f}; "
         f"successes end at step {res['success_length_median']:.0f} (median).", "",
         "## Lead time by failure type", "",
         "Alarm steps as stored by 12. Shares are over ALL failures of the type; each seed first, then the mean over "
         "seeds. Lead = t_fail - t_warn over the warned ones. Threshold `cv`: from the other half of the same SmolVLA "
         "run (at most 10% of its successes alarmed); `evta0`: carried over from eVTA0.", "",
         "| Threshold | Method | False alarms | Type | n | Recall | Warned before failure | >= 10 steps before | >= 20 steps before | Median lead, steps (s) | Quartiles of lead | Median alarm step (s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        for name in sels:
            d = r[name]
            L.append(f"| {r['protocol']} | {r['method']} | {r['fa']:.2f} | {name} | {d['n']} | {d['recall']:.2f} | "
                     f"{d['before']:.2f} | {d['before10']:.2f} | {d['before20']:.2f} | "
                     f"{d['lead_median']:+.0f} ({d['lead_median'] / SIM_HZ:+.2f}) | {d['lead_q25']:+.0f} to {d['lead_q75']:+.0f} | "
                     f"{d['t_warn_median']:.0f} ({d['t_warn_median'] / SIM_HZ:.2f}) |")
    L += ["", "## AUROC of the running-max risk at early steps (seed mean, 95% scene bootstrap)", "",
          "| Method | Failures counted | " + " | ".join(f"t={t}" for t in AUROC_STEPS) + " |",
          "|---|---|" + "---|" * len(AUROC_STEPS)]
    for m in METHODS:
        for name in sels:
            L.append(f"| {m} | {name} | " + " | ".join(
                f"{au[m][name][t]['auroc']:.2f} ({au[m][name][t]['lo']:.2f}-{au[m][name][t]['hi']:.2f})" for t in AUROC_STEPS) + " |")
    L += ["", "## Compute per control step", "",
          f"Control period at {SIM_HZ} Hz: {1000 / SIM_HZ:.0f} ms. Predictor on {timing.get('device', '?')}: encoder "
          f"{timing.get('encoder_ms', float('nan')):.2f} ms, MLP total {timing.get('mlp_total_ms', float('nan')):.2f} ms "
          f"({100 * timing.get('mlp_total_ms', float('nan')) / (1000 / SIM_HZ):.1f}% of a control period), GRU total "
          f"{timing.get('gru_total_ms', float('nan')):.2f} ms, Transformer total {timing.get('tf_total_ms', float('nan')):.2f} ms."]
    (a.out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
