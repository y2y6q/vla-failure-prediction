"""Reproduction check for the 11-29 Exp 1 Transformer runs (docs/plan_2026-11-29_exp1_tf.md, "核对").

For each new folder outputs/exp1_predictors_v2_tf*/ (12 run with --methods mlp,gru,tf) and its committed
counterpart outputs/exp1_predictors_v2*/ (mlp,gru only), compare the MLP / GRU / time results:
  - step_scores.csv.gz: per (run, episode, step) and column, how many values differ and the max difference;
  - metrics_by_run.csv: the largest difference per metric, and the rows whose 2-decimal rounding changes;
  - episodes.csv: how many first-alarm steps (t_warn) differ;
  - the selected epochs per seed.
Also lists the Transformer's selected epoch, eVTA0 selection score and tau per seed.

    python reports/exp1_tf_compare.py [--root outputs] > outputs/exp1_predictors_v2_tf/reproduction_check.txt
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

PAIRS = [("exp1_predictors_v2_tf", "exp1_predictors_v2"),
         ("exp1_predictors_v2_tf_select_final", "exp1_predictors_v2_select_final"),
         ("exp1_predictors_v2_tf_no_target_task", "exp1_predictors_v2_no_target_task"),
         ("exp1_predictors_v2_tf_on_signal_runs", "exp1_predictors_v2_on_signal_runs")]


def read_steps(p: Path) -> tuple[list[str], dict]:
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        r = csv.reader(fh)
        head = next(r)
        rows = {(x[0], x[1], x[2]): dict(zip(head[3:], x[3:])) for x in r}
    return head[3:], rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for new, old in PAIRS:
        dn, do = a.root / new, a.root / old
        print(f"=== {new}  vs  {old}")
        if not dn.exists():
            print("  (new folder missing)")
            continue
        mn = json.loads((dn / "metrics.json").read_text())
        mo = json.loads((do / "metrics.json").read_text())
        print(f"  devices: new {mn['timing'].get('device')} / old {mo['timing'].get('device')}; "
              f"torch new {mn['config']['torch']} / old {mo['config']['torch']}; "
              f"select {mn['config']['select']} / {mo['config']['select']}; "
              f"exclude {mn['config']['exclude_task']!r} / {mo['config']['exclude_task']!r}")
        for k in ("seeds", "epochs", "batch", "lr", "inputs"):
            if mn["config"][k] != mo["config"][k]:
                print(f"  CONFIG DIFFERS: {k} {mn['config'][k]} vs {mo['config'][k]}")
        for meth in ("mlp", "gru"):
            en = [s["best_epoch"] for s in mn["methods"][meth]["seeds"]]
            eo = [s["best_epoch"] for s in mo["methods"][meth]["seeds"]]
            print(f"  {meth} best epochs new {en} old {eo} -> {'same' if en == eo else 'DIFFERENT'}")
        tf = mn["methods"]["tf"]["seeds"]
        sel = [k for k in tf[0] if k.startswith("best_eval_")][0]
        print(f"  tf per seed (epoch, {sel}, tau, train_s): " +
              "; ".join(f"s{s['seed']}: {s['best_epoch']}, {s[sel]:.3f}, {s['tau']:.3f}, {s['train_s']}" for s in tf))

        cn, rn = read_steps(dn / "step_scores.csv.gz")
        co, ro = read_steps(do / "step_scores.csv.gz")
        print(f"  step rows new {len(rn)} old {len(ro)}; same keys: {set(rn) == set(ro)}; "
              f"tf columns: {[c for c in cn if c.startswith('tf_')]}")
        for c in co:
            vals = [(float(rn[k][c]), float(ro[k][c])) for k in ro if k in rn]
            nd = sum(1 for x, y in vals if x != y)
            md = max(abs(x - y) for x, y in vals)
            print(f"    {c}: {nd} of {len(vals)} values differ, max diff {md:.4f}")

        def load_rows(p):
            return {(r["threshold"], r["method"], r["run"]): r for r in csv.DictReader(open(p, encoding="utf-8"))}
        bn, bo = load_rows(dn / "metrics_by_run.csv"), load_rows(do / "metrics_by_run.csv")
        keys = [k for k in bo if k in bn]
        num = [c for c in next(iter(bo.values())) if c not in ("threshold", "method", "run", "seeds", "n", "n_fail",
                                                                "auroc_ci95_seed0")]
        worst, changed = {}, []
        for k in keys:
            for c in num:
                try:
                    x, y = float(bn[k][c]), float(bo[k][c])
                except ValueError:
                    continue
                if x != x and y != y:
                    continue
                d = abs(x - y)
                worst[c] = max(worst.get(c, 0.0), d)
                if f"{x:.2f}" != f"{y:.2f}":
                    changed.append(f"{k[0]}/{k[1]}/{k[2].replace('smolvla_batch_', '')}/{c}: {y:.4f} -> {x:.4f}")
            if bn[k]["auroc_ci95_seed0"] != bo[k]["auroc_ci95_seed0"]:
                changed.append(f"{k[0]}/{k[1]}/{k[2].replace('smolvla_batch_', '')}/auroc_ci95_seed0: "
                               f"{bo[k]['auroc_ci95_seed0']} -> {bn[k]['auroc_ci95_seed0']}")
        print(f"  metrics_by_run rows compared {len(keys)} (time/mlp/gru); largest difference: " +
              ", ".join(f"{c} {v:.4f}" for c, v in sorted(worst.items(), key=lambda t: -t[1])[:6]))
        print(f"  values whose 2-decimal rounding changes: {len(changed)}")
        for line in changed[:40]:
            print("    " + line)

        en = list(csv.DictReader(open(dn / "episodes.csv", encoding="utf-8")))
        eo = list(csv.DictReader(open(do / "episodes.csv", encoding="utf-8")))
        same_order = [(r["run"], r["episode"]) for r in en] == [(r["run"], r["episode"]) for r in eo]
        cols = [c for c in eo[0] if c.startswith("t_warn_")]
        nd = sum(1 for r1, r2 in zip(en, eo) for c in cols if r1[c] != r2[c])
        lab = sum(1 for r1, r2 in zip(en, eo) for c in ("success", "category", "t_fail") if r1[c] != r2[c])
        print(f"  episodes: same order {same_order}; label fields differing {lab}; "
              f"t_warn values differing {nd} of {len(en) * len(cols)}")
        print()


if __name__ == "__main__":
    main()
