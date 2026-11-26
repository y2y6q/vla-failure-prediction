"""team_plan section 5 "按失败类型统计的预警提前量": which kinds of failure are warned about in time?

Reads the per-episode tables of 12_train_predictors.py (episodes.csv: category, t_fail and the first alarm step
t_warn of every method and seed under both threshold protocols) and, optionally, of 13_eval_signal.py, and reports
for each method, threshold protocol and failure category (Missed Grasp, Wrong Placement, ...), pooled over the
SmolVLA runs: how many failures there are, the share that raised an alarm (recall), the median first alarm step,
the median lead time t_fail - t_warn over the alarmed ones and the share warned before t_fail. Multi-seed methods
are averaged over seeds (each seed computed separately first). Also the false-alarm share and median false-alarm
step on successes.

    python scripts/14_exp1_by_failure_type.py --pred outputs/exp1_predictors_v2 [--signal outputs/exp1_signal] \
        --out outputs/exp1_predictors_v2/by_failure_type
Writes by_failure_type.csv and by_failure_type.md to --out.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def nanmedian(x):
    return float(np.median(x)) if len(x) else float("nan")


def stats(rows: list[dict], col: str) -> dict:
    out = {}
    cats = sorted({r["category"] for r in rows if r["success"] == "False"})
    for cat in cats + ["(all failures)", "(successes)"]:
        if cat == "(successes)":
            sel = [r for r in rows if r["success"] == "True"]
        elif cat == "(all failures)":
            sel = [r for r in rows if r["success"] == "False"]
        else:
            sel = [r for r in rows if r["success"] == "False" and r["category"] == cat]
        tw = np.array([int(r[col]) for r in sel])
        al = tw >= 0
        d = {"n": len(sel), "alarm_share": float(al.mean()) if len(sel) else float("nan"),
             "t_warn_median": nanmedian(tw[al])}
        if cat != "(successes)":
            tf = np.array([int(r["t_fail"]) for r in sel])
            dt = tf[al] - tw[al]
            d.update({"t_fail_median": nanmedian(tf), "lead_median": nanmedian(dt),
                      "warned_before_fail_share": float((dt > 0).mean()) if len(dt) else float("nan")})
        out[cat] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="output folder of 12_train_predictors.py")
    ap.add_argument("--signal", type=Path, default=None, help="output folder of 13_eval_signal.py")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sources = [("pred", list(csv.DictReader(open(a.pred / "episodes.csv", encoding="utf-8"))))]
    if a.signal is not None:
        sources.append(("signal", list(csv.DictReader(open(a.signal / "episodes.csv", encoding="utf-8")))))

    groups = defaultdict(list)          # (method, protocol) -> [column per seed]
    for src, rows in sources:
        for col in rows[0]:
            if src == "pred":
                m = re.fullmatch(r"t_warn_(evta0|cv)_([a-z]+)(?:_s(\d+))?", col)
                if m:
                    groups[(m.group(2), m.group(1), src)].append(col)
            else:
                m = re.fullmatch(r"t_warn_(spread_[a-z]+)", col)
                if m:
                    groups[(f"signal:{m.group(1)}", "cv", src)].append(col)

    table = []
    for (meth, proto, src), cols in groups.items():
        rows = dict(sources)[src]
        per_seed = [stats(rows, c) for c in cols]
        for cat in per_seed[0]:
            agg = {k: float(np.nanmean([s[cat][k] for s in per_seed])) if any(
                not np.isnan(s[cat][k]) for s in per_seed) else float("nan")
                for k in per_seed[0][cat] if k != "n"}
            table.append({"method": meth, "threshold": proto, "seeds": len(cols), "category": cat,
                          "n": per_seed[0][cat]["n"], **{k: round(v, 3) for k, v in agg.items()}})

    a.out.mkdir(parents=True, exist_ok=True)
    keys = ["method", "threshold", "seeds", "category", "n", "alarm_share", "t_warn_median", "t_fail_median",
            "lead_median", "warned_before_fail_share"]
    with open(a.out / "by_failure_type.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in table:
            w.writerow({k: r.get(k, "") for k in keys})
    def fmt(v, share: bool) -> str:      # shares with 2 decimals, step counts as whole steps
        if v == "" or v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        return f"{v:.2f}" if share else f"{v:.0f}"
    lines = ["| 方法 | 阈值 | 类别 | 条数 | 报警比例 | 报警时刻中位数 | 失败时刻中位数 | Δt 中位数 | 在失败前报警的比例 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(table, key=lambda r: (r["threshold"], r["method"], r["category"])):
        lines.append(f"| {r['method']} | {r['threshold']} | {r['category']} | {r['n']} | {fmt(r['alarm_share'], True)} "
                     f"| {fmt(r['t_warn_median'], False)} | {fmt(r.get('t_fail_median', ''), False)} "
                     f"| {fmt(r.get('lead_median', ''), False)} | {fmt(r.get('warned_before_fail_share', ''), True)} |")
    lines.append("\n多种子的方法先逐个种子算，再取平均。(successes) 一行的报警比例就是误报率。"
                 "Δt = t_fail − t_warn，只统计报了警的失败；正数表示在失败发生前报警。")
    (a.out / "by_failure_type.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
