"""Exp 2 condition 2 (bowl moved 3 cm when the arm approaches; docs/plan_2026-11-27.md, item 4): each group with the
disturbance against the same group without it, on the same GPU (item 1's runs), the same 50 scenes and seeds.

    python scripts/20_disturb_compare.py --pair outputs/<disturbed run>=outputs/<undisturbed run> ... \
        --out outputs/exp2_disturb/vs_undisturbed

Per pair (planned before the runs):
  - successes without -> with the move; b = succeeded without and failed with, c = the other way; exact two-sided
    McNemar p (09's mcnemar_exact). The p values are also Holm-corrected over the pairs (added here, not in the plan);
  - VLA calls per episode (all / successes / failures, counted by 07a) and mean steps, with and without the move;
  - D: queries forced by the risk rule after the move (step > trigger step), per episode, and the share of triggered
    episodes with one within 20 steps after the move.
Checks and context:
  - the move itself from 18's disturb_check.json (triggered episodes, all checks ok, trigger before the first close);
  - successes by side of the move (+1 even episodes, -1 odd);
  - the paired episodes before the move: up to the trigger step the two runs should be the same rollout (same seed and
    scene; only cudnn.benchmark can make them differ), so the share of episodes whose online risk agrees on every step
    before the trigger (|diff| < 1e-4) and whose length is at least the trigger step is reported;
  - (descriptive, not planned) the online risk of the 10 steps after the move minus the 10 steps before, with the move
    and, at the same steps, without it.
Reads files that are in git (batch_episodes.csv, batch_summary.json, episodes.jsonl, risk.jsonl.gz,
disturb_check.json, failure_types_summary.json), or the recordings/ copies on Rivanna.
Writes pairs.csv, summary.json and report.md to --out.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c09 = load_module("c09", "09_compare_batches.py")
c16 = load_module("c16", "16_compare_groups.py")


def run_file(run: Path, name: str) -> Path | None:
    tds = sorted((run / "recordings").glob("*_*")) if (run / "recordings").is_dir() else []
    for p in ([tds[0] / name] if tds else []) + [run / name, run / f"{name}.gz"]:
        if p.exists():
            return p
    return None


def read_jsonl(path: Path) -> list[dict]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def risk_by_episode(run: Path) -> dict[int, dict[int, dict]]:
    p = run_file(run, "risk.jsonl")
    if p is None:
        raise SystemExit(f"{run.name}: no risk.jsonl(.gz)")
    out: dict[int, dict[int, dict]] = {}
    for r in read_jsonl(p):
        out.setdefault(int(r["episode"]), {})[int(r["step"])] = r
    return out


def m(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def compare(dist: Path, undist: Path) -> dict:
    dd, du = c09.load_run(dist), c09.load_run(undist)
    g, gu = c16.group_of(dd), c16.group_of(du)
    if g != gu:
        raise SystemExit(f"{dist.name} is group {g}, {undist.name} is group {gu}")
    if not c09.condition_of(dist).startswith("碗移动") or c09.condition_of(undist):
        raise SystemExit(f"want a disturbXcm_ run (cm > 0) = a run without disturbance: {dist.name} = {undist.name}")
    if set(dd["eps"]) != set(du["eps"]) or any((dd["eps"][k]["seed"], dd["eps"][k]["init"])
                                               != (du["eps"][k]["seed"], du["eps"][k]["init"]) for k in dd["eps"]):
        raise SystemExit(f"{dist.name} and {undist.name} do not have the same episodes, seeds and scenes")
    ks = sorted(dd["eps"])
    ep_rows = {int(r["episode"]): r for r in read_jsonl(run_file(dist, "episodes.jsonl"))}
    chk_p = dist / "disturb_check.json"
    chk = json.loads(chk_p.read_text(encoding="utf-8"))["summary"] if chk_p.exists() else None
    rd, ru = risk_by_episode(dist), risk_by_episode(undist)

    sd = {k: dd["eps"][k]["success"] for k in ks}
    su = {k: du["eps"][k]["success"] for k in ks}
    b = sum(su[k] and not sd[k] for k in ks)
    c = sum(sd[k] and not su[k] for k in ks)
    calls = lambda d, sel: m(d["eps"][k]["calls"] for k in ks if sel(k))
    row = {"group": g, "disturbed_run": dist.name, "undisturbed_run": undist.name, "episodes": len(ks),
           "succ_undisturbed": sum(su.values()), "succ_disturbed": sum(sd.values()), "b": b, "c": c,
           "mcnemar_p": c09.mcnemar_exact(b, c),
           "calls_undisturbed": calls(du, lambda k: True), "calls_disturbed": calls(dd, lambda k: True),
           "calls_succ_undisturbed": calls(du, lambda k: su[k]), "calls_succ_disturbed": calls(dd, lambda k: sd[k]),
           "calls_fail_undisturbed": calls(du, lambda k: not su[k]), "calls_fail_disturbed": calls(dd, lambda k: not sd[k]),
           "steps_undisturbed": m(du["eps"][k]["steps"] for k in ks), "steps_disturbed": m(dd["eps"][k]["steps"] for k in ks)}
    trig = {k: ep_rows[k].get("disturb_step") for k in ks}
    tk = [k for k in ks if trig[k] is not None]
    row["triggered"] = len(tk)
    for side in (1, -1):
        sel = [k for k in tk if ep_rows[k].get("disturb_side") == side]
        row[f"succ_side{side:+d}"] = f"{sum(sd[k] for k in sel)}/{len(sel)}"
    row["check_all_ok"] = chk["all_ok"] if chk else None
    row["check_problems"] = {k: v for k, v in chk["problems"].items() if v} if chk else None
    row["steps_trigger_to_first_close_median"] = (chk["steps_before_first_close"] or {}).get("median") if chk else None

    # pairing check: same rollout up to the trigger step?
    same = 0
    for k in tk:
        t = trig[k]
        a, u = rd.get(k, {}), ru.get(k, {})
        if all(s in a and s in u and abs(a[s]["risk"] - u[s]["risk"]) < 1e-4 for s in range(t + 1)):
            same += 1
    row["same_before_trigger"] = f"{same}/{len(tk)}"

    # D: forced queries after the move
    if g == "D":
        after = [sum(1 for s, r in rd[k].items() if r["cleared"] and s > trig[k]) for k in tk]
        within = [any(r["cleared"] and trig[k] < s <= trig[k] + 20 for s, r in rd[k].items()) for k in tk]
        row["forced_after_move_per_ep"] = m(after)
        row["forced_within20_share"] = float(np.mean(within)) if within else float("nan")
        row["forced_total_per_ep"] = m(sum(r["cleared"] for r in rd[k].values()) for k in ks)

    # descriptive: risk after - before the move, with and without it (same steps)
    def delta(risk: dict[int, dict], t: int) -> float | None:
        pre = [risk[s]["risk"] for s in range(t - 10, t) if s in risk]
        post = [risk[s]["risk"] for s in range(t + 1, t + 11) if s in risk]
        return float(np.mean(post) - np.mean(pre)) if len(pre) == 10 and len(post) == 10 else None
    dz = [delta(rd[k], trig[k]) for k in tk]
    du_ = [delta(ru.get(k, {}), trig[k]) for k in tk]
    row["risk_delta_disturbed_median"] = float(np.median([x for x in dz if x is not None])) if any(x is not None for x in dz) else float("nan")
    row["risk_delta_undisturbed_median"] = float(np.median([x for x in du_ if x is not None])) if any(x is not None for x in du_) else float("nan")
    row["failure_types_undisturbed"] = du["failure_types"]
    row["failure_types_disturbed"] = dd["failure_types"]
    row["flips_success_to_fail"] = [k for k in ks if su[k] and not sd[k]]
    row["flips_fail_to_success"] = [k for k in ks if sd[k] and not su[k]]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, metavar="DISTURBED=UNDISTURBED")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for p in a.pair:
        x, _, y = p.partition("=")
        if not y:
            raise SystemExit(f"--pair {p}: want DISTURBED=UNDISTURBED")
        rows.append(compare(Path(x), Path(y)))
    order = {g: i for i, g in enumerate(c16.GROUPS)}
    rows.sort(key=lambda r: order[r["group"]])
    for r, h in zip(rows, c16.holm([r["mcnemar_p"] for r in rows])):
        r["holm_p"] = h
    a.out.mkdir(parents=True, exist_ok=True)
    flat = [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else
                 round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
    keys = list(dict.fromkeys(k for r in flat for k in r))
    with open(a.out / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(flat)
    (a.out / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=float) + "\n",
                                        encoding="utf-8")
    f1 = lambda v: "–" if v is None or v != v else f"{v:.1f}"
    f2 = lambda v: "–" if v is None or v != v else f"{v:.2f}"
    fp = lambda v: f"{v:.2g}" if v < 0.001 else f"{v:.3f}"
    L = ["实验 2 条件 2（手臂接近时碗横移 3 cm）对无扰动：每组和第 1 项同一块 A40 上的无扰动运行比，同样 50 个场景和种子逐条配对。"
         "b = 无扰动成功、有扰动失败；c 反之。McNemar 精确双侧 p 是计划里定的；Holm（按组数校正）是这里另加的。", "",
         "| 组 | 成功 无扰动 → 有扰动 | b / c | McNemar p | Holm p | 调用/条 无 → 有 | 成功的 | 失败的 | 平均步数 无 → 有 | 按方向成功 (+1 / −1) | 触发 | 移动前同一轨迹 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {c16.GROUP_ZH[r['group']]} | {r['succ_undisturbed']} → {r['succ_disturbed']} | {r['b']} / {r['c']} "
                 f"| {fp(r['mcnemar_p'])} | {fp(r['holm_p'])} | {f2(r['calls_undisturbed'])} → {f2(r['calls_disturbed'])} "
                 f"| {f2(r['calls_succ_undisturbed'])} → {f2(r['calls_succ_disturbed'])} "
                 f"| {f2(r['calls_fail_undisturbed'])} → {f2(r['calls_fail_disturbed'])} "
                 f"| {f1(r['steps_undisturbed'])} → {f1(r['steps_disturbed'])} | {r['succ_side+1']} / {r['succ_side-1']} "
                 f"| {r['triggered']}/{r['episodes']} | {r['same_before_trigger']} |")
    L.append("")
    for r in rows:
        chk = ("没有 disturb_check.json（先跑 18）" if r["check_all_ok"] is None else "全部通过" if r["check_all_ok"]
               else "有问题：" + json.dumps(r["check_problems"], ensure_ascii=False))
        L.append(f"- {c16.GROUP_ZH[r['group']]}：18 的检查{chk}；"
                 f"触发到第一次合拢中位 {r['steps_trigger_to_first_close_median']} 步；"
                 f"失败类型（08 自动分类，没看图复核）无扰动 {json.dumps(r['failure_types_undisturbed'], ensure_ascii=False)}，"
                 f"有扰动 {json.dumps(r['failure_types_disturbed'], ensure_ascii=False)}；"
                 f"由成转败的场景 {r['flips_success_to_fail']}，由败转成 {r['flips_fail_to_success']}。")
        if r["group"] == "D":
            L.append(f"  D 组风险规则提前查询：每条共 {f2(r['forced_total_per_ep'])} 次，其中移动之后 {f2(r['forced_after_move_per_ep'])} 次；"
                     f"移动后 20 步内至少提前查询一次的比例 {f2(r['forced_within20_share'])}。")
    L += ["", "补充（计划里没有，只作描述）：移动后 10 步的在线风险平均减去移动前 10 步，中位数（有扰动 / 同一步上的无扰动）："]
    L.append("、".join(f"{r['group']} {f2(r['risk_delta_disturbed_median'])} / {f2(r['risk_delta_undisturbed_median'])}" for r in rows) + "。")
    L.append("\"移动前同一轨迹\"：触发步及以前每一步的在线风险都和无扰动那条相同（差 < 1e-4）的条数。不同时说明两次运行在移动前就已经分开"
             "（lerobot-eval 开了 cudnn.benchmark，见 README），配对仍按场景和种子，但这些条目的差别不全是移动造成的。")
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
