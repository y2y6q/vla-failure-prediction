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
  - the paired episodes before the move: up to the trigger step the two runs were expected to be the same rollout
    (same seed and scene), so the share of episodes whose online risk agrees on every step before the trigger
    (|diff| < 1e-4) and whose length is at least the trigger step is reported;
  - (descriptive, not planned) the online risk of the 10 steps after the move minus the 10 steps before, with the move
    and, at the same steps, without it.
Added after the first results (not in the plan; marked so in the report):
  - the 1e-4 test above turned out too strict: the DISTURB_CM=0 smoke episodes, which replay the undisturbed run step
    for step (same lengths, calls and outcome), still differ in online risk by up to 0.002 (GPU arithmetic). So the
    pairs are also compared with a tolerance of TOL = 0.01 (5 times that): how many agree up to the trigger, b / c
    among those, and the median step at which the others first differ by more than TOL;
  - why they part: lerobot_eval seeds torch once (lerobot_eval.py:833, set_seed(cfg.seed)) and passes the per-episode
    seed only to the environment, so SmolVLA's flow-matching noise is one stream for the whole run. Once an episode
    makes a different number of VLA calls in the two runs, every later episode draws different noise. Reported per
    pair: the first episode whose call count differs, and the first episode whose risk differs by more than TOL at
    step 1;
  - all five groups together: successes without / with the move, b / c, and a 95% interval of the difference from a
    bootstrap over scenes (each draw takes 50 scenes with their five pairs; 10000 draws, seed 0).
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
TOL = 0.01      # added after the first results: risk agreement that counts as "the same rollout" (see the docstring)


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
    # added after the first results: the same within TOL, and where the others first part
    same_tol, first_div = [], []
    for k in tk:
        a, u = rd.get(k, {}), ru.get(k, {})
        off = [s for s in range(trig[k] + 1) if s not in a or s not in u or abs(a[s]["risk"] - u[s]["risk"]) > TOL]
        (first_div.append(off[0]) if off else same_tol.append(k))
    row["same_before_trigger_tol"] = f"{len(same_tol)}/{len(tk)}"
    row["same_tol_episodes"] = same_tol
    row["same_tol_b_c"] = [sum(su[k] and not sd[k] for k in same_tol), sum(sd[k] and not su[k] for k in same_tol)]
    row["first_diverge_step_median"] = float(np.median(first_div)) if first_div else float("nan")
    row["trigger_step_median"] = float(np.median([trig[k] for k in tk])) if tk else float("nan")
    first_calls = next((k for k in ks if dd["eps"][k]["calls"] != du["eps"][k]["calls"]), None)
    step1 = [k for k in ks if 1 in rd.get(k, {}) and 1 in ru.get(k, {}) and abs(rd[k][1]["risk"] - ru[k][1]["risk"]) > TOL]
    row["first_episode_calls_differ"] = first_calls
    row["first_episode_risk_differs_at_step1"] = step1[0] if step1 else None
    row["episodes_risk_differs_at_step1"] = len(step1)
    row["_su"], row["_sd"] = su, sd                     # for the pooled bootstrap in main; not written out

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
    # added after the first results: all groups together, bootstrap over scenes
    scenes = sorted(rows[0]["_su"])
    if any(sorted(r["_su"]) != scenes for r in rows):
        raise SystemExit("the pairs do not all have the same scenes; no pooled row")
    U = np.array([[r["_su"][k] for r in rows] for k in scenes], float)
    D = np.array([[r["_sd"][k] for r in rows] for k in scenes], float)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(10000):
        i = rng.integers(0, len(scenes), len(scenes))
        bs.append(D[i].mean() - U[i].mean())
    pooled = {"note": "added after the first results, not in the plan", "groups": [r["group"] for r in rows],
              "episodes": int(U.size), "succ_undisturbed": int(U.sum()), "succ_disturbed": int(D.sum()),
              "b": int(sum(r["b"] for r in rows)), "c": int(sum(r["c"] for r in rows)),
              "diff_pp": 100 * float(D.mean() - U.mean()),
              "scene_bootstrap_ci95_pp": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]}
    for r in rows:
        r.pop("_su"), r.pop("_sd")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pooled.json").write_text(json.dumps(pooled, indent=1) + "\n", encoding="utf-8")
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
             "，配对仍按场景和种子，但这些条目的差别不全是移动造成的（原因见下）。")
    L += ["", f"**看了上面的结果之后加的（计划里没有）：**", "",
          f"- 差 < 1e-4 太严：`DISTURB_CM=0` 的冒烟两条和无扰动那次逐步走的是同一条轨迹（步数、调用、结果都一样），"
          f"在线风险仍差到 0.002（GPU 运算不完全确定）。改用容差 {TOL}（它的 5 倍）："]
    for r in rows:
        L.append(f"  - {c16.GROUP_ZH[r['group']]}：移动前同一轨迹 {r['same_before_trigger_tol']}（这些条里 b / c = "
                 f"{r['same_tol_b_c'][0]} / {r['same_tol_b_c'][1]}）；其余的第一次差超过 {TOL} 的步中位 "
                 f"{f1(r['first_diverge_step_median'])}，触发步中位 {f1(r['trigger_step_median'])}。")
    L.append("- 为什么会分开：lerobot_eval 只在开头设一次 torch 的随机种子（`lerobot_eval.py:833`），每条 episode 的种子只传给环境，"
             "所以 SmolVLA 每次查询用的随机噪声来自整个运行共用的一串随机数。只要某一条在两次运行里调用模型的次数不同，"
             "后面每一条用到的噪声就都错开了。逐组看（第一条调用次数不同的 episode → 第一条在第 1 步风险就差超过容差的 episode；"
             "第 1 步就不同的条数）：" + "；".join(f"{c16.GROUP_ZH[r['group']]} {r['first_episode_calls_differ']} → "
             f"{r['first_episode_risk_differs_at_step1']}（{r['episodes_risk_differs_at_step1']} 条）" for r in rows) + "。"
             "所以除了每组最前面几条，配对的两条是\"同一场景、不同的策略噪声\"，差别里混有策略本身的随机性（它不偏向哪一边）。")
    L.append(f"- 五组合计：成功 {pooled['succ_undisturbed']} → {pooled['succ_disturbed']}（共 {pooled['episodes']} 对），"
             f"b / c = {pooled['b']} / {pooled['c']}，成功率差 {pooled['diff_pp']:+.1f} 个百分点，按场景 bootstrap 95% "
             f"{pooled['scene_bootstrap_ci95_pp'][0]:+.1f} 到 {pooled['scene_bootstrap_ci95_pp'][1]:+.1f}"
             "（每次抽 50 个场景，每个场景带上它的五组配对，10000 次，随机种子 0）。")
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
