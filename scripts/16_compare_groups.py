"""Compare the 实验 2 groups over several seeds (docs/plan_2026-11-27.md, step 3; the methods were fixed there before
the runs).

Groups, read from each run (batch_summary.json's n_action_steps and the tag 07 puts in the folder name):
    default = n_action_steps 50 (the checkpoint's own value), A = 5, B = 10, C = 20, D = 20 with the risk rule (riskD_).
A riskShadow_ run (risk only logged, SmolVLA never replans because of it) counts as the group of its n_action_steps.
The seed of a run is the seed of its episode 0 (07: episode k uses LIBERO initial state k and seed SEED+k), so every
run has the same 50 initial scenes and the runs of one seed differ only in the group.

Each (group, seed) must appear once, and every run must have episodes 0..N-1 with initial state k for episode k.

Reported:
- successes per group and seed; per group over all seeds, with a Wilson 95% interval that treats the episodes as
  independent (they are not: the same 50 scenes repeat in every seed, see below);
- the comparisons fixed in the plan: A, B, C, D each vs default; D vs A, D vs B, D vs C; A vs C. "X vs Y" pairs the
  episodes with the same scene and seed. b = Y succeeded and X failed, c = Y failed and X succeeded, over all
  seeds that both groups have; exact two-sided McNemar p of b against b + c; Holm-corrected over the 8 comparisons;
  and a bootstrap 95% interval for success(X) - success(Y) that resamples the 50 scenes with replacement, each
  scene taking all its seeds along (the same resampled scenes for every comparison). The plan calls a difference
  significant when that interval excludes 0 and the Holm p < 0.05. McNemar treats the scene-seed pairs as
  independent, which overstates the evidence when a scene behaves the same in every seed; the scene bootstrap does not;
- VLA calls per episode (all / successes / failures, counted by 07a) and mean steps, per group;
- the number of successes per scene over all groups and seeds (hard scenes);
- failure types per group where 08 has been run on the runs (08's final counts).
Seconds are not compared: the plan runs the extra seeds two at a time (09 compares seconds within one seed).

    python scripts/16_compare_groups.py --runs outputs/smolvla_batch_*riskShadow_* outputs/smolvla_batch_*riskD_* \
        --out outputs/exp2_multiseed
Writes runs.csv, comparisons.csv, scenes.csv, summary.json and report.md to --out.
Reads only files that are in git (batch_summary.json, batch_episodes.csv, run_meta.txt, failure_types_summary.json).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GROUPS = ["default", "A", "B", "C", "D"]
GROUP_NAS = {"default": 50, "A": 5, "B": 10, "C": 20, "D": 20}
GROUP_ZH = {"default": "默认（每 50 步）", "A": "A（每 5 步）", "B": "B（每 10 步）", "C": "C（每 20 步）",
            "D": "D（每 20 步，风险高时提前）"}
# fixed in docs/plan_2026-11-27.md before the runs: (X, Y) = X compared with Y
COMPARISONS = [("A", "default"), ("B", "default"), ("C", "default"), ("D", "default"),
               ("D", "A"), ("D", "B"), ("D", "C"), ("A", "C")]
N_BOOT = 10000
BOOT_SEED = 0


def load_module(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c09 = load_module("c09", "09_compare_batches.py")


def group_of(d: dict) -> str:
    nas, name = int(d["summary"]["policy_n_action_steps"]), d["run"].name
    if "_sig" in name:
        raise SystemExit(f"{name}: a signal run (extra action samples per query); not one of the five groups")
    if "_riskD_" in name:
        if nas != GROUP_NAS["D"]:
            raise SystemExit(f"{name}: riskD_ run with n_action_steps {nas}, expected {GROUP_NAS['D']}")
        return "D"
    for g in ["default", "A", "B", "C"]:
        if nas == GROUP_NAS[g]:
            return g
    raise SystemExit(f"{name}: n_action_steps {nas} is none of the groups")


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def mean(xs) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs)) if xs else float("nan")


def fmt(x: float, nd: int = 1) -> str:
    return "" if x != x else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="07 runs, one per group and seed")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    runs: dict[tuple[str, int], dict] = {}
    n_eps = None
    for path in a.runs:
        d = c09.load_run(path)
        g = group_of(d)
        eps = d["eps"]
        if sorted(eps) != list(range(len(eps))):
            raise SystemExit(f"{path}: episodes are not numbered 0..n-1")
        seed = eps[0]["seed"]
        for k, e in eps.items():
            if e["init"] != k or e["seed"] != seed + k:
                raise SystemExit(f"{path} episode {k}: init state {e['init']} / seed {e['seed']}, "
                                 f"expected {k} / {seed + k}")
            if e["calls"] is None:
                raise SystemExit(f"{path}: VLA calls were not counted by 07a")
        if n_eps is None:
            n_eps = len(eps)
        elif len(eps) != n_eps:
            raise SystemExit(f"{path}: {len(eps)} episodes, other runs have {n_eps}")
        if (g, seed) in runs:
            raise SystemExit(f"group {g} seed {seed} given twice: {runs[(g, seed)]['run']} and {path}")
        d["group"], d["seed"], d["gpu"] = g, seed, c09.gpu_of(path)
        d["condition"] = c09.condition_of(path)
        other = next(iter(runs.values()), None)
        if other is not None and other["condition"] != d["condition"]:
            raise SystemExit(f"{path}: condition '{d['condition'] or '无扰动'}', but {other['run']} has "
                             f"'{other['condition'] or '无扰动'}'; compare one Exp 2 condition at a time")
        runs[(g, seed)] = d
    seeds = sorted({s for _, s in runs})
    condition = next(iter(runs.values()))["condition"] or "无扰动"
    groups = [g for g in GROUPS if any(k[0] == g for k in runs)]
    gpus = sorted({d["gpu"] for d in runs.values()})
    scenes = list(range(n_eps))

    def succ(g: str, s: int) -> np.ndarray:
        return np.array([runs[(g, s)]["eps"][k]["success"] for k in scenes], dtype=int)

    # per run
    run_rows = []
    for g in groups:
        for s in seeds:
            if (g, s) not in runs:
                continue
            d = runs[(g, s)]
            e = list(d["eps"].values())
            ft = d["failure_types"] or {}
            run_rows.append({
                "group": g, "seed": s, "run": d["run"].name, "gpu": d["gpu"], "episodes": len(e),
                "successes": sum(x["success"] for x in e),
                "mean_steps_all": round(mean(x["steps"] for x in e), 1),
                "mean_steps_success": round(mean(x["steps"] for x in e if x["success"]), 1),
                "mean_calls_all": round(mean(x["calls"] for x in e), 2),
                "mean_calls_success": round(mean(x["calls"] for x in e if x["success"]), 2),
                "mean_calls_failure": round(mean(x["calls"] for x in e if not x["success"]), 2),
                **{c: ft.get(c, "") for c in c09.CATS},
            })

    # per group over seeds
    group_rows = []
    for g in groups:
        e = [x for s in seeds if (g, s) in runs for x in runs[(g, s)]["eps"].values()]
        k, n = sum(x["success"] for x in e), len(e)
        lo, hi = c09.wilson(k, n)
        fts = [runs[(g, s)]["failure_types"] for s in seeds if (g, s) in runs]
        typed = all(f is not None for f in fts)
        group_rows.append({
            "group": g, "seeds": [s for s in seeds if (g, s) in runs],
            "per_seed": {s: int(succ(g, s).sum()) for s in seeds if (g, s) in runs},
            "successes": k, "episodes": n, "success_pc": round(100 * k / n, 1),
            "wilson95_pc_ignoring_scene_clusters": [round(lo, 1), round(hi, 1)],
            "mean_steps_all": round(mean(x["steps"] for x in e), 1),
            "mean_steps_success": round(mean(x["steps"] for x in e if x["success"]), 1),
            "mean_calls_all": round(mean(x["calls"] for x in e), 2),
            "mean_calls_success": round(mean(x["calls"] for x in e if x["success"]), 2),
            "mean_calls_failure": round(mean(x["calls"] for x in e if not x["success"]), 2),
            "failure_types": ({c: sum(f[c] for f in fts) for c in c09.CATS} if typed else None),
        })

    # comparisons
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n_eps, size=(N_BOOT, n_eps))
    comp_rows = []
    for x, y in COMPARISONS:
        if x not in groups or y not in groups:
            continue
        common = [s for s in seeds if (x, s) in runs and (y, s) in runs]
        if not common:
            continue
        sx = np.stack([succ(x, s) for s in common], axis=1)  # scenes x seeds
        sy = np.stack([succ(y, s) for s in common], axis=1)
        b = int(((sy == 1) & (sx == 0)).sum())
        c = int(((sy == 0) & (sx == 1)).sum())
        per_scene = (sx - sy).sum(axis=1)                      # successes of X minus Y in each scene
        diff = per_scene.sum() / sx.size
        boot = per_scene[boot_idx].sum(axis=1) / sx.size
        lo, hi = np.percentile(boot, [2.5, 97.5])
        comp_rows.append({
            "comparison": f"{x} vs {y}", "x": x, "y": y, "seeds": common,
            "per_seed_b_c": {s: [int(((sy[:, i] == 1) & (sx[:, i] == 0)).sum()),
                                 int(((sy[:, i] == 0) & (sx[:, i] == 1)).sum())] for i, s in enumerate(common)},
            "x_successes": int(sx.sum()), "y_successes": int(sy.sum()), "pairs": int(sx.size),
            "b_y_ok_x_fail": b, "c_y_fail_x_ok": c, "mcnemar_p": c09.mcnemar_exact(b, c),
            "diff_pc": round(100 * diff, 1),
            "scene_bootstrap95_pc": [round(100 * float(lo), 1), round(100 * float(hi), 1)],
            "scenes_where_x_better": int((per_scene > 0).sum()), "scenes_where_y_better": int((per_scene < 0).sum()),
        })
    for r, p in zip(comp_rows, holm([r["mcnemar_p"] for r in comp_rows])):
        r["holm_p"] = p
        lo, hi = r["scene_bootstrap95_pc"]
        r["significant"] = bool((lo > 0 or hi < 0) and p < 0.05)

    # scenes
    scene_rows = []
    for k in scenes:
        row = {"scene": k}
        tot = n = 0
        for g in groups:
            got = [int(runs[(g, s)]["eps"][k]["success"]) for s in seeds if (g, s) in runs]
            row[g] = sum(got)
            row[f"{g}_of"] = len(got)
            tot, n = tot + sum(got), n + len(got)
        row["total"], row["of"] = tot, n
        scene_rows.append(row)

    # write
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(run_rows)
    with open(a.out / "comparisons.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["comparison", "seeds", "x_successes", "y_successes", "pairs", "b_y_ok_x_fail", "c_y_fail_x_ok",
                "mcnemar_p", "holm_p", "diff_pc", "scene_bootstrap95_pc", "significant",
                "scenes_where_x_better", "scenes_where_y_better", "per_seed_b_c"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in comp_rows:
            w.writerow({**r, "seeds": " ".join(map(str, r["seeds"])),
                        "scene_bootstrap95_pc": f"{r['scene_bootstrap95_pc'][0]} to {r['scene_bootstrap95_pc'][1]}",
                        "per_seed_b_c": json.dumps(r["per_seed_b_c"])})
    with open(a.out / "scenes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scene_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(scene_rows)
    (a.out / "summary.json").write_text(json.dumps({
        "runs": {f"{g} seed {s}": d["run"].as_posix() for (g, s), d in sorted(runs.items())},
        "condition": condition, "seeds": seeds, "groups": groups, "gpus": gpus, "episodes_per_run": n_eps,
        "bootstrap": {"replicates": N_BOOT, "rng_seed": BOOT_SEED, "unit": "initial scene (all its seeds together)"},
        "per_run": run_rows, "per_group": group_rows, "comparisons": comp_rows, "scenes": scene_rows,
    }, indent=2) + "\n", encoding="utf-8")

    L = [f"条件：{condition}。种子：{', '.join(map(str, seeds))}；每组每个种子 {n_eps} 条（初始场景 0–{n_eps - 1}）；"
         f"GPU：{', '.join(gpus)}。", ""]
    L += ["| 组 | " + " | ".join(f"seed {s}" for s in seeds) + " | 合计 | 成功率（Wilson 95%，未考虑场景成簇） "
          "| 平均步数（全部 / 成功） | 每条 VLA 调用（全部 / 成功 / 失败） | 没抓到碗 | 掉落 | 放错位置 | 其他 |"]
    L.append("|" + "---|" * (L[-1].count("|") - 1))
    for r in group_rows:
        ft = r["failure_types"]
        cells = [str(r["per_seed"].get(s, "")) + (f"/{n_eps}" if s in r["per_seed"] else "") for s in seeds]
        lo, hi = r["wilson95_pc_ignoring_scene_clusters"]
        L.append(f"| {GROUP_ZH[r['group']]} | " + " | ".join(cells) + f" | {r['successes']}/{r['episodes']} "
                 f"| {r['success_pc']}% ({lo}–{hi}) | {r['mean_steps_all']} / {r['mean_steps_success']} "
                 f"| {r['mean_calls_all']} / {r['mean_calls_success']} / {fmt(r['mean_calls_failure'], 2)} | "
                 + (" | ".join(str(ft[c]) for c in c09.CATS) if ft else " |  |  | ") + " |")
    L += ["", "事先定好的比较（X 对 Y，同一场景、同一种子配对）：", "",
          "| 比较 | 种子 | X 成功 / Y 成功 | b（Y 成 X 败） | c（Y 败 X 成） | 精确 McNemar p | Holm p "
          "| 成功率差 X−Y | 按场景 bootstrap 95% | 显著 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in comp_rows:
        lo, hi = r["scene_bootstrap95_pc"]
        L.append(f"| {r['x']} 对 {r['y']} | {', '.join(map(str, r['seeds']))} | {r['x_successes']} / "
                 f"{r['y_successes']}（共 {r['pairs']}） | {r['b_y_ok_x_fail']} | {r['c_y_fail_x_ok']} "
                 f"| {r['mcnemar_p']:.2g} | {r['holm_p']:.2g} | {r['diff_pc']:+.1f} 个百分点 "
                 f"| {lo:+.1f} 到 {hi:+.1f} | {'是' if r['significant'] else '否'} |")
    hard = sorted(scene_rows, key=lambda r: (r["total"], r["scene"]))
    never = [r["scene"] for r in scene_rows if r["total"] == 0]
    always = [r["scene"] for r in scene_rows if r["total"] == r["of"]]
    L += ["", f"难场景（所有组、所有种子合计成功次数最少的 10 个，满分 {scene_rows[0]['of']}）：", "",
          "| 场景 | " + " | ".join(groups) + " | 合计 |", "|" + "---|" * (len(groups) + 2)]
    for r in hard[:10]:
        L.append(f"| {r['scene']} | " + " | ".join(f"{r[g]}/{r[g + '_of']}" for g in groups)
                 + f" | {r['total']}/{r['of']} |")
    L += ["", f"从未成功的场景：{never if never else '无'}；每次都成功的场景：{len(always)} 个。", "",
          "b、c 按同一场景、同一种子配对计数。精确 McNemar 把这些配对当作相互独立；同一场景在不同种子里往往结果相同，"
          "所以它会高估证据。按场景重抽样的 bootstrap（每次抽 50 个场景，每个场景带上它的全部种子，"
          f"{N_BOOT} 次，随机种子 {BOOT_SEED}）考虑了这一点。按计划，只有 bootstrap 区间不含 0、且 Holm 校正后 "
          "p < 0.05 才算显著。失败类型来自 08（规则；看过图的组用复核后的结果），空白表示有运行还没分类。"
          "秒数不在这里比较（加种子的运行是两路同时跑的）。"]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
