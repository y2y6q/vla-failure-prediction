"""Compare several 07_run_smolvla_batch.sh runs that used the same initial states (team_plan 实验 2, no disturbance).

Per run: n_action_steps (how many actions of each predicted chunk are executed before SmolVLA is queried again),
successes / episodes with a Wilson 95% interval, mean steps over all episodes and over successes, mean wall
seconds per episode, mean VLA calls per episode (counted by 07a where the run has the count, otherwise the value
implied by the step count, ceil(steps / n_action_steps)), and the failure-type counts of 08 when that has been run.

Each run is also compared with a reference run episode by episode. Episode k of every 07 run starts from LIBERO
initial state k with seed SEED+k, so the pairs share the initial scene; the script stops if they do not. Reported:
b = reference succeeded and this run failed, c = reference failed and this run succeeded, and the exact two-sided
McNemar p-value (binomial test of b against b+c at 0.5); and how many episodes have exactly the same success and
step count as the reference (a replay check when the run should reproduce the reference, e.g. with signals on).

    python scripts/09_compare_batches.py --ref outputs/smolvla_batch_<ts> \
        --runs outputs/smolvla_batch_nas5_<ts> outputs/smolvla_batch_nas10_<ts> ... --out outputs/exp2_no_disturbance
Writes comparison.csv, comparison.json and comparison.md (a table to paste into the README or paper) to --out.
Reads only files that are in git (batch_summary.json, batch_episodes.csv, failure_types_summary.json, and the
risk_config.json of risk runs, for the group label).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

CATS = ["Missed Grasp", "Dropped Object", "Wrong Placement", "Other/Unclear"]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Same interval as 07b (and LeRobot's pc_success_ci95), in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_run(run: Path) -> dict:
    summary = json.loads((run / "batch_summary.json").read_text())
    if not summary.get("all_checks_ok"):
        raise SystemExit(f"{run}: 07b checks did not all pass; look at batch_summary.json first")
    rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
    eps = {}
    for r in rows:
        calls = r.get("vla_calls") or ""
        eps[int(r["episode"])] = {
            "seed": int(r["seed"]), "init": int(r["init_state_index"]), "success": r["success"] == "True",
            "steps": int(r["n_steps"]), "wall_s": float(r["wall_s"]),
            "calls": int(calls) if calls not in ("", "None") else None,
            "calls_expected": float(r["vla_calls_expected"]),
        }
    ft = run / "failure_types_summary.json"
    return {"run": run, "summary": summary, "eps": eps,
            "failure_types": json.loads(ft.read_text())["final_counts"] if ft.exists() else None}


def condition_of(run: Path) -> str:
    """Exp 2 condition from the folder tag 07 adds with DISTURB_CM (disturbXcm_); "" = no disturbance."""
    import re
    m = re.search(r"_disturb([0-9.]+)cm_", run.name)
    if not m:
        return ""
    return f"碗移动 {m.group(1)} cm" if float(m.group(1)) > 0 else "扰动只记录、不移动"


def risk_kind(run: Path) -> str | None:
    """The risk config's kind ("internal_mlp" for D', 25_dprime.py; None for Exp 1's CNN-feature MLP)."""
    p = run / "risk_config.json"
    return json.loads(p.read_text(encoding="utf-8")).get("kind") if p.exists() else None


def label_of(d: dict) -> str:
    """Group label from the run folder's tags (07 adds sigK_ / riskD_ / riskShadow_ / disturbXcm_ to the name), and
    for risk runs whose risk_config.json says "kind": "internal_mlp", that the risk came from SmolVLA's internal
    features (D' and its calibration run C')."""
    name, nas = d["run"].name, d["summary"]["policy_n_action_steps"]
    cond = condition_of(d["run"])
    cond = f"；{cond}" if cond else ""
    internal = risk_kind(d["run"]) == "internal_mlp"
    if "_riskD_" in name:
        return f"{nas}，内部特征风险高时提前（D′ 组{cond}）" if internal else f"{nas}，风险高时提前（D 组{cond}）"
    if "_riskShadow_" in name:
        return f"{nas}（只记内部特征风险{cond}）" if internal else f"{nas}（只记风险{cond}）"
    if "_sig" in name:
        return f"{nas}（带信号{cond}）"
    return f"{nas}（{cond[1:]}）" if cond else str(nas)


def gpu_of(run: Path) -> str:
    meta = run / "run_meta.txt"
    if not meta.exists():
        return ""
    names = [ln.split(",")[0].strip() for ln in meta.read_text(encoding="utf-8").splitlines() if ln.startswith("NVIDIA")]
    return names[0].replace("NVIDIA ", "").replace("GeForce ", "") if names else ""


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def describe(d: dict) -> dict:
    eps = d["eps"].values()
    n, k = len(eps), sum(e["success"] for e in eps)
    lo, hi = wilson(k, n)
    counted = all(e["calls"] is not None for e in eps)
    row = {
        "run": d["run"].name,
        "group": label_of(d),
        "gpu": gpu_of(d["run"]),
        "n_action_steps": d["summary"]["policy_n_action_steps"],
        "episodes": n,
        "successes": k,
        "success_pc": round(100 * k / n, 1),
        "success_ci95_pc": f"{lo:.1f}-{hi:.1f}",
        "mean_steps_all": round(mean([e["steps"] for e in eps]), 1),
        "mean_steps_success": round(mean([e["steps"] for e in eps if e["success"]]), 1),
        "mean_wall_s_per_episode": round(mean([e["wall_s"] for e in eps]), 1),
        "mean_vla_calls": round(mean([e["calls"] if counted else e["calls_expected"] for e in eps]), 2),
        "vla_calls_source": "counted by 07a" if counted else "ceil(steps / n_action_steps)",
        "timeouts": sum(e["steps"] >= d["summary"]["max_steps"] for e in eps),
    }
    for c in CATS:
        row[c] = d["failure_types"][c] if d["failure_types"] else ""
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True, help="reference run, e.g. the checkpoint default")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ref = load_run(a.ref)
    runs = [load_run(r) for r in a.runs]
    rows = [{**describe(ref), "vs_ref_b_ref_ok_run_fail": "", "vs_ref_c_ref_fail_run_ok": "", "mcnemar_p": "",
             "same_success_and_steps_as_ref": ""}]
    for d in runs:
        if set(d["eps"]) != set(ref["eps"]):
            raise SystemExit(f"{d['run']}: different episode numbers than the reference")
        for k, e in d["eps"].items():
            r = ref["eps"][k]
            if (e["seed"], e["init"]) != (r["seed"], r["init"]):
                raise SystemExit(f"{d['run']} episode {k}: seed/init state differ from the reference")
        b = sum(ref["eps"][k]["success"] and not e["success"] for k, e in d["eps"].items())
        c = sum(not ref["eps"][k]["success"] and e["success"] for k, e in d["eps"].items())
        same = sum((e["success"], e["steps"]) == (ref["eps"][k]["success"], ref["eps"][k]["steps"])
                   for k, e in d["eps"].items())
        rows.append({**describe(d), "vs_ref_b_ref_ok_run_fail": b, "vs_ref_c_ref_fail_run_ok": c,
                     "mcnemar_p": f"{mcnemar_exact(b, c):.2g}", "same_success_and_steps_as_ref": same})
    rows.sort(key=lambda r: (r["n_action_steps"], r["group"]))

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (a.out / "comparison.json").write_text(json.dumps(
        {"reference": a.ref.as_posix(), "runs": [r.as_posix() for r in a.runs], "rows": rows}, indent=2) + "\n")
    head = ("| 每多少步重新查询 SmolVLA (n_action_steps) | GPU | 成功 | 成功率 (95% CI) | 平均步数（全部 / 成功） "
            "| 每条平均秒数 | 每条平均 VLA 调用 | 与参考配对 b / c, p | 没抓到碗 | 掉落 | 放错位置 | 其他 |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        pair = ("参考" if r["run"] == a.ref.name else
                f"{r['vs_ref_b_ref_ok_run_fail']} / {r['vs_ref_c_ref_fail_run_ok']}, p={r['mcnemar_p']}")
        lines.append(f"| {r['group']} | {r['gpu']} | {r['successes']}/{r['episodes']} | {r['success_pc']}% "
                     f"({r['success_ci95_pc']}) | {r['mean_steps_all']} / {r['mean_steps_success']} "
                     f"| {r['mean_wall_s_per_episode']} | {r['mean_vla_calls']}"
                     f"{'' if r['vla_calls_source'] == 'counted by 07a' else '*'} | {pair} "
                     f"| {r['Missed Grasp']} | {r['Dropped Object']} | {r['Wrong Placement']} | {r['Other/Unclear']} |")
    note = ("\nb = 参考成功、这一组失败的初始场景数；c = 参考失败、这一组成功的数；p = 精确 McNemar 检验（双侧）。"
            "失败类型来自 08（状态规则 + 看图复核），空白表示这一组还没分类。"
            "带 * 的调用次数不是数出来的，而是按 ceil(步数 / n_action_steps) 算的（这组跑的时候 07a 还没有计数）。\n")
    (a.out / "comparison.md").write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the table has Chinese headers; Windows consoles default to cp1252
    print("\n".join(lines))


if __name__ == "__main__":
    main()
