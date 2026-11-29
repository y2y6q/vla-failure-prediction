"""New direction (11-29), check of the online internal-signal shadow (07 INTERNAL_SHADOW=1, 07a VLA_INTERNAL_SHADOW).

For each episode of a shadow run (its recordings/<task>/internal_shadow/episode_XXX.npz):

  1. Bookkeeping: the npz noise tag is the run folder name (22's seed for --batch 1), one shadow row per step,
     queried steps = model_queries in episodes.jsonl, exec_action = the action the recording stores (parquet).
  2. Replay: the shadow must not change what SmolVLA does. Against a reference run with the same seed and settings
     (e.g. smolvla_batch_20261126_034050, seed 1000, checkpoint default): same success and step count, and the
     executed actions step by step (max |diff|; known GPU nondeterminism between runs is about 1e-3).
  3. Online vs offline: 22 run on the same recordings with --batch 1 (same noise seeds) differs from the shadow only
     by the frames (raw vs AV1 mp4). Per step: cosine similarity of feat_meanH (10 x 720, flattened) and its relative
     L2 difference, |diff| of the mean flow-matching loss (fm_draw mean) and of act0. For scale, the same differences
     between consecutive online steps (t vs t + 1), and the correlation of the per-step fm between online and offline.
  4. Cost: shadow_ms per step (median, 90th percentile, sum per episode) and the episode wall time vs the reference.

    python scripts/24_internal_shadow_check.py --run outputs/smolvla_batch_intShadow_<ts> \
        --offline /scratch/$USER/vla_internal_shadowcheck --ref outputs/smolvla_batch_20261126_034050 \
        --out outputs/exp3_internal/shadow_check.json
--offline is 22's --out (the folder that holds <run name>/episode_XXX.npz). Prints a summary and writes --out.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


def task_dir(run: Path) -> Path:
    d = sorted((run / "recordings").glob("*_*"))
    if len(d) != 1:
        raise SystemExit(f"{run}: expected one task folder in recordings/, got {d}")
    return d[0]


def parquet_actions(run: Path, ep: int) -> np.ndarray:
    files = sorted((task_dir(run) / f"episode_{ep:03d}").glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"{run.name} episode {ep}: no parquet")
    df = pd.concat([pd.read_parquet(p) for p in files])
    return np.stack(df["action"].to_numpy()).astype(np.float32)


def episodes_csv(run: Path) -> dict:
    return {int(r["episode"]): r for r in csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8"))}


def episodes_jsonl(run: Path) -> dict:
    out = {}
    for line in open(task_dir(run) / "episodes.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[int(r["episode"])] = r
    return out


def q(x, ps=(0, 50, 90, 100)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(x, p)), 6) for p in ps}


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def rel_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the 07 INTERNAL_SHADOW=1 run folder")
    ap.add_argument("--offline", type=Path, required=True, help="22's --out for this run, run with --batch 1")
    ap.add_argument("--ref", type=Path, help="a reference run with the same seed and settings, without the shadow")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run = a.run.resolve()
    shadow = sorted((task_dir(run) / "internal_shadow").glob("episode_*.npz"))
    if not shadow:
        raise SystemExit(f"{run.name}: no internal_shadow/episode_*.npz")
    rows_csv, rows_js = episodes_csv(run), episodes_jsonl(run)
    ref_csv = episodes_csv(a.ref.resolve()) if a.ref else {}
    res = {"run": run.name, "offline": str(a.offline), "ref": a.ref.name if a.ref else None, "episodes": []}
    for f in shadow:
        ep = int(f.stem.split("_")[1])
        z = dict(np.load(f))
        T = int(z["n_frames"])
        r = {"episode": ep, "n_steps": T, "success": bool(z["success"])}
        # 1. bookkeeping
        js = rows_js[ep]
        pq = parquet_actions(run, ep)
        r["noise_tag_ok"] = str(z["noise_tag"]) == run.name
        r["rows_ok"] = all(len(z[k]) == T for k in ("feat_meanH", "fm_draw", "act0", "exec_action", "queried",
                                                     "shadow_ms")) and np.array_equal(z["steps"], np.arange(T))
        r["queries"] = {"queried_steps": int(z["queried"].sum()), "q_feat": int(len(z["q_steps"])),
                        "model_queries": js.get("model_queries"),
                        "q_steps_head": z["q_steps"][:8].tolist()}
        r["queries_ok"] = r["queries"]["queried_steps"] == r["queries"]["q_feat"] == js.get("model_queries")
        r["exec_vs_parquet_max_abs"] = float(np.abs(z["exec_action"] - pq).max()) if len(pq) == T else None
        r["csv_agrees"] = (rows_csv[ep]["success"] == str(bool(z["success"])) and int(rows_csv[ep]["n_steps"]) == T)
        # 2. replay against the reference run
        if a.ref:
            rc = ref_csv[ep]
            pr = parquet_actions(a.ref.resolve(), ep)
            n = min(len(pr), len(pq))
            d = np.abs(pr[:n] - pq[:n]).max(1)
            r["replay"] = {"ref_success": rc["success"] == "True", "ref_n_steps": int(rc["n_steps"]),
                           "same_success_and_steps": rc["success"] == str(bool(z["success"])) and
                           int(rc["n_steps"]) == T,
                           "action_max_abs": round(float(d.max()), 6),
                           "action_max_abs_first_20": round(float(d[:20].max()), 6),
                           "first_step_over_1e-3": int(np.argmax(d > 1e-3)) if (d > 1e-3).any() else None,
                           "ref_wall_s": float(rc["wall_s"]), "wall_s": js.get("wall_s")}
        # 3. online vs offline (22 --batch 1)
        off_f = a.offline / run.name / f"episode_{ep:03d}.npz"
        if off_f.exists():
            o = dict(np.load(off_f))
            if not np.array_equal(o["steps"], np.arange(T)):
                raise SystemExit(f"{off_f}: steps are not 0..{T - 1} (run 22 with --stride 1)")
            fm_on, fm_off = z["fm_draw"].mean(1), o["fm_draw"].mean(1)
            cos = cos_rows(z["feat_meanH"], o["feat_meanH"])
            rel = rel_rows(z["feat_meanH"], o["feat_meanH"])
            cos_next = cos_rows(z["feat_meanH"][1:], z["feat_meanH"][:-1])
            rel_next = rel_rows(z["feat_meanH"][1:], z["feat_meanH"][:-1])
            r["online_vs_offline"] = {
                "feat_meanH_cos": q(cos), "feat_meanH_rel_l2": q(rel),
                "consecutive_online_cos": q(cos_next), "consecutive_online_rel_l2": q(rel_next),
                "fm_abs_diff": q(np.abs(fm_on - fm_off)), "fm_online": q(fm_on), "fm_offline": q(fm_off),
                "fm_consecutive_abs_diff": q(np.abs(np.diff(fm_on))),
                "fm_corr": round(float(np.corrcoef(fm_on, fm_off)[0, 1]), 4),
                "act0_abs_diff": q(np.abs(z["act0"] - o["act0"]).max(1)),
                "act0_online_vs_exec": q(np.abs(z["act0"] - z["exec_action"]).max(1)),
                "exec_online_vs_offline_max_abs": float(np.abs(z["exec_action"] - o["exec_action"]).max())}
        else:
            r["online_vs_offline"] = f"missing {off_f}"
        # executed chunk's hidden states (policy noise) vs the shadow's (own noise) at the query steps, for reference
        if len(z["q_steps"]):
            r["query_vs_shadow_cos"] = q(cos_rows(z["q_feat_meanH"], z["feat_meanH"][z["q_steps"]]))
        # 4. cost
        ms = z["shadow_ms"].astype(np.float64)
        r["shadow_ms"] = {**q(ms, (50, 90)), "sum_s": round(float(ms.sum()) / 1000, 1)}
        res["episodes"].append(r)
        print(f"[ep {ep:03d}] " + json.dumps(r), flush=True)
    E = res["episodes"]
    res["all_bookkeeping_ok"] = all(e["noise_tag_ok"] and e["rows_ok"] and e["queries_ok"] and e["csv_agrees"] and
                                    (e["exec_vs_parquet_max_abs"] is not None and
                                     e["exec_vs_parquet_max_abs"] < 1e-5) for e in E)
    if a.ref:
        res["all_replay_same_success_and_steps"] = all(e["replay"]["same_success_and_steps"] for e in E)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[done] bookkeeping ok {res['all_bookkeeping_ok']}, replay same "
          f"{res.get('all_replay_same_success_and_steps')} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
