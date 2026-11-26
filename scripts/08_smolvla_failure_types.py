"""Failure types for a 07_run_smolvla_batch.sh run, from the recorded robot state (no learning).

Reuses the state features of 04_failure_taxonomy.py unchanged (calibrate / features / classify) on the
LeRobot recording instead of an eVTA0 HDF5 file. The recorded fields have the same layout:
  observation.state[:, 0:3]  end-effector position (m)      (LeRobot builds the 8-D LIBERO state as
  observation.state[:, 6:8]  gripper finger qpos            eef pos, axis-angle, finger qpos:
  action[:, 6]               gripper command (> 0 = close)  src/lerobot/sim/integrations/libero.py)
Reference values (grasp height, plate region, workspace) are calibrated from the SAME run's successful
episodes, as 04 does, so nothing is tuned on the failures.

The four classes follow 06_failure_categories.py (team_plan section 5):
  Missed Grasp     no stable lifted hold
  Wrong Placement  stable lifted hold, then the gripper was opened inside the goal (plate) region
  Dropped Object   stable lifted hold that ended (slip or open) outside the goal region
  Other/Unclear    anything else (for example still holding at timeout)
  Timeout          separate flag: the episode ran to the step limit
06 additionally checks that the bowl moved rigidly with the gripper by tracking its rim in the wrist
image; that check is NOT ported here (the SmolVLA recordings are 360x360 video, its pixel thresholds were
set on eVTA0's 256x256 frames). So "stable hold" here is state-only, and a reviewer CSV from looking at
the frames is compared against it row by row.

    python scripts/08_smolvla_failure_types.py --run-dir outputs/smolvla_batch_YYYYmmdd_HHMMSS \
        [--review data/labels/<run>_review.csv]
Writes <run>/failure_types.csv and <run>/failure_types_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("failure_taxonomy_04", HERE / "04_failure_taxonomy.py")
t04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t04)

CATS = ["Missed Grasp", "Dropped Object", "Wrong Placement", "Other/Unclear"]


def load_episode(ep_dir: Path, episode: int, success: bool) -> dict:
    parquet = sorted(ep_dir.glob("data/chunk-*/file-*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parquet])
    s = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
    a = np.stack(df["action"].to_numpy()).astype(np.float64)
    return {"key": f"episode_{episode:03d}", "success": success, "pos": s[:, :3],
            "width": s[:, 6] - s[:, 7], "close_cmd": a[:, 6] > 0, "T": len(s)}


def four_class(f: dict) -> tuple[str, str]:
    """Same decision order as 06_failure_categories.auto_category, with the state-only stable hold."""
    if f["n_stable_holds"] == 0:
        return "Missed Grasp", "no stable lifted hold (state only)"
    if f["first_goal_release_t"] is not None:
        return "Wrong Placement", f"stable hold, gripper opened inside the plate region at t={f['first_goal_release_t']}"
    first_end = f["hold_endings"].split(";")[0].split("@")[0] if f["hold_endings"] else ""
    if first_end in ("slip", "open"):
        return "Dropped Object", f"stable hold ended by '{first_end}' outside the plate region"
    return "Other/Unclear", f"stable hold, neither opened at the plate nor lost before it (hold endings: {f['hold_endings']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--review", type=Path, default=None)
    a = ap.parse_args()
    run = a.run_dir
    rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
    task_dir = next(iter(sorted((run / "recordings").glob("*_*"))))
    eps = [load_episode(task_dir / f"episode_{int(r['episode']):03d}", int(r["episode"]), r["success"] == "True")
           for r in rows]
    succ = [d for d in eps if d["success"]]
    if not succ:
        raise SystemExit("no successful episode to calibrate the reference values on")
    ref = t04.calibrate(succ)
    review = {}
    if a.review is not None:
        review = {int(r["episode"]): r for r in csv.DictReader(open(a.review, encoding="utf-8"))}

    out = []
    for d in eps:
        if d["success"]:
            continue
        f = t04.features(d, ref)
        typ, sub, why04 = t04.classify(f)
        cat, why = four_class(f)
        ep = int(d["key"].split("_")[1])
        rv = review.get(ep, {})
        out.append({
            "episode": ep, "T": d["T"], "timeout": d["T"] >= 280,
            "auto_category": cat, "auto_reason": why, "type_04": typ, "subtype_04": sub,
            "first_close_t": f["first_close_t"], "first_close_dz_m": f["first_close_dz"],
            "first_empty_close_t": f["first_empty_close_t"], "first_stable_hold_t": f["first_stable_hold_t"],
            "hold_endings": f["hold_endings"], "first_goal_release_t": f["first_goal_release_t"],
            "reached_goal_holding": f["reached_goal_holding"], "final_in_goal": f["final_in_goal"],
            "final_holding": f["final_holding"], "final_width_m": f["final_width"], "n_close_cmds": f["n_close_cmds"],
            "flags_04": t04.flags(f),
            "reviewer_category": rv.get("reviewer_category", ""), "visual_note": rv.get("visual_note", ""),
            "agree": (rv.get("reviewer_category") == cat) if rv else "",
        })
    with open(run / "failure_types.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    reviewed = [r for r in out if r["reviewer_category"]]
    summary = {
        "run_dir": str(run),
        "n_failures": len(out),
        "n_timeout": sum(r["timeout"] for r in out),
        "auto_counts": {c: sum(r["auto_category"] == c for r in out) for c in CATS},
        "reviewer_counts": {c: sum(r["reviewer_category"] == c for r in out) for c in CATS} if reviewed else None,
        "n_reviewed": len(reviewed),
        "n_agree": sum(r["agree"] is True for r in reviewed),
        "disagreements": [{k: r[k] for k in ("episode", "auto_category", "reviewer_category", "auto_reason",
                                             "visual_note")} for r in reviewed if r["agree"] is False],
        "subtypes_04": dict(Counter(f"{r['type_04']}/{r['subtype_04']}" for r in out)),
        "reference_from_successes": ref,
    }
    (run / "failure_types_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
