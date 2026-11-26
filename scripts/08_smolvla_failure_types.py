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
        [--review data/labels/<run>_review.csv] [--frames 39:200,233,258 --frames 44:105,111,279]
Writes <run>/failure_types.csv and <run>/failure_types_summary.json. Each --frames EPISODE:STEP,... also writes
<run>/failure_types_frames/episode_XXX.jpg: front and wrist camera at those steps, each labelled with the state
the rules look at (finger width w in cm, gripper command C = close / O = open, hand height dz in cm relative
to the median height where successful episodes first closed the gripper), for checking a disagreement by eye.

Review CSV columns: episode, reviewer_category (first pass, chosen from the frames before seeing this script's
output), visual_note, reviewer, and optionally adjudicated_category / adjudication_note (filled only after a
disagreement was re-checked on extra frames). final_category = adjudicated_category if given, else the
reviewer's category, else the automatic one.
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
_spec = importlib.util.spec_from_file_location("summarize_batch_07b", HERE / "07b_summarize_batch.py")
t07b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t07b)

CATS = ["Missed Grasp", "Dropped Object", "Wrong Placement", "Other/Unclear"]


def frame_sheet(ep_dir: Path, d: dict, ref: dict, steps: list[int], out: Path, size: int = 260) -> list[int]:
    """Front row(s) above wrist row(s) at the given steps, each tile labelled with the state at that step."""
    steps = [t for t in steps if 0 <= t < d["T"]]
    blocks = []
    for key, name in ((t07b.FRONT, "front"), (t07b.WRIST, "wrist")):
        vp = t07b.video_path(ep_dir, key)
        if vp is None:
            continue
        _, frames = t07b.read_frames(vp, set(steps))
        tiles = []
        for t in steps:
            if t not in frames:
                continue
            dz = (d["pos"][t, 2] - ref["success_close_z_median"]) * 100
            label = (f"{name} t={t} w={d['width'][t] * 100:.1f} {'C' if d['close_cmd'][t] else 'O'} "
                     f"dz={dz:+.1f}")
            tiles.append(t07b.tile(frames[t], size, label, None))
        if tiles:
            blocks.append(t07b.grid(tiles, cols=min(len(tiles), 5)))
    if not blocks:
        return []
    width = max(b.shape[1] for b in blocks)
    blocks = [np.pad(b, ((0, 0), (0, width - b.shape[1]), (0, 0)), constant_values=255) for b in blocks]
    head = np.full((30, width, 3), 255, np.uint8)
    title = f"{d['key']}  w = finger width (cm), C/O = gripper command, dz = hand height vs success grasp (cm)"
    t07b.cv2.putText(head, title, (6, 21), t07b.cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, t07b.cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    t07b.save_jpg(out, np.vstack([head, *blocks]))
    return steps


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
    first = f["hold_endings"].split(";")[0] if f["hold_endings"] else ""
    first_end = first.split("@")[0]
    if first_end in ("slip", "open"):
        return "Dropped Object", (f"first stable hold ended by '{first}' (fingers closed on nothing / gripper opened), "
                                  "and the gripper was never opened inside the plate region")
    return "Other/Unclear", f"stable hold, neither opened at the plate nor lost before it (hold endings: {f['hold_endings']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--review", type=Path, default=None)
    ap.add_argument("--frames", action="append", default=[], metavar="EPISODE:STEP,STEP,...")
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
        adjudicated = rv.get("adjudicated_category") or ""
        final = adjudicated or rv.get("reviewer_category") or cat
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
            "adjudicated_category": adjudicated, "adjudication_note": rv.get("adjudication_note") or "",
            "final_category": final,
        })
    by_key = {int(d["key"].split("_")[1]): d for d in eps}
    sheets = {}
    for spec in a.frames:
        ep_s, steps_s = spec.split(":")
        ep = int(ep_s)
        out_jpg = run / "failure_types_frames" / f"episode_{ep:03d}.jpg"
        used = frame_sheet(task_dir / f"episode_{ep:03d}", by_key[ep], ref, [int(s) for s in steps_s.split(",")],
                           out_jpg)
        sheets[ep] = {"file": str(out_jpg.relative_to(run)), "steps": used}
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
                                             "visual_note", "adjudicated_category", "adjudication_note")}
                          for r in reviewed if r["agree"] is False],
        "final_counts": {c: sum(r["final_category"] == c for r in out) for c in CATS},
        "frame_sheets": sheets,
        "subtypes_04": dict(Counter(f"{r['type_04']}/{r['subtype_04']}" for r in out)),
        "reference_from_successes": ref,
    }
    (run / "failure_types_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
