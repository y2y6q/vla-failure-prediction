"""Rule-based failure-type classification for one eVTA0 LIBERO task file (no learning).

Signals used (all real HDF5 fields):
  obs_robot_states[:, 0:3]  end-effector position (world frame, m)
  obs_robot_states[:, 6:8]  gripper finger qpos; width = s[6] - s[7]
  actions[:, 6]             gripper command (> 0 = close, < 0 = open)
  attrs.success             original binary outcome (the only outcome label used)

Reference values (grasp height, goal/plate region, workspace box) are calibrated from this
file's SUCCESSFUL trajectories only, so nothing about failures is hand-tuned per trajectory.

Taxonomy (primary type = the furthest task stage reached, then how it ended):
  grasp_failure          never achieved a lifted, stable (plateaued width) hold of an object
    - empty_close        closed fully on nothing near the object height (missed / misaligned)
    - no_committed_close never closed fully near the object (hovering, aborted closes);
                         a full close, if any, happened in the air
    - no_close           gripper was never commanded closed
  transport_failure      achieved a lifted hold but never lowered the object into the goal region
    - dropped / released_early / carried_away (still holding elsewhere at timeout)
  place_failure          carried a held object into the goal region (xy radius AND low enough) but the task was not
                         satisfied by the time limit
    - held_at_goal       still holding the object at the goal at timeout
    - released_at_goal   opened the gripper inside the goal region, still not successful
    - left_goal          reached the goal while holding, then moved away from it
Flags (can co-occur with any type):
  out_of_workspace       end-effector left the box spanned by successful trajectories (+margin)
  regrasp                more than one close command
  high_first_close       first close happened >= DZ_HIGH above the successful grasp height

Usage:
    python scripts/04_failure_taxonomy.py --hdf5 data/evta0/libero_spatial/<task>_data.hdf5
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ---- all tunable constants in one place -------------------------------------------------
CFG = {
    # finger width (m) at or below which the gripper closed on nothing. Calibrated: settled hold
    # width of successful trajectories has min 0.0036; visually confirmed empty closes sit at 0.001-0.0026.
    "W_EMPTY": 0.003,
    "W_HOLD_MAX": 0.03,      # width below which a closed gripper is considered to hold an object
    "MIN_HOLD_STEPS": 8,     # consecutive steps of hold required for a "stable hold"
    "PLATEAU_TOL": 0.0015,   # width range (m) allowed inside a hold window (fingers have stopped closing)
    "GOAL_Z_MARGIN": 0.03,   # goal region also requires z <= max(success final z) + this (m)
    "NEAR_OBJECT_DZ": 0.06,  # an empty close within this height of the success grasp height = "missed at the object"
    # ... and only if the arm was not already rising when the close started (z rise over the
    # previous RISE_WINDOW steps). Observed: at-object misses rise <= 0.003 m, in-air closes >= 0.026 m.
    "RISE_WINDOW": 5,
    "RISE_TOL": 0.01,
    "MIN_LIFT": 0.04,        # z rise (m) above the close height required during a stable hold
    "GOAL_RADIUS_MARGIN": 0.03,  # added to the max xy distance of successful final eef to goal center
    "WORKSPACE_MARGIN": 0.15,    # added to each side of the success eef bounding box (m)
    "DZ_HIGH": 0.02,         # first close this much above success grasp height => flag
    "SHEET_FRAMES": 10,
}


def to_uint8(x: np.ndarray) -> np.ndarray:
    return x if x.dtype == np.uint8 else np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True runs."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def load(f: h5py.File, key: str) -> dict:
    g = f[key]
    s = g["obs_robot_states"][:].astype(np.float64)
    a = g["actions"][:].astype(np.float64)
    return {"key": key, "success": bool(g.attrs["success"]), "pos": s[:, :3],
            "width": s[:, 6] - s[:, 7], "close_cmd": a[:, 6] > 0, "T": len(s)}


def calibrate(succ: list[dict]) -> dict:
    close_z, finals = [], []
    for d in succ:
        idx = np.flatnonzero(d["close_cmd"])
        close_z.append(d["pos"][idx[0], 2])
        finals.append(d["pos"][-1, :2])
    finals = np.array(finals)
    center = np.median(finals, axis=0)
    allpos = np.concatenate([d["pos"] for d in succ])
    m = CFG["WORKSPACE_MARGIN"]
    return {
        "success_close_z_median": float(np.median(close_z)),
        "goal_center_xy": center.tolist(),
        "goal_radius": float(np.linalg.norm(finals - center, axis=1).max() + CFG["GOAL_RADIUS_MARGIN"]),
        "goal_z_max": float(max(d["pos"][-1, 2] for d in succ) + CFG["GOAL_Z_MARGIN"]),
        "workspace_lo": (allpos.min(0) - m).tolist(),
        "workspace_hi": (allpos.max(0) + m).tolist(),
        "n_success_used": len(succ),
    }


def features(d: dict, ref: dict) -> dict:
    pos, w, cmd, T = d["pos"], d["width"], d["close_cmd"], d["T"]
    goal_d = np.linalg.norm(pos[:, :2] - np.array(ref["goal_center_xy"]), axis=1)
    in_goal = (goal_d <= ref["goal_radius"]) & (pos[:, 2] <= ref["goal_z_max"])
    close_starts = [s for s, _ in runs(cmd)]
    hold = cmd & (w > CFG["W_EMPTY"]) & (w < CFG["W_HOLD_MAX"])
    stable = []
    for s, e in runs(hold):
        if e - s < CFG["MIN_HOLD_STEPS"] or pos[s:e, 2].max() - pos[s, 2] < CFG["MIN_LIFT"]:
            continue
        n = CFG["MIN_HOLD_STEPS"]
        win_range = [w[i:i + n].max() - w[i:i + n].min() for i in range(s, e - n + 1)]
        if min(win_range) <= CFG["PLATEAU_TOL"]:
            stable.append((s, e))
    empty_mask = cmd & (w <= CFG["W_EMPTY"])
    empty_close = bool(empty_mask.any())
    first_empty_t = int(np.flatnonzero(empty_mask)[0]) if empty_close else None
    # height is measured where the close command that ended empty STARTED (the policy often
    # closes and lifts at the same time, so the height at full closure overstates the miss)
    empty_run_start = None
    if first_empty_t is not None:
        empty_run_start = first_empty_t
        while empty_run_start > 0 and cmd[empty_run_start - 1]:
            empty_run_start -= 1
    lo, hi = np.array(ref["workspace_lo"]), np.array(ref["workspace_hi"])
    oow = (pos < lo) | (pos > hi)
    held_in_goal = hold & in_goal
    # how each stable hold ended: "open" (gripper commanded open), "slip" (width collapsed to
    # empty while still commanded closed), or "end" (still holding at the last step)
    endings = []
    for s, e in stable:
        if e >= T:
            endings.append(("end", T - 1))
        elif not cmd[e]:
            endings.append(("open", e))
        else:
            endings.append(("slip", e))
    first_goal_release = next((t for kind, t in endings if kind == "open" and in_goal[t]), None)
    f = {
        "traj_key": d["key"], "success": d["success"], "T": T,
        "n_close_cmds": len(close_starts),
        "first_close_t": close_starts[0] if close_starts else None,
        "first_close_dz": (round(float(pos[close_starts[0], 2] - ref["success_close_z_median"]), 4)
                           if close_starts else None),
        "empty_close_any": empty_close,
        "first_empty_close_t": first_empty_t,
        "empty_close_cmd_start_t": empty_run_start,
        "empty_close_start_rise": (round(float(pos[empty_run_start, 2]
                                               - pos[max(empty_run_start - CFG["RISE_WINDOW"], 0), 2]), 4)
                                   if empty_run_start is not None else None),
        "first_empty_close_dz": (round(float(pos[empty_run_start, 2] - ref["success_close_z_median"]), 4)
                                 if empty_run_start is not None else None),
        "n_stable_holds": len(stable),
        "first_stable_hold_t": stable[0][0] if stable else None,
        "hold_endings": ";".join(f"{k}@{t}" for k, t in endings),
        "first_goal_release_t": first_goal_release,
        "reached_goal_holding": bool(held_in_goal.any()),
        "first_goal_hold_t": int(np.flatnonzero(held_in_goal)[0]) if held_in_goal.any() else None,
        "final_goal_dist": round(float(goal_d[-1]), 4),
        "final_in_goal": bool(in_goal[-1]),
        "final_width": round(float(w[-1]), 4),
        "final_holding": bool(hold[-1]),
        "final_gripper_open_cmd": bool(not cmd[-1]),
        "out_of_workspace": bool(oow.any()),
        "first_oow_t": int(np.flatnonzero(oow.any(1))[0]) if oow.any() else None,
        "max_z": round(float(pos[:, 2].max()), 3),
    }
    return f


def classify(f: dict) -> tuple[str, str, str]:
    if f["success"]:
        return "success", "", "attrs.success == True"
    if f["n_stable_holds"] == 0:
        if f["n_close_cmds"] == 0:
            return "grasp_failure", "no_close", "gripper never commanded closed"
        if (f["empty_close_any"] and f["first_empty_close_dz"] <= CFG["NEAR_OBJECT_DZ"]
                and f["empty_close_start_rise"] <= CFG["RISE_TOL"]):
            return ("grasp_failure", "empty_close",
                    f"closed fully on nothing {f['first_empty_close_dz']:+.3f} m from the grasp height; no stable hold")
        return ("grasp_failure", "no_committed_close",
                "never closed fully at the object height (hesitation / aborted closes); any full close happened in the air")
    if not f["reached_goal_holding"]:
        first_end = f["hold_endings"].split(";")[0].split("@")[0]
        sub = {"slip": "dropped", "open": "released_early", "end": "carried_away"}[first_end]
        return ("transport_failure", sub,
                f"stable lifted hold, but never lowered into the goal region; first hold ended by '{first_end}'")
    if f["first_goal_release_t"] is not None:
        return ("place_failure", "released_at_goal",
                f"opened the gripper inside the goal region at t={f['first_goal_release_t']}; success predicate still false")
    if f["final_holding"] and f["final_in_goal"]:
        return "place_failure", "held_at_goal", "still holding the object inside the goal region at timeout, never released"
    return "place_failure", "left_goal", "reached goal holding, then lost/carried the object away without releasing in the goal"


def flags(f: dict) -> str:
    out = []
    if f["out_of_workspace"]:
        out.append("out_of_workspace")
    if f["n_close_cmds"] > 1:
        out.append("regrasp")
    if f["first_close_dz"] is not None and f["first_close_dz"] >= CFG["DZ_HIGH"]:
        out.append("high_first_close")
    return ";".join(out)


def sheet(g: h5py.Group, d: dict, f: dict, label: str, ref: dict, out: Path) -> None:
    T = d["T"]
    idx = np.linspace(0, T - 1, CFG["SHEET_FRAMES"]).round().astype(int)
    main = to_uint8(g["obs_main_images"][idx])
    wrist = to_uint8(g["obs_wrist_images"][idx])
    n = len(idx)
    fig = plt.figure(figsize=(2.0 * n, 6.6))
    gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 1.1])
    for j, t in enumerate(idx):
        for row, imgs in ((0, main), (1, wrist)):
            ax = fig.add_subplot(gs[row, j])
            ax.imshow(imgs[j])
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"t={t}", fontsize=8)
    ax = fig.add_subplot(gs[2, :])
    tt = np.arange(T)
    goal_d = np.linalg.norm(d["pos"][:, :2] - np.array(ref["goal_center_xy"]), axis=1)
    ax.plot(tt, d["width"] * 10, label="finger width x10 (m)")
    ax.plot(tt, d["pos"][:, 2] - ref["success_close_z_median"], label="z - success grasp z (m)")
    ax.plot(tt, goal_d, label="xy dist to goal (m)")
    ax.fill_between(tt, -0.1, 0.9, where=d["close_cmd"], color="gray", alpha=0.15, label="close cmd")
    ax.axhline(ref["goal_radius"], color="green", ls=":", lw=1, label="goal radius")
    ax.set_ylim(-0.1, 0.9); ax.set_xlim(0, T - 1); ax.legend(fontsize=7, ncol=5, loc="upper right")
    fig.suptitle(f"{d['key']}  success={d['success']}  auto={label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "failure_types")
    ap.add_argument("--sheets", choices=["failures", "all", "none"], default="failures")
    ap.add_argument("--manual", type=Path, default=None,
                    help="CSV of visual labels for THIS task file (traj_key,manual_type,manual_subtype,...)")
    args = ap.parse_args()
    (args.out / "sheets").mkdir(parents=True, exist_ok=True)

    with h5py.File(args.hdf5, "r") as fh:
        keys = sorted([k for k in fh.keys() if k.startswith("traj_")], key=lambda k: int(k.split("_")[1]))
        data = [load(fh, k) for k in keys]
        ref = calibrate([d for d in data if d["success"]])
        rows = []
        for d in data:
            ft = features(d, ref)
            ptype, sub, why = classify(ft)
            ft.update({"auto_type": ptype, "auto_subtype": sub, "auto_flags": flags(ft), "auto_rationale": why})
            rows.append(ft)
            if args.sheets == "all" or (args.sheets == "failures" and not d["success"]):
                sheet(fh[d["key"]], d, ft, f"{ptype}/{sub}" if sub else ptype, ref,
                      args.out / "sheets" / f"{d['key']}.png")

    with (args.out / "features_and_auto_labels.csv").open("w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (args.out / "calibration.json").write_text(json.dumps({"cfg": CFG, "reference": ref}, indent=2))

    # sanity: the rules must not call any successful trajectory a failure stage
    succ_rows = [r for r in rows if r["success"]]
    sanity = {"success_with_stable_hold": sum(r["n_stable_holds"] > 0 for r in succ_rows),
              "success_reached_goal_holding": sum(r["reached_goal_holding"] for r in succ_rows),
              "success_out_of_workspace": sum(r["out_of_workspace"] for r in succ_rows),
              "n_success": len(succ_rows)}
    print("reference:", json.dumps(ref, indent=1))
    print("sanity on successes:", sanity)
    print()
    for r in rows:
        if not r["success"]:
            print(f'{r["traj_key"]:8s} {r["auto_type"]:17s} {r["auto_subtype"]:16s} flags={r["auto_flags"]:40s} '
                  f'close@{r["first_close_t"]} dz={r["first_close_dz"]} holds={r["n_stable_holds"]} '
                  f'goal_hold@{r["first_goal_hold_t"]} ends={r["hold_endings"]} '
                  f'final_d={r["final_goal_dist"]} w_end={r["final_width"]}')
    from collections import Counter
    c = Counter((r["auto_type"], r["auto_subtype"]) for r in rows if not r["success"])
    print("\ncounts:", dict(c))

    # ---- compare with manual visual labels, if present ----------------------------------
    manual_p = args.manual
    if manual_p is not None and manual_p.exists():
        with manual_p.open(newline="", encoding="utf-8") as fh:
            manual = {r["traj_key"]: r for r in csv.DictReader(fh)}
        merged, n_type, n_sub = [], 0, 0
        for r in rows:
            if r["success"]:
                continue
            m = manual.get(r["traj_key"], {})
            same_t = m.get("manual_type") == r["auto_type"]
            same_s = same_t and m.get("manual_subtype") == r["auto_subtype"]
            n_type += same_t; n_sub += same_s
            merged.append({"traj_key": r["traj_key"], "T": r["T"],
                           "auto_type": r["auto_type"], "auto_subtype": r["auto_subtype"],
                           "manual_type": m.get("manual_type"), "manual_subtype": m.get("manual_subtype"),
                           "type_agree": same_t, "subtype_agree": same_s, "auto_flags": r["auto_flags"],
                           "visual_confidence": m.get("visual_confidence"), "manual_note": m.get("note"),
                           "auto_rationale": r["auto_rationale"]})
        with (args.out / "failure_types_final.csv").open("w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=list(merged[0].keys()))
            w.writeheader(); w.writerows(merged)
        print(f"\nagreement with manual labels: type {n_type}/{len(merged)}, subtype {n_sub}/{len(merged)}")
        for m in merged:
            if not m["subtype_agree"]:
                print("  DISAGREE", m["traj_key"], m["auto_type"], m["auto_subtype"], "vs",
                      m["manual_type"], m["manual_subtype"])


if __name__ == "__main__":
    main()
