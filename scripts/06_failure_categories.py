"""Four-way failure categorisation (+ Timeout flag) for one eVTA0 LIBERO task file. Read-only, no learning.

Categories (one per failed trajectory):
  Missed Grasp     the bowl was never lifted and carried with the gripper
  Dropped Object   the bowl was lifted and carried, then lost before reaching the goal region
  Wrong Placement  the bowl was lifted and carried, the gripper was opened inside the goal region,
                   and LIBERO's success flag never became true afterwards
  Other/Unclear    none of the above, or the evidence cannot separate the candidates
Timeout (separate, may overlap): the episode reached the dataset's maximum length without success.

Evidence (all from stored HDF5 fields; the HDF5 has no object poses):
  state   : obs_robot_states (eef xyz, finger qpos -> width), actions[:, 6] (gripper command)
  object  : the bowl's yellow rim in obs_wrist_images. While the bowl is rigidly held, its rim stays at a
            fixed image row while the camera moves 10-15 cm (successes: <= 8 px). A bowl left on the table
            drifts with camera height, and a slip shows as a sudden jump with no camera motion.
  outcome : attrs.success (original binary label)

The automatic rule uses only state + object signals; a reviewer CSV (visual inspection of main/wrist
frames) gives the final category and may override the rule. Any disagreement is reported.

Inputs : --hdf5 <task file>, --features (CSV written by 04_failure_taxonomy.py for the same file),
         --review (reviewer CSV: traj_key, reviewer_category, placement_defect_visibility, visual_note)
Outputs: per-trajectory CSV, summary CSV, LaTeX (booktabs) table, Markdown table, rendered PNG table.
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
CATS = ["Missed Grasp", "Dropped Object", "Wrong Placement", "Other/Unclear"]
CFG = {
    "RIM_RGB_MIN": (0.6, 0.6),   # yellow rim pixels: R > 0.6, G > 0.6 ...
    "RIM_B_MAX": 0.4,            # ... and B < 0.4 (stored float images in [0, 1])
    "CARRY_START_OFFSET": 12,    # carry window starts this many steps after the stable hold begins
    "CARRY_END_MARGIN": 3,       # and ends this many steps before release / episode end
    "RIGID_RIM_MAX_PX": 10,      # rim-row range during carry at or below this => bowl moved with gripper
    "SLIP_JUMP_PX": 30,          # single-step rim jump >= this with |dz| < SLIP_MAX_DZ => slip event
    "SLIP_MAX_DZ": 0.01,
    "SLIP_SETTLE_LAG": 3,        # ... and the fingers were already settled: |width[t-1] - width[t-1-LAG]| <
    "SLIP_SETTLED_DW": 0.003,    #     this (excludes the bowl being pulled into the grip while fingers close)
}


def rim_rows(wrist: np.ndarray) -> np.ndarray:
    r, g, b = wrist[..., 0], wrist[..., 1], wrist[..., 2]
    mask = (r > CFG["RIM_RGB_MIN"][0]) & (g > CFG["RIM_RGB_MIN"][1]) & (b < CFG["RIM_B_MAX"])
    rows = mask.any(axis=2)
    return np.array([np.flatnonzero(x)[0] if x.any() else -1 for x in rows])


def opt_int(v: str) -> int | None:
    return int(v) if v not in ("", None, "None") else None


def evidence(g: h5py.Group, feat: dict, ref: dict) -> dict:
    s = g["obs_robot_states"][:].astype(np.float64)
    z = s[:, 2]
    T = len(z)
    hold_t = opt_int(feat["first_stable_hold_t"])
    rel_t = opt_int(feat["first_goal_release_t"])
    close_t = opt_int(feat["first_close_t"])
    ev = {"T": T, "first_close_t": close_t, "stable_hold_t": hold_t,
          "goal_release_t": rel_t, "hold_endings": feat["hold_endings"],
          "n_close_cmds": int(feat["n_close_cmds"]), "out_of_workspace": feat["out_of_workspace"] == "True",
          "final_goal_dist_m": float(feat["final_goal_dist"])}
    # grasp location vs the successes' grasp location (is it the right bowl?)
    ev["grasp_xy_dev_from_success_m"] = (round(float(np.linalg.norm(s[close_t, :2] - ref["success_grasp_xy"])), 3)
                                         if close_t is not None else None)
    # release location vs the goal (plate) region learned from successes
    if rel_t is not None:
        ev["release_goal_xy_dist_m"] = round(float(np.linalg.norm(s[rel_t, :2] - ref["goal_center_xy"])), 3)
        ev["release_z_minus_success_final_z_m"] = round(float(z[rel_t] - ref["success_final_z"]), 3)
        ev["steps_after_release_without_success"] = T - rel_t
    else:
        ev["release_goal_xy_dist_m"] = ev["release_z_minus_success_final_z_m"] = None
        ev["steps_after_release_without_success"] = None
    if hold_t is not None:
        a = hold_t + CFG["CARRY_START_OFFSET"]
        e = (rel_t if rel_t is not None else T) - CFG["CARRY_END_MARGIN"]
        rows = rim_rows(g["obs_wrist_images"][a:e])
        valid = rows[rows >= 0]
        ev.update({"carry_window": f"{a}-{e}", "carry_z_span_m": round(float(np.ptp(z[a:e])), 3),
                   "carry_rim_range_px": int(np.ptp(valid)) if len(valid) else None,
                   "carry_rim_frames": f"{len(valid)}/{len(rows)}"})
    else:
        ev.update({"carry_window": "", "carry_z_span_m": None, "carry_rim_range_px": None, "carry_rim_frames": ""})
    # slip detector over the first close-command run (+10 steps)
    t0 = ev["first_close_t"]
    if t0 is not None:
        t1 = min(T, t0 + 60)
        rows = rim_rows(g["obs_wrist_images"][t0:t1])
        jumps = [(t0 + i + 1, int(rows[i + 1] - rows[i]), float(z[t0 + i + 1] - z[t0 + i]))
                 for i in range(len(rows) - 1) if rows[i] >= 0 and rows[i + 1] >= 0]
        width = s[:, 6] - s[:, 7]
        lag = CFG["SLIP_SETTLE_LAG"]
        slips = [j for j in jumps if abs(j[1]) >= CFG["SLIP_JUMP_PX"] and abs(j[2]) < CFG["SLIP_MAX_DZ"]
                 and j[0] - 1 - lag >= 0 and abs(width[j[0] - 1] - width[j[0] - 1 - lag]) < CFG["SLIP_SETTLED_DW"]]
        ev["slip_event"] = f"t={slips[0][0]} jump={slips[0][1]}px dz={slips[0][2]:.3f}m" if slips else ""
        ev["slip_t"] = slips[0][0] if slips else None
        ev["slip_jump_px"] = slips[0][1] if slips else None
        # eef rise from the close command to just before the slip (upper bound on how far the bowl was lifted)
        ev["eef_rise_before_slip_m"] = round(float(z[slips[0][0] - 1] - z[t0]), 3) if slips else None
    else:
        ev["slip_event"] = ""
        ev["slip_t"] = ev["slip_jump_px"] = ev["eef_rise_before_slip_m"] = None
    return ev


def auto_category(ev: dict) -> tuple[str, str]:
    carried = ev["stable_hold_t"] is not None and ev["carry_rim_range_px"] is not None \
        and ev["carry_rim_range_px"] <= CFG["RIGID_RIM_MAX_PX"]
    if not carried:
        why = "no stable lifted hold with the bowl moving rigidly with the gripper"
        if ev["slip_event"]:
            why += f"; slip event {ev['slip_event']} (bowl was in contact, then lost)"
        return "Missed Grasp", why
    if ev["goal_release_t"] is not None:
        return "Wrong Placement", (f"bowl carried rigidly (rim range {ev['carry_rim_range_px']} px over "
                                   f"{ev['carry_z_span_m']} m of camera motion), gripper opened inside the goal "
                                   f"region at t={ev['goal_release_t']}, success never became true")
    first_end = ev["hold_endings"].split(";")[0].split("@")[0] if ev["hold_endings"] else ""
    if first_end in ("slip", "open"):
        return "Dropped Object", f"bowl carried rigidly, then hold ended by '{first_end}' outside the goal region"
    return "Other/Unclear", "bowl carried but neither released at the goal nor lost before it"


def rng(vals: list, fmt: str = "{:g}") -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}–{fmt.format(hi)}"


def render_png(path: Path, title: str, header: list[str], body: list[list[str]], widths: list[float],
               rule_before: set[int]) -> None:
    """Booktabs-style table drawn with plain text + rules (top-aligned cells, wrapped by the caller)."""
    line_h = 0.163                      # inches per text line at 8.5 pt
    pad = 0.09
    heights = [max(c.count("\n") + 1 for c in row) * line_h + 2 * pad for row in [header] + body]
    title_lines = title.count("\n") + 1
    title_h = title_lines * 0.22 + 0.12
    W = sum(widths) + 0.3
    H = title_h + sum(heights) + 0.15
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    x0 = 0.15
    xs = [x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    x_end = x0 + sum(widths)
    ax.text(x0, 0.08, title, va="top", ha="left", fontsize=9.5)
    y = title_h
    ax.plot([x0, x_end], [y, y], color="black", lw=1.2)
    for r, row in enumerate([header] + body):
        if r - 1 in rule_before:
            ax.plot([x0, x_end], [y, y], color="black", lw=0.6)
        for c, txt in enumerate(row):
            ax.text(xs[c] + 0.06, y + pad, txt, va="top", ha="left", fontsize=8.5,
                    fontweight="bold" if r == 0 else "normal", linespacing=1.35)
        y += heights[r]
        if r == 0:
            ax.plot([x0, x_end], [y, y], color="black", lw=0.6)
    ax.plot([x0, x_end], [y, y], color="black", lw=1.2)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=None,
                    help="calibration.json written by 04 (default: next to --features)")
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    calib_p = a.calibration or a.features.parent / "calibration.json"

    feats = {r["traj_key"]: r for r in csv.DictReader(a.features.open(encoding="utf-8"))}
    review = {r["traj_key"]: r for r in csv.DictReader(a.review.open(encoding="utf-8"))}
    calib = json.loads(calib_p.read_text(encoding="utf-8"))["reference"]

    with h5py.File(a.hdf5, "r") as f:
        keys = sorted([k for k in f if k.startswith("traj_")], key=lambda k: int(k.split("_")[1]))
        prompt = f[keys[0]].attrs["task_prompt"]
        prompt = prompt.decode() if isinstance(prompt, bytes) else str(prompt)
        lengths = {k: f[k]["dones"].shape[0] for k in keys}
        succ = {k: bool(f[k].attrs["success"]) for k in keys}
        max_T = max(lengths.values())
        max_T_success = max(lengths[k] for k in keys if succ[k])
        # reference values from the successful rollouts of the same task
        sg, sz, sdev = [], [], []
        for k in keys:
            if succ[k]:
                st = f[k]["obs_robot_states"][:]
                sg.append(st[int(feats[k]["first_close_t"]), :2])
                sz.append(st[-1, 2])
        ref = {"goal_center_xy": np.array(calib["goal_center_xy"]),
               "success_grasp_xy": np.median(np.array(sg), axis=0), "success_final_z": float(np.median(sz))}
        sdev = [float(np.linalg.norm(x - ref["success_grasp_xy"])) for x in sg]
        ref_info = {"success_grasp_xy_median": ref["success_grasp_xy"].round(4).tolist(),
                    "success_grasp_xy_dev_max_m": round(max(sdev), 3),
                    "success_final_eef_z_median_m": round(ref["success_final_z"], 4),
                    "goal_center_xy": calib["goal_center_xy"], "goal_radius_m": calib["goal_radius"]}
        rows = []
        for k in keys:
            if succ[k]:
                continue
            ev = evidence(f[k], feats[k], ref)
            dones = f[k]["dones"][:]
            timeout = ev["T"] == max_T and bool(dones[-1]) and not dones[:-1].any()
            auto, why = auto_category(ev)
            rv = review.get(k, {})
            final = rv.get("reviewer_category") or auto
            if final not in CATS:
                raise ValueError(f"{k}: unknown category {final!r}")
            rows.append({"traj_key": k, "original_label": "failure", "T": ev["T"], "timeout": timeout,
                         "category": final, "auto_category": auto, "auto_agrees": auto == final,
                         "placement_defect_visibility": rv.get("placement_defect_visibility", ""),
                         "first_close_t": ev["first_close_t"],
                         "grasp_xy_dev_from_success_m": ev["grasp_xy_dev_from_success_m"],
                         "stable_hold_t": ev["stable_hold_t"],
                         "carry_window": ev["carry_window"], "carry_z_span_m": ev["carry_z_span_m"],
                         "carry_rim_range_px": ev["carry_rim_range_px"], "carry_rim_frames": ev["carry_rim_frames"],
                         "goal_release_t": ev["goal_release_t"],
                         "release_goal_xy_dist_m": ev["release_goal_xy_dist_m"],
                         "release_z_minus_success_final_z_m": ev["release_z_minus_success_final_z_m"],
                         "steps_after_release_without_success": ev["steps_after_release_without_success"],
                         "slip_event": ev["slip_event"], "eef_rise_before_slip_m": ev["eef_rise_before_slip_m"],
                         "n_close_cmds": ev["n_close_cmds"], "out_of_workspace_later": ev["out_of_workspace"],
                         "final_eef_goal_dist_m": ev["final_goal_dist_m"],
                         "auto_rationale": why, "visual_note": rv.get("visual_note", "")})

    n = len(rows)

    def sel(c: str) -> list[dict]:
        return [r for r in rows if r["category"] == c]

    # ---- per-category decision basis, built from the measured evidence ----------------------------
    wp = sel("Wrong Placement")
    basis = {
        "Missed Grasp": "Criterion: bowl never lifted with the gripper. No trajectory met it unambiguously "
                        f"(traj 46 is a candidate, see Other/Unclear); every failure closed the gripper at the "
                        f"target bowl (grasp xy within "
                        f"{rng([100 * r['grasp_xy_dev_from_success_m'] for r in rows], '{:.1f}')} cm of the "
                        "successes' median grasp point).",
        "Dropped Object": "Criterion: bowl lifted and carried, then lost before the goal region. No trajectory "
                          "met it unambiguously (traj 46 is a candidate, see Other/Unclear).",
        "Wrong Placement": (
            "Bowl carried rigidly (wrist-view rim row varies "
            f"{rng([r['carry_rim_range_px'] for r in wp])} px over "
            f"{rng([r['carry_z_span_m'] for r in wp], '{:.2f}')} m of camera travel); gripper opened over the "
            f"plate (t={rng([r['goal_release_t'] for r in wp])}, "
            f"{rng([100 * r['release_goal_xy_dist_m'] for r in wp], '{:.1f}')} cm from the goal centre); "
            "bowl stays on the plate but off-centre, success never triggers in the remaining "
            f"{min(r['steps_after_release_without_success'] for r in wp)}+ steps."),
        "Other/Unclear": "; ".join(
            f"traj {r['traj_key'].split('_')[1]}: rim pinch, bowl slipped at t={r['slip_event'].split()[0][2:]} "
            f"after ≤{100 * r['eef_rise_before_slip_m']:.0f} cm of gripper rise and landed back at its start; "
            "lift-off cannot be verified without object pose, so Missed Grasp vs Dropped Object is ambiguous"
            if r["slip_event"] else f"traj {r['traj_key'].split('_')[1]}: see visual note"
            for r in sel("Other/Unclear")) + ".",
        "Timeout (overlapping)": f"Episode ran to the maximum stored length ({max_T} steps; all successes end by "
                                 f"step {max_T_success}) with only the last done flag set and no success.",
    }

    summary = []
    for c in CATS:
        ids = [r["traj_key"] for r in sel(c)]
        summary.append({"category": c, "count": len(ids), "percent_of_failures": round(100 * len(ids) / n, 1),
                        "trajectory_ids": " ".join(i.replace("traj_", "") for i in ids),
                        "decision_basis": basis[c]})
    t_ids = [r["traj_key"] for r in rows if r["timeout"]]
    summary.append({"category": "Timeout (overlapping)", "count": len(t_ids),
                    "percent_of_failures": round(100 * len(t_ids) / n, 1),
                    "trajectory_ids": " ".join(i.replace("traj_", "") for i in t_ids),
                    "decision_basis": basis["Timeout (overlapping)"]})

    def write_csv(p: Path, data: list[dict]) -> None:
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader(); w.writerows(data)
    write_csv(a.out / "failure_categories_per_trajectory.csv", rows)
    write_csv(a.out / "failure_category_summary.csv", summary)

    # ---- LaTeX (booktabs) --------------------------------------------------------------------------
    def tex_esc(s: str) -> str:
        return (s.replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("&", r"\&")
                .replace("_", r"\_").replace("≤", r"$\le$")
                .replace("–", "--"))
    tex = [r"% requires \usepackage{booktabs,tabularx}",r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{Failure modes of the " + str(n) + r" failed rollouts of the LIBERO-Spatial task "
           r"\textit{``" + prompt + r"''} in the eVTA$_0$ dataset. The four categories are mutually exclusive; "
           r"Timeout is reported separately and overlaps with them. Percentages are of the " + str(n) +
           r" failures. Evidence comes from robot state, gripper commands and the main/wrist camera images; "
           r"the dataset stores no object poses.}",
           r"\label{tab:failure_modes}",
           r"\begin{tabularx}{\textwidth}{@{}l r r >{\raggedright\arraybackslash}p{3.3cm} >{\raggedright\arraybackslash}X@{}}", r"\toprule",
           r"Category & $n$ & \% & Trajectory IDs & Decision basis \\", r"\midrule"]
    for s in summary:
        if s["category"].startswith("Timeout"):
            tex.append(r"\midrule")
        ids = s["trajectory_ids"].replace(" ", ", ") or "--"
        tex.append(f"{s['category']} & {s['count']} & {s['percent_of_failures']:.1f} & {ids} & "
                   f"{tex_esc(s['decision_basis'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    (a.out / "failure_category_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---- Markdown --------------------------------------------------------------------------------
    md = [f"**Table. Failure modes of the {n} failed rollouts (\"{prompt}\", eVTA0).** "
          "Categories are mutually exclusive; Timeout overlaps with them.", "",
          "| Category | n | % of failures | Trajectory IDs | Decision basis |", "|---|---:|---:|---|---|"]
    for s in summary:
        md.append(f"| {s['category']} | {s['count']} | {s['percent_of_failures']:.1f} | "
                  f"{s['trajectory_ids'].replace(' ', ', ') or '-'} | {s['decision_basis']} |")
    (a.out / "failure_category_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- PNG ------------------------------------------------------------------------------------
    import textwrap
    body = [[s["category"], str(s["count"]), f"{s['percent_of_failures']:.1f}",
             textwrap.fill(s["trajectory_ids"].replace(" ", ", ") or "–", 30),
             textwrap.fill(s["decision_basis"], 84)] for s in summary]
    render_png(a.out / "failure_category_table.png",
               f"Table. Failure modes of the {n} failed rollouts — LIBERO-Spatial \"{prompt}\" (eVTA0).\n"
               "The four categories are mutually exclusive; Timeout is reported separately and overlaps with them.",
               ["Category", "n", "% of failures", "Trajectory IDs", "Decision basis"], body,
               [1.65, 0.35, 1.0, 2.45, 5.9], rule_before={len(summary) - 1})

    meta = {"hdf5": str(a.hdf5), "task_prompt": prompt, "n_failures": n, "max_episode_length_in_data": max_T,
            "max_success_length": max_T_success, "reference_from_successes": ref_info, "cfg": CFG,
            "auto_vs_final_agreement": f"{sum(r['auto_agrees'] for r in rows)}/{n}",
            "disagreements": [{k: r[k] for k in ("traj_key", "auto_category", "category")}
                              for r in rows if not r["auto_agrees"]]}
    (a.out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
