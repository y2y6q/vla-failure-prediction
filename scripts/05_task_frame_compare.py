"""Label audit + real-frame comparison figure for ONE eVTA0 LIBERO task file (read-only).

  1. counts success / failure from four local sources and checks they agree per trajectory:
       HDF5 group attrs (success, pre_*_terminal_reward, rewards[-1])
       train/libero/libero_trajectory_split.csv
       eval/libero/policy_rollouts/policy400_terminal_manifest.csv   (eval split only)
       data/libero/augmentation_report.json  rows
  2. picks one success and one failure trajectory (deterministic rule, or --success/--failure)
  3. takes the first, middle and last frame of obs_main_images (stored camera frames;
     nothing is rendered or simulated)
  4. writes a 2x3 comparison PNG, the six raw frames as lossless PNGs, and a JSON + Markdown report

The HDF5 file is opened with mode "r"; size + mtime are recorded before and after the run.

Usage:
    python scripts/05_task_frame_compare.py \
        --hdf5 data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_data.hdf5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "evta0_meta"
FIG_DPI = 200          # output resolution of the comparison figure
PANEL_INCH = 5.0       # each panel 5 in x 200 dpi = 1000 px (nearest-neighbour upsampling of 256 px)


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def write_markdown(rep: dict, path: Path) -> None:
    c = rep["counts_by_source"]
    names = {
        "hdf5_attrs_success": "HDF5 `attrs.success`",
        "hdf5_pre_srpo_aligned_terminal_reward": "HDF5 `attrs.pre_srpo_aligned_terminal_reward == 1`",
        "hdf5_rewards_last_eq_1": "HDF5 `rewards[-1] == 1.0`",
        "split_csv": "`train/libero/libero_trajectory_split.csv`",
        "augmentation_report": "`data/libero/augmentation_report.json` rows",
        "manifest_csv_eval_only": "`eval/libero/policy_rollouts/policy400_terminal_manifest.csv` (eval only)",
    }
    L = [f"# Data check: {rep['task_prompt']}", "",
         f"- Generated: {rep['generated']} by `scripts/05_task_frame_compare.py`",
         f"- File: `{rep['hdf5']}`",
         f"- Size: {rep['file_size_bytes']:,} bytes; SHA256 `{rep['sha256']}`",
         f"- Opened read-only (`h5py.File(..., 'r')`); size unchanged = {rep['file_unchanged']['size']}, "
         f"mtime unchanged = {rep['file_unchanged']['mtime']}",
         f"- Trajectories in HDF5: {rep['n_trajectories_in_hdf5']}; eVTA0 `task_index` = {rep['eVTA0_task_index']} "
         "(eVTA0's own numbering, not the LIBERO suite task id)", "",
         "## Success / failure counts by source", "",
         "| source | n | success | failure |", "|---|---|---|---|"]
    for k, v in c.items():
        L.append(f"| {names.get(k, k)} | {v['n']} | {v['success']} | {v['failure']} |")
    L += ["", f"Per-trajectory agreement across all sources: **{rep['per_trajectory_all_sources_agree']}** "
          f"(disagreeing: {rep['disagreeing_trajectories'] or 'none'}). Full table: `per_trajectory_labels.csv`.", "",
          "Checks per trajectory: split CSV success, report success, both `pre_*_terminal_reward` attrs, report "
          "`original_terminal_reward`, `rewards[-1]==1.0` iff success, only the last `dones` is True, and the "
          "manifest outcome when the trajectory is in the eval manifest.", "",
          "Label note: the original binary label is `attrs.success` (= `pre_*_terminal_reward`). For failures, "
          "`rewards[-1]` is eVTA0's soft augmented target in (0, 1), not the raw outcome.", "",
          "| outcome | T min | T median | T max |", "|---|---|---|---|"]
    for tag, s in rep["length_stats"].items():
        L.append(f"| {tag} | {s['min']} | {s['median']} | {s['max']} |")
    L += ["", "## Selected trajectories and frames", ""]
    for tag, s in rep["selected"].items():
        lab = s["labels"]
        L += [f"### {tag}: `{s['traj_key']}`", "",
              f"- Selection rule: {s['selection_rule']}",
              f"- T = {s['T']}; frames used: start t={s['frame_indices'][0]}, middle t={s['frame_indices'][1]}, "
              f"end t={s['frame_indices'][2]} (`(T-1)//2` for the middle)",
              f"- Labels: attrs.success={lab['hdf5_attrs_success']}, split CSV={lab['csv_success']} "
              f"({lab['csv_split']}), manifest={lab['manifest_outcome']}, report={lab['report_success']}, "
              f"rewards[-1]={lab['hdf5_rewards_last']:.4f}",
              f"- Image field: `obs_main_images`, native {s['native_resolution']}, stored "
              f"{s['conversion'].get('stored_dtype')}; conversion {s['conversion'].get('conversion')} "
              f"(max deviation of x*255 from an integer: {s['conversion'].get('max_dev_from_k_over_255', 0):.2e})",
              "- Lossless native-resolution frames: " + ", ".join(f"`{p}`" for p in s["frames_png"]), ""]
    L += ["## Figure", "",
          f"`{rep['figure_png']}` ({rep['figure_px'][0]}x{rep['figure_px'][1]} px). The six panels are the stored "
          "256x256 frames shown with nearest-neighbour upsampling (each source pixel repeated, no interpolation, "
          "no simulator rendering, no generated content). Frames are displayed as stored, without flipping.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def tkey(k: str) -> int:
    return int(k.split("_")[1])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def to_uint8(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """eVTA0 stores frames as float32 in [0, 1] whose values are k/255; convert back exactly."""
    if x.dtype == np.uint8:
        return x, {"stored_dtype": "uint8", "conversion": "none"}
    scaled = x.astype(np.float64) * 255.0
    dev = float(np.abs(scaled - np.rint(scaled)).max())
    info = {"stored_dtype": str(x.dtype), "min": float(x.min()), "max": float(x.max()),
            "max_dev_from_k_over_255": dev, "conversion": "rint(x*255) -> uint8"}
    if x.min() < 0 or x.max() > 1 + 1e-6:
        raise ValueError(f"unexpected image range {info}")
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8), info


def read_csv_rows(path: Path, file_suffix: str) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return {r["traj_key"]: r for r in csv.DictReader(fh) if r["file"] == file_suffix}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--success", default=None, help="traj key to use as the success example")
    ap.add_argument("--failure", default=None, help="traj key to use as the failure example")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-hash", action="store_true", help="skip the sha256 of the HDF5 file")
    a = ap.parse_args()

    h5 = a.hdf5.resolve()
    task_name = h5.name.removesuffix("_data.hdf5")
    out = a.out or ROOT / "outputs" / "task_compare" / task_name
    (out / "frames").mkdir(parents=True, exist_ok=True)
    st_before = os.stat(h5)
    file_hash = None if a.no_hash else sha256(h5)

    file_suffix = f"{a.suite}/{h5.name}"
    split = read_csv_rows(META / "libero_trajectory_split.csv", file_suffix)
    manifest = read_csv_rows(META / "policy400_terminal_manifest.csv", file_suffix)

    with h5py.File(h5, "r") as f:
        keys = sorted([k for k in f.keys() if k.startswith("traj_")], key=tkey)
        prompt = f[keys[0]].attrs["task_prompt"]
        prompt = prompt.decode() if isinstance(prompt, bytes) else str(prompt)
        report_rows = {r["traj_key"]: r for r in
                       json.loads((META / "augmentation_report.json").read_text(encoding="utf-8"))["rows"]
                       if r["task_prompt"] == prompt}

        per = []
        for k in keys:
            g = f[k]
            rew = g["rewards"][:]
            dones = g["dones"][:]
            succ = bool(g.attrs["success"])
            s, m, r = split.get(k), manifest.get(k), report_rows.get(k)
            row = {
                "traj_key": k, "T": int(rew.shape[0]),
                "hdf5_attrs_success": succ,
                "hdf5_pre_srpo_aligned_terminal_reward": float(g.attrs.get("pre_srpo_aligned_terminal_reward", np.nan)),
                "hdf5_pre_vjepa2_terminal_reward": float(g.attrs.get("pre_vjepa2_terminal_reward", np.nan)),
                "hdf5_rewards_last": float(rew[-1]),
                "hdf5_only_last_done": bool(dones[-1] and not dones[:-1].any()),
                "csv_split": s["split"] if s else None,
                "csv_success": (s["success"] == "True") if s else None,
                "manifest_outcome": m["outcome"] if m else None,
                "report_success": bool(r["success"]) if r else None,
                "report_original_terminal_reward": r.get("original_terminal_reward") if r else None,
            }
            checks = [
                row["csv_success"] == succ,
                row["report_success"] == succ,
                row["hdf5_pre_srpo_aligned_terminal_reward"] == float(succ),
                row["hdf5_pre_vjepa2_terminal_reward"] == float(succ),
                row["report_original_terminal_reward"] is not None
                and float(row["report_original_terminal_reward"]) == float(succ),
                (row["hdf5_rewards_last"] == 1.0) == succ,
                row["hdf5_only_last_done"],
            ]
            if m:
                checks.append((m["outcome"] == "success") == succ)
            row["all_sources_agree"] = all(checks)
            per.append(row)
        schema = {name: {"shape": list(d.shape), "dtype": str(d.dtype)}
                  for name, d in f[keys[0]].items()}

        def counts(vals):
            vals = [v for v in vals if v is not None]
            return {"n": len(vals), "success": sum(bool(v) for v in vals),
                    "failure": sum(not v for v in vals)}
        count_table = {
            "hdf5_attrs_success": counts([r["hdf5_attrs_success"] for r in per]),
            "hdf5_pre_srpo_aligned_terminal_reward": counts([r["hdf5_pre_srpo_aligned_terminal_reward"] == 1.0 for r in per]),
            "hdf5_rewards_last_eq_1": counts([r["hdf5_rewards_last"] == 1.0 for r in per]),
            "split_csv": counts([split[k]["success"] == "True" for k in split]),
            "augmentation_report": counts([bool(report_rows[k]["success"]) for k in report_rows]),
            "manifest_csv_eval_only": counts([manifest[k]["outcome"] == "success" for k in manifest]),
        }
        n_agree = sum(r["all_sources_agree"] for r in per)

        # ---- choose examples: lowest index whose labels agree everywhere AND that is in the
        # eval manifest (so four sources confirm it); fall back to any agreeing trajectory.
        def pick(want: bool, override: str | None) -> tuple[str, str]:
            if override:
                return override, "user override (--success/--failure)"
            ok = [r for r in per if r["hdf5_attrs_success"] == want and r["all_sources_agree"]]
            in_m = [r for r in ok if r["manifest_outcome"] is not None]
            chosen = (in_m or ok)[0]
            rule = ("lowest traj index with agreeing labels that is also in the eval manifest"
                    if in_m else "lowest traj index with agreeing labels")
            return chosen["traj_key"], rule
        sel = {"success": pick(True, a.success), "failure": pick(False, a.failure)}

        panels, frame_meta = {}, {}
        for tag, (k, rule) in sel.items():
            g = f[k]
            T = g["obs_main_images"].shape[0]
            idx = [0, (T - 1) // 2, T - 1]
            raw = g["obs_main_images"][idx]
            imgs, conv = to_uint8(raw)
            panels[tag] = (k, idx, imgs)
            files = []
            for name, t, im in zip(("start", "middle", "end"), idx, imgs):
                p = out / "frames" / f"{tag}_{k}_{name}_t{t:03d}.png"
                Image.fromarray(im).save(p)          # lossless, native resolution
                files.append(rel(p))
            prow = next(r for r in per if r["traj_key"] == k)
            frame_meta[tag] = {"traj_key": k, "selection_rule": rule, "T": T, "frame_indices": idx,
                               "native_resolution": list(imgs.shape[1:]), "conversion": conv,
                               "frames_png": files, "labels": prow}

    st_after = os.stat(h5)

    # ---- figure ------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(3 * PANEL_INCH, 2 * PANEL_INCH + 1.2), dpi=FIG_DPI)
    for row, tag in enumerate(("success", "failure")):
        k, idx, imgs = panels[tag]
        lab = frame_meta[tag]["labels"]
        color = "#1a7f37" if lab["hdf5_attrs_success"] else "#b42318"
        for col, (name, t) in enumerate(zip(("start", "middle", "end"), idx)):
            ax = axes[row, col]
            ax.imshow(imgs[col], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(color); sp.set_linewidth(3)
            ax.set_title(f"{name}  t={t} / {frame_meta[tag]['T'] - 1}", fontsize=13)
        verdict = "SUCCESS" if lab["hdf5_attrs_success"] else "FAILURE"
        axes[row, 0].set_ylabel(f"{k}\noriginal label: {verdict}\n(attrs.success={lab['hdf5_attrs_success']}, "
                                f"T={frame_meta[tag]['T']})", fontsize=13, color=color)
    fig.suptitle(f"eVTA0 / {a.suite} / {prompt}\nobs_main_images (stored frames, 256x256, shown "
                 f"with nearest-neighbour upsampling; no rendering)", fontsize=14)
    fig.tight_layout()
    fig_path = out / f"{task_name}_success_vs_failure_2x3.png"
    fig.savefig(fig_path, dpi=FIG_DPI)
    plt.close(fig)

    # ---- report -------------------------------------------------------------------------------
    rep = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "hdf5": str(h5), "task_prompt": prompt, "suite": a.suite,
        "file_size_bytes": st_before.st_size, "sha256": file_hash,
        "file_unchanged": {"size": st_before.st_size == st_after.st_size,
                           "mtime": st_before.st_mtime == st_after.st_mtime, "opened_mode": "r"},
        "n_trajectories_in_hdf5": len(keys),
        "eVTA0_task_index": int(f_attr) if (f_attr := report_rows[keys[0]].get("task_index")) is not None else None,
        "schema_traj0": schema,
        "counts_by_source": count_table,
        "per_trajectory_all_sources_agree": f"{n_agree}/{len(per)}",
        "disagreeing_trajectories": [r["traj_key"] for r in per if not r["all_sources_agree"]],
        "length_stats": {
            tag: {"min": int(min(Ts)), "median": float(np.median(Ts)), "max": int(max(Ts))}
            for tag, Ts in (("success", [r["T"] for r in per if r["hdf5_attrs_success"]]),
                            ("failure", [r["T"] for r in per if not r["hdf5_attrs_success"]]))},
        "selected": frame_meta,
        "figure_png": rel(fig_path),
        "figure_px": [int(3 * PANEL_INCH * FIG_DPI), int((2 * PANEL_INCH + 1.2) * FIG_DPI)],
    }
    (out / "data_check_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "per_trajectory_labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0].keys()))
        w.writeheader(); w.writerows(per)
    write_markdown(rep, out / "data_check_report.md")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("selected", "schema_traj0")},
                     indent=2, ensure_ascii=False))
    for tag in ("success", "failure"):
        s = frame_meta[tag]
        print(tag, s["traj_key"], "T", s["T"], "frames", s["frame_indices"], "|", s["selection_rule"],
              "| conv", s["conversion"])


if __name__ == "__main__":
    main()
