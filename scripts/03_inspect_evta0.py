"""Inspect one eVTA0 LIBERO rollout HDF5 file (read-only).

What it does:
  1. dumps the real HDF5 schema (groups / datasets / shapes / dtypes / attrs)
  2. builds one row per trajectory and joins the three label sources:
       - HDF5 group attrs (success, pre_terminal_reward, ...)
       - train/libero/libero_trajectory_split.csv            (split, success)
       - eval/libero/policy_rollouts/policy400_terminal_manifest.csv (outcome, terminal_target)
       - data/libero/augmentation_report.json  rows            (original / augmented terminal reward)
  3. runs consistency checks between those sources
  4. saves frame strips + GIFs of one success and one failure trajectory

Usage (from the project root):
    python scripts/03_inspect_evta0.py \
        --hdf5 data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "evta0_meta"


def to_py(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist() if v.size <= 16 else f"ndarray{v.shape}"
    return v


def schema(f: h5py.File, max_groups: int = 2) -> dict:
    out = {"file_attrs": {k: to_py(v) for k, v in f.attrs.items()},
           "top_level_keys_count": len(f.keys()),
           "top_level_key_examples": sorted(f.keys())[:10],
           "example_groups": {}}
    for key in sorted(f.keys(), key=traj_sort_key)[:max_groups]:
        g = f[key]
        entry = {"attrs": {k: to_py(v) for k, v in g.attrs.items()}, "datasets": {}}
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                entry["datasets"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype),
                                           "compression": obj.compression}
        g.visititems(visit)
        out["example_groups"][key] = entry
    return out


def traj_sort_key(k: str):
    try:
        return (0, int(k.split("_")[-1]))
    except ValueError:
        return (1, k)


def load_csv(path: Path, file_suffix: str) -> dict[str, dict]:
    if not path.exists():
        print(f"[warn] missing {path}")
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {r["traj_key"]: r for r in csv.DictReader(fh) if r["file"].endswith(file_suffix)}


def load_report(path: Path, prompt: str) -> dict[str, dict]:
    if not path.exists():
        print(f"[warn] missing {path}")
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {r["traj_key"]: r for r in rows if r["task_prompt"] == prompt}


def to_uint8(x: np.ndarray) -> np.ndarray:
    """eVTA0 stores images as float32 in [0, 1] (values are k/255), not uint8."""
    if x.dtype == np.uint8:
        return x
    if x.min() < 0 or x.max() > 1.0 + 1e-6:
        raise ValueError(f"unexpected image range [{x.min()}, {x.max()}]")
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def frame_strip(imgs: np.ndarray, idx: list[int], label: str) -> Image.Image:
    tiles = [Image.fromarray(imgs[i]) for i in idx]
    w, h = tiles[0].size
    canvas = Image.new("RGB", (w * len(tiles), h + 18), "white")
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), label, fill="black")
    for j, (t, i) in enumerate(zip(tiles, idx)):
        canvas.paste(t, (j * w, 18))
        d.text((j * w + 4, 20), f"t={i}", fill="yellow")
    return canvas


def save_visuals(g: h5py.Group, key: str, tag: str, out_dir: Path, n: int = 8) -> dict:
    main = g["obs_main_images"]
    wrist = g["obs_wrist_images"]
    T = main.shape[0]
    idx = sorted(set(np.linspace(0, T - 1, n).round().astype(int).tolist()))
    m = to_uint8(main[idx])  # fancy indexing reads only these frames
    w = to_uint8(wrist[idx])
    top = frame_strip(m, list(range(len(idx))), f"{tag} {key}  obs_main_images (as stored), T={T}")
    bot = frame_strip(w, list(range(len(idx))), f"{tag} {key}  obs_wrist_images (as stored)")
    # relabel tiles with real time index
    for strip in (top, bot):
        d = ImageDraw.Draw(strip)
        tw = m.shape[2]
        for j, i in enumerate(idx):
            d.rectangle([j * tw + 2, 19, j * tw + 60, 32], fill="black")
            d.text((j * tw + 4, 20), f"t={i}", fill="yellow")
    both = Image.new("RGB", (top.width, top.height + bot.height), "white")
    both.paste(top, (0, 0))
    both.paste(bot, (0, top.height))
    png = out_dir / f"{tag}_{key}_frames.png"
    both.save(png)
    # GIF of the main camera, subsampled to <= 60 frames
    step = max(1, T // 60)
    frames = [Image.fromarray(x) for x in to_uint8(main[::step])]
    gif = out_dir / f"{tag}_{key}_main.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=80, loop=0)
    return {"png": str(png.relative_to(ROOT)), "gif": str(gif.relative_to(ROOT)), "frames_shown": idx}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True, type=Path)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "evta0")
    args = ap.parse_args()
    args.out = args.out.resolve()     # relative --out paths would break relative_to(ROOT) below
    args.out.mkdir(parents=True, exist_ok=True)

    fname = args.hdf5.name
    file_suffix = f"{args.suite}/{fname}"
    split = load_csv(META / "libero_trajectory_split.csv", file_suffix)
    manifest = load_csv(META / "policy400_terminal_manifest.csv", file_suffix)

    rows = []
    with h5py.File(args.hdf5, "r") as f:
        sch = schema(f)
        keys = sorted([k for k in f.keys() if k.startswith("traj_")], key=traj_sort_key)
        prompt0 = to_py(f[keys[0]].attrs.get("task_prompt", ""))
        report = load_report(META / "augmentation_report.json", prompt0)
        for k in keys:
            g = f[k]
            a = {kk: to_py(v) for kk, v in g.attrs.items()}
            rew = g["rewards"][:].astype(np.float64)
            dones = g["dones"][:].astype(bool)
            done_idx = np.flatnonzero(dones)
            s, m, r = split.get(k, {}), manifest.get(k, {}), report.get(k, {})
            rows.append({
                "traj_key": k,
                "T": int(rew.shape[0]),
                "main_img_shape": "x".join(map(str, g["obs_main_images"].shape[1:])),
                "action_dim": int(g["actions"].shape[1]) if g["actions"].ndim == 2 else None,
                "attr_success": a.get("success"),
                "attr_pre_srpo_aligned_terminal_reward": a.get("pre_srpo_aligned_terminal_reward"),
                "attr_pre_vjepa2_terminal_reward": a.get("pre_vjepa2_terminal_reward"),
                "attr_augmented_terminal_reward": a.get("augmented_terminal_reward"),
                "attr_task_index": a.get("task_index"),
                "terminal_reward": float(rew[-1]),
                "action_min": float(np.min(g["actions"][:])),
                "action_max": float(np.max(g["actions"][:])),
                "nonterminal_reward_absmax": float(np.abs(rew[:-1]).max()) if len(rew) > 1 else 0.0,
                "n_dones_true": int(dones.sum()),
                "first_done_idx": int(done_idx[0]) if len(done_idx) else None,
                "csv_split": s.get("split"),
                "csv_success": s.get("success"),
                "manifest_outcome": m.get("outcome"),
                "manifest_terminal_target": m.get("terminal_target"),
                "report_original_terminal_reward": r.get("original_terminal_reward"),
                "report_augmented_terminal_reward": r.get("augmented_terminal_reward"),
                "other_attrs": json.dumps({kk: v for kk, v in a.items() if kk not in
                                           ("success", "pre_srpo_aligned_terminal_reward", "pre_vjepa2_terminal_reward",
                                                     "augmented_terminal_reward", "task_index",
                                                     "augmentation_model")},
                                          ensure_ascii=False),
            })

        # ---- consistency checks -------------------------------------------------
        checks = {}
        def chk(name, ok_list):
            bad = [r["traj_key"] for r, ok in zip(rows, ok_list) if not ok]
            checks[name] = {"n_ok": len(rows) - len(bad), "n_bad": len(bad), "bad": bad[:20]}
        succ = [bool(r["attr_success"]) for r in rows]
        chk("attr_success == csv_success",
            [str(r["attr_success"]) == r["csv_success"] for r in rows])
        chk("attr_success == report.success",
            [r["traj_key"] in report and bool(report[r["traj_key"]]["success"]) == s
             for r, s in zip(rows, succ)])
        chk("success <=> terminal_reward == 1.0",
            [(r["terminal_reward"] == 1.0) == s for r, s in zip(rows, succ)])
        chk("failure terminal_reward in (0,1)  [soft label]",
            [s or (0.0 < r["terminal_reward"] < 1.0) for r, s in zip(rows, succ)])
        for attr in ("attr_pre_srpo_aligned_terminal_reward", "attr_pre_vjepa2_terminal_reward"):
            chk(f"{attr} == float(success)  [raw binary label]",
                [r[attr] is not None and float(r[attr]) == float(s) for r, s in zip(rows, succ)])
        chk("terminal_reward == attr augmented_terminal_reward",
            [r["attr_augmented_terminal_reward"] is not None and
             abs(r["terminal_reward"] - r["attr_augmented_terminal_reward"]) < 1e-6 for r in rows])
        chk("report.original_terminal_reward == float(success)",
            [r["report_original_terminal_reward"] is not None and
             float(r["report_original_terminal_reward"]) == float(s) for r, s in zip(rows, succ)])
        chk("terminal_reward == report.augmented_terminal_reward",
            [r["report_augmented_terminal_reward"] is not None and
             abs(r["terminal_reward"] - r["report_augmented_terminal_reward"]) < 1e-6 for r in rows])
        chk("only last done is True",
            [r["n_dones_true"] >= 1 and r["first_done_idx"] == r["T"] - 1 for r in rows])
        chk("non-terminal rewards all zero",
            [r["nonterminal_reward_absmax"] == 0.0 for r in rows])
        chk("manifest outcome matches (eval rows only)",
            [r["manifest_outcome"] is None or (r["manifest_outcome"] == "success") == s
             for r, s in zip(rows, succ)])

        # ---- visuals ---------------------------------------------------------
        first_s = next(r["traj_key"] for r in rows if r["attr_success"])
        first_f = next(r["traj_key"] for r in rows if not r["attr_success"])
        visuals = {"success": save_visuals(f[first_s], first_s, "success", args.out),
                   "failure": save_visuals(f[first_f], first_f, "failure", args.out)}

    # ---- write outputs -------------------------------------------------------
    traj_csv = args.out / "trajectory_stats.csv"
    with traj_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def group_stats(sel):
        T = np.array([r["T"] for r in sel]) if sel else np.array([0])
        return {"n": len(sel), "T_min": int(T.min()), "T_mean": round(float(T.mean()), 1),
                "T_median": float(np.median(T)), "T_max": int(T.max())}
    summary = []
    for split_name in ("all", "train", "eval"):
        sel = rows if split_name == "all" else [r for r in rows if r["csv_split"] == split_name]
        for outcome in ("success", "failure"):
            ss = [r for r in sel if bool(r["attr_success"]) == (outcome == "success")]
            summary.append({"split": split_name, "outcome": outcome, **group_stats(ss)})
    fail_targets = [r["terminal_reward"] for r in rows if not r["attr_success"]]
    sum_csv = args.out / "summary_stats.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    result = {
        "hdf5": str(args.hdf5),
        "task_prompt": prompt0,
        "schema": sch,
        "n_trajectories": len(rows),
        "n_success": sum(bool(r["attr_success"]) for r in rows),
        "n_failure": sum(not r["attr_success"] for r in rows),
        "failure_soft_terminal_target": {
            "min": min(fail_targets) if fail_targets else None,
            "max": max(fail_targets) if fail_targets else None,
            "mean": float(np.mean(fail_targets)) if fail_targets else None},
        "checks": checks,
        "visuals": visuals,
        "outputs": [str(p.relative_to(ROOT)) for p in (traj_csv, sum_csv)],
    }
    (args.out / "inspection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "schema"}, indent=2, ensure_ascii=False))
    print("\nSCHEMA:", json.dumps(sch, indent=2, ensure_ascii=False))
    print("\nSUMMARY:")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
