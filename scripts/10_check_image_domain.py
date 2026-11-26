"""Before team_plan 实验 1: do the SmolVLA recordings look like the eVTA0 frames the predictors will be trained on?

The predictors are trained on eVTA0 images (HDF5, float32 in [0,1], 256x256) and tested on our SmolVLA recordings
(LeRobot mp4, 360x360, after LeRobot's 180-degree flip). If the two differ in orientation or channel order, a
predictor trained on one would see something else at test time. This script measures it instead of guessing:

  - eVTA0: the first frame (t=0) of every trajectory of one task, main and wrist camera.
  - SmolVLA: the first frame of every episode of one 07 run, front (observation.images.image) and wrist
    (observation.images.image2), decoded from the mp4 (OpenCV gives BGR) and resized to 256x256 (INTER_AREA).
  - For each of 8 variants (identity / rotate 180 / flip left-right / flip up-down, each as RGB or BGR) and each
    SmolVLA first frame: the mean absolute pixel difference (0-255) to the closest eVTA0 first frame.
  - The variant with the smallest median difference is the one to use; the script also reports how far the
    best variant is from the others, the per-channel means of both sets, and whether the closest eVTA0
    trajectory has the same index as the SmolVLA episode (both are LIBERO initial states 0..49 if eVTA0 used them).

    python scripts/10_check_image_domain.py --hdf5 <eVTA0 task .hdf5> --run-dir outputs/smolvla_batch_<...> \
        --out outputs/image_domain_check
Writes check.json and compare.jpg (rows: SmolVLA as recorded, SmolVLA in the best variant, the closest eVTA0
frame, the absolute difference) to --out. Reads only; changes no data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

CAMS = {  # name: (eVTA0 dataset, LeRobot video key)
    "main": ("obs_main_images", "observation.images.image"),
    "wrist": ("obs_wrist_images", "observation.images.image2"),
}
GEOM = {
    "identity": lambda x: x,
    "rot180": lambda x: x[::-1, ::-1],
    "flip_lr": lambda x: x[:, ::-1],
    "flip_ud": lambda x: x[::-1, :],
}


def to_uint8(x: np.ndarray) -> np.ndarray:
    return x if x.dtype == np.uint8 else np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def evta0_first_frames(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
        out = {cam: np.stack([to_uint8(f[k][ds][0]) for k in keys]) for cam, (ds, _) in CAMS.items()}
    return keys, out


def first_frame(mp4: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read {mp4}")
    return frame  # BGR, as OpenCV decodes it


def smolvla_first_frames(run: Path, size: int) -> tuple[list[int], dict[str, np.ndarray]]:
    task_dir = next(iter(sorted((run / "recordings").glob("*_*"))))
    eps = sorted(int(p.name.split("_")[1]) for p in task_dir.glob("episode_*"))
    out = {}
    for cam, (_, key) in CAMS.items():
        frames = []
        for e in eps:
            vids = sorted((task_dir / f"episode_{e:03d}").glob(f"videos/{key}/chunk-*/file-*.mp4"))
            if len(vids) != 1:
                raise SystemExit(f"episode {e}: expected one {key} video, found {len(vids)}")
            frames.append(cv2.resize(first_frame(vids[0]), (size, size), interpolation=cv2.INTER_AREA))
        out[cam] = np.stack(frames)
    return eps, out


def variant(x_bgr: np.ndarray, geom: str, order: str) -> np.ndarray:
    x = x_bgr[..., ::-1] if order == "rgb" else x_bgr
    return np.ascontiguousarray(GEOM[geom](x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    keys, ev = evta0_first_frames(a.hdf5)
    size = ev["main"].shape[1]
    eps, sv = smolvla_first_frames(a.run_dir, size)
    result = {"hdf5": a.hdf5.name, "run_dir": a.run_dir.as_posix(), "n_evta0": len(keys), "n_smolvla": len(eps),
              "size": size, "cameras": {}}
    rows = []
    for cam in CAMS:
        e = ev[cam].astype(np.float32)                                           # (N, H, W, 3), RGB per eVTA0
        table = {}
        for geom in GEOM:
            for order in ("rgb", "bgr"):
                d = np.stack([np.abs(variant(x, geom, order).astype(np.float32)[None] - e).mean(axis=(1, 2, 3))
                              for x in sv[cam]])                                    # (n_smolvla, n_evta0)
                best = d.argmin(axis=1)
                table[f"{geom}/{order}"] = {
                    "median_min_diff": round(float(np.median(d.min(axis=1))), 2),
                    "max_min_diff": round(float(d.min(axis=1).max()), 2),
                    "closest_has_same_index": int(sum(int(keys[j].split("_")[1]) == ep for ep, j in zip(eps, best))),
                    "distinct_closest": int(len(set(best.tolist()))),
                    "_best": best, "_d": d,
                }
        ranked = sorted(table, key=lambda v: table[v]["median_min_diff"])
        win, runner = ranked[0], ranked[1]
        g, o = win.split("/")
        s_best = np.stack([variant(x, g, o) for x in sv[cam]])
        result["cameras"][cam] = {
            "best_variant": win,
            "runner_up": runner,
            "variants": {v: {k: x for k, x in t.items() if not k.startswith("_")} for v, t in table.items()},
            "channel_means_smolvla_best_variant": [round(float(c), 1) for c in s_best.reshape(-1, 3).mean(0)],
            "channel_means_evta0": [round(float(c), 1) for c in ev[cam].reshape(-1, 3).mean(0)],
        }
        # picture: episode 0 as recorded (shown as RGB), in the winning variant, its closest eVTA0 frame, difference
        j = int(table[win]["_best"][0])
        raw = sv[cam][0][..., ::-1]
        diff = np.abs(s_best[0].astype(np.int16) - ev[cam][j].astype(np.int16)).astype(np.uint8)
        tiles = [raw, s_best[0] if o == "rgb" else s_best[0][..., ::-1], ev[cam][j], np.clip(diff * 3, 0, 255)]
        labels = [f"SmolVLA ep{eps[0]} {cam} as recorded", f"SmolVLA in {win}", f"eVTA0 {keys[j]} t=0",
                  f"|diff| x3 (mean {table[win]['_d'][0, j]:.1f})"]
        row = []
        for t, lab in zip(tiles, labels):
            band = np.full((24, size, 3), 255, np.uint8)
            cv2.putText(band, lab, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(np.vstack([np.ascontiguousarray(t)[..., ::-1], band]))  # back to BGR for imwrite
        rows.append(np.hstack(row))
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / "compare.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (a.out / "check.json").write_text(json.dumps(result, indent=2) + "\n")
    for cam, r in result["cameras"].items():
        print(cam, "best:", r["best_variant"], r["variants"][r["best_variant"]], "runner-up:", r["runner_up"],
              r["variants"][r["runner_up"]])


if __name__ == "__main__":
    main()
