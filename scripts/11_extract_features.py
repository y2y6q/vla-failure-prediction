"""team_plan 实验 1, step 1: per-step image features for the failure predictors (no training here).

Every step of every trajectory becomes two 512-d vectors (main / front camera and wrist camera) from a frozen
ImageNet ResNet-18 (torchvision ResNet18_Weights.IMAGENET1K_V1, classifier removed), plus the 8-d robot state.
The CNN is frozen; the predictors in 12 are small heads on top of these vectors.

Sources (identical preprocessing, so a predictor trained on eVTA0 sees the same kind of input on SmolVLA):
  - eVTA0 LIBERO-Spatial HDF5 (training / validation data): obs_main_images, obs_wrist_images (float32 in [0,1],
    256x256, RGB) -> uint8; obs_robot_states; attrs success; split (train / eval) from
    data/evta0_meta/libero_trajectory_split.csv.
  - SmolVLA 07 runs (test data): every frame of observation.images.image (front) and .image2 (wrist) decoded
    from the mp4, BGR -> RGB, resized 360 -> 256 with INTER_AREA; observation.state from the parquet; success
    from batch_episodes.csv. 10_check_image_domain.py found that this needs no rotation or flip to match eVTA0
    (median first-frame difference 4.2 / 5.5 of 255 against 14.6 / 18.5 for the next-best variant).
  Then for both: uint8 RGB 256 -> float [0,1] -> bilinear (antialiased) resize to 224 -> ImageNet mean/std.

    python scripts/11_extract_features.py --evta0-dir /scratch/$USER/evta0/libero_spatial \
        --runs outputs/smolvla_batch_<ts> ... --out /scratch/$USER/vla_features
Writes evta0_spatial.npz, smolvla_<run>.npz and features_meta.json to --out. Each npz holds the per-step arrays
feats (N, 2, 512) float16 and state (N, 8) float32, and per-trajectory arrays start, length, success, name,
group, split.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

REPO = Path(__file__).resolve().parent.parent
SPLIT_CSV = REPO / "data" / "evta0_meta" / "libero_trajectory_split.csv"
FRONT, WRIST = "observation.images.image", "observation.images.image2"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_encoder(device: torch.device) -> torch.nn.Module:
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    return m.eval().to(device)


@torch.no_grad()
def encode(model: torch.nn.Module, frames: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    """frames: (N, 256, 256, 3) uint8 RGB -> (N, 512) float16."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + bs])).to(device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = (x - mean) / std
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = model(x)
        out.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def to_uint8(x: np.ndarray) -> np.ndarray:
    return x if x.dtype == np.uint8 else np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def read_video_rgb256(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)[..., ::-1])
    cap.release()
    return np.stack(frames)


class Writer:
    def __init__(self):
        self.feats, self.state, self.rows = [], [], []
        self.n = 0

    def add(self, feats: np.ndarray, state: np.ndarray, **row) -> None:
        if len(feats) != len(state):
            raise SystemExit(f"{row}: {len(feats)} feature steps but {len(state)} state steps")
        self.feats.append(feats)
        self.state.append(state.astype(np.float32))
        self.rows.append({"start": self.n, "length": len(feats), **row})
        self.n += len(feats)

    def save(self, path: Path) -> dict:
        cols = {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]}
        np.savez(path, feats=np.concatenate(self.feats), state=np.concatenate(self.state), **cols)
        return {"file": path.name, "trajectories": len(self.rows), "steps": self.n,
                "successes": int(sum(r["success"] for r in self.rows))}


def read_evta0_traj(job: tuple[str, str]) -> tuple[str, str, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Worker: one trajectory -> uint8 frames (decompressing the gzip float32 HDF5 is the slow part)."""
    path, key = job
    with h5py.File(path, "r") as f:
        g = f[key]
        return (Path(path).name, key, to_uint8(g["obs_main_images"][:]), to_uint8(g["obs_wrist_images"][:]),
                g["obs_robot_states"][:], bool(g.attrs["success"]))


def do_evta0(d: Path, model, device, workers: int, max_traj: int = 0) -> Writer:
    split = {(r["file"].split("/")[-1], r["traj_key"]): r for r in csv.DictReader(open(SPLIT_CSV))}
    files = sorted(d.glob("*.hdf5"))
    if len(files) != 10:
        raise SystemExit(f"expected the 10 LIBERO-Spatial files in {d}, found {len(files)}")
    jobs = []
    for p in files:
        with h5py.File(p, "r") as f:
            jobs += [(str(p), k) for k in sorted(f.keys(), key=lambda k: int(k.split("_")[1]))]
    missing = [j for j in jobs if (Path(j[0]).name, j[1]) not in split]
    if missing or len(jobs) != sum(r["file"].startswith("libero_spatial/") for r in split.values()):
        raise SystemExit(f"HDF5 trajectories and split CSV disagree (missing from CSV: {missing[:5]})")
    if max_traj:
        jobs = jobs[:max_traj]
    w = Writer()
    with mp.get_context("spawn").Pool(workers) as pool:
        for name, key, main, wrist, state, success in pool.imap(read_evta0_traj, jobs, chunksize=1):
            s = split[(name, key)]
            if (s["success"] == "True") != success:
                raise SystemExit(f"{name} {key}: split CSV success {s['success']} != attrs {success}")
            feats = np.stack([encode(model, main, device), encode(model, wrist, device)], axis=1)
            w.add(feats, state, success=success, name=key, group=name.replace("_data.hdf5", ""), split=s["split"])
            if len(w.rows) % 50 == 0:
                print(f"[evta0] {len(w.rows)}/{len(jobs)} trajectories, {w.n} steps", flush=True)
    return w


def do_run(run: Path, model, device) -> Writer:
    rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
    task_dir = next(iter(sorted((run / "recordings").glob("*_*"))))
    w = Writer()
    for r in rows:
        ep = int(r["episode"])
        ep_dir = task_dir / f"episode_{ep:03d}"
        vids = {k: sorted(ep_dir.glob(f"videos/{k}/chunk-*/file-*.mp4")) for k in (FRONT, WRIST)}
        if any(len(v) != 1 for v in vids.values()):
            raise SystemExit(f"{run.name} episode {ep}: expected one video per camera")
        front, wrist = read_video_rgb256(vids[FRONT][0]), read_video_rgb256(vids[WRIST][0])
        df = pd.concat([pd.read_parquet(p) for p in sorted(ep_dir.glob("data/chunk-*/file-*.parquet"))])
        state = np.stack(df["observation.state"].to_numpy())
        n = int(r["n_steps"])
        if not (len(front) == len(wrist) == len(state) == n):
            raise SystemExit(f"{run.name} episode {ep}: front {len(front)}, wrist {len(wrist)}, state {len(state)}, "
                             f"n_steps {n}")
        feats = np.stack([encode(model, front, device), encode(model, wrist, device)], axis=1)
        w.add(feats, state, success=r["success"] == "True", name=f"episode_{ep:03d}", group=run.name, split="test")
    print(f"[smolvla] {run.name}: {len(w.rows)} episodes, {w.n} steps", flush=True)
    return w


def default_workers() -> int:
    """CPUs this process may use (the Slurm allocation, not the whole node), minus one for the GPU loop; at most 8."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    return max(1, min(8, n - 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evta0-dir", type=Path, default=None)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="processes that read and decompress the eVTA0 HDF5 files")
    ap.add_argument("--max-trajectories", type=int, default=0, help="smoke test: only the first N eVTA0 trajectories")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = build_encoder(device)
    meta_path = a.out / "features_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"outputs": {}}
    meta.update({"encoder": "torchvision resnet18 IMAGENET1K_V1, fc removed, frozen, fp16 autocast on cuda",
                 "preprocess": "uint8 RGB 256x256 -> [0,1] -> bilinear antialias 224 -> ImageNet mean/std",
                 "smolvla_frames": "mp4 decoded with OpenCV, BGR->RGB, INTER_AREA 360->256",
                 "torch": torch.__version__, "torchvision": torchvision.__version__, "device": str(device),
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None})
    if a.evta0_dir is not None:
        t = time.time()
        w = do_evta0(a.evta0_dir, model, device, a.workers, a.max_trajectories)
        meta["outputs"]["evta0_spatial"] = {**w.save(a.out / "evta0_spatial.npz"), "seconds": round(time.time() - t, 1),
                                            "workers": a.workers}
    for run in a.runs:
        t = time.time()
        meta["outputs"][run.name] = {**do_run(run, model, device).save(a.out / f"smolvla_{run.name}.npz"),
                                     "seconds": round(time.time() - t, 1)}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["outputs"], indent=2))


if __name__ == "__main__":
    main()
