"""Collect the artifacts of one lerobot-eval run: success result, video, screenshots.

Does not assume a fixed output layout: it searches the run dir for *.mp4 and eval_info*.json
and prints what it found, so the real layout of the installed LeRobot version is recorded.

    python scripts/02b_postprocess_run.py --run-dir outputs/smolvla_run_YYYYmmdd_HHMMSS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def grab(video: Path, out_dir: Path) -> list[str]:
    # With --eval.recording=true every camera's video is called file-000.mp4, so the name must come from
    # the whole relative path (it contains the camera key), or the second camera overwrites the first.
    name = str(video.relative_to(out_dir).with_suffix("")).replace("/", "__")
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = []
    for tag, idx in (("first", 0), ("middle", n // 2), ("last", max(n - 1, 0))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            p = out_dir / f"screenshot_{name}_{tag}_f{idx}.png"
            cv2.imwrite(str(p), frame)
            saved.append(p.name)
    cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    files = sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file())
    videos = sorted(run.rglob("*.mp4"))
    infos = sorted(run.rglob("eval_info*.json"))
    summary = {"run_dir": str(run), "files": files, "videos": [str(v.relative_to(run)) for v in videos],
               "screenshots": [], "eval_info_files": [str(p.relative_to(run)) for p in infos]}
    for v in videos:
        summary["screenshots"] += grab(v, run)
    if infos:
        info = json.loads(infos[0].read_text())
        summary["eval_info_top_keys"] = list(info.keys())
        # keep the raw info; success fields are reported exactly as LeRobot wrote them
        summary["eval_info"] = info
    (run / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "eval_info"}, indent=2))
    if infos:
        print(json.dumps(summary["eval_info"], indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
