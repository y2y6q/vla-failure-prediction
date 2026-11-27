"""Summarize a 07_run_smolvla_batch.sh run: per-episode table, failure rate, contact sheets, failure strips.

Reads only what the run wrote:
  <run>/eval_info.json                               lerobot-eval's own result (per-episode success and seed)
  <run>/recordings/<suite>_<id>/episodes.jsonl       one line per episode, written by 07a while running
  <run>/recordings/<suite>_<id>/episode_XXX/         that episode's LeRobotDataset (parquet + one mp4 per camera)
Writes into <run>:
  batch_episodes.csv           one row per episode
  batch_summary.json           counts, failure rate with a 95% Wilson interval, step statistics, checks
  sheet_first_frames.jpg       front camera, first frame of every episode (one LIBERO initial state each)
  sheet_last_frames.jpg        front camera, last recorded frame of every episode; red = failure
  failures/episode_XXX.jpg     each failure over time: front camera above, wrist camera below
  failures/success_example_episode_XXX.jpg   the same strip for the first successful episode, for contrast

Nothing here decides success: success is LIBERO's check as recorded by lerobot-eval. The script only
cross-checks the three places that report it (eval_info.json, episodes.jsonl, the recorded next.success).

    python scripts/07b_summarize_batch.py --run-dir outputs/smolvla_batch_YYYYmmdd_HHMMSS
    python scripts/07b_summarize_batch.py --run-dir ... --compare-run outputs/smolvla_run_20261126_004915
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FRONT = "observation.images.image"   # agentview camera, as named by LeRobot's LIBERO env
WRIST = "observation.images.image2"  # robot0_eye_in_hand camera
# libero_spatial step limit in LeRobot 0.7.1 (src/lerobot/sim/integrations/libero.py, TASK_SUITE_MAX_STEPS)
DEFAULT_MAX_STEPS = 280


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n, in percent."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (100 * (centre - half), 100 * (centre + half))


def flat_bool(series: pd.Series) -> np.ndarray:
    """Recorded bool features have shape (1,) per frame; flatten them to one bool per frame."""
    return np.array([bool(np.asarray(v).reshape(-1)[0]) for v in series])


def video_path(episode_dir: Path, key: str) -> Path | None:
    files = sorted(episode_dir.glob(f"videos/{key}/chunk-*/file-*.mp4"))
    return files[0] if len(files) == 1 else None


def read_frames(path: Path, wanted: set[int] | None) -> tuple[int, dict[int, np.ndarray]]:
    """Decode the whole video; return (frame count, {index: BGR frame} for the wanted indices, or all)."""
    cap = cv2.VideoCapture(str(path))
    frames, i = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if wanted is None or i in wanted:
            frames[i] = frame
        i += 1
    cap.release()
    return i, frames


def last_index(frames: dict[int, np.ndarray]) -> int:
    return max(frames) if frames else -1


def save_jpg(path: Path, img: np.ndarray) -> None:
    """JPEG at quality 90: about a fifth of the PNG size, so the pictures of every run can go into git."""
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def tile(frame: np.ndarray, size: int, label: str, colour: tuple[int, int, int] | None) -> np.ndarray:
    img = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    band = np.full((22, size, 3), 255, np.uint8)
    cv2.putText(band, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    out = np.vstack([img, band])
    if colour is not None:
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), colour, 4)
    return out


def grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / cols)
    sheet = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for n, t in enumerate(tiles):
        r, c = divmod(n, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return sheet


def strip(episode_dir: Path, n_frames: int, title: str, out: Path, size: int = 200) -> None:
    """6 moments of one episode, front camera row above wrist camera row."""
    idx = sorted({round(f * (n_frames - 1)) for f in (0, 0.2, 0.4, 0.6, 0.8, 1.0)})
    rows = []
    for key, name in ((FRONT, "front"), (WRIST, "wrist")):
        vp = video_path(episode_dir, key)
        if vp is None:
            continue
        _, frames = read_frames(vp, set(idx))
        rows.append(np.hstack([tile(frames[i], size, f"{name} step {i}", None) for i in idx if i in frames]))
    if not rows:
        return
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    head = np.full((30, width, 3), 255, np.uint8)
    cv2.putText(head, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_jpg(out, np.vstack([head, *rows]))


def n_action_steps_from_log(run: Path) -> int | None:
    """The policy's n_action_steps as lerobot-eval printed its config at start-up (pformat of the cfg)."""
    log = run / "lerobot_eval.log"
    if not log.exists():
        return None
    m = re.search(r"'n_action_steps':\s*(\d+)", log.read_text(errors="replace"))
    return int(m.group(1)) if m else None


def count_init_states(suite: str, task_id: int) -> tuple[int | None, str]:
    """How many fixed initial states LIBERO has for this task (episode k uses state k mod this number)."""
    try:
        from lerobot.sim.integrations.libero import _get_suite, get_task_init_states

        return len(get_task_init_states(_get_suite(suite), task_id)), "lerobot.sim.integrations.libero"
    except Exception as exc:  # report, do not guess
        return None, f"could not load: {exc!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--compare-run", type=Path, default=None,
                    help="an earlier single-episode run with the same seed, to compare episode 0 against")
    a = ap.parse_args()
    run = a.run_dir
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # --- lerobot-eval's own result ---
    info_path = run / "eval_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    check("eval_info.json exists", info is not None, str(info_path))
    task = info["per_task"][0] if info else None
    suite = task["task_group"] if task else None
    task_id = task["task_id"] if task else None
    rec_dirs = sorted((run / "recordings").glob("*_*"))
    if task is None and len(rec_dirs) == 1:  # run stopped early: fall back to the folder name
        suite, _, tid = rec_dirs[0].name.rpartition("_")
        task_id = int(tid)
    task_dir = run / "recordings" / f"{suite}_{task_id}"
    # lerobot-eval keeps per-episode results as lists under per_task[i].metrics (successes, sum_rewards, ...),
    # in episode order; it does not keep seeds there, so seeds come from episodes.jsonl.
    per_episode_info = {i: {"success": s} for i, s in enumerate(task["metrics"]["successes"])} if task else {}

    # --- 07a's per-episode lines ---
    jsonl = task_dir / "episodes.jsonl"
    live = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()] if jsonl.exists() else []
    check("episodes.jsonl exists", bool(live), str(jsonl))
    n_init, init_src = count_init_states(suite, task_id) if suite is not None else (None, "no task")
    # SmolVLA refills its action queue only when it is empty (modeling_smolvla.py, select_action), so an
    # episode of n steps queries the model ceil(n / n_action_steps) times.
    nas = n_action_steps_from_log(run)
    check("n_action_steps read from lerobot_eval.log", nas is not None, str(nas))

    rows = []
    for e in live:
        ep = e["episode"]
        ep_dir = task_dir / e["recording_dir"]
        parquet = sorted(ep_dir.glob("data/chunk-*/file-*.parquet"))
        df = pd.concat([pd.read_parquet(p) for p in parquet]) if parquet else None
        rec_frames = 0 if df is None else len(df)
        rec_success = bool(flat_bool(df["next.success"]).any()) if df is not None else None
        rec_last_done = bool(flat_bool(df["next.done"])[-1]) if df is not None and len(df) else None
        vids = {}
        for key in (FRONT, WRIST):
            vp = video_path(ep_dir, key)
            vids[key] = read_frames(vp, set())[0] if vp else None
        ev_success = per_episode_info.get(ep, {}).get("success")
        row = {
            "episode": ep,
            "seed": e["seed"],
            "init_state_index": (ep % n_init) if n_init else None,
            "success": e["success"],
            "n_steps": e["n_steps"],
            "timeout": (not e["success"]) and e["n_steps"] >= a.max_steps,
            "wall_s": e["wall_s"],
            "vla_calls": e.get("model_queries"),
            # group D (07a with VLA_RISK_CONFIG) also queries when its risk rule clears the queue; 07a then logs
            # how many queries the rule asked for, which must equal the counted model queries
            "vla_calls_expected": e.get("model_queries_expected", math.ceil(e["n_steps"] / nas) if nas else None),
            "recorded_frames": rec_frames,
            "recorded_success": rec_success,
            "eval_info_success": ev_success,
            "video_frames_front": vids[FRONT],
            "video_frames_wrist": vids[WRIST],
        }
        rows.append(row)
        problems = []
        if rec_frames != e["n_steps"]:
            problems.append(f"recorded frames {rec_frames} != steps {e['n_steps']}")
        if rec_success != e["success"]:
            problems.append(f"recorded next.success {rec_success} != {e['success']}")
        if info is not None and ev_success is not None and bool(ev_success) != e["success"]:
            problems.append(f"eval_info success {ev_success} != {e['success']}")
        if row["vla_calls"] is not None and row["vla_calls"] != row["vla_calls_expected"]:
            problems.append(f"counted {row['vla_calls']} model queries, expected "
                            f"{'by the risk rule' if 'model_queries_expected' in e else 'ceil(steps/n_action_steps)'}="
                            f"{row['vla_calls_expected']}")
        if rec_last_done is not True:
            problems.append(f"last next.done is {rec_last_done}")
        for key, n in vids.items():
            if n != rec_frames:
                problems.append(f"{key} has {n} video frames, parquet has {rec_frames}")
        if problems:
            check(f"episode {ep} consistent", False, "; ".join(problems))

    n = len(rows)
    n_fail = sum(not r["success"] for r in rows)
    expected = None
    if info:
        expected = info.get("overall", {}).get("n_episodes")
    check("every episode recorded", expected is None or n == expected, f"{n} recorded, eval_info says {expected}")
    check("all per-episode cross-checks passed",
          not any(c["check"].startswith("episode ") for c in checks), "see failed rows above if any")
    check("episodes numbered 0..n-1 without gaps", [r["episode"] for r in rows] == list(range(n)), "")
    check("number of LIBERO initial states known", n_init is not None, f"{n_init} ({init_src})")
    check("seeds are SEED+episode", all(r["seed"] == rows[0]["seed"] + r["episode"] for r in rows) if rows else False,
          f"first seed {rows[0]['seed'] if rows else None}")

    # --- first frames: one initial state per episode, so they should not all be the same ---
    firsts, lasts = {}, {}
    for r in rows:
        vp = video_path(task_dir / f"episode_{r['episode']:03d}", FRONT)
        if vp is None:
            continue
        count, frames = read_frames(vp, {0, r["recorded_frames"] - 1})
        firsts[r["episode"]] = frames.get(0)
        lasts[r["episode"]] = frames.get(last_index(frames))
    distinct = len({f.tobytes() for f in firsts.values() if f is not None})
    check("first frames differ between episodes", distinct == len(firsts) or len(firsts) <= 1,
          f"{distinct} distinct first frames out of {len(firsts)}")

    # --- episode 0 against the earlier single run (same seed, same initial state 0) ---
    compare = None
    if a.compare_run is not None and 0 in firsts:
        ref_dir = next(iter(sorted((a.compare_run / "recordings").glob("*_*"))), None)
        ref_vp = video_path(ref_dir, FRONT) if ref_dir else None
        ref_info = json.loads((a.compare_run / "eval_info.json").read_text()) if (
            a.compare_run / "eval_info.json").exists() else None
        if ref_vp is not None:
            ref_count, ref_frames = read_frames(ref_vp, {0})
            diff = float(np.abs(ref_frames[0].astype(int) - firsts[0].astype(int)).mean())
            compare = {"run": str(a.compare_run), "ref_frames": ref_count,
                       "ref_success": ref_info["per_task"][0]["metrics"]["successes"] if ref_info else None,
                       "episode0_frames": rows[0]["recorded_frames"], "episode0_success": rows[0]["success"],
                       "first_frame_mean_abs_diff": round(diff, 3)}
            check("episode 0 starts like the earlier single run", diff < 1.0,
                  f"mean abs pixel difference {diff:.3f} (0-255 scale)")

    # --- pictures ---
    if firsts:
        def lab(r):
            return f"ep{r['episode']:02d} {'S' if r['success'] else 'F'} {r['n_steps']}"
        tiles = [tile(firsts[r["episode"]], 144, lab(r), None) for r in rows if firsts.get(r["episode"]) is not None]
        save_jpg(run / "sheet_first_frames.jpg", grid(tiles, 10))
        tiles = [tile(lasts[r["episode"]], 144, lab(r), (0, 160, 0) if r["success"] else (0, 0, 230))
                 for r in rows if lasts.get(r["episode"]) is not None]
        save_jpg(run / "sheet_last_frames.jpg", grid(tiles, 10))
    for r in rows:
        ep_dir = task_dir / f"episode_{r['episode']:03d}"
        if not r["success"]:
            strip(ep_dir, r["recorded_frames"],
                  f"episode {r['episode']} FAILED after {r['n_steps']} steps (seed {r['seed']})",
                  run / "failures" / f"episode_{r['episode']:03d}.jpg")
    first_ok = next((r for r in rows if r["success"]), None)
    if first_ok is not None:
        strip(task_dir / f"episode_{first_ok['episode']:03d}", first_ok["recorded_frames"],
              f"episode {first_ok['episode']} succeeded after {first_ok['n_steps']} steps (seed {first_ok['seed']})",
              run / "failures" / f"success_example_episode_{first_ok['episode']:03d}.jpg")

    # --- table and summary ---
    if rows:
        with open(run / "batch_episodes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    ok_steps = [r["n_steps"] for r in rows if r["success"]]
    fail_lo, fail_hi = wilson(n_fail, n)
    summary = {
        "run_dir": str(run),
        "task": f"{suite} task {task_id}",
        "n_episodes": n,
        "n_success": n - n_fail,
        "n_failure": n_fail,
        "failure_rate_pc": round(100 * n_fail / n, 1) if n else None,
        "failure_rate_ci95_wilson_pc": [round(fail_lo, 1), round(fail_hi, 1)],
        "n_timeout": sum(r["timeout"] for r in rows),
        "failed_episodes": [r["episode"] for r in rows if not r["success"]],
        "success_steps": {
            "mean": round(statistics.mean(ok_steps), 1) if ok_steps else None,
            "median": statistics.median(ok_steps) if ok_steps else None,
            "min": min(ok_steps) if ok_steps else None,
            "max": max(ok_steps) if ok_steps else None,
        },
        "wall_s_total": round(sum(r["wall_s"] for r in rows), 1),
        "max_steps": a.max_steps,
        "policy_n_action_steps": nas,
        "mean_vla_calls": round(statistics.mean(r["vla_calls"] for r in rows), 2)
        if rows and all(r["vla_calls"] is not None for r in rows) else None,
        "mean_vla_calls_expected": round(statistics.mean(r["vla_calls_expected"] for r in rows), 2)
        if rows and nas else None,
        "n_init_states": n_init,
        "eval_info_overall": None if not info else {
            k: info["overall"].get(k) for k in ("n_episodes", "n_success", "pc_success", "pc_success_ci95", "eval_s")},
        "compare_with_single_run": compare,
        "checks": checks,
        "all_checks_ok": all(c["ok"] for c in checks),
    }
    if info:
        lo, hi = info["overall"]["pc_success_ci95"]
        check("failure interval = 100 - lerobot's success interval",
              abs((100 - hi) - fail_lo) < 0.05 and abs((100 - lo) - fail_hi) < 0.05,
              f"failure [{fail_lo:.2f}, {fail_hi:.2f}] vs success [{lo:.2f}, {hi:.2f}]")
        summary["all_checks_ok"] = all(c["ok"] for c in checks)
    (run / "batch_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "checks"}, indent=2))
    for c in checks:
        print(("[ok]   " if c["ok"] else "[FAIL] ") + c["check"] + (f" -- {c['detail']}" if c["detail"] else ""))


if __name__ == "__main__":
    main()
