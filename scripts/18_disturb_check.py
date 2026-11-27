"""Checks of an Exp 2 disturbance run (07 with DISTURB_CM; docs/plan_2026-11-27.md, item 4), and frame sheets to see
the move.

    python scripts/18_disturb_check.py --run outputs/smolvla_batch_<...>_disturb3cm_<ts> [--frames 0 --frames 1]

From each episode's line in episodes.jsonl (07a) and, when recordings/ is there (Rivanna), its parquet:
  - triggered: episodes in which the move happened (disturb_step set); the others are listed;
  - the move: measured 3.0 cm (within 0.05 cm of DISTURB_CM), nothing but the table touching the bowl after it, and the
    bowl at rest afterwards (drift and height change over the next 10 steps < 0.5 cm);
  - timing: trigger step vs the first gripper close command (action dim 7 > 0); triggers at or after it are listed;
  - with DISTURB_TRACE=1: the gripper-site position the trigger used vs the recorded observation.state (end-effector
    position) at the trigger step, which should be the same point.
Problems are listed, never dropped. Writes <run>/disturb_check.json and prints a summary.
--frames EP writes <run>/disturb_frames/episode_XXX.jpg: front and wrist camera at the trigger step -1, the trigger
step, +1, +5 and +10. Recorded frame t is the observation before action t, and the bowl is moved inside env step t,
so the move shows from frame t+1 on.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--frames", type=int, action="append", default=[], metavar="EPISODE")
    a = ap.parse_args()
    run = a.run
    tds = sorted((run / "recordings").glob("*_*")) if (run / "recordings").is_dir() else []
    td = tds[0] if tds else None
    rows = read_jsonl(td / "episodes.jsonl" if td else run / "episodes.jsonl")
    if not rows or any("disturb_cm" not in r for r in rows):
        raise SystemExit(f"{run}: not a DISTURB_CM run (no disturb_cm in episodes.jsonl)")
    cm = float(rows[0]["disturb_cm"])
    trace = {}
    if td is not None and (td / "disturb_trace.jsonl").exists():
        for r in read_jsonl(td / "disturb_trace.jsonl"):
            trace[(r["episode"], r["t"])] = r

    eps = []
    for r in rows:
        k, t = int(r["episode"]), r.get("disturb_step")
        e = {"episode": k, "success": r["success"], "n_steps": r["n_steps"], "model_queries": r.get("model_queries"),
             "risk_forced_queries": r.get("risk_forced_queries"), "disturb_step": t}
        for key in ("disturb_dist_m", "disturb_side", "disturb_moved_cm", "disturb_plate_dist_change_cm",
                    "disturb_contacts_before", "disturb_contacts_after", "disturb_drift10_cm", "disturb_dz10_cm"):
            if key in r:
                e[key] = r[key]
        e["first_close_step"] = None
        if td is not None:
            pq = sorted((td / f"episode_{k:03d}").glob("data/chunk-*/file-*.parquet"))
            df = pd.concat([pd.read_parquet(p) for p in pq])
            act = np.stack(df["action"].to_numpy()).astype(np.float64)
            st = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
            closes = np.nonzero(act[:, 6] > 0)[0]
            e["first_close_step"] = int(closes[0]) if len(closes) else None
            if t is not None and (k, t) in trace:
                e["trace_eef_vs_state_mm"] = round(1000 * float(np.linalg.norm(np.array(trace[(k, t)]["eef"]) - st[t, :3])), 3)
        e["steps_before_first_close"] = (None if t is None or e["first_close_step"] is None
                                         else e["first_close_step"] - t)
        eps.append(e)

    trig = [e for e in eps if e["disturb_step"] is not None]
    problems = {
        "not_triggered": [e["episode"] for e in eps if e["disturb_step"] is None],
        "triggered_at_or_after_first_close": [e["episode"] for e in trig if e["steps_before_first_close"] is not None
                                              and e["steps_before_first_close"] <= 0],
        "trace_eef_vs_state_over_1mm": [e["episode"] for e in trig if e.get("trace_eef_vs_state_mm", 0) > 1.0],
    }
    if cm > 0:
        problems["moved_not_disturb_cm"] = [e["episode"] for e in trig if abs(e.get("disturb_moved_cm", -1.0) - cm) > 0.05]
        problems["touching_more_than_the_table_after"] = [
            [e["episode"], e.get("disturb_contacts_after")] for e in trig if set(e.get("disturb_contacts_after", [])) - {"table"}]
        problems["not_at_rest_10_steps_later"] = [
            e["episode"] for e in trig if e.get("disturb_drift10_cm") is not None
            and (e["disturb_drift10_cm"] >= 0.5 or abs(e["disturb_dz10_cm"]) >= 0.5)]
        problems["ended_within_10_steps_of_the_move"] = [e["episode"] for e in trig if "disturb_drift10_cm" not in e]

    def stats(xs: list) -> dict | None:
        xs = [x for x in xs if x is not None]
        return None if not xs else {"min": min(xs), "median": float(np.median(xs)), "max": max(xs), "n": len(xs)}

    summary = {
        "run": run.name, "disturb_cm": cm, "disturb_radius_m": rows[0].get("disturb_radius_m"), "episodes": len(eps),
        "successes": sum(e["success"] for e in eps), "triggered": len(trig),
        "successes_by_side": {str(s): [sum(e["success"] for e in trig if e.get("disturb_side") == s),
                                       sum(1 for e in trig if e.get("disturb_side") == s)] for s in (1, -1)},
        "trigger_step": stats([e["disturb_step"] for e in trig]),
        "trigger_dist_m": stats([e.get("disturb_dist_m") for e in trig]),
        "first_close_step": stats([e["first_close_step"] for e in eps]),
        "steps_before_first_close": stats([e["steps_before_first_close"] for e in trig]),
        "moved_cm": stats([e.get("disturb_moved_cm") for e in trig]),
        "drift10_cm": stats([e.get("disturb_drift10_cm") for e in trig]),
        "trace_eef_vs_state_mm": stats([e.get("trace_eef_vs_state_mm") for e in trig]),
        "problems": problems, "all_ok": not any(problems.values()),
        "recordings_read": td is not None,
    }
    (run / "disturb_check.json").write_text(json.dumps({"summary": summary, "episodes": eps}, indent=1) + "\n",
                                            encoding="utf-8")
    print(json.dumps(summary, indent=1))

    if a.frames:
        if td is None:
            raise SystemExit("--frames needs recordings/")
        t07b = load_module("t07b", "07b_summarize_batch.py")
        by_ep = {e["episode"]: e for e in eps}
        for k in a.frames:
            t = by_ep[k]["disturb_step"]
            if t is None:
                print(f"episode {k}: no move, no frames")
                continue
            steps = [s for s in (t - 1, t, t + 1, t + 5, t + 10) if 0 <= s < by_ep[k]["n_steps"]]
            blocks = []
            for key, name in ((t07b.FRONT, "front"), (t07b.WRIST, "wrist")):
                vp = t07b.video_path(td / f"episode_{k:03d}", key)
                _, frames = t07b.read_frames(vp, set(steps))
                tiles = [t07b.tile(frames[s], 260, f"{name} t={s}" + (" (before)" if s <= t else " (after)"), None)
                         for s in steps if s in frames]
                blocks.append(t07b.grid(tiles, cols=len(tiles)))
            out = run / "disturb_frames" / f"episode_{k:03d}.jpg"
            out.parent.mkdir(exist_ok=True)
            t07b.save_jpg(out, np.vstack(blocks))
            print(f"episode {k}: {out}")


if __name__ == "__main__":
    main()
