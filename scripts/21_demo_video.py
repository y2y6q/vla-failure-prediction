"""Make the course demo video from recorded runs and the risk logged online (plan: docs/demo_video_plan.md).

What goes on screen and where it comes from:
  robot pictures     frames LeRobot recorded during the run (<run>/recordings/.../episode_XXX/videos/...mp4),
                     only resized and placed on the canvas
  risk curves        <run>/risk.jsonl.gz, the risk 07a computed online at every step of that run
  VLA queries        the same file: "query" (SmolVLA was called at that step), "cleared" (called early by the risk rule)
  bowl push          <run>/disturb_check.json (18): the step the bowl was moved
  gray risk curves   the same scene's risk.jsonl.gz in the runs without the push (default: the shadow run; D: the
                     undisturbed D run), to show the risk also rises there without the push
  success / failure  <run>/batch_episodes.csv: LIBERO's own check as recorded by lerobot-eval
  result numbers     read from the committed result files (see load_numbers) and written to numbers_check.md

The episodes are chosen by the rules written in docs/demo_video_plan.md before this script was run (select()),
and the choice, with every candidate, goes to selection.json.

Runs on Rivanna in the lerobot env (OpenCV decodes the AV1 recordings; ffmpeg there has libx264):
    python scripts/21_demo_video.py \
        --rec smolvla_batch_riskShadow_20261127_032837=$HOME/vla_failure_prediction/outputs/smolvla_batch_riskShadow_20261127_032837 \
        --rec smolvla_batch_riskShadow_disturb3cm_20261127_050959=$HOME/vla_wt_disturb/outputs/smolvla_batch_riskShadow_disturb3cm_20261127_050959 \
        --rec smolvla_batch_nas20_riskD_disturb3cm_20261127_053843=$HOME/vla_wt_disturb/outputs/smolvla_batch_nas20_riskD_disturb3cm_20261127_053843 \
        --out outputs/demo_video
    python scripts/21_demo_video.py --select-only        # only the episode choice (needs no recordings)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import socket
import statistics as st
import subprocess
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SIM_HZ = 1280, 720, 30, 20      # LeRobot's LIBERO env records and steps at 20 Hz
FRONT = "observation.images.image"           # agentview camera
WRIST = "observation.images.image2"          # wrist camera
MAX_STEPS = 280                              # libero_spatial step limit in LeRobot 0.7.1

TITLE = "Failure Prediction for a Frozen VLA Policy"
NAMES = "Yi Ping, Yiqun Yin, Junyan Huang"
COURSE = "CS 6501 Learning for Interactive Robots  ·  UVA  ·  Fall 2026"

SHADOW = "smolvla_batch_riskShadow_20261127_032837"           # default, seed 1000, A40, risk logged only
D_UNDIST = "smolvla_batch_nas20_riskD_20261126_211743"        # group D, seed 1000, A40, no push
DEF_DIST = "smolvla_batch_riskShadow_disturb3cm_20261127_050959"  # default with the 3 cm push
D_DIST = "smolvla_batch_nas20_riskD_disturb3cm_20261127_053843"   # group D with the 3 cm push
RISK_CFG = Path("outputs/exp2_risk_adaptive/risk_config_online.json")
WINDOW_P = 86                                # rule P compares steps 0-85 (the shortest success is 86 steps)

BG, PANEL, GRID = (16, 20, 28), (28, 34, 46), (60, 68, 86)
FG, MUTED, GRAY = (236, 239, 244), (156, 165, 180), (128, 134, 146)
GREEN, RED, YELLOW = (84, 204, 124), (238, 92, 92), (255, 202, 64)
BLUE, PURPLE, ORANGE = (96, 165, 250), (196, 140, 252), (251, 146, 60)


# ---------------------------------------------------------------- data

class Run:
    def __init__(self, repo: Path, name: str, rec: Path | None):
        self.name = name
        self.dir = repo / "outputs" / name
        self.rec = rec if rec is not None else self.dir
        self.eps = {}
        with open(self.dir / "batch_episodes.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.eps[int(r["episode"])] = {"success": r["success"] == "True", "n_steps": int(r["n_steps"]),
                                               "frames": int(r["video_frames_front"]), "calls": int(r["vla_calls"]),
                                               "seed": int(r["seed"])}
        self.risk = {}
        p = self.dir / "risk.jsonl.gz"
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.risk.setdefault(row["episode"], []).append(row)
            for e, rows in self.risk.items():
                rows.sort(key=lambda r: r["step"])
                assert [r["step"] for r in rows] == list(range(len(rows))), (name, e)
        p = self.dir / "disturb_check.json"
        self.disturb = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        p = self.dir / "risk_config.json"
        self.cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def curve(self, e: int) -> np.ndarray:
        rows = self.risk[e]
        assert len(rows) == self.eps[e]["n_steps"], (self.name, e, len(rows), self.eps[e]["n_steps"])
        return np.array([r["risk"] for r in rows], dtype=float)

    def queries(self, e: int) -> list[int]:
        q = [r["step"] for r in self.risk[e] if r["query"]]
        assert len(q) == self.eps[e]["calls"], (self.name, e, len(q), self.eps[e]["calls"])
        return q

    def forced(self, e: int) -> list[int]:
        return [r["step"] for r in self.risk[e] if r["cleared"]]

    def disturb_ep(self, e: int) -> dict:
        return {d["episode"]: d for d in self.disturb["episodes"]}[e]

    def disturb_problems(self) -> set[int]:
        bad = set()
        for items in self.disturb["summary"]["problems"].values():
            for it in items:
                bad.add(int(it[0]) if isinstance(it, list) else int(it))
        return bad

    def video(self, e: int, key: str) -> list[np.ndarray]:
        import cv2
        files = sorted(self.rec.glob(f"recordings/*/episode_{e:03d}/videos/{key}/chunk-*/file-*.mp4"))
        assert len(files) == 1, (self.name, e, key, files)
        cap = cv2.VideoCapture(str(files[0]))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        n = self.eps[e]["n_steps"]
        assert len(frames) == n == self.eps[e]["frames"], (self.name, e, key, len(frames), n)
        return frames


def select(runs: dict[str, Run]) -> dict:
    """The three rules of docs/demo_video_plan.md, applied as written there."""
    sh = runs[SHADOW]
    out = {"rules": "docs/demo_video_plan.md, section 挑 episode 的规则"}

    # rule S: episode 0 of the default seed-1000 A40 shadow run
    assert sh.eps[0]["success"], "rule S expects episode 0 to be a success"
    out["S"] = {"run": SHADOW, "episode": 0, "success": True, "n_steps": sh.eps[0]["n_steps"]}

    # rule P: per class, the episode closest (mean squared difference, steps 0-85) to the class's per-step median
    succ = sorted(e for e, r in sh.eps.items() if r["success"])
    fail = sorted(e for e, r in sh.eps.items() if not r["success"])
    shortest = min(sh.eps[e]["n_steps"] for e in succ)
    assert shortest == WINDOW_P, f"the plan fixed the window at {WINDOW_P} steps, the shortest success is {shortest}"
    picks = {}
    for cls, group in (("success", succ), ("failure", fail)):
        mat = np.stack([sh.curve(e)[:WINDOW_P] for e in group])
        med = np.median(mat, axis=0)
        dist = {e: float(np.mean((sh.curve(e)[:WINDOW_P] - med) ** 2)) for e in group if e != 0}
        best = min(dist, key=lambda e: (dist[e], e))
        picks[cls] = {"episode": best, "msd": round(dist[best], 5), "n_steps": sh.eps[best]["n_steps"],
                      "candidates_msd": {str(e): round(v, 5) for e, v in sorted(dist.items())}}
    out["P"] = {"run": SHADOW, "window_steps": WINDOW_P, **picks}

    # rule X: scenes where the push met the design in both pushed runs, both groups succeeded without the push,
    # the default failed and D succeeded with it, and D re-queried early (risk rule) within 10 steps after the push
    dd, dD, uD = runs[DEF_DIST], runs[D_DIST], runs[D_UNDIST]
    bad = dd.disturb_problems() | dD.disturb_problems()
    rows = []
    for e in range(50):
        for r in (sh, uD, dd, dD):
            assert r.eps[e]["seed"] == 1000 + e, (r.name, e)
        t_def, t_d = dd.disturb_ep(e).get("disturb_step"), dD.disturb_ep(e).get("disturb_step")
        c1 = e not in bad and t_def is not None and t_d is not None
        c2 = sh.eps[e]["success"] and uD.eps[e]["success"]
        c3 = (not dd.eps[e]["success"]) and dD.eps[e]["success"]
        early = [s for s in dD.forced(e) if t_d is not None and t_d < s <= t_d + 10]
        c4 = bool(early)
        rows.append({"episode": e, "c1_push_ok_both": c1, "c2_both_succeed_without_push": c2,
                     "c3_default_fails_D_succeeds_with_push": c3, "c4_D_early_query_within_10": c4,
                     "push_step_default": t_def, "push_step_D": t_d, "D_early_queries_after_push": early})
    ok = [r["episode"] for r in rows if r["c1_push_ok_both"] and r["c2_both_succeed_without_push"]
          and r["c3_default_fails_D_succeeds_with_push"] and r["c4_D_early_query_within_10"]]
    first3 = [r["episode"] for r in rows if r["c1_push_ok_both"] and r["c2_both_succeed_without_push"]
              and r["c3_default_fails_D_succeeds_with_push"]]
    assert ok, "no scene meets rule X"
    out["X"] = {"runs": {"default_push": DEF_DIST, "D_push": D_DIST, "default_no_push": SHADOW, "D_no_push": D_UNDIST},
                "meets_conditions_1_to_3": first3, "meets_all": ok, "episode": ok[0],
                "excluded_by_18": sorted(bad), "per_scene": rows}
    return out


def load_numbers(repo: Path) -> dict:
    """Every number on the result cards, read from the committed result files."""
    o = repo / "outputs"
    rd = lambda p: json.loads((o / p).read_text(encoding="utf-8"))
    ms = {g["group"]: g for g in rd("exp2_multiseed/summary.json")["per_group"]}
    dg = {g["group"]: g for g in rd("exp2_disturb/groups_seed1000/summary.json")["per_group"]}
    pooled = rd("exp2_disturb/vs_undisturbed/pooled.json")
    m = rd("exp1_predictors_v2/metrics.json")
    mlp, cv, tm = m["methods"]["mlp"]["runs"]["all_runs"], m["methods"]["mlp"]["runs_cv"]["all_runs"], \
        m["methods"]["time"]["runs"]["all_runs"][0]
    early = lambda x: st.mean(x["auroc_at_step"][k] for k in ("20", "40", "60", "80"))
    with open(o / "exp1_predictors_v2/by_failure_type/by_failure_type.csv", encoding="utf-8") as f:
        bft = {(r["method"], r["threshold"], r["category"]): r for r in csv.DictReader(f)}
    mg, wp = bft[("mlp", "cv", "Missed Grasp")], bft[("mlp", "cv", "Wrong Placement")]
    n = {
        "e1_n": (mlp[0]["n"], "exp1_predictors_v2/metrics.json methods.mlp.runs.all_runs[0].n"),
        "e1_nfail": (mlp[0]["n_fail"], "... .n_fail"),
        "e1_auroc": (st.mean(x["auroc"] for x in mlp), "mean of methods.mlp.runs.all_runs[*].auroc (5 seeds)"),
        "e1_auroc_time": (tm["auroc"], "methods.time.runs.all_runs[0].auroc"),
        "e1_early": (st.mean(early(x) for x in mlp), "mean over seeds of mean auroc_at_step 20/40/60/80"),
        "e1_early_time": (early(tm), "the same for methods.time"),
        "e1_recall": (st.mean(x["recall"] for x in cv), "mean of methods.mlp.runs_cv.all_runs[*].recall"),
        "e1_fpr": (st.mean(x["fpr"] for x in cv), "mean of methods.mlp.runs_cv.all_runs[*].fpr"),
        "e1_mg_lead": (float(mg["lead_median"]), "by_failure_type.csv mlp/cv/Missed Grasp lead_median"),
        "e1_mg_before": (float(mg["warned_before_fail_share"]), "... warned_before_fail_share"),
        "e1_wp_before": (float(wp["warned_before_fail_share"]), "by_failure_type.csv mlp/cv/Wrong Placement warned_before_fail_share"),
        "e1_ms": (m["timing"]["mlp_total_ms"], "metrics.json timing.mlp_total_ms"),
        "pooled_pp": (pooled["diff_pp"], "exp2_disturb/vs_undisturbed/pooled.json diff_pp"),
    }
    with gzip.open(o / SHADOW / "risk.jsonl.gz", "rt", encoding="utf-8") as f:
        ms_online = [json.loads(line)["risk_ms"] for line in f if line.strip()]
    with gzip.open(o / SHADOW / "risk.jsonl.gz", "rt", encoding="utf-8") as f:
        steps = [json.loads(line)["step"] for line in f if line.strip()]
    n["online_ms"] = (st.median(m_ for m_, s_ in zip(ms_online, steps) if s_ > 0),
                      f"{SHADOW}/risk.jsonl.gz: median risk_ms over steps >= 1 (step 0 includes warm-up)")
    vu = {g["group"]: g for g in rd("exp2_disturb/vs_undisturbed/summary.json")}
    for g in ("default", "A", "B", "C", "D"):
        n[f"ms_{g}"] = (ms[g]["successes"], f"exp2_multiseed/summary.json per_group[{g}].successes")
        n[f"ms_{g}_n"] = (ms[g]["episodes"], f"... per_group[{g}].episodes")
        n[f"ms_{g}_calls"] = (ms[g]["mean_calls_all"], f"... per_group[{g}].mean_calls_all")
        n[f"ms_{g}_pc"] = (ms[g]["success_pc"], f"... per_group[{g}].success_pc")
        n[f"dist_{g}"] = (dg[g]["successes"], f"exp2_disturb/groups_seed1000/summary.json per_group[{g}].successes")
        n[f"dist_{g}_n"] = (dg[g]["episodes"], f"... per_group[{g}].episodes")
        assert vu[g]["succ_disturbed"] == dg[g]["successes"] and vu[g]["episodes"] == 50, g
        n[f"nopush_{g}"] = (vu[g]["succ_undisturbed"], f"exp2_disturb/vs_undisturbed/summary.json [{g}].succ_undisturbed")
        # backs the push-scene caption "the risk rose about as much as, or less than, at the same steps without the push":
        # median over episodes of (mean risk in the 10 steps after the push - mean in the 10 steps before), README step 19.
        # A is the one group where the rise with the push is higher (0.124 vs 0.119), hence "about as much"
        n[f"rise_push_{g}"] = (vu[g]["risk_delta_disturbed_median"], f"... [{g}].risk_delta_disturbed_median")
        n[f"rise_nopush_{g}"] = (vu[g]["risk_delta_undisturbed_median"], f"... [{g}].risk_delta_undisturbed_median")
        assert n[f"rise_push_{g}"][0] <= n[f"rise_nopush_{g}"][0] + 0.01, ("the caption's claim does not hold for", g)
    return n


def push_counts(runs: dict[str, Run]) -> dict:
    """Default vs D on the same 50 pushed scenes (LIBERO's success from batch_episodes.csv), for the push caption."""
    a, b = runs[DEF_DIST].eps, runs[D_DIST].eps
    src = f"{DEF_DIST} vs {D_DIST} batch_episodes.csv, scenes 0-49"
    return {"push_dfail_Dsucc": (sum(1 for e in range(50) if not a[e]["success"] and b[e]["success"]),
                                 "default failed, D succeeded: " + src),
            "push_dsucc_Dfail": (sum(1 for e in range(50) if a[e]["success"] and not b[e]["success"]),
                                 "default succeeded, D failed: " + src)}


# ---------------------------------------------------------------- drawing helpers

def fx(x, nd: int = 0) -> str:
    """Round half up from the shortest decimal text of x, the way the README tables are written.
    Python's format() works on the binary value and turns 7.55 into 7.5 (version 1 of the video did that)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


_FONTS: dict = {}


def F(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    if (size, bold) not in _FONTS:
        import matplotlib
        p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        _FONTS[(size, bold)] = ImageFont.truetype(str(p), size)
    return _FONTS[(size, bold)]


def wrap(text: str, font, width: float) -> list[str]:
    lines = []
    for para_ in text.split("\n"):
        cur = ""
        for w in para_.split(" "):
            t = w if not cur else cur + " " + w
            if font.getlength(t) <= width:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def para(d, x, y, text, size, color=FG, width=1100, bold=False, gap=1.32) -> int:
    f = F(size, bold)
    for line in wrap(text, f, width):
        d.text((x, y), line, font=f, fill=color)
        y += int(size * gap)
    return y


def bullet(d, x, y, text, size, color=FG, width=1100, gap=1.32, dot=None) -> int:
    d.text((x, y), "•", font=F(size, True), fill=dot or color)
    return para(d, x + int(size * 1.1), y, text, size, color, width - int(size * 1.1), gap=gap)


def tag(d, x, y, text, color, size=19, fg=(14, 16, 20)):
    f = F(size, True)
    w = f.getlength(text)
    d.rounded_rectangle([x, y, x + w + 20, y + size + 14], radius=7, fill=color)
    d.text((x + 10, y + 6), text, font=f, fill=fg)


def box(d, xy, lines, size=18, fill=PANEL, outline=GRID, color=FG):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=10, fill=fill, outline=outline, width=2)
    lh = int(size * 1.4)
    y = (y0 + y1 - lh * len(lines)) // 2
    for i, ln in enumerate(lines):
        f = F(size, i == 0)
        d.text(((x0 + x1 - f.getlength(ln)) / 2, y), ln, font=f, fill=color if i == 0 else MUTED)
        y += lh


def arrow(d, x0, y, x1, color=MUTED):
    d.line([(x0, y), (x1 - 10, y)], fill=color, width=3)
    d.polygon([(x1, y), (x1 - 13, y - 7), (x1 - 13, y + 7)], fill=color)


def dashed(d, x0, x1, y, color, dash=8, gap=6):
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=color, width=1)
        x += dash + gap


def paste(img: Image.Image, frame: Image.Image, x: int, y: int, border=None, bw=4):
    img.paste(frame, (x, y))
    if border is not None:
        ImageDraw.Draw(img).rectangle([x - bw, y - bw, x + frame.width + bw - 1, y + frame.height + bw - 1],
                                      outline=border, width=bw)


class Plot:
    """Risk vs step. Static part drawn once (into the scene's base image), curves and marks per frame."""

    def __init__(self, d, xy, x_max, taus, title=None):
        self.x0, self.y0, self.x1, self.y1 = xy
        self.px0, self.py0, self.px1, self.py1 = self.x0 + 46, self.y0 + (34 if title else 14), self.x1 - 50, self.y1 - 34
        self.x_max = x_max
        d.rounded_rectangle(xy, radius=8, fill=PANEL)
        if title:
            d.text((self.x0 + 12, self.y0 + 8), title, font=F(16, True), fill=FG)
        for v in (0.0, 0.5, 1.0):
            y = self.Y(v)
            d.line([(self.px0, y), (self.px1, y)], fill=GRID, width=1)
            d.text((self.x0 + 10, y - 9), f"{v:.1f}", font=F(14), fill=MUTED)
        for v, name in zip(taus, ("low", "high")):
            y = self.Y(v)
            dashed(d, self.px0, self.px1, y, MUTED)
            d.text((self.px1 + 6, y - 9), fx(v, 2), font=F(14), fill=MUTED)
        step = 50 if x_max > 150 else 25
        for s in range(0, x_max + 1, step):
            x = self.X(s)
            d.line([(x, self.py1), (x, self.py1 + 4)], fill=MUTED)
            d.text((x - 10, self.py1 + 8), str(s), font=F(13), fill=MUTED)

    def X(self, s):
        return self.px0 + (self.px1 - self.px0) * s / self.x_max

    def Y(self, v):
        return self.py1 - (self.py1 - self.py0) * float(np.clip(v, 0, 1))

    def curve(self, d, vals, upto, color, width=3, dot=True):
        upto = min(upto, len(vals) - 1)
        pts = [(self.X(s), self.Y(vals[s])) for s in range(upto + 1)]
        if len(pts) > 1:
            d.line(pts, fill=color, width=width, joint="curve")
        if dot:
            x, y = pts[-1]
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color)

    def tick(self, d, s, color, h=12):
        x = self.X(s)
        d.line([(x, self.py1 - h), (x, self.py1)], fill=color, width=3)

    def vline(self, d, s, color, label=None):
        x = self.X(s)
        d.line([(x, self.py0), (x, self.py1)], fill=color, width=2)
        if label:
            d.text((x + 5, self.py0), label, font=F(14, True), fill=color)


def frames_to(frames: list[np.ndarray], size: int) -> list[Image.Image]:
    return [Image.fromarray(f).resize((size, size), Image.LANCZOS) for f in frames]


def schedule(last_step: int, segs: list[tuple[float, float]]) -> list[tuple[int, float]]:
    """(sim step, speed) for each output frame; segs = [(until_step, speed), ...], the last until = inf."""
    out, t = [], 0.0
    while int(t) <= last_step:
        s = int(t)
        sp = next(sp for until, sp in segs if s < until)
        out.append((s, sp))
        t += sp * SIM_HZ / FPS
    if out[-1][0] != last_step:
        out.append((last_step, out[-1][1]))
    return out


def speed_txt(sp: float) -> str:
    return "paused" if sp == 0 else f"{sp:g}× speed"


# ---------------------------------------------------------------- scenes

def scene_title(c) -> tuple[int, callable]:
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    y = para(d, 70, 200, TITLE, 52, FG, 660, bold=True, gap=1.2)
    y += 22
    d.line([(72, y), (260, y)], fill=YELLOW, width=4)
    y += 34
    y = para(d, 70, y, NAMES, 30, FG, 680)
    para(d, 70, y + 16, COURSE, 19, MUTED, 680)
    paste(base, c["S_front_420"][0], 790, 150, border=GRID, bw=2)
    d.text((790, 582), "LIBERO-Spatial (MuJoCo), recorded frame", font=F(16), fill=MUTED)
    return 90, lambda k: base


def scene_setup(c) -> tuple[int, callable]:
    fr, wr = c["S_front_400"], c["S_wrist_400"]
    n = len(fr)
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((40, 26), "The task and the robot policy", font=F(32, True), fill=FG)
    d.text((40, 76), f"“{c['task']}”", font=F(22), fill=YELLOW)
    d.text((40, 540), "front camera", font=F(16), fill=MUTED)
    d.text((460, 540), "wrist camera", font=F(16), fill=MUTED)
    y = 140
    for t in ("Policy: SmolVLA (lerobot/smolvla_libero), weights frozen",
              "Each query returns a chunk of 50 actions; by default all 50 are executed before the next query",
              "Success is LIBERO's own check; time limit 280 steps",
              "1× speed = 20 control steps per second"):
        y = bullet(d, 885, y, t, 20, FG, 360) + 14
    lead, sch = 12, schedule(n - 1, [(float("inf"), 1.0)])
    total = 240
    assert lead + len(sch) <= total - 30

    def render(k):
        img = base.copy()
        dd = ImageDraw.Draw(img)
        i = 0 if k < lead else min(k - lead, len(sch) - 1)
        s = sch[i][0]
        paste(img, fr[s], 40, 130)
        paste(img, wr[s], 460, 130)
        dd.text((40, 590), f"step {s + 1} / {n}   ·   1× speed", font=F(18), fill=MUTED)
        if k >= lead + len(sch):
            tag(dd, 40, 628, f"LIBERO: success at step {n}", GREEN)
        return img
    return total, render


def scene_idea(c) -> tuple[int, callable]:
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((40, 26), "Idea: predict failure online; re-plan earlier when risk is high", font=F(26, True), fill=FG)
    d.text((40, 90), "1 · Failure predictor (next to the policy, at every step)", font=F(22, True), fill=BLUE)
    # images -> ResNet-18 (512 each); the 8-number robot state skips ResNet and is joined to the image features
    # (11_extract_features.py: 512 + 512 + 8 = 1032 inputs to the MLP)
    paste(base, c["S_front_120"][0], 40, 132, border=GRID, bw=2)
    paste(base, c["S_wrist_120"][0], 172, 132, border=GRID, bw=2)
    d.text((40, 256), "front", font=F(14), fill=MUTED)
    d.text((172, 256), "wrist", font=F(14), fill=MUTED)
    arrow(d, 300, 192, 332)
    box(d, (336, 132, 540, 252), ["ResNet-18", "ImageNet, frozen", "512 per camera"], 18)
    box(d, (40, 280, 292, 320), ["robot state: 8 numbers"], 17)
    arrow(d, 548, 192, 588)
    d.line([(296, 300), (692, 300)], fill=MUTED, width=3)
    d.line([(692, 300), (692, 264)], fill=MUTED, width=3)
    d.polygon([(692, 254), (685, 267), (699, 267)], fill=MUTED)
    box(d, (592, 132, 792, 252), ["joined", "512 + 512 + 8", "= 1032 numbers"], 18)
    arrow(d, 800, 192, 840)
    box(d, (844, 132, 1014, 252), ["small MLP", "mean of 5 seeds"], 18)
    arrow(d, 1022, 192, 1054)
    box(d, (1058, 132, 1240, 252), ["failure risk", "0 to 1, each step", f"≈{fx(c['num']['online_ms'][0])} ms per step"],
        17, outline=BLUE)
    para(d, 40, 334, "Trained on eVTA0: 400 public, labelled LIBERO-Spatial rollouts (10 tasks). "
                     "No SmolVLA rollouts were used for training.", 17, MUTED, 1200)
    layer2 = base.copy()
    d2 = ImageDraw.Draw(layer2)
    tl, th = fx(c["tau_low"], 2), fx(c["tau_high"], 2)
    d2.text((40, 380), "2 · Risk-adaptive re-planning (group D)", font=F(22, True), fill=ORANGE)
    for i, (cond, act) in enumerate(((f"risk < {tl}", "next query after 20 steps"),
                                     (f"{tl} ≤ risk < {th}", "re-query once 10 steps have run"),
                                     (f"risk ≥ {th}", "re-query once 5 steps have run"))):
        x0 = 40 + i * 404
        box(d2, (x0, 422, x0 + 388, 512), [cond, act], 20, outline=ORANGE if i else GRID)
    para(d2, 40, 528, "Re-query = clear the actions still waiting in SmolVLA's queue and ask it again. "
                      "Group D queues only the first 20 of each 50-action chunk. "
                      "Thresholds = median and 90th percentile of the risk on successful episodes "
                      "of a separate SmolVLA calibration run.", 18, MUTED, 1200)
    d2.text((40, 652), "SmolVLA's weights and LIBERO's success check are never changed.", font=F(21, True), fill=FG)
    return 330, lambda k: base if k < 120 else layer2


def scene_predict(c) -> tuple[int, callable]:
    pa, pb = c["P_success"], c["P_failure"]
    va, vb = c["Pa_front_330"], c["Pb_front_330"]
    ra, rb = c["Pa_risk"], c["Pb_risk"]
    na, nb = len(va), len(vb)
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((40, 24), "Exp 1 · Predicting failure while the robot runs", font=F(30, True), fill=FG)
    d.text((40, 72), "Risk is computed online at every step; here it is only logged "
                     "(SmolVLA re-queries every 50 steps as usual).", font=F(17), fill=MUTED)
    d.rectangle([40, 456, 52, 468], fill=BLUE)
    d.text((60, 452), f"Episode A (scene {pa})", font=F(18, True), fill=FG)
    d.rectangle([390, 456, 402, 468], fill=PURPLE)
    d.text((410, 452), f"Episode B (scene {pb})", font=F(18, True), fill=FG)
    plot = Plot(d, (750, 112, 1240, 470), MAX_STEPS, (c["tau_low"], c["tau_high"]), title="failure risk")
    d.text((plot.px1 - 26, plot.py1 + 8 + 14), "step", font=F(13), fill=MUTED)
    para(d, 40, 560, f"Episodes picked by a fixed rule: the success and the failure whose risk curves are closest "
                     f"to their group's median curve (steps 0–85). Dashed lines: group D's thresholds. "
                     f"Successful episodes often spike too while the gripper approaches the bowl: over "
                     f"{c['num']['e1_n'][0]} test episodes, AUROC over steps 20–80 is "
                     f"{fx(c['num']['e1_early'][0], 2)} (step count alone: {fx(c['num']['e1_early_time'][0], 2)}).",
         17, MUTED, 1200)
    last = max(na, nb) - 1
    lead, sch, hold = 20, schedule(last, [(float("inf"), 2.0)]), 80

    def render(k):
        img = base.copy()
        dd = ImageDraw.Draw(img)
        i = 0 if k < lead else min(k - lead, len(sch) - 1)
        s, sp = sch[i]
        ended = k >= lead + len(sch)
        sa, sb = min(s, na - 1), min(s, nb - 1)
        paste(img, va[sa], 40, 112)
        paste(img, vb[sb], 390, 112)
        plot.curve(dd, ra, sa, BLUE)
        plot.curve(dd, rb, sb, PURPLE)
        dd.text((plot.px0, 482), f"step {s + 1}   ·   {speed_txt(sp)}", font=F(17), fill=MUTED)
        for n_, ok, x in ((na, c["Pa_ok"], 40), (nb, c["Pb_ok"], 390)):
            if ok and k >= lead and s >= n_ - 1:
                tag(dd, x, 488, "LIBERO: success", GREEN)
                dd.text((x, 526), f"at step {n_}", font=F(16), fill=MUTED)
            if not ok and ended:
                tag(dd, x, 488, "LIBERO: failure", RED)
                dd.text((x, 526), f"hit the {MAX_STEPS}-step limit", font=F(16), fill=MUTED)
        return img
    return lead + len(sch) + hold, render


def scene_push(c) -> tuple[int, callable]:
    e = c["X"]
    vd, vD = c["Xd_front_300"], c["XD_front_300"]
    VS, VY, IX = 300, 104, 316          # video size, video top, info column offset within a panel
    rd_, rD = c["Xd_risk"], c["XD_risk"]
    # the same scene in the runs without the push (default: the shadow run; D: the undisturbed D run), drawn in gray,
    # so it shows that the risk also rises here without the push (README step 19: it did not react to the push itself)
    rd_np, rD_np = c["Xd_risk_nopush"], c["XD_risk_nopush"]
    qd, qD, fD = c["Xd_q"], c["XD_q"], c["XD_forced"]
    td, tD = c["Xd_push"], c["XD_push"]
    nd, nD = len(vd), len(vD)
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((40, 24), "Exp 2 · The bowl is pushed 3 cm as the gripper approaches", font=F(30, True), fill=FG)
    d.text((40, 72), f"Same initial scene ({e}). When the gripper first comes within 10 cm (horizontally), "
                     f"the bowl is moved 3 cm sideways.", font=F(17), fill=MUTED)
    panels = []
    for x0, name, sub in ((40, "Default", "re-queries every 50 steps"),
                          (660, "Risk-adaptive (D)", "re-queries after 20 / 10 / 5 steps, chosen by the risk")):
        d.text((x0 + IX, 108), name, font=F(22, True), fill=FG)
        para(d, x0 + IX, 140, sub, 16, MUTED, 580 - IX)
        panels.append(Plot(d, (x0, 436, x0 + 580, 578), MAX_STEPS, (c["tau_low"], c["tau_high"])))
    # the no-push risk is drawn whole from the start, as a fixed reference under the live curve
    panels[0].curve(d, rd_np, len(rd_np) - 1, GRAY, width=2, dot=False)
    panels[1].curve(d, rD_np, len(rD_np) - 1, GRAY, width=2, dot=False)
    d.text((40, 414), "risk (logged only)", font=F(15, True), fill=MUTED)
    d.text((660, 414), "risk (used to schedule queries)", font=F(15, True), fill=MUTED)
    lx = 660 + IX
    d.line([(lx, 306), (lx, 320)], fill=BLUE, width=3)
    d.text((lx + 10, 304), "SmolVLA query", font=F(15), fill=MUTED)
    d.line([(lx, 332), (lx, 346)], fill=ORANGE, width=3)
    d.text((lx + 10, 330), "early query (risk rule)", font=F(15), fill=MUTED)
    d.line([(lx - 6, 365), (lx + 4, 365)], fill=GRAY, width=2)
    d.text((lx + 10, 356), "risk, same scene, no push", font=F(15), fill=MUTED)
    nm = c["num"]
    gs = ("default", "A", "B", "C", "D")
    rp, rn = [nm[f"rise_push_{g}"][0] for g in gs], [nm[f"rise_nopush_{g}"][0] for g in gs]
    y = para(d, 40, 588, f"Gray: the same scene without the push (separate runs, whole episode). Its risk also rises here, "
                         f"as the gripper reaches the bowl. Over all 50 scenes the risk rose about as much as, or less than, "
                         f"at the same steps without the push (median 10-step rise, five groups: "
                         f"{fx(min(rp), 2)}–{fx(max(rp), 2)} with, {fx(min(rn), 2)}–{fx(max(rn), 2)} without).",
             15, MUTED, 1200)
    para(d, 40, y + 4, f"This scene was picked by a rule fixed before making the video: default failed, D succeeded, "
                       f"and D re-queried early within 10 steps of the push. Of the 50 pushed scenes, default failed "
                       f"while D succeeded in {nm['push_dfail_Dsucc'][0]}, the reverse in {nm['push_dsucc_Dfail'][0]}. "
                       f"In total: default {nm['dist_default'][0]}/50, D {nm['dist_D'][0]}/50, and a fixed re-query every "
                       f"5 steps also {nm['dist_A'][0]}/50. The two runs also draw different sampling noise inside SmolVLA.",
         15, MUTED, 1200)
    last = max(nd, nD) - 1
    slow_until = max(td, tD) + 30
    lead, sch, hold = 20, schedule(last, [(slow_until, 1.0), (float("inf"), 3.0)]), 150   # 5 s to read the caption
    # pause 1 s on the first frame that shows the moved bowl in both panels, so the 3 cm shift can be seen
    j = next(i for i, (s, _) in enumerate(sch) if s >= max(td, tD) + 1)
    sch = sch[:j] + [(sch[j][0], 0.0)] * FPS + sch[j:]

    def render(k):
        img = base.copy()
        dd = ImageDraw.Draw(img)
        i = 0 if k < lead else min(k - lead, len(sch) - 1)
        s, sp = sch[i]
        ended = k >= lead + len(sch)
        for x0, v, r, q, forced, tp, n_, ok, plot in (
                (40, vd, rd_, qd, [], td, nd, c["Xd_ok"], panels[0]),
                (660, vD, rD, qD, fD, tD, nD, c["XD_ok"], panels[1])):
            si = min(s, n_ - 1)
            flash = tp + 1 <= si <= tp + 25
            paste(img, v[si], x0, VY, border=YELLOW if flash else None, bw=5)
            if flash:
                tag(dd, x0 + 8, VY + 8, "bowl pushed 3 cm", YELLOW, 17)
            plot.curve(dd, r, si, BLUE if x0 == 40 else ORANGE)
            for qs in q:
                if qs <= si:
                    plot.tick(dd, qs, ORANGE if qs in forced else BLUE)
            if si > tp:
                plot.vline(dd, tp + 1, YELLOW, "push")
            nq = sum(1 for qs in q if qs <= si)
            nf = sum(1 for qs in forced if qs <= si)
            dd.text((x0 + IX, 200), f"step {si + 1}", font=F(18), fill=FG)
            dd.text((x0 + IX, 228), f"SmolVLA queries so far: {nq}", font=F(17), fill=FG)
            if x0 == 660:
                dd.text((x0 + IX, 256), f"of these, early: {nf}", font=F(17), fill=ORANGE)
            if k >= lead and si >= n_ - 1 and ok:
                tag(dd, x0 + 8, VY + VS - 44, f"LIBERO: success (step {n_})", GREEN, 16)
            elif ended and not ok:
                tag(dd, x0 + 8, VY + VS - 44, "LIBERO: failure (time limit)", RED, 16)
        dd.text((1240 - F(17).getlength(speed_txt(sp)), 74), speed_txt(sp), font=F(17), fill=YELLOW)
        return img
    return lead + len(sch) + hold, render


def scene_results(c) -> tuple[int, callable]:
    nm = c["num"]
    v = lambda k: nm[k][0]
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((40, 24), "Results", font=F(32, True), fill=FG)
    d.text((40, 84), "Exp 1 · Predicting failure", font=F(24, True), fill=BLUE)
    d.text((40, 118), f"{v('e1_n')} SmolVLA episodes ({v('e1_nfail')} failures), never used for training",
           font=F(17), fill=MUTED)
    y = 156
    for t in (f"Whole-episode AUROC {fx(v('e1_auroc'), 2)}, but step count alone gets {fx(v('e1_auroc_time'), 2)}: "
              f"failures always run to the {MAX_STEPS}-step limit",
              f"Steps 20–80: AUROC {fx(v('e1_early'), 2)} vs {fx(v('e1_early_time'), 2)} for step count",
              f"Threshold calibrated on SmolVLA: recall {fx(v('e1_recall'), 2)}, false alarms {fx(v('e1_fpr'), 2)}",
              f"Missed grasps: alarm a median {fx(v('e1_mg_lead'))} steps before the empty grasp "
              f"({fx(100 * v('e1_mg_before'))}% in time); wrong placements rarely in time "
              f"({fx(100 * v('e1_wp_before'))}%)",
              f"Cost: about {fx(v('online_ms'))} ms per step online (median, A40); "
              f"{fx(v('e1_ms'))} ms in the offline timing (RTX 3090)"):
        y = bullet(d, 40, y, t, 19, FG, 560, dot=BLUE) + 10
    d.text((660, 84), "Exp 2 · How often to re-query SmolVLA", font=F(24, True), fill=ORANGE)
    d.text((660, 118), "success out of 150 (3 seeds × 50), queries per episode", font=F(17), fill=MUTED)
    rows = (("default", "every 50 (default)"), ("C", "every 20 steps"), ("B", "every 10 steps"),
            ("A", "every 5 steps"), ("D", "risk-adaptive"))
    y = 158
    for g, label in rows:
        nsucc, ntot = v(f"ms_{g}"), v(f"ms_{g}_n")
        d.text((660, y + 6), label, font=F(18, g == "D"), fill=ORANGE if g == "D" else FG)
        bw = int(250 * nsucc / ntot)
        d.rectangle([860, y + 4, 860 + 250, y + 30], fill=PANEL)
        d.rectangle([860, y + 4, 860 + bw, y + 30], fill=ORANGE if g == "D" else BLUE)
        d.text((1120, y + 6), f"{nsucc}  ·  {fx(v(f'ms_{g}_calls'), 1)}", font=F(18), fill=FG)
        y += 46
    push = " / ".join(str(v(f"dist_{g}")) for g, _ in rows)
    nopush = " / ".join(str(v(f"nopush_{g}")) for g, _ in rows)
    y = para(d, 660, y + 10, f"With the 3 cm push (seed 1000 only, 50 scenes, rows in the same order): {push} of 50. "
                             f"The same 50 scenes without the push: {nopush}. Every group drops "
                             f"({fx(v('pooled_pp'))} points pooled).".replace("-", "−"), 17, MUTED, 580)
    gain = [v(f"ms_{g}_pc") - v("ms_default_pc") for g in ("A", "B", "C", "D")]
    d.rounded_rectangle([40, 586, 1240, 690], radius=10, fill=PANEL)
    para(d, 60, 602, f"Re-querying more often than every 50 steps adds {fx(min(gain))} to {fx(max(gain))} points of "
                     f"success. Choosing when to re-query by predicted risk was not better than a fixed rate.",
         22, FG, 1160, bold=True)
    c["gain_pp"] = (min(gain), max(gain))
    return 450, lambda k: base


def scene_end(c) -> tuple[int, callable]:
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((70, 150), "Takeaways", font=F(36, True), fill=FG)
    y = 230
    nm = c["num"]
    for t in (f"A light predictor (≈{fx(nm['online_ms'][0])} ms per step) warns before most missed grasps "
              f"(median {fx(nm['e1_mg_lead'][0])} steps early) but rarely before wrong placements, "
              f"and false-alarms on {fx(100 * nm['e1_fpr'][0])}% of successful episodes.",
              "Re-planning more often helps a lot; scheduling it by predicted risk did not beat a fixed rate.",
              "All clips are recorded runs. SmolVLA is frozen; LIBERO's success check is unchanged."):
        y = bullet(d, 70, y, t, 24, FG, 1120, dot=YELLOW) + 18
    d.text((70, 620), f"{TITLE}  ·  {NAMES}", font=F(18), fill=MUTED)
    return 180, lambda k: base


# ---------------------------------------------------------------- main

def fade(img: Image.Image, k: int, n: int, fade_in: bool, frames: int = 8) -> np.ndarray:
    a = np.asarray(img).astype(np.float32)
    alpha = 1.0
    if fade_in and k < frames:
        alpha = (k + 1) / (frames + 1)
    if k >= n - frames:
        alpha = min(alpha, (n - k) / (frames + 1))
    if alpha < 1.0:
        a = a * alpha + np.array(BG, np.float32) * (1 - alpha)
    return a.astype(np.uint8)


def write_numbers(path: Path, num: dict, gain) -> None:
    lines = ["# 演示视频里的数字和来源（21_demo_video.py 生成）", "",
             "每个数字都由脚本从下面的已提交文件读出，再格式化后画到画面上。README 里对应的表：第 14 步（实验 1）、"
             "第 18 步（实验 2 三个种子）、第 19 步（扰动）。", "",
             "| 名称 | 值 | 来源（相对 outputs/） |", "|---|---|---|"]
    for k, (val, src) in num.items():
        lines.append(f"| {k} | {val} | {src} |")
    lines.append(f"| gain_pp (A/B/C/D 对默认，最小 / 最大) | {gain[0]:.1f} / {gain[1]:.1f} | 由 ms_*_pc 算 |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--rec", action="append", default=[], help="RUN=DIR: where that run's recordings/ folder is")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo_video"))
    ap.add_argument("--select-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rec = {}
    for s in a.rec:
        name, path = s.split("=", 1)
        rec[name] = Path(path).expanduser()
    runs = {n: Run(a.repo, n, rec.get(n)) for n in (SHADOW, D_UNDIST, DEF_DIST, D_DIST)}
    cfg = json.loads((a.repo / RISK_CFG).read_text(encoding="utf-8"))
    for n in (D_UNDIST, D_DIST):
        assert runs[n].cfg is not None and runs[n].cfg["tau_low"] == cfg["tau_low"] \
            and runs[n].cfg["tau_high"] == cfg["tau_high"], n
    sel = select(runs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "selection.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("selection:", json.dumps({k: sel[k] for k in ("S",)}),
          "P success", sel["P"]["success"]["episode"], "P failure", sel["P"]["failure"]["episode"],
          "X meets 1-3", sel["X"]["meets_conditions_1_to_3"], "X meets all", sel["X"]["meets_all"],
          "-> X", sel["X"]["episode"], flush=True)
    if a.select_only:
        return

    sh, dd, dD = runs[SHADOW], runs[DEF_DIST], runs[D_DIST]
    num = load_numbers(a.repo)
    c = {"num": num, "tau_low": cfg["tau_low"], "tau_high": cfg["tau_high"],
         "task": json.loads((sh.dir / "task_descriptions.json").read_text(encoding="utf-8"))["libero_spatial_8"]}
    s_front, s_wrist = sh.video(0, FRONT), sh.video(0, WRIST)
    c["S_front_420"], c["S_front_400"], c["S_front_120"] = frames_to(s_front[:1], 420), frames_to(s_front, 400), \
        frames_to(s_front[:1], 120)
    c["S_wrist_400"], c["S_wrist_120"] = frames_to(s_wrist, 400), frames_to(s_wrist[:1], 120)
    pa, pb = sel["P"]["success"]["episode"], sel["P"]["failure"]["episode"]
    c.update(P_success=pa, P_failure=pb, Pa_ok=sh.eps[pa]["success"], Pb_ok=sh.eps[pb]["success"],
             Pa_front_330=frames_to(sh.video(pa, FRONT), 330), Pb_front_330=frames_to(sh.video(pb, FRONT), 330),
             Pa_risk=sh.curve(pa), Pb_risk=sh.curve(pb))
    assert c["Pa_ok"] and not c["Pb_ok"]
    x = sel["X"]["episode"]
    uD = runs[D_UNDIST]
    c.update(X=x, Xd_front_300=frames_to(dd.video(x, FRONT), 300), XD_front_300=frames_to(dD.video(x, FRONT), 300),
             Xd_risk=dd.curve(x), XD_risk=dD.curve(x), Xd_risk_nopush=sh.curve(x), XD_risk_nopush=uD.curve(x),
             Xd_q=dd.queries(x), XD_q=dD.queries(x), XD_forced=dD.forced(x),
             Xd_push=dd.disturb_ep(x)["disturb_step"], XD_push=dD.disturb_ep(x)["disturb_step"],
             Xd_ok=dd.eps[x]["success"], XD_ok=dD.eps[x]["success"])
    assert dd.forced(x) == [], "the default run must not have risk-forced queries"
    assert len(c["XD_forced"]) == dD.disturb_ep(x)["risk_forced_queries"]
    assert not c["Xd_ok"] and c["XD_ok"]
    num.update(push_counts(runs))
    print(f"inputs loaded in {time.time() - t0:.0f} s", flush=True)

    scenes = [("title", scene_title), ("setup", scene_setup), ("idea", scene_idea), ("predict", scene_predict),
              ("push", scene_push), ("results", scene_results), ("end", scene_end)]
    built = [(name, *fn(c)) for name, fn in scenes]
    total = sum(n for _, n, _ in built)
    print("scenes:", [(name, n, round(n / FPS, 1)) for name, n, _ in built], "total", total, "frames",
          round(total / FPS, 1), "s", flush=True)
    assert 30 * FPS <= total <= 90 * FPS, "the course asks for 30 s to 1.5 min"

    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg not found"
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    print("ffmpeg:", ff, "|", ver, flush=True)
    mp4 = a.out / "demo_video.mp4"
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    check_dir = a.out / "check_frames"
    check_dir.mkdir(exist_ok=True)
    thumbs, g = [], 0
    for si, (name, n, render) in enumerate(built):
        keep = {min(n - 1, int(n * f)) for f in (0.15, 0.5, 0.9)}
        save = {n // 2, n - 10}
        if si == 0:
            save.add(int(1.0 * FPS))       # the title must be readable within the first 2 s
        for k in range(n):
            frame = fade(render(k), k, n, fade_in=si > 0)
            proc.stdin.write(frame.tobytes())
            if k in keep:
                thumbs.append((name, g + k, Image.fromarray(frame).resize((416, 234), Image.LANCZOS)))
            if k in save:
                Image.fromarray(frame).save(check_dir / f"{si + 1}_{name}_t{(g + k) / FPS:05.1f}s.jpg", quality=90)
        g += n
        print(f"  scene {name}: {n} frames, {time.time() - t0:.0f} s", flush=True)
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"

    cols = 3
    sheet = Image.new("RGB", (cols * 416, ((len(thumbs) + cols - 1) // cols) * 262), BG)
    sd = ImageDraw.Draw(sheet)
    for i, (name, k, im) in enumerate(thumbs):
        tx, ty = (i % cols) * 416, (i // cols) * 262
        sheet.paste(im, (tx, ty))
        sd.text((tx + 6, ty + 238), f"{name}  t={k / FPS:.1f}s", font=F(15), fill=MUTED)
    sheet.save(a.out / "storyboard.jpg", quality=88)
    write_numbers(a.out / "numbers_check.md", num, c["gain_pp"])
    meta = {"host": socket.gethostname(), "frames": total, "seconds": round(total / FPS, 2), "fps": FPS,
            "size": [W, H], "ffmpeg": ver, "scenes": [(name, n) for name, n, _ in built],
            "selection": {"S": 0, "P_success": pa, "P_failure": pb, "X": x}, "elapsed_s": round(time.time() - t0)}
    (a.out / "video_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print("wrote", mp4, f"({mp4.stat().st_size / 1e6:.1f} MB)", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
