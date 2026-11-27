"""team_plan 实验 1, the large-model baseline: the public eVTA0 reward model scores the same 200 SmolVLA test episodes
as the trained predictors (docs/plan_2026-11-27.md, item 5). Nothing is trained or tuned here; SmolVLA and eVTA0 both
stay frozen.

eVTA0 (github.com/duowuyms/eVTA0, evta0/evta0/{model,protocol,data}.py; weights notmuch2/eVTA0_models
reward_model/libero/checkpoint_adapter.pth on Qwen/Qwen3-VL-4B-Instruct) maps a fixed instruction, the task prompt and
w = 5 frames per camera at steps [t-8, t-6, t-4, t-2, t] (main and wrist camera interleaved, black frames before step
0) to p_t = P(success). Our risk is 1 - p_t.

Subcommands. score runs in the eVTA0 env of scripts/setup_evta0_env.sh on a GPU (HF_HOME pointing at the downloaded
base model); eval runs wherever 12_train_predictors.py imports (no GPU, no eVTA0 env):

  score --runs RUN ... --out DIR [--stride S] [--batch B] [--episodes N] [--sanity N] [--time N]
      Frames of each episode exactly as 11 reads them (its read_video_rgb256: OpenCV decode of the recorded mp4,
      BGR -> RGB, INTER_AREA 360 -> 256). Scored at t = 0, S, 2S, ... and T-1. Writes DIR/<run>.csv.gz (episode, t,
      p_success) when a run is finished (a run that already has its file is skipped, so a job that ends midway keeps
      the finished runs) and DIR/score_meta.json (versions, checkpoint hash, prompt, stride, speed).
      --sanity N first scores the first N eVTA0 trajectories of this task's eval split (frames straight from the HDF5,
      made uint8 the way eVTA0's data.py does) at stride --sanity-stride: a check that the pipeline is wired up
      right, not an evaluation (the model may have been trained on them). Writes DIR/sanity.csv and sanity.json.
      --time N: wall time of one state (batch 1, from the two windows of uint8 256x256 frames to p_t, the processor
      included), median of N calls after 3 warm-up calls.
  eval --scores DIR --runs RUN ... --out OUT [--pred outputs/exp1_predictors_v2]
      Risk 1 - p held from each scored step to the next (step t only uses frames <= t). 12's evaluate with 12's
      2-fold CV thresholds inside each run (as in 13; the pooled row reuses the per-run thresholds); the elapsed-time
      reference (t / 280) on the same episodes. Labels and t_fail from each run's failure_types.csv via 12's
      t_fail_for, checked episode by episode against --pred's episodes.csv. The predictors' CV rows of --pred are put
      next to it. Writes metrics.json, metrics_by_run.csv, episodes.csv (12's format, so 14 can read it: columns
      t_warn_cv_evtarm and t_warn_cv_time) and summary.md.
  describe --scores DIR --runs RUN ... --out OUT [--pred-steps outputs/exp1_predictors_v2/step_scores.csv.gz]
      Added after eval's results, not in the plan: p at step 0, at which step the risk peaks, the AUROC of the risk at
      step t alone (t = 0, 20, ..., 80; no running max) next to 12's MLP / GRU at the same steps, and the AUROC at the
      last scored step. Writes describe.json and describe.md.

    python scripts/19_evta0_baseline.py score --runs outputs/smolvla_batch_<ts> ... --out outputs/exp1_evta0/scores \
        --evta0-code ~/vla_work/eVTA0 --hdf5 /scratch/$USER/evta0/libero_spatial/<task>_data.hdf5 --sanity 10 --time 30
    python scripts/19_evta0_baseline.py eval --scores outputs/exp1_evta0/scores --runs outputs/smolvla_batch_<ts> ... \
        --out outputs/exp1_evta0
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPLIT_CSV = REPO / "data" / "evta0_meta" / "libero_trajectory_split.csv"
TASK_FILE = "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5"
W, S = 5, 2                      # eVTA0 context window and frame interval; load_checkpoint_state checks them
CKPT_FILE = "reward_model/libero/checkpoint_adapter.pth"


def load_module(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def anchors_for(T: int, stride: int) -> list[int]:
    a = list(range(0, T, stride))
    if a[-1] != T - 1:
        a.append(T - 1)
    return a


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- score (GPU)
class Scorer:
    def __init__(self, a):
        sys.path.insert(0, str(Path(a.evta0_code).expanduser() / "evta0"))
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from evta0.data import frames_to_uint8
        from evta0.model import EVTA0
        from evta0.protocol import ordered_history_indices
        self.torch, self.frames_to_uint8, self.hist = torch, frames_to_uint8, ordered_history_indices
        if [ordered_history_indices(20, W, S), ordered_history_indices(3, W, S)] != [[12, 14, 16, 18, 20],
                                                                                    [-5, -3, -1, 1, 3]]:
            raise SystemExit("eVTA0's history indices are not [t-8, t-6, t-4, t-2, t]")
        ckpt = Path(a.ckpt) if a.ckpt else Path(hf_hub_download("notmuch2/eVTA0_models", CKPT_FILE))
        base_dir = snapshot_download(a.base, local_files_only=True)
        t0 = time.time()
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = ck.get("model_state", ck) if isinstance(ck, dict) else ck
        # The code's own goal prompt (not the checkpoint's), so the protocol check also compares the prompt hash.
        self.model = EVTA0(pretrained_path=a.base, device_map={"": 0}, context_window=W, frame_interval=S)
        self.model.load_checkpoint_state(state)
        self.model.eval()
        self.load_s = time.time() - t0
        scalars = lambda d: {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool))}
        self.meta = {
            "checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt),
            "checkpoint_outer_keys": sorted(ck) if isinstance(ck, dict) else None,
            "checkpoint_metadata": scalars(ck) if isinstance(ck, dict) else None,
            "checkpoint_protocol": {k: state.get(k) for k in ("protocol_version", "prompt_version", "context_window",
                                                               "frame_interval", "target_horizon", "padding_policy",
                                                               "goal_prompt_sha256", "pretrained_path")},
            "base_model": a.base, "base_model_snapshot": base_dir,
            "evta0_code_commit": subprocess.run(["git", "-C", str(Path(a.evta0_code).expanduser()), "rev-parse", "HEAD"],
                                                capture_output=True, text=True).stdout.strip(),
            "load_s": round(self.load_s, 1),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         **{m: __import__(m).__version__ for m in ("transformers", "peft", "accelerate", "cv2")}},
            "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
        }

    def windows(self, frames: np.ndarray, anchors: list[int]) -> np.ndarray:
        zero = np.zeros_like(frames[0])
        return np.stack([np.stack([frames[i] if i >= 0 else zero for i in self.hist(t, W, S)]) for t in anchors])

    def predict(self, prompt: str, mains: np.ndarray, wrists: np.ndarray, bs: int) -> np.ndarray:
        torch = self.torch
        out = np.empty(len(mains), np.float64)
        for i in range(0, len(mains), bs):
            j = min(i + bs, len(mains))
            batch = {"task_prompt": [prompt] * (j - i),
                     "obs": {"main_images": torch.from_numpy(mains[i:j]), "wrist_images": torch.from_numpy(wrists[i:j])}}
            with torch.inference_mode():
                out[i:j] = self.model.predict(batch).float().cpu().numpy()
        return out


def task_prompt_of(hdf5: Path) -> tuple[str, list[str]]:
    """The prompt eVTA0's data.py would use for this file (attrs task_prompt, else task_description, else file name),
    and the distinct prompts over all its trajectories."""
    import h5py
    seen = []
    with h5py.File(hdf5, "r") as f:
        for k in f:
            if k.startswith("traj_"):
                at = f[k].attrs
                p = next((str(at[n]) for n in ("task_prompt", "task_description") if n in at), None)
                if p is None:
                    p = hdf5.stem[:-len("_data")].replace("_", " ")
                if p not in seen:
                    seen.append(p)
    return seen[0], seen


def run_sanity(sc: Scorer, a, prompt: str, out: Path) -> dict:
    import h5py
    rows =[r for r in csv.DictReader(open(SPLIT_CSV, encoding="utf-8"))
            if r["file"].endswith("/" + TASK_FILE) and r["split"] == "eval"][:a.sanity]
    res = []
    with h5py.File(a.hdf5, "r") as f:
        for r in rows:
            g = f[r["traj_key"]]
            main, wrist = sc.frames_to_uint8(g["obs_main_images"][:]), sc.frames_to_uint8(g["obs_wrist_images"][:])
            T = len(main)
            anc = anchors_for(T, a.sanity_stride)
            t0 = time.time()
            p = sc.predict(prompt, sc.windows(main, anc), sc.windows(wrist, anc), a.batch)
            res.append({"traj_key": r["traj_key"], "success": r["success"] == "True", "T": T,
                        "attrs_success": bool(g.attrs["success"]) if "success" in g.attrs else None,
                        "terminal_target": float(np.asarray(g["rewards"][-1])) if "rewards" in g else None,
                        "p_first": float(p[0]), "p_last": float(p[-1]), "p_mean": float(p.mean()),
                        "p_min": float(p.min()), "p_max": float(p.max()), "n_scored": len(anc),
                        "s": round(time.time() - t0, 1), "p": [round(float(x), 4) for x in p], "t": anc})
            print(f"[sanity] {r['traj_key']} success={r['success']} T={T} p_first={p[0]:.3f} p_last={p[-1]:.3f} "
                  f"p_mean={p.mean():.3f}", flush=True)
    succ = [x["p_last"] for x in res if x["success"]]
    fail = [x["p_last"] for x in res if not x["success"]]
    pairs = [(s, f) for s in succ for f in fail]
    summ = {"n": len(res), "n_success": len(succ), "n_fail": len(fail), "stride": a.sanity_stride,
            "p_last_success_mean": float(np.mean(succ)) if succ else None,
            "p_last_fail_mean": float(np.mean(fail)) if fail else None,
            "auc_p_last_success_above_fail": (sum((s > f) + 0.5 * (s == f) for s, f in pairs) / len(pairs)) if pairs else None,
            "all_scores_equal": len({x for r in res for x in r["p"]}) == 1}
    with open(out / "sanity.csv", "w", newline="", encoding="utf-8") as fh:
        keys = [k for k in res[0] if k not in ("p", "t")]
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows([{k: r[k] for k in keys} for r in res])
    (out / "sanity.json").write_text(json.dumps({"summary": summ, "trajectories": res}, indent=1) + "\n", encoding="utf-8")
    print("[sanity]", json.dumps(summ), flush=True)
    return summ


def time_one(sc: Scorer, prompt: str, frames_main: np.ndarray, frames_wrist: np.ndarray, n: int) -> dict:
    torch = sc.torch
    t = min(40, len(frames_main) - 1)
    ts = []
    for i in range(n + 3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sc.predict(prompt, sc.windows(frames_main, [t]), sc.windows(frames_wrist, [t]), 1)
        torch.cuda.synchronize()
        if i >= 3:
            ts.append(time.perf_counter() - t0)
    return {"n": n, "ms_median": round(1000 * float(np.median(ts)), 1), "ms_min": round(1000 * min(ts), 1),
            "ms_max": round(1000 * max(ts), 1), "batch": 1}


def cmd_score(a) -> None:
    m11 = load_module("m11", "11_extract_features.py")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    sc = Scorer(a)
    prompt, prompts = task_prompt_of(a.hdf5)
    meta = {**sc.meta, "task_prompt": prompt, "task_prompts_in_file": prompts, "stride": a.stride, "batch": a.batch,
            "episodes_limit": a.episodes, "frames": "11.read_video_rgb256: OpenCV, BGR->RGB, INTER_AREA 360->256",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": {}}
    print(json.dumps(meta, indent=1), flush=True)
    meta_path = out / "score_meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["runs"] = old.get("runs", {})
        for k in ("stride", "task_prompt", "checkpoint_sha256"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"{out} was scored with {k}={old.get(k)}, now {meta[k]}; use another --out")
        for k in ("sanity", "time_per_state"):
            if k in old:
                meta[k] = old[k]
    save_meta = lambda: meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    if a.sanity:
        meta["sanity"] = run_sanity(sc, a, prompt, out)
        save_meta()
    for run in a.runs:
        dst = out / f"{run.name}.csv.gz"
        if dst.exists():
            print(f"[skip] {dst} exists", flush=True)
            continue
        rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
        if a.episodes:
            rows = rows[:a.episodes]
        task_dir = next(iter(sorted((run / "recordings").glob("*_*"))))
        lines, t_run, n_states = [], time.time(), 0
        for r in rows:
            ep, T = int(r["episode"]), int(r["n_steps"])
            ep_dir = task_dir / f"episode_{ep:03d}"
            vids = {k: sorted(ep_dir.glob(f"videos/{k}/chunk-*/file-*.mp4")) for k in (m11.FRONT, m11.WRIST)}
            if any(len(v) != 1 for v in vids.values()):
                raise SystemExit(f"{run.name} episode {ep}: expected one video per camera")
            front, wrist = m11.read_video_rgb256(vids[m11.FRONT][0]), m11.read_video_rgb256(vids[m11.WRIST][0])
            if not (len(front) == len(wrist) == T):
                raise SystemExit(f"{run.name} episode {ep}: front {len(front)}, wrist {len(wrist)}, n_steps {T}")
            if a.time and "time_per_state" not in meta:
                meta["time_per_state"] = time_one(sc, prompt, front, wrist, a.time)
                print("[time]", json.dumps(meta["time_per_state"]), flush=True)
                save_meta()
            anc = anchors_for(T, a.stride)
            t0 = time.time()
            p = sc.predict(prompt, sc.windows(front, anc), sc.windows(wrist, anc), a.batch)
            dt = time.time() - t0
            n_states += len(anc)
            lines += [f"{ep},{t},{x:.6f}" for t, x in zip(anc, p)]
            print(f"[score] {run.name} ep {ep} T={T} success={r['success']} n={len(anc)} {dt:.1f}s "
                  f"({len(anc) / dt:.1f}/s) p_first={p[0]:.3f} p_min={p.min():.3f} p_last={p[-1]:.3f}", flush=True)
        tmp = dst.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
            fh.write("episode,t,p_success\n" + "\n".join(lines) + "\n")
        os.replace(tmp, dst)
        el = time.time() - t_run
        meta["runs"][run.name] = {"episodes": len(rows), "states": n_states, "s": round(el, 1),
                                  "states_per_s": round(n_states / el, 2), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        save_meta()
        print(f"[run done] {run.name} {meta['runs'][run.name]}", flush=True)
    print("[done]", out, flush=True)


# ----------------------------------------------------------------------------------------------- eval (CPU)
METRICS = ("auroc", "accuracy", "precision", "recall", "fpr", "lead_median", "lead_frac_before_fail",
           "t_warn_median_failures", "lead_to_end_median")


def load_eval_run(run: Path, scores: Path, stride: int, p12) -> list[dict]:
    eps_rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
    ft = {int(r["episode"]): r for r in csv.DictReader(open(run / "failure_types.csv", encoding="utf-8"))}
    sc: dict[int, list[tuple[int, float]]] = {}
    with gzip.open(scores / f"{run.name}.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sc.setdefault(int(r["episode"]), []).append((int(r["t"]), float(r["p_success"])))
    if len(sc) != len(eps_rows):
        raise SystemExit(f"{run.name}: {len(sc)} scored episodes, {len(eps_rows)} in batch_episodes.csv")
    eps = []
    for r in eps_rows:
        k, T = int(r["episode"]), int(r["n_steps"])
        success = r["success"] == "True"
        row = None if success else ft.get(k)
        if not success and row is None:
            raise SystemExit(f"{run.name} episode {k} failed but is not in failure_types.csv")
        tf, src = p12.t_fail_for(row, T)
        pts = sorted(sc[k])
        if [t for t, _ in pts] != anchors_for(T, stride):
            raise SystemExit(f"{run.name} episode {k}: scored steps are not the stride-{stride} grid of T = {T}")
        risk = np.empty(T)
        for i, (t, p) in enumerate(pts):
            risk[t:pts[i + 1][0] if i + 1 < len(pts) else T] = 1.0 - p
        eps.append({"run": run.name, "episode": k, "T": T, "success": success,
                    "category": "" if success else row["final_category"], "t_fail": tf, "t_fail_source": src,
                    "curves": {"evtarm": risk, "time": np.arange(T) / p12.MAX_STEPS},
                    "p_first": pts[0][1], "p_last": pts[-1][1]})
    return eps


def cmd_eval(a) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p12 = load_module("p12", "12_train_predictors.py")
    meta = json.loads((a.scores / "score_meta.json").read_text(encoding="utf-8"))
    stride = int(meta["stride"])
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        pred_name = a.pred.resolve().relative_to(REPO).as_posix()
    except ValueError:
        pred_name = str(a.pred)
    runs = [(run.name, load_eval_run(run, a.scores, stride, p12)) for run in a.runs]
    methods = ["evtarm", "time"]

    # labels: the same episodes, outcomes, categories and t_fail as the predictors' table?
    pred_eps = {(r["run"], int(r["episode"])): r for r in csv.DictReader(open(a.pred / "episodes.csv", encoding="utf-8"))}
    mism, missing = [], []
    for _, eps in runs:
        for e in eps:
            pr = pred_eps.get((e["run"], e["episode"]))
            if pr is None:
                missing.append([e["run"], e["episode"]])
                continue
            mine = (str(e["T"]), str(e["success"]), e["category"], str(e["t_fail"]))
            theirs = (pr["T"], pr["success"], pr["category"], pr["t_fail"])
            if mine != theirs:
                mism.append({"run": e["run"], "episode": e["episode"], "here": mine, "pred": theirs})
    label_check = {"pred": pred_name, "episodes_compared": sum(len(e) for _, e in runs) - len(missing),
                   "not_in_pred": missing, "mismatches": mism}

    results = {"scores": str(a.scores), "stride": stride, "score_meta": {k: meta.get(k) for k in (
        "checkpoint", "checkpoint_sha256", "base_model", "base_model_snapshot", "evta0_code_commit", "task_prompt",
        "versions", "gpu", "time_per_state", "sanity", "runs")}, "label_check": label_check, "runs": []}
    rows, ep_rows, tau_store = [], [], {}
    groups = runs + ([("all_runs", [e for _, es in runs for e in es])] if len(runs) > 1 else [])
    for name, eps in groups:
        labels = np.array([not e["success"] for e in eps])
        tf = np.array([e["t_fail"] for e in eps])
        res = {"run": name, "n": len(eps), "n_fail": int(labels.sum()), "methods": {}}
        for m in methods:
            curves = [e["curves"][m] for e in eps]
            if name == "all_runs":
                taus = np.concatenate([tau_store[(rn, m)] for rn, _ in runs])
            else:
                taus = tau_store[(name, m)] = p12.cv_taus(curves, labels, [e["episode"] for e in eps])
            r = p12.evaluate(curves, labels, taus, tf)
            res["methods"][m] = r
            rows.append({"method": m, "run": name, "n": r["n"], "n_fail": r["n_fail"],
                         **{k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, "")) for k in METRICS},
                         "auroc_ci95": "{:.3f}-{:.3f}".format(*r["auroc_ci95"]),
                         "auroc_early": round(float(np.mean([r["auroc_at_step"][t] for t in p12.EARLY_STEPS])), 4),
                         **{f"auroc@{t}": round(r["auroc_at_step"][t], 4) for t in p12.AUROC_STEPS}})
        if name != "all_runs":
            for j, e in enumerate(eps):
                ep_rows.append({**{k: e[k] for k in ("run", "episode", "T", "success", "category", "t_fail",
                                                     "t_fail_source")},
                                **{f"t_warn_cv_{m}": res["methods"][m]["t_warn"][j] for m in methods},
                                "p_first": round(e["p_first"], 4), "p_last": round(e["p_last"], 4)})
        for m in methods:
            res["methods"][m].pop("t_warn")
        results["runs"].append(res)

    # the predictors' CV rows (and their time row, which must equal ours if the episodes and labels are the same)
    pred_rows = {(r["method"], r["run"]): r for r in csv.DictReader(open(a.pred / "metrics_by_run.csv", encoding="utf-8"))
                 if r["threshold"] == "CV"}
    results["pred_cv_rows"] = {f"{m}|{rn}": pred_rows[(m, rn)] for (m, rn) in pred_rows}
    ours_time = next(r for r in rows if r["method"] == "time" and r["run"] == "all_runs") if len(runs) > 1 else None
    if ours_time and ("time", "all_runs") in pred_rows:
        pt = pred_rows[("time", "all_runs")]
        results["time_row_equals_pred"] = all(abs(float(pt[k]) - float(ours_time[k])) < 1e-3
                                              for k in ("auroc", "accuracy", "recall", "fpr", "auroc_early")
                                              if pt.get(k) not in ("", None) and ours_time.get(k) != "")

    with open(a.out / "metrics_by_run.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ep_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ep_rows)
    (a.out / "metrics.json").write_text(json.dumps(results, indent=1, default=float) + "\n", encoding="utf-8")

    fmt = lambda v: "–" if v in ("", None) or (isinstance(v, float) and math.isnan(v)) else f"{float(v):.2f}"
    head = ("| 方法 | 运行 | AUROC (95% CI) | 第20–80步平均 | " + " | ".join(f"@{t}" for t in (20, 40, 60, 80, 100, 150))
            + " | 准确率 | 召回率 | 误报率 | Δt 中位数 | Δt>0 比例 | 报警时刻中位数 |")
    lines = [f"eVTA0 奖励模型基线（`19_evta0_baseline.py`）：每 {stride} 步打一次分，风险 = 1 − 成功概率，"
             "两次打分之间沿用上一次的分数。阈值用同一运行里另一半（奇偶编号）episode 的成功轨迹选（误报不超过 10%），"
             "和 12 / 13 的 CV 一样。", "", head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        lines.append(f"| {r['method']} | {r['run']} ({r['n_fail']}/{r['n']} 失败) | {fmt(r['auroc'])} ({r['auroc_ci95']}) "
                     f"| {fmt(r['auroc_early'])} | " + " | ".join(fmt(r[f'auroc@{t}']) for t in (20, 40, 60, 80, 100, 150))
                     + f" | {fmt(r['accuracy'])} | {fmt(r['recall'])} | {fmt(r['fpr'])} | {fmt(r['lead_median'])} "
                     f"| {fmt(r['lead_frac_before_fail'])} | {fmt(r['t_warn_median_failures'])} |")
    if len(runs) > 1:
        lines += ["", f"同样 {sum(len(e) for _, e in runs)} 条上，`{pred_name}` 的 CV 行（4 组合计；MLP、GRU 是 5 个种子的平均）：", "",
                  "| 方法 | AUROC | 第20–80步平均 | @20 | @40 | @60 | @80 | @100 | @150 | 准确率 | 召回率 | 误报率 | Δt 中位数 | Δt>0 比例 | 报警时刻中位数 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in ("mlp", "gru", "time"):
            pr = pred_rows.get((m, "all_runs"))
            if pr:
                lines.append(f"| {m} | {fmt(pr['auroc'])} | {fmt(pr['auroc_early'])} | "
                             + " | ".join(fmt(pr[f'auroc@{t}']) for t in (20, 40, 60, 80, 100, 150))
                             + f" | {fmt(pr['accuracy'])} | {fmt(pr['recall'])} | {fmt(pr['fpr'])} | {fmt(pr['lead_median'])} "
                             f"| {fmt(pr['lead_frac_before_fail'])} | {fmt(pr['t_warn_median_failures'])} |")
    tp = meta.get("time_per_state") or {}
    lines += ["", f"标签核对（和 `{pred_name}/episodes.csv` 比 T、成败、类别、t_fail）：比了 {label_check['episodes_compared']} 条，"
              f"不一致 {len(mism)} 条，对方没有的 {len(missing)} 条。"
              + (f"按步数一行和对方 CV 的按步数一行{'相同' if results.get('time_row_equals_pred') else '不同'}。"
                 if "time_row_equals_pred" in results else ""),
              f"每个状态的打分耗时（batch 1，{meta.get('gpu')}，含预处理，{tp.get('n')} 次中位数）：{tp.get('ms_median')} ms。"
              "这块 GPU 当时同时在跑 SmolVLA，只看数量级。"]
    if meta.get("sanity"):
        s = meta["sanity"]
        lines.append(f"流程检查（eVTA0 数据里这个任务验证集 {s['n']} 条，直接读 HDF5，不是评估）：最后一步成功概率，"
                     f"成功 {s['n_success']} 条平均 {fmt(s['p_last_success_mean'])}，失败 {s['n_fail']} 条平均 "
                     f"{fmt(s['p_last_fail_mean'])}。")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_describe(a) -> None:
    """Added after eval's results (not in the plan): where eVTA0's p_t sits over an episode, to explain eval's numbers.
    12's metrics take the running max of the risk, so what matters is where the risk 1 - p_t is highest."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p12 = load_module("p12", "12_train_predictors.py")
    stride = int(json.loads((a.scores / "score_meta.json").read_text(encoding="utf-8"))["stride"])
    eps = [e for run in a.runs for e in load_eval_run(run, a.scores, stride, p12)]
    fail = np.array([not e["success"] for e in eps])
    p = [1.0 - e["curves"]["evtarm"] for e in eps]
    rng = np.random.default_rng(0)

    def auroc_ci(score: np.ndarray, lab: np.ndarray) -> tuple[float, float, float]:
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(lab), len(lab))
            if 0 < lab[i].sum() < len(i):
                bs.append(p12.auroc(score[i], lab[i]))
        return p12.auroc(score, lab), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    out = {"note": "added after eval's results; descriptive, not in docs/plan_2026-11-27.md", "stride": stride,
           "n": len(eps), "n_fail": int(fail.sum())}
    # 1. the risk's running max: at which step is it reached?
    am = np.array([int(np.argmax(1.0 - c)) for c in p])
    out["argmax_risk_step"] = {"le_8": int((am <= 8).sum()), "median_success": float(np.median(am[~fail])),
                               "median_failure": float(np.median(am[fail]))}
    out["p0"] = {"min": float(min(c[0] for c in p)), "max": float(max(c[0] for c in p)),
                 "mean_success": float(np.mean([c[0] for c, f in zip(p, fail) if not f])),
                 "mean_failure": float(np.mean([c[0] for c, f in zip(p, fail) if f]))}
    # 2. the risk at step t alone (not the running max), episodes still running at t
    snap = []
    for t in (0, 20, 40, 60, 80):
        keep = np.array([e["T"] > t for e in eps])
        sc = np.array([1.0 - c[t] for c, k in zip(p, keep) if k])
        a_, lo, hi = auroc_ci(sc, fail[keep])
        snap.append({"t": t, "n": int(keep.sum()), "n_fail": int(fail[keep].sum()), "auroc": a_, "lo": lo, "hi": hi,
                     "p_mean_success": float(np.mean([c[t] for c, k, f in zip(p, keep, fail) if k and not f])),
                     "p_mean_failure": float(np.mean([c[t] for c, k, f in zip(p, keep, fail) if k and f]))})
    out["snapshot"] = snap
    # 2b. the same for the trained predictors (12's step_scores.csv.gz: risk of every seed at every step), per seed
    pred_snap = {}
    if a.pred_steps:
        cols: dict[tuple[str, int], dict[str, list[float]]] = {}
        with gzip.open(a.pred_steps, "rt", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            seeds = [c for c in rd.fieldnames if c.split("_")[0] in ("mlp", "gru")]
            for r in rd:
                d = cols.setdefault((r["run"], int(r["episode"])), {c: [] for c in seeds})
                if int(r["step"]) != len(d[seeds[0]]):
                    raise SystemExit(f"{a.pred_steps}: steps of {r['run']} {r['episode']} not in order")
                for c in seeds:
                    d[c].append(float(r[c]))
        for e in eps:
            if len(cols[(e["run"], e["episode"])][seeds[0]]) != e["T"]:
                raise SystemExit(f"{a.pred_steps}: {e['run']} {e['episode']} has a different number of steps")
        for m in ("mlp", "gru"):
            per_t = []
            for t in (0, 20, 40, 60, 80):
                keep = np.array([e["T"] > t for e in eps])
                vals = [p12.auroc(np.array([cols[(e["run"], e["episode"])][c][t] for e, k in zip(eps, keep) if k]),
                                  fail[keep]) for c in seeds if c.startswith(m + "_")]
                per_t.append({"t": t, "auroc_mean_over_seeds": float(np.mean(vals)), "min": float(min(vals)),
                              "max": float(max(vals)), "seeds": len(vals)})
            pred_snap[m] = per_t
        out["pred_snapshot"] = {"file": str(a.pred_steps), **pred_snap}
    # 3. the last scored step (the episode's end: success = LIBERO's success step, failure = step 279)
    last = np.array([1.0 - c[-1] for c in p])
    a_, lo, hi = auroc_ci(last, fail)
    out["last_step"] = {"auroc": a_, "lo": lo, "hi": hi, "p_mean_success": float(np.mean(1.0 - last[~fail])),
                        "p_mean_failure": float(np.mean(1.0 - last[fail]))}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "describe.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    f2 = lambda v: f"{v:.2f}"
    lines = [f"eVTA0 的 p_t 在 episode 里怎么走（{len(eps)} 条，{int(fail.sum())} 条失败）。**看了 eval 的结果之后加的描述，"
             "不在事先的计划里。**", "",
             f"- 第 0 步的成功概率：{f2(out['p0']['min'])}–{f2(out['p0']['max'])}（成功的平均 {f2(out['p0']['mean_success'])}，"
             f"失败的 {f2(out['p0']['mean_failure'])}）。风险 1 − p 的最大值出现在第 8 步及以前的有 "
             f"{out['argmax_risk_step']['le_8']}/{len(eps)} 条。12 的指标取风险的累计最大值，所以它们主要由开头几步决定。",
             "", "只看第 t 步的风险（不取累计最大值；只算第 t 步时还没结束的 episode）：", "",
             "| 第 t 步 | 条数（失败） | eVTA0 AUROC（bootstrap 95%） | p_t 平均：成功 | p_t 平均：失败 |"
             + ("".join(f" {m.upper()} AUROC（5 个种子平均，最小–最大） |" for m in pred_snap)),
             "|---|---|---|---|---|" + "---|" * len(pred_snap)]
    for i, s in enumerate(snap):
        lines.append(f"| {s['t']} | {s['n']}（{s['n_fail']}） | {f2(s['auroc'])}（{f2(s['lo'])}–{f2(s['hi'])}） "
                     f"| {f2(s['p_mean_success'])} | {f2(s['p_mean_failure'])} |"
                     + "".join(f" {f2(v[i]['auroc_mean_over_seeds'])}（{f2(v[i]['min'])}–{f2(v[i]['max'])}） |"
                               for v in pred_snap.values()))
    ls_ = out["last_step"]
    lines += ["", f"最后一个打分步（成功的是 LIBERO 判成功的那一步，失败的是第 279 步）：AUROC {f2(ls_['auroc'])}"
              f"（{f2(ls_['lo'])}–{f2(ls_['hi'])}），p 平均成功 {f2(ls_['p_mean_success'])}、失败 {f2(ls_['p_mean_failure'])}。"
              "这时结果已经发生，这一行说明模型能认出结果，不算提前预测。"]
    (a.out / "describe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, nargs="*", default=[])
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--evta0-code", default="~/vla_work/eVTA0", help="clone of github.com/duowuyms/eVTA0")
    s.add_argument("--hdf5", type=Path, required=True, help=f"eVTA0 libero_spatial/{TASK_FILE} (prompt, sanity)")
    s.add_argument("--ckpt", default="", help=f"default: notmuch2/eVTA0_models {CKPT_FILE} from the HF cache")
    s.add_argument("--base", default="Qwen/Qwen3-VL-4B-Instruct")
    s.add_argument("--stride", type=int, default=2)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--episodes", type=int, default=0, help="smoke test: only the first N episodes of each run")
    s.add_argument("--sanity", type=int, default=0)
    s.add_argument("--sanity-stride", type=int, default=10)
    s.add_argument("--time", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--scores", type=Path, required=True)
    e.add_argument("--runs", type=Path, nargs="+", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--pred", type=Path, default=REPO / "outputs" / "exp1_predictors_v2")
    d = sub.add_parser("describe", help="added after eval's results: where p_t sits over an episode")
    d.add_argument("--scores", type=Path, required=True)
    d.add_argument("--runs", type=Path, nargs="+", required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--pred-steps", type=Path, default=REPO / "outputs" / "exp1_predictors_v2" / "step_scores.csv.gz",
                   help="12's per-step risks of MLP / GRU on the same episodes, for the same table ('' to skip)")
    a = ap.parse_args()
    if a.cmd == "score":
        if a.stride < 1 or a.batch < 1:
            raise SystemExit("--stride and --batch must be >= 1")
        cmd_score(a)
    elif a.cmd == "describe":
        cmd_describe(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
