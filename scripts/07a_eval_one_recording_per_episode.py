"""lerobot-eval, but each episode is recorded into its own folder, so --eval.recording works for many episodes.

Why this wrapper exists (LeRobot d490e47 = 0.7.1, the version setup_linux.sh installs):
  - rollout() creates a new LeRobotDataset at <output_dir>/recordings/<suite>_<task_id> for every batch of
    episodes (src/lerobot/scripts/lerobot_eval.py:240-257);
  - LeRobotDatasetMetadata.create() does root.mkdir(exist_ok=False) (src/lerobot/datasets/dataset_metadata.py:842).
  So with --eval.recording=true and more episodes than --eval.batch_size, the second batch stops with
  FileExistsError.

What it changes: only the folder each rollout records into, <task dir>/episode_000, episode_001, ...
Policy, environment, initial states, seeds, the step limit, LIBERO's success check and eval_info.json all stay
lerobot-eval's own. It also prints one "[episode] {...}" line per finished episode and appends the same line
to <task dir>/episodes.jsonl, because lerobot-eval itself writes results only at the very end. That line
includes model_queries: how many times the policy predicted a new action chunk in the episode, counted by
wrapping the policy's _get_action_chunk without changing its inputs or outputs.

Only --eval.batch_size=1 is supported: then one rollout is one episode, and episode k starts from LIBERO
initial state k (LiberoEnv.reset uses init_state_id, which starts at 0 and grows by n_envs=1 per reset,
src/lerobot/sim/integrations/libero.py:209-211, 380-382; the vector env never auto-resets,
src/lerobot/sim/local_vector_env.py).

Optional training-free signal (team_plan 实验 1, "免训练" baseline): with the environment variable
VLA_SIGNAL_SAMPLES=K (K >= 2), every time SmolVLA predicts a chunk, K extra chunks are sampled from the same
observation with fresh flow-matching noise, and their spread is written to <task dir>/signals.jsonl (one line per
query). The executed chunk is the original one, unchanged; the CPU and CUDA random states are saved before the extra
samples and restored after them, so the noise of every later query is the same as without the signal and the
episode should replay exactly (09_compare_batches.py counts the episodes whose success and step count are
identical to a reference run without signals).
Spread = standard deviation over the K extra samples plus the executed one, per action dimension and chunk step,
averaged over the steps that will be executed (the first n_action_steps) and over dims 0-2 (position), 3-5
(rotation), 6 (gripper), and all 7. Units are the policy's normalized action space.

Optional risk-adaptive replanning (team_plan 实验 2, group D): with VLA_RISK_CONFIG=<json from
15_risk_adaptive.py calibrate>, the failure predictor of 实验 1 (frozen ResNet-18 features of the front and wrist
camera + 8-d state -> mean of 5 MLP heads) scores every step before SmolVLA's action queue is read. The frames and
state are taken from the raw environment observation with lerobot_eval._build_raw_frame, i.e. exactly what the
recording stores (before video compression), resized 360 -> 256 with INTER_AREA like 11 does for the recordings.
With s = actions executed since the last SmolVLA query, the queue is cleared (so SmolVLA is queried now) when
s >= intervals.high and risk >= tau_high, or s >= intervals.low and risk >= tau_low; otherwise SmolVLA is queried
when the queue runs out (n_action_steps, must equal the config's). Nothing else changes: same model and weights,
same success check. Every step's risk goes to <task dir>/risk.jsonl.
  VLA_RISK_SHADOW=1: compute and log the risk the same way but never clear the queue (SmolVLA runs exactly as
    without the config). Used to calibrate the thresholds on the risk 07a really computes online, from raw frames;
    the risk recomputed from the recorded mp4 differs (15_risk_adaptive.py check). Also used for the fixed-interval
    groups, so every group pays the same risk computation per step; then any n_action_steps is allowed.
  VLA_RISK_SAVE_FRAMES=1: also save the 256x256 frames and the state the risk was computed from, one
    <task dir>/risk_frames/episode_XXX.npz per episode (uint8, 0.4 MB per step before zip compression; meant for
    a few episodes), so 15 check can recompute the online risk offline and compare raw frames with the decoded mp4.

    python scripts/07a_eval_one_recording_per_episode.py <the same arguments as lerobot-eval>
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

import lerobot.scripts.lerobot_eval as lerobot_eval

_original_rollout = lerobot_eval.rollout
_episode_counter = {"next": 0}
_chunk_calls = {"n": 0}
_steps = {"n": 0}              # select_action calls in the current episode = env step about to be taken
_signal = {"K": int(os.environ.get("VLA_SIGNAL_SAMPLES", "0") or 0), "rows": []}
if _signal["K"] == 1:
    raise SystemExit("VLA_SIGNAL_SAMPLES must be 0 (off) or >= 2")
_risk = {"cfg_path": os.environ.get("VLA_RISK_CONFIG") or None, "cfg": None, "rows": [], "since": 0, "obs": None,
         "shadow": os.environ.get("VLA_RISK_SHADOW", "0") == "1",
         "save_frames": os.environ.get("VLA_RISK_SAVE_FRAMES", "0") == "1", "frames": []}
if (_risk["shadow"] or _risk["save_frames"]) and not _risk["cfg_path"]:
    raise SystemExit("VLA_RISK_SHADOW / VLA_RISK_SAVE_FRAMES need VLA_RISK_CONFIG")


def _risk_init(policy, env_features) -> None:
    """Load the encoder and MLP heads once (on the policy's device)."""
    import importlib.util

    if _risk["cfg"] is not None:
        return
    repo = Path(__file__).resolve().parent.parent
    mods = {}
    for name, fn in (("f11", "11_extract_features.py"), ("p12", "12_train_predictors.py")):
        spec = importlib.util.spec_from_file_location(name, repo / "scripts" / fn)
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    cfg = json.loads(Path(_risk["cfg_path"]).read_text(encoding="utf-8"))
    # the rule's intervals assume the config's n_action_steps; a shadow run never applies the rule, so any
    # n_action_steps is fine there (used to log the same risk in groups that replan every 5 / 10 / 50 steps)
    if not _risk["shadow"] and int(policy.config.n_action_steps) != int(cfg["n_action_steps"]):
        raise SystemExit(f"VLA_RISK_CONFIG needs --policy.n_action_steps={cfg['n_action_steps']}, "
                         f"got {policy.config.n_action_steps} (only VLA_RISK_SHADOW=1 allows another value)")
    if cfg["inputs"] != ["main", "wrist", "state"]:
        raise SystemExit(f"07a's risk hook expects inputs main,wrist,state, got {cfg['inputs']}")
    if env_features is None:
        raise SystemExit("VLA_RISK_CONFIG needs --eval.recording=true (the raw frame is built like the recording's)")
    device = next(policy.parameters()).device
    heads = []
    for path in cfg["checkpoints"]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["kind"] != "mlp" or list(ck["inputs"]) != cfg["inputs"]:
            raise SystemExit(f"{path}: not an MLP on {cfg['inputs']}")
        m = mods["p12"].MLP(ck["d_in"])
        m.load_state_dict(ck["state_dict"])
        heads.append((m.eval().to(device), torch.tensor(ck["norm_mean"], dtype=torch.float32, device=device),
                      torch.tensor(ck["norm_std"], dtype=torch.float32, device=device)))
    features = lerobot_eval._env_features_to_dataset_features(env_features)
    keys = ("observation.images.image", "observation.images.image2", "observation.state")
    if any(k not in features for k in keys):
        raise SystemExit(f"recording features {sorted(features)} lack one of {keys}")
    _risk.update(cfg=cfg, f11=mods["f11"], encoder=mods["f11"].build_encoder(device), heads=heads, device=device,
                 features=features, keys=keys)


def _risk_now() -> float:
    """Failure risk of the current raw observation (mean of the MLP heads)."""
    import cv2
    import numpy as np

    frame = lerobot_eval._build_raw_frame(_risk["obs"], 0, np.zeros(1, dtype=np.float32), 0.0, False, False, "",
                                          _risk["features"])
    imgs = []
    for k in _risk["keys"][:2]:
        img = np.asarray(frame[k])
        if img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
            raise SystemExit(f"{k}: expected HWC uint8 RGB, got {img.shape} {img.dtype}")
        imgs.append(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA))
    f = _risk["f11"].encode(_risk["encoder"], np.stack(imgs), _risk["device"]).astype(np.float32)   # (2, 512)
    state = np.asarray(frame[_risk["keys"][2]], dtype=np.float32).reshape(-1)
    if _risk["save_frames"]:
        _risk["frames"].append((imgs[0], imgs[1], state.copy()))
    x = torch.from_numpy(np.concatenate([f[0], f[1], state])).to(_risk["device"])
    with torch.no_grad():
        ps = [torch.sigmoid(m(((x - mu) / sd)[None, None]))[0, 0].item() for m, mu, sd in _risk["heads"]]
    return float(np.mean(ps))


def _spread(chunks: torch.Tensor, n_exec: int) -> dict:
    """chunks: (S, 1, chunk, dims) -> mean std over samples, for the executed steps, per dim group."""
    std = chunks[:, 0, :n_exec, :7].float().std(dim=0, unbiased=True)  # (n_exec, 7)
    return {"spread_pos": float(std[:, 0:3].mean()), "spread_rot": float(std[:, 3:6].mean()),
            "spread_grip": float(std[:, 6].mean()), "spread_all": float(std.mean())}


def _count_model_queries(policy) -> bool:
    """Count how often the policy predicts a new action chunk (read-only: the result is passed through).

    SmolVLA's select_action calls self._get_action_chunk only when its action queue is empty
    (src/lerobot/policies/smolvla/modeling_smolvla.py, select_action), so this is the number of model queries.
    With VLA_SIGNAL_SAMPLES it also records the spread of extra samples (see the module docstring).
    """
    if getattr(policy, "_07a_counting", False):
        return True
    inner = getattr(policy, "_get_action_chunk", None)
    if inner is None:
        return False

    def counted(*a, **k):
        _chunk_calls["n"] += 1
        _risk["since"] = 0
        out = inner(*a, **k)
        if _signal["K"] >= 2:
            if out.shape[0] != 1:
                raise SystemExit("signals need --eval.batch_size=1")
            cpu_state = torch.get_rng_state()
            cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            t0 = time.perf_counter()
            with torch.no_grad():
                extra = [inner(*a, **{**k, "noise": None}) for _ in range(_signal["K"])]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            torch.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            n_exec = min(int(policy.config.n_action_steps), out.shape[1])
            row = {"query": _chunk_calls["n"] - 1, "step": _steps["n"], "K": _signal["K"], "n_exec": n_exec,
                   **_spread(torch.stack([out.detach(), *[e.detach() for e in extra]]), n_exec),
                   "extra_s": round(dt, 4)}
            _signal["rows"].append(row)
        return out

    policy._get_action_chunk = counted
    policy._07a_counting = True
    inner_select = policy.select_action

    def stepped(*a, **k):
        if _risk["cfg"] is not None:
            t0 = time.perf_counter()
            p = _risk_now()
            cfg, s = _risk["cfg"], _risk["since"]
            need = (cfg["intervals"]["high"] if p >= cfg["tau_high"] else
                    cfg["intervals"]["low"] if p >= cfg["tau_low"] else cfg["n_action_steps"])
            queue = policy._queues[lerobot_eval.ACTION]
            n_queued = len(queue)
            cleared = not _risk["shadow"] and n_queued > 0 and s >= need
            if cleared:
                queue.clear()
            _risk["rows"].append({"step": _steps["n"], "risk": round(p, 5), "since_query": s, "interval": need,
                                  "queued": n_queued, "cleared": cleared, "query": cleared or n_queued == 0,
                                  "risk_ms": round(1000 * (time.perf_counter() - t0), 2)})
        out = inner_select(*a, **k)
        _steps["n"] += 1
        _risk["since"] += 1
        return out

    policy.select_action = stepped
    return True


def _rollout_one_recording_per_episode(*args, **kwargs):
    env = kwargs["env"] if "env" in kwargs else args[0]
    if env.num_envs != 1:
        raise SystemExit(f"07a supports --eval.batch_size=1 only; got {env.num_envs} envs per batch")
    counting = _count_model_queries(kwargs.get("policy"))
    _chunk_calls["n"] = 0
    _steps["n"] = 0
    _signal["rows"] = []
    _risk["rows"], _risk["since"], _risk["obs"], _risk["frames"] = [], 0, None, []
    if _risk["cfg_path"]:
        if not counting:
            raise SystemExit("VLA_RISK_CONFIG needs a policy with _get_action_chunk (SmolVLA)")
        _risk_init(kwargs["policy"], kwargs.get("env_features"))
        if not getattr(env, "_07a_obs_hook", False):     # keep the latest raw observation for _risk_now
            import copy
            orig_reset, orig_step = env.reset, env.step

            def reset(*a, **k):
                out = orig_reset(*a, **k)
                _risk["obs"] = copy.deepcopy(out[0])
                return out

            def step(*a, **k):
                out = orig_step(*a, **k)
                _risk["obs"] = copy.deepcopy(out[0])
                return out

            env.reset, env.step = reset, step
            env._07a_obs_hook = True

    episode = _episode_counter["next"]
    task_dir = kwargs.get("recording_dir")
    if task_dir is not None:
        kwargs["recording_dir"] = Path(task_dir) / f"episode_{episode:03d}"

    seeds = kwargs.get("seeds")
    start = time.time()
    data = _original_rollout(*args, **kwargs)
    wall_s = time.time() - start

    # data["done"] is cumulative (batch, steps); with one env the loop stops at its first done step,
    # which is either LIBERO's success or the suite's step limit (280 for libero_spatial).
    done = data["done"][0].to(int)
    n_steps = int(torch.argmax(done).item()) + 1 if bool(done.any()) else int(done.shape[0])
    success = bool(data["success"][0, :n_steps].any().item())
    row = {
        "episode": episode,
        "seed": None if not seeds else int(seeds[0]),
        "success": success,
        "n_steps": n_steps,
        "wall_s": round(wall_s, 1),
        "model_queries": _chunk_calls["n"] if counting else None,
        "recording_dir": None if task_dir is None else f"episode_{episode:03d}",
    }
    if _signal["K"] >= 2:
        row["signal_queries"] = len(_signal["rows"])
        row["signal_extra_s"] = round(sum(r["extra_s"] for r in _signal["rows"]), 2)
    if _risk["cfg"] is not None:
        rr = _risk["rows"]
        row["model_queries_expected"] = sum(r["query"] for r in rr)      # from the rule; 07b compares
        row["risk_forced_queries"] = sum(r["cleared"] for r in rr)
        row["risk_steps"] = len(rr)
        row["risk_ms_median"] = sorted(r["risk_ms"] for r in rr)[len(rr) // 2] if rr else None
        row["risk_shadow"] = _risk["shadow"]
    print("[episode] " + json.dumps(row), flush=True)
    if task_dir is not None:
        with open(Path(task_dir) / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if _signal["K"] >= 2:
            with open(Path(task_dir) / "signals.jsonl", "a", encoding="utf-8") as f:
                for r in _signal["rows"]:
                    f.write(json.dumps({"episode": episode, **r}) + "\n")
        if _risk["cfg"] is not None:
            with open(Path(task_dir) / "risk.jsonl", "a", encoding="utf-8") as f:
                for r in _risk["rows"]:
                    f.write(json.dumps({"episode": episode, **r}) + "\n")
            if _risk["save_frames"]:
                import numpy as np
                fr = _risk["frames"]
                if len(fr) != len(_risk["rows"]):
                    raise SystemExit(f"episode {episode}: {len(fr)} saved frames but {len(_risk['rows'])} risk rows")
                out_dir = Path(task_dir) / "risk_frames"
                out_dir.mkdir(exist_ok=True)
                np.savez_compressed(out_dir / f"episode_{episode:03d}.npz", front=np.stack([x[0] for x in fr]),
                         wrist=np.stack([x[1] for x in fr]), state=np.stack([x[2] for x in fr]),
                         step=np.array([r["step"] for r in _risk["rows"]]))

    _episode_counter["next"] = episode + 1
    return data


# eval_policy() looks rollout up as a module global at call time, so replacing the attribute is enough.
lerobot_eval.rollout = _rollout_one_recording_per_episode

if __name__ == "__main__":
    lerobot_eval.main()
