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
        out = inner_select(*a, **k)
        _steps["n"] += 1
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
    print("[episode] " + json.dumps(row), flush=True)
    if task_dir is not None:
        with open(Path(task_dir) / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if _signal["K"] >= 2:
            with open(Path(task_dir) / "signals.jsonl", "a", encoding="utf-8") as f:
                for r in _signal["rows"]:
                    f.write(json.dumps({"episode": episode, **r}) + "\n")

    _episode_counter["next"] = episode + 1
    return data


# eval_policy() looks rollout up as a module global at call time, so replacing the attribute is enough.
lerobot_eval.rollout = _rollout_one_recording_per_episode

if __name__ == "__main__":
    lerobot_eval.main()
