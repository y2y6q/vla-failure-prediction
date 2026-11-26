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

    python scripts/07a_eval_one_recording_per_episode.py <the same arguments as lerobot-eval>
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import lerobot.scripts.lerobot_eval as lerobot_eval

_original_rollout = lerobot_eval.rollout
_episode_counter = {"next": 0}
_chunk_calls = {"n": 0}


def _count_model_queries(policy) -> bool:
    """Count how often the policy predicts a new action chunk (read-only: the result is passed through).

    SmolVLA's select_action calls self._get_action_chunk only when its action queue is empty
    (src/lerobot/policies/smolvla/modeling_smolvla.py, select_action), so this is the number of model queries.
    """
    if getattr(policy, "_07a_counting", False):
        return True
    inner = getattr(policy, "_get_action_chunk", None)
    if inner is None:
        return False

    def counted(*a, **k):
        _chunk_calls["n"] += 1
        return inner(*a, **k)

    policy._get_action_chunk = counted
    policy._07a_counting = True
    return True


def _rollout_one_recording_per_episode(*args, **kwargs):
    env = kwargs["env"] if "env" in kwargs else args[0]
    if env.num_envs != 1:
        raise SystemExit(f"07a supports --eval.batch_size=1 only; got {env.num_envs} envs per batch")
    counting = _count_model_queries(kwargs.get("policy"))
    _chunk_calls["n"] = 0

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
    print("[episode] " + json.dumps(row), flush=True)
    if task_dir is not None:
        with open(Path(task_dir) / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    _episode_counter["next"] = episode + 1
    return data


# eval_policy() looks rollout up as a module global at call time, so replacing the attribute is enough.
lerobot_eval.rollout = _rollout_one_recording_per_episode

if __name__ == "__main__":
    lerobot_eval.main()
