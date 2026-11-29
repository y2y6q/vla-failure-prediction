"""New direction (11-29), step 1, offline: SmolVLA's own internal signals at every recorded step.

The frozen lerobot/smolvla_libero is run again, without the simulator, on each recorded observation (front and
wrist frame decoded from the episode's mp4, observation.state from its parquet, the task text from its meta). Per
step this writes two signals:

  SAFE-style features (main method; Gu et al., arXiv 2506.09937). The action expert's last hidden states, i.e.
    the input of model.action_out_proj, at every Euler step of SmolVLA's flow-matching sampler. A forward pre-hook
    reads them; nothing in SmolVLA changes. Full shape per step: (num_steps 10, chunk 50, width 720). Saved:
      feat_meanH (10, 720)    mean over the 50 chunk positions, for every Euler step
      feat_ends  (2, 2, 720)  [first / last Euler step] x [first / last chunk position]
    so that SAFE's aggregations (mean / first / last / first&last along each axis) can be built later.

  Diff-DAgger-style flow-matching loss (training-free baseline; Lee, Kang, Kuo, arXiv 2410.14868, Eq. 2). Take the
    chunk SmolVLA just generated, a_r (normalized, the 7 action dims, the padding set to 0 as prepare_action does
    for training targets), and compute SmolVLA's own training loss on it for --n-loss random (noise, time) draws:
    x_t = t * eps + (1 - t) * a_r, target u = eps - a_r, loss = mean((u - v_theta(x_t, t))^2) over the 7 dims.
    Time t ~ Beta(1.5, 1) * 0.999 + 0.001 like VLAFlowMatching.sample_time. v_theta is computed with the prefix
    (images + language + state) key/value cache, exactly as the Euler steps compute it; --check compares one draw
    with the full training forward (VLAFlowMatching.forward), which recomputes the prefix.
      fm_draw (n_loss,)       loss of each draw (mean over chunk and dims)
      fm_pos  (50,)           loss per chunk position (mean over draws and dims)

  Also: act0 (7,), the first action of the regenerated chunk after the postprocessor (unnormalized, like the action
  SmolVLA would execute), next to exec_action (7,), the action that was executed at that step (parquet), and state.

Input path (the same as lerobot_eval.rollout, LeRobot d490e47): the LIBERO sim returns canonical observations
(lerobot/sim/integrations/libero.py: images already rotated 180 degrees, state = eef pos + axis-angle + gripper
qpos, 8-d), which are what the recording stores; prepare_canonical_observation (uint8 HWC -> float CHW in [0, 1]);
"task" added; the env preprocessor (identity for SmolVLA + LIBERO: envs/configs.py EnvConfig.get_env_processors);
the policy preprocessor loaded from the checkpoint with lerobot_eval's overrides (rename_map, device). The model
side (prefix, KV cache, euler_integrate, denoise_step) repeats SmolVLA.sample_actions line for line; --check
confirms the chunk equals sample_actions' on the same noise.
Differences from online: the frames went through AV1 (crf 30) compression, and the noise is fresh (seeded per run,
episode and step, so a rerun gives the same numbers). 07a's VLA_INTERNAL_SHADOW computes the same signals online from
the raw frames, with the seed this script uses for --batch 1; so 22 --batch 1 on such a run differs from its
internal_shadow/ files only by the frames (and batch-size numerics).

    python scripts/22_vla_internal_signals.py --runs outputs/smolvla_batch_<ts> ... --out /scratch/$USER/vla_internal
    python scripts/22_vla_internal_signals.py --runs <run> --episodes 0 1 --check --out /scratch/$USER/vla_internal_smoke

Writes <out>/<run>/episode_XXX.npz (one per episode; existing files are skipped) and <out>/<run>/run_meta.json;
with --check also <out>/check.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

FRONT, WRIST, STATE = "observation.images.image", "observation.images.image2", "observation.state"
RENAME = {"observation.images.image": "observation.images.camera1",
          "observation.images.image2": "observation.images.camera2"}
POLICY = "lerobot/smolvla_libero"


def load_policy(device: str):
    """Policy, pre/post processors and env preprocessor, built as lerobot_eval.eval_main builds them."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(POLICY)
    cfg.pretrained_path = POLICY
    cfg.device = device
    env_cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[8])
    env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=RENAME)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=cfg.pretrained_path, pretrained_revision=None,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": RENAME}})
    return policy, pre, post, env_pre


def read_video_rgb(path: Path) -> np.ndarray:
    """All frames, uint8 RGB HWC, as stored (no resize: the policy does its own)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    return np.ascontiguousarray(np.stack(frames))


def read_episode(run: Path, task_dir: Path, row: dict) -> dict:
    ep = int(row["episode"])
    ep_dir = task_dir / f"episode_{ep:03d}"
    vids = {k: sorted(ep_dir.glob(f"videos/{k}/chunk-*/file-*.mp4")) for k in (FRONT, WRIST)}
    if any(len(v) != 1 for v in vids.values()):
        raise SystemExit(f"{run.name} episode {ep}: expected one video per camera, got {vids}")
    front, wrist = read_video_rgb(vids[FRONT][0]), read_video_rgb(vids[WRIST][0])
    df = pd.concat([pd.read_parquet(p) for p in sorted(ep_dir.glob("data/chunk-*/file-*.parquet"))])
    state = np.stack(df[STATE].to_numpy()).astype(np.float32)
    action = np.stack(df["action"].to_numpy()).astype(np.float32)
    # the text lerobot_eval passed as observation["task"] (env.call("task_description")), saved by 07b; the
    # recording's own meta/tasks.parquet must contain the same text
    task = json.loads((run / "task_descriptions.json").read_text(encoding="utf-8"))[task_dir.name]
    tasks = pd.read_parquet(ep_dir / "meta" / "tasks.parquet")
    if task not in set(map(str, tasks.index)) | set(map(str, tasks.to_numpy().ravel())):
        raise SystemExit(f"{run.name} episode {ep}: task {task!r} not in meta/tasks.parquet ({tasks})")
    n = int(row["n_steps"])
    if not (len(front) == len(wrist) == len(state) == len(action) == n):
        raise SystemExit(f"{run.name} episode {ep}: front {len(front)}, wrist {len(wrist)}, state {len(state)}, "
                         f"action {len(action)}, n_steps {n}")
    pq_success = bool(np.asarray(df["next.success"].to_numpy().tolist()).any())
    if pq_success != (row["success"] == "True"):
        raise SystemExit(f"{run.name} episode {ep}: parquet next.success {pq_success}, csv {row['success']}")
    return {"episode": ep, "front": front, "wrist": wrist, "state": state, "action": action, "task": str(task),
            "success": pq_success, "scene": int(row["init_state_index"]), "seed": int(row["seed"])}


class Signals:
    """SmolVLA's sampler, repeated from VLAFlowMatching.sample_actions, with the hook and the loss draws."""

    def __init__(self, policy, pre, post, env_pre, n_loss: int):
        import lerobot.policies.smolvla.modeling_smolvla as ms
        from lerobot.envs.utils import prepare_canonical_observation
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        self.ms, self.prep_obs = ms, prepare_canonical_observation
        self.tok_key, self.mask_key = OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        self.policy, self.pre, self.post, self.env_pre = policy, pre, post, env_pre
        self.m = policy.model
        self.cfg = policy.config
        if not self.cfg.use_cache:
            raise SystemExit("config.use_cache is False; the loss draws reuse the prefix cache")
        if self.m._rtc_enabled():
            raise SystemExit("RTC is enabled in the checkpoint config; sample_actions would differ")
        self.adim = int(self.cfg.action_feature.shape[0])
        self.n_loss = n_loss
        self.device = next(policy.parameters()).device
        self.buf, self.on = [], False
        self.m.action_out_proj.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        if self.on:
            self.buf.append(inputs[0].detach().float())

    def batch(self, front, wrist, state, task):
        obs = self.prep_obs({FRONT: front, WRIST: wrist, STATE: state})
        obs["task"] = [task] * len(state)
        obs = self.env_pre(obs)
        return self.pre(obs)

    @torch.inference_mode()
    def run(self, b, seed: int, check: bool = False) -> dict:
        ms, m = self.ms, self.m
        images, img_masks = self.policy.prepare_images(b)
        state = self.policy.prepare_state(b)
        lang_tokens, lang_masks = b[self.tok_key], b[self.mask_key]
        bsize = state.shape[0]
        g = torch.Generator(device=self.device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        noise = torch.randn((bsize, self.cfg.chunk_size, self.cfg.max_action_dim), generator=g, device=self.device)

        # --- VLAFlowMatching.sample_actions, same calls in the same order ---
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state)
        prefix_att_2d_masks = ms.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = m.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=self.cfg.use_cache)

        def denoise(x_t, t):
            return m.denoise_step(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values,
                                  timestep=t)

        self.buf, self.on = [], True
        try:
            actions = ms.euler_integrate(denoise, noise, self.cfg.num_steps, rtc_processor=m.rtc_processor,
                                         rtc_enabled=m._rtc_enabled())
        finally:
            self.on = False
        E = torch.stack(self.buf, dim=1)  # (B, num_steps, chunk, width)
        if E.shape[1] != self.cfg.num_steps:
            raise SystemExit(f"hook saw {E.shape[1]} calls, expected num_steps {self.cfg.num_steps}")

        # --- flow-matching loss of the generated chunk (Diff-DAgger Eq. 2) ---
        a = actions.clone()
        a[:, :, self.adim:] = 0.0
        losses, draws = [], []
        for _ in range(self.n_loss):
            eps = torch.randn(a.shape, generator=g, device=self.device)
            t = torch.from_numpy(rng.beta(1.5, 1.0, bsize) * 0.999 + 0.001).float().to(self.device)
            x_t, u_t, model_t = ms.make_flow_matching_inputs(a, eps, t, convention=ms.FlowConvention.NOISE_AT_ONE)
            v_t = denoise(x_t, model_t)
            losses.append(F.mse_loss(u_t, v_t, reduction="none")[:, :, : self.adim])
            draws.append((eps, t))
        L = torch.stack(losses, dim=1)  # (B, n_loss, chunk, adim)

        act0 = self.post(actions[:, 0, : self.adim].clone())
        k_ends, h_ends = [0, E.shape[1] - 1], [0, E.shape[2] - 1]
        out = {"feat_meanH": E.mean(dim=2).half().cpu().numpy(),
               "feat_ends": E[:, k_ends][:, :, h_ends].half().cpu().numpy(),
               "fm_draw": L.mean(dim=(2, 3)).float().cpu().numpy(),
               "fm_pos": L.mean(dim=(1, 3)).half().cpu().numpy(),
               "act0": act0.float().cpu().numpy()}
        if check:
            ref = m.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone())
            eps, t = draws[0]
            full = m.forward(images, img_masks, lang_tokens, lang_masks, state, a, noise=eps, time=t)
            out["check"] = {
                "chunk_vs_sample_actions_max_abs": float((ref - actions).abs().max()),
                "loss_cache_vs_forward_max_abs": float((full[:, :, : self.adim].mean(dim=(1, 2))
                                                        - L[:, 0].mean(dim=(1, 2))).abs().max()),
                "loss_draw0_mean": float(L[:, 0].mean()),
                "feature_shape": list(E.shape)}
        return out


def run_meta(run: Path) -> dict:
    s = json.loads((run / "batch_summary.json").read_text(encoding="utf-8"))
    return {"policy_n_action_steps": s.get("policy_n_action_steps"),
            "run_meta_txt": (run / "run_meta.txt").read_text(encoding="utf-8").strip().splitlines()[:2]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--episodes", nargs="*", type=int, help="only these episode numbers (default: all)")
    ap.add_argument("--stride", type=int, default=1, help="every k-th step (always includes step 0)")
    ap.add_argument("--batch", type=int, default=16, help="steps per forward pass")
    ap.add_argument("--n-loss", type=int, default=8, help="(noise, time) draws for the flow-matching loss")
    ap.add_argument("--check", action="store_true", help="parity checks on the first batch of each episode, plus "
                    "a control with the images rotated by 180 degrees (writes check.json)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    policy, pre, post, env_pre = load_policy(device)
    sig = Signals(policy, pre, post, env_pre, a.n_loss)
    print(f"[load] {POLICY} on {device} in {time.time() - t0:.1f}s; dtype {next(policy.parameters()).dtype}; "
          f"chunk {sig.cfg.chunk_size}, num_steps {sig.cfg.num_steps}, n_loss {a.n_loss}", flush=True)
    checks = []
    for run in a.runs:
        run = run.resolve()
        rows = list(csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")))
        if a.episodes:
            rows = [r for r in rows if int(r["episode"]) in set(a.episodes)]
        task_dirs = sorted((run / "recordings").glob("*_*"))
        if len(task_dirs) != 1:
            raise SystemExit(f"{run.name}: expected one task folder in recordings/, got {task_dirs}")
        od = a.out / run.name
        od.mkdir(parents=True, exist_ok=True)
        meta = {"run": str(run), **run_meta(run), "policy": POLICY, "stride": a.stride, "batch": a.batch,
                "n_loss": a.n_loss, "host": socket.gethostname(), "python": platform.python_version(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "episodes": []}
        todo = [r for r in rows if not (od / f"episode_{int(r['episode']):03d}.npz").exists()]
        print(f"[run] {run.name}: {len(rows)} episodes, {len(rows) - len(todo)} already done", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(read_episode, run, task_dirs[0], r) for r in todo[:2]]
            for i, r in enumerate(todo):
                ep = futs[i].result()
                if i + 2 < len(todo):
                    futs.append(pool.submit(read_episode, run, task_dirs[0], todo[i + 2]))
                te = time.time()
                steps = np.arange(0, len(ep["state"]), a.stride)
                parts = []
                for j in range(0, len(steps), a.batch):
                    idx = steps[j: j + a.batch]
                    seed = zlib.crc32(f"{run.name}/{ep['episode']}/{int(idx[0])}".encode())
                    b = sig.batch(ep["front"][idx], ep["wrist"][idx], ep["state"][idx], ep["task"])
                    do_check = a.check and j == 0
                    o = sig.run(b, seed, check=do_check)
                    if do_check:
                        rot = sig.batch(np.ascontiguousarray(ep["front"][idx][:, ::-1, ::-1]),
                                        np.ascontiguousarray(ep["wrist"][idx][:, ::-1, ::-1]), ep["state"][idx],
                                        ep["task"])
                        o_rot = sig.run(rot, seed)
                        ex = ep["action"][idx]
                        c = {"run": run.name, "episode": ep["episode"], "steps": idx.tolist(), **o.pop("check"),
                             "act0_vs_executed_mae": float(np.abs(o["act0"] - ex).mean()),
                             "act0_vs_executed_mae_rotated_images": float(np.abs(o_rot["act0"] - ex).mean()),
                             "fm_mean": float(o["fm_draw"].mean()),
                             "fm_mean_rotated_images": float(o_rot["fm_draw"].mean())}
                        checks.append(c)
                        print("[check] " + json.dumps(c), flush=True)
                    parts.append(o)
                res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                np.savez(od / f"episode_{ep['episode']:03d}.npz", steps=steps, state=ep["state"][steps],
                         exec_action=ep["action"][steps], success=ep["success"], scene=ep["scene"],
                         seed=ep["seed"], n_frames=len(ep["state"]), task=ep["task"], **res)
                dt = time.time() - te
                meta["episodes"].append({"episode": ep["episode"], "n_steps": int(len(steps)), "s": round(dt, 2)})
                print(f"[ep] {run.name} {ep['episode']:03d} success={ep['success']} steps={len(steps)} "
                      f"{dt:.1f}s ({1000 * dt / max(1, len(steps)):.0f} ms/step) fm={res['fm_draw'].mean():.4f}",
                      flush=True)
        prev = od / "run_meta.json"
        if prev.exists():
            old = json.loads(prev.read_text(encoding="utf-8"))
            meta["episodes"] = old.get("episodes", []) + meta["episodes"]
        prev.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if a.check:
        (a.out / "check.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
