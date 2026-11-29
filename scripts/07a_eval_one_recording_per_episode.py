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
  A config with "kind": "internal_mlp" (D', docs/plan_2026-11-29_dprime.md; written by 25_dprime.py) takes the risk
    from SmolVLA's own hidden states instead: it needs VLA_INTERNAL_SHADOW=1 (below), runs the shadow pass first, and
    scores its feat_meanH (mean over the Euler steps, z-scored) with 23's int_mlp heads of the cross-validation fold
    whose test scenes hold this episode's scene (mean of the seeds' sigmoids); then the same rule. Without thresholds
    (tau_low / tau_high null) it is only allowed with VLA_RISK_SHADOW=1 (calibration run).

Optional disturbance (team_plan 实验 2, condition 2, "机械臂接近时把碗移动 3 cm"): with VLA_DISTURB_CM=3, the first
time in an episode that the gripper site comes within VLA_DISTURB_RADIUS metres (default 0.10, horizontal distance)
of the target bowl (akita_black_bowl_1, the BDDL goal's bowl), the bowl's free joint is moved 3 cm sideways,
perpendicular to the bowl -> plate line (one side on even episodes, the other on odd ones), its velocity is zeroed
and the simulation state recomputed, right before that step's action is applied. Nothing else changes: LIBERO's
success check is computed from the object positions at check time, as always. Each episode's line gets the step,
the distance, the bowl before / after, the measured move, the bodies touching the bowl before / after, and how far it
drifted in the next 10 steps. VLA_DISTURB_CM=0 moves nothing and only logs when the move would have happened;
VLA_DISTURB_TRACE=1 also writes every step's gripper / bowl position to <task dir>/disturb_trace.jsonl. The LIBERO
env must run in this process: pass --eval.use_async_envs=false (07 does when DISTURB_CM is set).

Optional internal-signal shadow (new direction 11-29, online part): with VLA_INTERNAL_SHADOW=1, at every step, right
before SmolVLA's select_action, SmolVLA is run once more on the very batch select_action receives (after lerobot_eval's
env and policy preprocessors, i.e. from the raw frames, no video compression) with 22_vla_internal_signals.Signals:
the action expert's hidden states at every Euler step (feat_meanH, feat_ends) and the Diff-DAgger-style flow-matching
loss of the chunk it generates (VLA_INTERNAL_NLOSS draws, default 8), exactly as 22 computes them offline. Its noise
comes from its own torch.Generator seeded with crc32("<run folder>/<episode>/<step>"), which is 22's seed for that
step when 22 runs with --batch 1; so 22 --batch 1 on this run's recordings gives the same numbers except for the
frames (decoded mp4 instead of raw). The global CPU / CUDA random states are saved before and restored after, and
the executed action is not touched: SmolVLA runs as without the shadow. At SmolVLA's own queries the hidden states of
the chunk that is really executed are also kept (q_feat_meanH, q_feat_ends; free, read by the same hook). One
<task dir>/internal_shadow/episode_XXX.npz per episode (22's keys plus exec_action, queried, q_*, shadow_ms). The
shadow costs about one extra SmolVLA query per step (logged in shadow_ms).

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
_risk = {"cfg_path": os.environ.get("VLA_RISK_CONFIG") or None, "cfg": None, "kind": None, "rows": [], "since": 0,
         "obs": None,
         "shadow": os.environ.get("VLA_RISK_SHADOW", "0") == "1",
         "save_frames": os.environ.get("VLA_RISK_SAVE_FRAMES", "0") == "1", "frames": []}
if (_risk["shadow"] or _risk["save_frames"]) and not _risk["cfg_path"]:
    raise SystemExit("VLA_RISK_SHADOW / VLA_RISK_SAVE_FRAMES need VLA_RISK_CONFIG")

# team_plan 实验 2, condition 2 ("机械臂接近时把碗移动 3 cm"); see the docstring and docs/plan_2026-11-27.md, item 4.
_DISTURB_BOWL, _DISTURB_PLATE = "akita_black_bowl_1", "plate_1"   # the task's BDDL: goal (On akita_black_bowl_1 plate_1)
_disturb = {"cm": None if os.environ.get("VLA_DISTURB_CM", "") == "" else float(os.environ["VLA_DISTURB_CM"]),
            "radius": float(os.environ.get("VLA_DISTURB_RADIUS", "0.10")),
            "trace": os.environ.get("VLA_DISTURB_TRACE", "0") == "1",
            "t": 0, "k": 0, "row": None, "after": None, "trace_rows": []}
if _disturb["cm"] is None and _disturb["trace"]:
    raise SystemExit("VLA_DISTURB_TRACE needs VLA_DISTURB_CM (0 = only log when the move would happen)")

# New direction (11-29), online part: SmolVLA's own internal signals, logged only (see the docstring).
_internal = {"on": os.environ.get("VLA_INTERNAL_SHADOW", "0") == "1",
             "n_loss": int(os.environ.get("VLA_INTERNAL_NLOSS", "8") or 8),
             "sig": None, "post": None, "tag": None, "rows": [], "exec": [], "queried": [], "q": [], "ms": []}


def _internal_init(policy, postprocessor, task_dir) -> None:
    """22's Signals on the running policy (its pre-hook on action_out_proj only reads, and only while switched on)."""
    import importlib.util

    if task_dir is None:
        raise SystemExit("VLA_INTERNAL_SHADOW needs --eval.recording=true (the npz files go next to the recordings)")
    # the noise seed tag is the run folder, as in 22 (<output_dir>/recordings/<suite>_<task_id>)
    _internal["tag"] = Path(task_dir).parents[1].name
    if _internal["sig"] is not None:
        return
    repo = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("s22", repo / "scripts" / "22_vla_internal_signals.py")
    s22 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s22)
    _internal["sig"] = s22.Signals(policy, None, postprocessor, None, _internal["n_loss"])
    _internal["post"] = postprocessor


def _internal_now(batch) -> None:
    """One shadow pass of SmolVLA on the batch select_action is about to receive."""
    import zlib

    t0 = time.perf_counter()
    seed = zlib.crc32(f"{_internal['tag']}/{_episode_counter['next']}/{_steps['n']}".encode())
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        o = _internal["sig"].run(batch, seed)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    if any(v.shape[0] != 1 for v in o.values()):
        raise SystemExit("VLA_INTERNAL_SHADOW needs --eval.batch_size=1")
    _internal["rows"].append({k: v[0] for k, v in o.items()})
    _internal["ms"].append(1000 * (time.perf_counter() - t0))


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
    if cfg.get("kind") == "internal_mlp":
        _risk_init_internal(policy, cfg, mods["p12"])
        return
    if cfg.get("kind") is not None:
        raise SystemExit(f"unknown risk config kind {cfg['kind']!r}")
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


def _risk_init_internal(policy, cfg: dict, p12) -> None:
    """D' (docs/plan_2026-11-29_dprime.md): 23's int_mlp heads, one set per cross-validation fold."""
    if not _internal["on"]:
        raise SystemExit("an internal_mlp risk config needs VLA_INTERNAL_SHADOW=1 (the risk is computed from the "
                         "shadow pass's hidden states)")
    if not _risk["shadow"] and (cfg.get("tau_low") is None or cfg.get("tau_high") is None):
        raise SystemExit("an internal_mlp risk config without thresholds needs VLA_RISK_SHADOW=1")
    if _risk["save_frames"]:
        raise SystemExit("VLA_RISK_SAVE_FRAMES is for the CNN risk; the internal features are saved by the shadow")
    device = next(policy.parameters()).device
    fold_of = {int(k): int(v) for k, v in cfg["fold_of_scene"].items()}
    by_fold = {}
    for path in cfg["checkpoints"]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["kind"] != "mlp" or ck["feature"] != "int" or ck["internal_agg"] != "mean":
            raise SystemExit(f"{path}: not an int_mlp head on the mean over Euler steps")
        if any(fold_of[s] != int(ck["fold"]) for s in ck["test_scenes"]):
            raise SystemExit(f"{path}: its test scenes are not fold {ck['fold']} of the config's fold_of_scene")
        m = p12.MLP(int(ck["d_in"]))
        m.load_state_dict(ck["state_dict"])
        by_fold.setdefault(int(ck["fold"]), []).append(
            (m.eval().to(device), torch.as_tensor(ck["norm_mean"], dtype=torch.float32, device=device),
             torch.as_tensor(ck["norm_std"], dtype=torch.float32, device=device)))
    n_per_fold = {f: len(v) for f, v in by_fold.items()}
    if set(fold_of.values()) != set(by_fold) or len(set(n_per_fold.values())) != 1:
        raise SystemExit(f"models per fold {n_per_fold}, folds in fold_of_scene {sorted(set(fold_of.values()))}")
    _risk.update(cfg=cfg, kind="internal_mlp", by_fold=by_fold, fold_of=fold_of, device=device)


def _risk_now_internal() -> tuple[float, dict]:
    """Risk from this step's shadow pass: z-scored mean over the Euler steps of feat_meanH (stored as float16, exactly
    23's input), mean sigmoid of the heads of the fold whose test scenes hold this episode's scene."""
    import numpy as np

    scene = _episode_counter["next"]          # episode k starts from LIBERO initial state k (module docstring)
    if scene not in _risk["fold_of"]:
        raise SystemExit(f"episode {scene}: no fold for this scene in the risk config")
    fold = _risk["fold_of"][scene]
    f = _internal["rows"][-1]["feat_meanH"]   # (num_steps, width), float16, this step's shadow pass
    x = torch.from_numpy(f.astype(np.float32).mean(0)).to(_risk["device"])
    with torch.no_grad():
        ps = [torch.sigmoid(m(((x - mu) / sd)[None, None]))[0, 0].item() for m, mu, sd in _risk["by_fold"][fold]]
    return float(np.mean(ps)), {"scene": scene, "fold": fold}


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
        sig = _internal["sig"]
        if sig is not None:          # the hidden states of the chunk that is really executed (same hook, read only)
            sig.buf, sig.on = [], True
        try:
            out = inner(*a, **k)
        finally:
            if sig is not None:
                sig.on = False
        if sig is not None:
            E = torch.stack(sig.buf, dim=1)                     # (1, num_steps, chunk, width)
            if E.shape[0] != 1 or E.shape[1] != int(policy.config.num_steps):
                raise SystemExit(f"query hook saw {tuple(E.shape)}; needs batch 1 and num_steps calls")
            _internal["q"].append((_steps["n"], E.mean(dim=2)[0].half().cpu().numpy(),
                                   E[:, [0, E.shape[1] - 1]][:, :, [0, E.shape[2] - 1]][0].half().cpu().numpy()))
            sig.buf = []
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
        internal_risk = _risk["kind"] == "internal_mlp"
        if internal_risk:                     # D': the risk needs this step's shadow pass, so it runs first
            _internal_now(a[0] if a else k["batch"])
        if _risk["cfg"] is not None:
            t0 = time.perf_counter()
            p, extra = _risk_now_internal() if internal_risk else (_risk_now(), {})
            cfg, s = _risk["cfg"], _risk["since"]
            if cfg.get("tau_high") is None:   # internal_mlp config before calibration (VLA_RISK_SHADOW=1 only)
                need = cfg["n_action_steps"]
            else:
                need = (cfg["intervals"]["high"] if p >= cfg["tau_high"] else
                        cfg["intervals"]["low"] if p >= cfg["tau_low"] else cfg["n_action_steps"])
            queue = policy._queues[lerobot_eval.ACTION]
            n_queued = len(queue)
            cleared = not _risk["shadow"] and n_queued > 0 and s >= need
            if cleared:
                queue.clear()
            _risk["rows"].append({"step": _steps["n"], "risk": round(p, 5), "since_query": s, "interval": need,
                                  "queued": n_queued, "cleared": cleared, "query": cleared or n_queued == 0,
                                  **extra, "risk_ms": round(1000 * (time.perf_counter() - t0), 2)})
        if _internal["sig"] is not None:
            if not internal_risk:
                _internal_now(a[0] if a else k["batch"])
            n_q = len(_internal["q"])
        out = inner_select(*a, **k)
        if _internal["sig"] is not None:
            _internal["queried"].append(len(_internal["q"]) > n_q)
            _internal["exec"].append(_internal["post"](out.detach().clone()).float().cpu().numpy().reshape(-1))
        _steps["n"] += 1
        _risk["since"] += 1
        return out

    policy.select_action = stepped
    return True


def _disturb_geometry(le):
    """robosuite env, sim, and the world positions of the bowl, the plate and the gripper site (read fresh every step:
    a reset may rebuild the simulation)."""
    e = le._env.env
    sim = e.sim
    site = getattr(e.robots[0], "eef_site_id", None)
    if site is None:
        site = sim.model.site_name2id("gripper0_grip_site")
    return (e, sim, sim.data.body_xpos[e.obj_body_id[_DISTURB_BOWL]].copy(),
            sim.data.body_xpos[e.obj_body_id[_DISTURB_PLATE]].copy(), sim.data.site_xpos[site].copy())


def _disturb_contacts(e, sim) -> list[str]:
    """Bodies (by the root body of their subtree) touching the bowl right now."""
    m, d = sim.model, sim.data
    root = m.body_rootid
    bowl = root[e.obj_body_id[_DISTURB_BOWL]]
    names = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = root[m.geom_bodyid[c.geom1]], root[m.geom_bodyid[c.geom2]]
        if bowl in (b1, b2) and b1 != b2:
            names.add(m.body_id2name(int(b2 if b1 == bowl else b1)))
    return sorted(names)


def _disturb_before_step(le, action) -> None:
    """Before env step t: the first time the gripper site is within `radius` (horizontal distance) of the bowl, move
    the bowl `cm` centimetres sideways, perpendicular to the bowl -> plate line (so its distance to the plate stays
    the same), to one side on even episodes and the other on odd ones; zero its velocity and recompute the
    simulation state. The action of step t was chosen from the observation before the move. With cm = 0 nothing
    moves; only the step it would have happened at is logged."""
    import numpy as np
    d = _disturb
    e, sim, bowl, plate, eef = _disturb_geometry(le)
    dist = float(np.linalg.norm((eef - bowl)[:2]))
    if d["trace"]:
        d["trace_rows"].append({"t": d["t"], "eef": [round(float(x), 4) for x in eef],
                                "bowl": [round(float(x), 4) for x in bowl], "dist": round(dist, 4),
                                "grip": round(float(np.asarray(action).reshape(-1)[-1]), 3)})
    if d["row"] is not None or dist > d["radius"]:
        return
    u = (plate - bowl)[:2] / np.linalg.norm((plate - bowl)[:2])
    side = 1 if d["k"] % 2 == 0 else -1
    n = side * np.array([-u[1], u[0]])
    row = {"disturb_step": d["t"], "disturb_dist_m": round(dist, 4), "disturb_side": side,
           "disturb_bowl_before": [round(float(x), 4) for x in bowl],
           "disturb_contacts_before": _disturb_contacts(e, sim)}
    if d["cm"] > 0:
        joint = e.objects_dict[_DISTURB_BOWL].joints[0]
        q = np.array(sim.data.get_joint_qpos(joint), dtype=float)
        q[:2] += n * d["cm"] / 100.0
        sim.data.set_joint_qpos(joint, q)
        sim.data.set_joint_qvel(joint, np.zeros(6))
        sim.forward()
        after = sim.data.body_xpos[e.obj_body_id[_DISTURB_BOWL]].copy()
        row["disturb_bowl_after"] = [round(float(x), 4) for x in after]
        row["disturb_moved_cm"] = round(100 * float(np.linalg.norm((after - bowl)[:2])), 3)
        row["disturb_plate_dist_change_cm"] = round(
            100 * float(np.linalg.norm((plate - after)[:2]) - np.linalg.norm((plate - bowl)[:2])), 3)
        row["disturb_contacts_after"] = _disturb_contacts(e, sim)
        d["after"] = after
    d["row"] = row


def _disturb_after_step(le) -> None:
    """10 steps after the move: how far the bowl drifted since (it should rest where it was put)."""
    import numpy as np
    d = _disturb
    d["t"] += 1
    if d["after"] is not None and d["row"] is not None and d["t"] == d["row"]["disturb_step"] + 10:
        _, _, bowl, _, _ = _disturb_geometry(le)
        d["row"]["disturb_drift10_cm"] = round(100 * float(np.linalg.norm((bowl - d["after"])[:2])), 3)
        d["row"]["disturb_dz10_cm"] = round(100 * float(bowl[2] - d["after"][2]), 3)


def _disturb_hook(vec_env) -> None:
    """Wrap the LIBERO env's step; it must live in this process (--eval.use_async_envs=false)."""
    envs = getattr(vec_env, "_envs", None)
    if not envs:
        vec_env._build()
        envs = vec_env._envs
    le = getattr(envs[0], "unwrapped", envs[0])     # under any gym wrappers; a worker-process env has no .unwrapped
    if not hasattr(le, "_env"):
        raise SystemExit(f"VLA_DISTURB_CM needs the LIBERO env in this process (got {type(le).__name__}); "
                         "pass --eval.use_async_envs=false")
    if getattr(le, "_07a_disturb_hook", False):
        return
    orig = le.step

    def step(action, *a, **k):
        _disturb_before_step(le, action)
        out = orig(action, *a, **k)
        _disturb_after_step(le)
        return out

    le.step = step
    le._07a_disturb_hook = True


def _rollout_one_recording_per_episode(*args, **kwargs):
    env = kwargs["env"] if "env" in kwargs else args[0]
    if env.num_envs != 1:
        raise SystemExit(f"07a supports --eval.batch_size=1 only; got {env.num_envs} envs per batch")
    counting = _count_model_queries(kwargs.get("policy"))
    _chunk_calls["n"] = 0
    _steps["n"] = 0
    _signal["rows"] = []
    _risk["rows"], _risk["since"], _risk["obs"], _risk["frames"] = [], 0, None, []
    _internal.update(rows=[], exec=[], queried=[], q=[], ms=[])
    if _internal["on"]:
        if not counting:
            raise SystemExit("VLA_INTERNAL_SHADOW needs a policy with _get_action_chunk (SmolVLA)")
        _internal_init(kwargs["policy"], kwargs["postprocessor"], kwargs.get("recording_dir"))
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
    if _disturb["cm"] is not None:
        _disturb.update(t=0, k=episode, row=None, after=None, trace_rows=[])
        _disturb_hook(env)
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
    if _disturb["cm"] is not None:
        if _disturb["t"] != n_steps:
            raise SystemExit(f"episode {episode}: the disturbance hook saw {_disturb['t']} env steps, "
                             f"the rollout {n_steps}")
        row["disturb_cm"], row["disturb_radius_m"] = _disturb["cm"], _disturb["radius"]
        row.update(_disturb["row"] or {"disturb_step": None})
    if _internal["sig"] is not None:
        ir, ms = _internal["rows"], sorted(_internal["ms"])
        if not (len(ir) == len(_internal["exec"]) == len(_internal["queried"]) == n_steps):
            raise SystemExit(f"episode {episode}: internal shadow saw {len(ir)} steps, {len(_internal['exec'])} "
                             f"actions, the rollout {n_steps}")
        if sum(_internal["queried"]) != len(_internal["q"]) or (counting and len(_internal["q"]) != _chunk_calls["n"]):
            raise SystemExit(f"episode {episode}: {len(_internal['q'])} query hidden states, "
                             f"{sum(_internal['queried'])} query steps, {_chunk_calls['n']} model queries")
        row["internal_shadow"] = True
        row["internal_steps"] = len(ir)
        row["internal_ms_median"] = round(ms[len(ms) // 2], 1)
        row["internal_fm_mean"] = round(float(sum(float(r["fm_draw"].mean()) for r in ir) / len(ir)), 5)
    print("[episode] " + json.dumps(row), flush=True)
    if task_dir is not None:
        with open(Path(task_dir) / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if _disturb["trace"]:
            with open(Path(task_dir) / "disturb_trace.jsonl", "a", encoding="utf-8") as f:
                for r in _disturb["trace_rows"]:
                    f.write(json.dumps({"episode": episode, **r}) + "\n")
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
        if _internal["sig"] is not None:
            import numpy as np
            ir, q = _internal["rows"], _internal["q"]
            out_dir = Path(task_dir) / "internal_shadow"
            out_dir.mkdir(exist_ok=True)
            # 22's keys (scene = LIBERO initial state = episode, see above), plus the online-only ones
            np.savez(out_dir / f"episode_{episode:03d}.npz", steps=np.arange(n_steps), success=success, scene=episode,
                     seed=-1 if not seeds else int(seeds[0]), n_frames=n_steps, noise_tag=_internal["tag"],
                     **{k: np.stack([r[k] for r in ir]) for k in ir[0]},
                     exec_action=np.stack(_internal["exec"]).astype(np.float32),
                     queried=np.array(_internal["queried"], dtype=bool),
                     q_steps=np.array([x[0] for x in q], dtype=np.int64),
                     q_feat_meanH=np.stack([x[1] for x in q]), q_feat_ends=np.stack([x[2] for x in q]),
                     shadow_ms=np.array(_internal["ms"], dtype=np.float32))

    _episode_counter["next"] = episode + 1
    return data


# eval_policy() looks rollout up as a module global at call time, so replacing the attribute is enough.
lerobot_eval.rollout = _rollout_one_recording_per_episode

if __name__ == "__main__":
    lerobot_eval.main()
