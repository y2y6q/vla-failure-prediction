"""team_plan 实验 1: train the small failure predictors on eVTA0 and test them on our SmolVLA runs.

Input: the per-step features of 11_extract_features.py (frozen ResNet-18, main + wrist camera, 8-d robot state).
Only the small heads below are trained; the CNN and SmolVLA stay frozen.

Methods (each outputs a failure risk p_t in [0, 1] at every step t, using only steps <= t):
  - time:  p_t = t / 280, no model. A reference point, not a team_plan method: in both datasets failures run until
           the step limit and successes stop early, so "still running" alone already predicts failure late in an
           episode. A learned predictor is only useful if it warns earlier than this.
  - mlp:   CNN features of step t -> MLP (one frame at a time).
  - gru:   CNN features of steps 0..t -> GRU (uses the history).
  - tf:    CNN features of steps 0..t -> causal Transformer (TFHead: 2 layers, 4 heads, width 128, learned
           positions; added 11-29 with the same recipe, docs/plan_2026-11-29_exp1_tf.md). Not in the default
           --methods, so the earlier commands still train MLP and GRU only.

Training (eVTA0 LIBERO-Spatial, train split of data/evta0_meta/libero_trajectory_split.csv, 400 trajectories):
every step of a trajectory gets the trajectory's label (1 = failure); the loss weights each trajectory equally and
the two classes equally. The epoch is chosen on the eVTA0 eval split (100 trajectories): by default (--select early)
the mean AUROC of max_{s<=t} p_s at t = 20, 40, 60, 80. The first version used the AUROC of max_t p_t over the
whole trajectory (--select final), but on eVTA0 that is 1.0 for every epoch and even for the elapsed-time
reference, because eVTA0 failures always run 250 steps and successes stop earlier; the choice then fell to the
eval loss. Each method is trained with several seeds; the tables report mean and standard deviation over seeds.
--exclude-task leaves one eVTA0 task out of training and eval (e.g. the target task, whose 50 eVTA0 rollouts start
from the same 50 LIBERO initial scenes as our SmolVLA episodes) to measure transfer from the other tasks alone.

Alarm rule (team_plan section 5, the same for every method): alarm at the first step with p_t > tau. Two ways to
choose tau, both reported:
  - eVTA0: on the eVTA0 eval split, so that at most 10% of its successful trajectories raise an alarm. Nothing
    from the SmolVLA runs is used for training, model selection or this tau.
  - CV: inside each SmolVLA run, 2-fold by episode parity: the successes of the odd episodes set tau for the even
    ones and vice versa (again at most 10% alarmed). This is the only option for the training-free signal
    (13_eval_signal.py), so it is the like-for-like comparison with it. AUROC does not depend on tau.

Metrics on each SmolVLA run (episodes = trajectories; failure = positive class):
  - AUROC of the episode score max_t p_t, and AUROC at fixed steps t using max_{s <= t} p_s (an episode that
    already ended keeps its last value), with a bootstrap 95% interval over episodes for the final AUROC;
  - at tau: accuracy, precision, recall, false-alarm rate (FPR on successes);
  - lead time dt = t_fail - t_warn for failures that raised an alarm (positive = warned before the failure).
    t_fail comes from 08 (failure_types.csv, final category after review): Missed Grasp -> first_empty_close_t
    (the fingers close on nothing), Wrong Placement -> first_goal_release_t (the gripper opens with the bowl
    outside the success region), Dropped Object -> the end of the first stable hold, Other/Unclear or a missing
    value -> T (the step limit). Also dt_end = T - t_warn (how long before the timeout);
  - per-step inference time on the same GPU, from two uint8 256x256 frames to p_t (preprocessing + ResNet-18 +
    head), median over repeated runs. The GRU head is timed as one recurrent step; the Transformer head as one
    full forward over a 280-step history (the step limit, worst case, no KV cache), keeping the last output.

    python scripts/12_train_predictors.py --features /scratch/$USER/vla_features --out outputs/exp1_predictors \
        --ckpt /scratch/$USER/vla_predictors
Writes metrics.json, metrics_by_run.csv, summary.md, episodes.csv (per test episode: label, t_fail, t_warn per
method and seed), step_scores.csv.gz (p_t of every method and seed at every step of every test episode) and, if
matplotlib is installed, auroc_vs_step.png, lead_time.png and risk_curves.png to --out; model weights to --ckpt.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
MAX_STEPS = 280            # LIBERO-Spatial step limit in LeRobot (all SmolVLA failures end here)
AUROC_STEPS = [20, 40, 60, 80, 100, 120, 150, 200, 280]
TARGET_FPR = 0.10


# ----------------------------------------------------------------------------------------------- data
def load_npz(path: Path) -> dict:
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    d["n"] = len(d["start"])
    return d


def traj_slices(d: dict) -> list[slice]:
    return [slice(int(s), int(s) + int(n)) for s, n in zip(d["start"], d["length"])]


def make_inputs(d: dict, inputs: list[str]) -> np.ndarray:
    parts = []
    if "main" in inputs:
        parts.append(d["feats"][:, 0].astype(np.float32))
    if "wrist" in inputs:
        parts.append(d["feats"][:, 1].astype(np.float32))
    if "state" in inputs:
        parts.append(d["state"].astype(np.float32))
    return np.concatenate(parts, axis=1)


class Normalizer:
    def __init__(self, x: np.ndarray):
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def to_padded(xs: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(x) for x in xs)
    out = torch.zeros(len(xs), T, xs[0].shape[1], device=device)
    mask = torch.zeros(len(xs), T, dtype=torch.bool, device=device)
    for i, x in enumerate(xs):
        out[i, :len(x)] = torch.from_numpy(x).to(device)
        mask[i, :len(x)] = True
    return out, mask


# ----------------------------------------------------------------------------------------------- models
class MLP(nn.Module):
    """One frame at a time: p_t depends only on step t."""

    def __init__(self, d_in: int, hidden: int = 256, p_drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p_drop),
                                 nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, T, D) -> (B, T) logits
        return self.net(x).squeeze(-1)


class GRUHead(nn.Module):
    """Causal: p_t depends on steps 0..t (padding at the end does not change earlier outputs)."""

    def __init__(self, d_in: int, hidden: int = 128, p_drop: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p_drop))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(x))
        return self.out(h).squeeze(-1)

    def step(self, x_t: torch.Tensor, h: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """One online step for timing: x_t (B, D)."""
        o, h = self.gru(self.proj(x_t).unsqueeze(1), h)
        return self.out(o[:, 0]).squeeze(-1), h


class TFHead(nn.Module):
    """Causal Transformer: p_t depends on steps 0..t (padding at the end does not change earlier outputs).
    Defined for 23_internal_predictors.py (Exp 3) and moved here unchanged on 11-29 so that Exp 1 and Exp 3 share
    one copy; 23 now uses this class."""

    def __init__(self, d_in: int, hidden: int = 128, layers: int = 2, heads: int = 4, p_drop: float = 0.3,
                 max_len: int = 512):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p_drop))
        self.pos = nn.Embedding(max_len, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = self.proj(x) + self.pos(torch.arange(T, device=x.device))[None]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)   # True = not attended
        return self.out(self.enc(h, mask=mask)).squeeze(-1)


MODELS = {"mlp": MLP, "gru": GRUHead, "tf": TFHead}


# ----------------------------------------------------------------------------------------------- metrics
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; labels 1 = failure (positive)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auroc(scores: np.ndarray, labels: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(scores), len(scores))
        a = auroc(scores[idx], labels[idx])
        if not math.isnan(a):
            vals.append(a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def choose_tau(succ_max: np.ndarray, target_fpr: float = TARGET_FPR) -> float:
    """Smallest tau with at most floor(target * n) successes having max p > tau."""
    m = np.sort(np.asarray(succ_max))[::-1]
    k = int(math.floor(target_fpr * len(m)))
    return float(m[k]) if k < len(m) else float("-inf")


def cv_taus(curves: list[np.ndarray], labels: np.ndarray, episodes: list[int]) -> np.ndarray:
    """Threshold for each episode chosen on the OTHER half of the same run (2-fold by episode parity):
    the successes with odd index set tau for the even ones and vice versa (at most 10% of them alarmed)."""
    labels = np.asarray(labels, bool)
    par = np.array(episodes) % 2
    taus = {}
    for p in (0, 1):
        other = [c.max() for c, l, q in zip(curves, labels, par) if q != p and not l]
        taus[p] = choose_tau(np.array(other))
    return np.array([taus[q] for q in par])


def evaluate(curves: list[np.ndarray], labels: np.ndarray, tau, t_fail: np.ndarray | None = None,
             boot: bool = True) -> dict:
    """curves: per-episode risk p_t (length T_i); labels 1 = failure; tau: one threshold or one per episode."""
    labels = np.asarray(labels, bool)
    final = np.array([c.max() for c in curves])
    r = {"n": int(len(curves)), "n_fail": int(labels.sum()), "auroc": auroc(final, labels)}
    if boot:
        r["auroc_ci95"] = bootstrap_auroc(final, labels)
    r["auroc_at_step"] = {}
    for t in AUROC_STEPS:
        s = np.array([c[:t].max() for c in curves])
        r["auroc_at_step"][t] = auroc(s, labels)
    taus = np.broadcast_to(np.asarray(tau, float), (len(curves),))
    t_warn = np.array([int(np.argmax(c > tt)) if (c > tt).any() else -1 for c, tt in zip(curves, taus)])
    alarm = t_warn >= 0
    tp, fp = int((alarm & labels).sum()), int((alarm & ~labels).sum())
    fn, tn = int((~alarm & labels).sum()), int((~alarm & ~labels).sum())
    r.update({"tau": float(taus[0]) if np.ndim(tau) == 0 else sorted({float(x) for x in taus}),
              "tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "accuracy": (tp + tn) / len(labels),
              "precision": tp / (tp + fp) if tp + fp else float("nan"),
              "recall": tp / (tp + fn) if tp + fn else float("nan"),
              "fpr": fp / (fp + tn) if fp + tn else float("nan"),
              "recall_ci95": wilson(tp, tp + fn), "fpr_ci95": wilson(fp, fp + tn)})
    det = alarm & labels
    if t_fail is not None and det.any():
        dt = np.asarray(t_fail)[det] - t_warn[det]
        r.update({"lead_median": float(np.median(dt)), "lead_mean": float(dt.mean()),
                  "lead_frac_before_fail": float((dt > 0).mean()),
                  "t_warn_median_failures": float(np.median(t_warn[det]))})
    if det.any():
        T = np.array([len(c) for c in curves])
        r["lead_to_end_median"] = float(np.median(T[det] - t_warn[det]))
    r["t_warn"] = t_warn.tolist()
    return r


# ----------------------------------------------------------------------------------------------- training
EARLY_STEPS = [20, 40, 60, 80]


def selection_score(curves: list[np.ndarray], labels: np.ndarray, select: str) -> float:
    """'final': AUROC of max_t p_t. 'early': mean AUROC of max_{s<=t} p_s at t = 20, 40, 60, 80.
    On eVTA0 'final' saturates (failures always run 250 steps, so the episode length alone gives AUROC 1.0 and
    every epoch ties); 'early' looks at steps where trajectories of both kinds are still running."""
    if select == "final":
        return auroc(np.array([c.max() for c in curves]), labels)
    return float(np.mean([auroc(np.array([c[:t].max() for c in curves]), labels) for t in EARLY_STEPS]))


def train_one(kind: str, xs_tr, ys_tr, xs_ev, ys_ev, d_in: int, seed: int, device, epochs: int, bs: int,
              lr: float, select: str = "early") -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[kind](d_in).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n_pos, n_neg = sum(ys_tr), len(ys_tr) - sum(ys_tr)
    cls_w = {1: len(ys_tr) / (2 * n_pos), 0: len(ys_tr) / (2 * n_neg)}
    rng = np.random.default_rng(seed)
    best = {"auroc": -1.0, "loss": float("inf"), "epoch": -1, "state": None}
    history = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xs_tr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            x, m = to_padded([xs_tr[j] for j in idx], device)
            y = torch.tensor([float(ys_tr[j]) for j in idx], device=device)[:, None].expand_as(m)
            w = torch.tensor([cls_w[int(ys_tr[j])] / len(xs_tr[j]) for j in idx], device=device)[:, None]
            loss_t = nn.functional.binary_cross_entropy_with_logits(model(x), y, reduction="none")
            loss = (loss_t * w * m).sum() / len(idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        curves = predict(model, xs_ev, device)
        a = selection_score(curves, np.array(ys_ev), select)
        ev_loss = float(np.mean([np.mean(-(y * np.log(np.clip(c, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - c, 1e-6, 1))))
                                 for c, y in zip(curves, ys_ev)]))
        history.append({"epoch": ep, "train_loss": tot / len(xs_tr), f"eval_{select}_auroc": a, "eval_loss": ev_loss})
        if a > best["auroc"] + 1e-9 or (abs(a - best["auroc"]) <= 1e-9 and ev_loss < best["loss"]):
            best = {"auroc": a, "loss": ev_loss, "epoch": ep, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], f"best_eval_{select}_auroc": best["auroc"], "history": history}


@torch.no_grad()
def predict(model: nn.Module, xs: list[np.ndarray], device, bs: int = 64) -> list[np.ndarray]:
    model.eval()
    out = []
    for i in range(0, len(xs), bs):
        chunk = xs[i:i + bs]
        x, _ = to_padded(chunk, device)
        p = torch.sigmoid(model(x)).cpu().numpy()
        out += [p[j, :len(c)] for j, c in enumerate(chunk)]
    return out


# ----------------------------------------------------------------------------------------------- timing
@torch.no_grad()
def time_per_step(heads: dict, normalizer: Normalizer, inputs: list[str], device, n: int = 300) -> dict:
    """Online cost of one step: two uint8 256x256 RGB frames + state -> p_t."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("f11", REPO / "scripts" / "11_extract_features.py")
    f11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f11)
    enc = f11.build_encoder(device)
    mean = torch.tensor(f11.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(f11.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    nm = torch.tensor(normalizer.mean, device=device)
    ns = torch.tensor(normalizer.std, device=device)
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
    state = rng.standard_normal(8).astype(np.float32)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def features():
        x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = enc((x - mean) / std).float()
        parts = ([f[0]] if "main" in inputs else []) + ([f[1]] if "wrist" in inputs else []) + \
                ([torch.from_numpy(state).to(device)] if "state" in inputs else [])
        return ((torch.cat(parts) - nm) / ns)[None]

    res = {}
    for _ in range(30):
        features()
    sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        features()
        sync()
        ts.append(time.perf_counter() - t0)
    res["encoder_ms"] = 1000 * float(np.median(ts))
    x = features()
    for name, h in heads.items():
        h.eval()
        hidden = None
        ts = []
        for i in range(n + 30):
            t0 = time.perf_counter()
            if isinstance(h, GRUHead):
                logit, hidden = h.step(x, hidden)
            elif isinstance(h, TFHead):      # worst case: full forward over a MAX_STEPS-step history, no KV cache
                logit = h(x[:, None].expand(1, MAX_STEPS, x.shape[1]))[:, -1]
            else:
                logit = h(x[:, None])[:, 0]
            torch.sigmoid(logit).item()
            sync()
            if i >= 30:
                ts.append(time.perf_counter() - t0)
        res[f"{name}_head_ms"] = 1000 * float(np.median(ts))
        res[f"{name}_total_ms"] = res["encoder_ms"] + res[f"{name}_head_ms"]
    res["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    return res


# ----------------------------------------------------------------------------------------------- SmolVLA labels
def t_fail_for(row: dict | None, T: int) -> tuple[int, str]:
    if row is None:
        return T, "success"
    cat = row["final_category"]
    if cat == "Missed Grasp" and row["first_empty_close_t"]:
        return int(float(row["first_empty_close_t"])), "first_empty_close_t"
    if cat == "Wrong Placement":
        if row["first_goal_release_t"]:
            return int(float(row["first_goal_release_t"])), "first_goal_release_t"
        opens = [e for e in (row["hold_endings"] or "").split(";") if e.startswith("open@")]
        if opens:
            return int(opens[0].split("@")[1]), "first open in hold_endings"
    if cat == "Dropped Object" and row["hold_endings"]:
        return int(row["hold_endings"].split(";")[0].split("@")[1]), "first hold ending"
    return T, "T (no failure moment)"


def load_test_run(path: Path, runs_root: Path) -> tuple[dict, list[dict]]:
    d = load_npz(path)
    run = str(d["group"][0])
    ft = {int(r["episode"]): r for r in csv.DictReader(open(runs_root / run / "failure_types.csv", encoding="utf-8"))}
    info = []
    for i in range(d["n"]):
        ep = int(str(d["name"][i]).split("_")[1])
        T = int(d["length"][i])
        success = bool(d["success"][i])
        row = None if success else ft.get(ep)
        if not success and row is None:
            raise SystemExit(f"{run} episode {ep} failed but is not in failure_types.csv; run 08 first")
        tf, src = t_fail_for(row, T)
        info.append({"run": run, "episode": ep, "T": T, "success": success,
                     "category": "" if success else row["final_category"], "t_fail": tf, "t_fail_source": src})
    return d, info


# ----------------------------------------------------------------------------------------------- main
def mean_std(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=REPO / "outputs")
    ap.add_argument("--inputs", default="main,wrist,state")
    ap.add_argument("--methods", default="mlp,gru")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--select", choices=["early", "final"], default="early",
                    help="epoch selection on the eVTA0 eval split (see selection_score)")
    ap.add_argument("--exclude-task", default="",
                    help="leave out the eVTA0 trajectories of the task whose file name contains this text "
                         "(train and eval), e.g. the target task, to test transfer from the other tasks only")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # summary table has Chinese headers
    inputs = a.inputs.split(",")
    methods = a.methods.split(",")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    a.ckpt.mkdir(parents=True, exist_ok=True)

    ev = load_npz(a.features / "evta0_spatial.npz")
    X = make_inputs(ev, inputs)
    sl = traj_slices(ev)
    split = ev["split"].astype(str)
    group = ev["group"].astype(str)
    y = (~ev["success"].astype(bool)).astype(int)
    keep = [i for i in range(ev["n"]) if not (a.exclude_task and a.exclude_task in group[i])]
    if a.exclude_task and len(keep) == ev["n"]:
        raise SystemExit(f"--exclude-task {a.exclude_task!r} matches no eVTA0 task")
    tr_idx = [i for i in keep if split[i] == "train"]
    ev_idx = [i for i in keep if split[i] == "eval"]
    norm = Normalizer(np.concatenate([X[sl[i]] for i in tr_idx]))
    xs_tr, ys_tr = [norm(X[sl[i]]) for i in tr_idx], [int(y[i]) for i in tr_idx]
    xs_ev, ys_ev = [norm(X[sl[i]]) for i in ev_idx], [int(y[i]) for i in ev_idx]
    print(f"eVTA0 train {len(tr_idx)} ({sum(ys_tr)} failures), eval {len(ev_idx)} ({sum(ys_ev)} failures), "
          f"{len(set(group[keep]))} tasks; inputs {inputs} -> {X.shape[1]} dims; select {a.select}", flush=True)

    tests = []
    for p in sorted(a.features.glob("smolvla_*.npz")):
        d, info = load_test_run(p, a.runs_root)
        Xt = make_inputs(d, inputs)
        tests.append({"run": info[0]["run"], "xs": [norm(Xt[s]) for s in traj_slices(d)], "info": info})
        print(f"test {info[0]['run']}: {len(info)} episodes, {sum(not i['success'] for i in info)} failures", flush=True)
    if len(tests) > 1:   # all runs together (the runs share their 50 initial states, so these are not independent)
        tests.append({"run": "all_runs", "xs": [x for t in tests for x in t["xs"]],
                      "info": [i for t in tests for i in t["info"]]})

    results = {"config": {**vars(a), "features": str(a.features), "out": str(a.out), "ckpt": str(a.ckpt),
                          "runs_root": str(a.runs_root), "inputs": inputs, "device": str(device),
                          "target_fpr": TARGET_FPR, "auroc_steps": AUROC_STEPS, "early_steps": EARLY_STEPS,
                          "torch": torch.__version__},
               "evta0": {"tasks": sorted(set(group[keep])), "train": len(tr_idx), "train_failures": sum(ys_tr),
                         "eval": len(ev_idx), "eval_failures": sum(ys_ev)},
               "threshold_protocols": {
                   "evta0": "tau chosen on the eVTA0 eval split (at most 10% of its successes alarmed); "
                            "nothing from SmolVLA is used",
                   "cv": "tau chosen inside each SmolVLA run on the successes of the other half of the episodes "
                         "(2-fold by episode parity, at most 10% alarmed); same rule as the training-free signal"},
               "methods": {}}
    step_cols = {}      # (run, episode) -> {col: curve}
    heads_for_timing = {}

    def score_tests(m: dict, curves_for, tau_evta0: float) -> None:
        cv_store = {}
        for t in tests:
            c = curves_for(t)
            lab = np.array([not i["success"] for i in t["info"]])
            tf = np.array([i["t_fail"] for i in t["info"]])
            m["runs"][t["run"]].append(evaluate(c, lab, tau_evta0, tf))
            if t["run"] == "all_runs":    # pool the alarms of the per-run CV thresholds; no new threshold
                taus = np.concatenate([cv_store[s["run"]] for s in tests if s["run"] != "all_runs"])
            else:
                taus = cv_store[t["run"]] = cv_taus(c, lab, [i["episode"] for i in t["info"]])
            m["runs_cv"][t["run"]].append(evaluate(c, lab, taus, tf, boot=False))
            if t["run"] != "all_runs":
                for i, cc in zip(t["info"], c):
                    step_cols.setdefault((i["run"], i["episode"]), {})[m["_col"]] = cc

    # time reference
    def time_curves(lengths):
        return [np.arange(L) / MAX_STEPS for L in lengths]
    ev_curves = time_curves([len(x) for x in xs_ev])
    tau = choose_tau(np.array([c.max() for c, l in zip(ev_curves, ys_ev) if l == 0]))
    m = {"evta0_eval": [evaluate(ev_curves, np.array(ys_ev), tau, boot=False)],
         "runs": {t["run"]: [] for t in tests}, "runs_cv": {t["run"]: [] for t in tests}, "_col": "time"}
    score_tests(m, lambda t: time_curves([len(x) for x in t["xs"]]), tau)
    results["methods"]["time"] = m

    for kind in methods:
        m = {"seeds": [], "evta0_eval": [], "runs": {t["run"]: [] for t in tests},
             "runs_cv": {t["run"]: [] for t in tests}}
        for seed in range(a.seeds):
            t0 = time.time()
            model, hist = train_one(kind, xs_tr, ys_tr, xs_ev, ys_ev, X.shape[1], seed, device, a.epochs, a.batch,
                                    a.lr, a.select)
            ev_c = predict(model, xs_ev, device)
            tau = choose_tau(np.array([c.max() for c, l in zip(ev_c, ys_ev) if l == 0]))
            m["evta0_eval"].append(evaluate(ev_c, np.array(ys_ev), tau, boot=False))
            m["seeds"].append({"seed": seed, "tau": tau, "train_s": round(time.time() - t0, 1),
                               **{k: v for k, v in hist.items() if k != "history"}, "history": hist["history"]})
            torch.save({"state_dict": model.state_dict(), "kind": kind, "inputs": inputs, "d_in": X.shape[1],
                        "norm_mean": norm.mean, "norm_std": norm.std, "tau": tau, "seed": seed,
                        "exclude_task": a.exclude_task, "select": a.select},
                       a.ckpt / f"{kind}_seed{seed}.pt")
            m["_col"] = f"{kind}_s{seed}"
            score_tests(m, lambda t: predict(model, t["xs"], device), tau)
            ev_sel = hist[f"best_eval_{a.select}_auroc"]
            print(f"{kind} seed {seed}: best epoch {hist['best_epoch']}, eVTA0 eval {a.select} AUROC {ev_sel:.3f}, "
                  f"tau {tau:.3f}; " + ", ".join(
                      f"{r.replace('smolvla_batch_', '')}: AUROC {v[-1]['auroc']:.3f} "
                      f"@20-80 {np.mean([v[-1]['auroc_at_step'][s] for s in EARLY_STEPS]):.3f} "
                      f"rec/fpr {v[-1]['recall']:.2f}/{v[-1]['fpr']:.2f} "
                      f"cv {m['runs_cv'][r][-1]['recall']:.2f}/{m['runs_cv'][r][-1]['fpr']:.2f}"
                      for r, v in m["runs"].items()), flush=True)
            if seed == 0:
                heads_for_timing[kind] = model
        results["methods"][kind] = m
    for m in results["methods"].values():
        m.pop("_col", None)

    results["timing"] = time_per_step(heads_for_timing, norm, inputs, device) if heads_for_timing else {}
    print("timing", results["timing"], flush=True)
    write_outputs(a.out, results, tests, step_cols)


# ----------------------------------------------------------------------------------------------- outputs
METRICS = ["auroc", "accuracy", "precision", "recall", "fpr", "lead_median", "lead_frac_before_fail",
           "t_warn_median_failures", "lead_to_end_median"]


def write_outputs(out: Path, results: dict, tests: list[dict], step_cols: dict) -> None:
    rows = []
    for proto, key in (("eVTA0", "runs"), ("CV", "runs_cv")):
        for meth, m in results["methods"].items():
            for run, evs in m[key].items():
                row = {"threshold": proto, "method": meth, "run": run, "seeds": len(evs), "n": evs[0]["n"],
                       "n_fail": evs[0]["n_fail"]}
                for k in METRICS:
                    mu, sd = mean_std([e.get(k) for e in evs])
                    row[k], row[k + "_sd"] = round(mu, 4), round(sd, 4)
                early = [float(np.mean([e["auroc_at_step"][t] for t in EARLY_STEPS])) for e in evs]
                row["auroc_early"], row["auroc_early_sd"] = [round(x, 4) for x in mean_std(early)]
                for t in AUROC_STEPS:
                    row[f"auroc@{t}"] = round(mean_std([e["auroc_at_step"][t] for e in evs])[0], 4)
                ci = results["methods"][meth]["runs"][run][0]["auroc_ci95"]
                row["auroc_ci95_seed0"] = "{:.3f}-{:.3f}".format(*ci)
                rows.append(row)
    with open(out / "metrics_by_run.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # per-episode table: first alarm step of every method / seed under both threshold protocols
    ep_rows = []
    for t in tests:
        if t["run"] == "all_runs":
            continue
        for j, i in enumerate(t["info"]):
            r = dict(i)
            for proto, key in (("evta0", "runs"), ("cv", "runs_cv")):
                for meth, m in results["methods"].items():
                    for s, e in enumerate(m[key][t["run"]]):
                        r[f"t_warn_{proto}_{meth}" + (f"_s{s}" if meth != "time" else "")] = e["t_warn"][j]
            ep_rows.append(r)
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ep_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ep_rows)

    with gzip.open(out / "step_scores.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        cols = sorted({c for v in step_cols.values() for c in v}, key=lambda c: (c != "time", c))
        fh.write("run,episode,step," + ",".join(cols) + "\n")
        for (run, ep), v in step_cols.items():
            T = len(v["time"])
            for s in range(T):
                fh.write(f"{run},{ep},{s}," + ",".join(f"{v[c][s]:.4f}" for c in cols) + "\n")

    slim = copy.deepcopy(results)
    for m in slim["methods"].values():
        for key in ("runs", "runs_cv"):
            for evs in m[key].values():
                for e in evs:
                    e.pop("t_warn", None)
        for e in m["evta0_eval"]:
            e.pop("t_warn", None)
    (out / "metrics.json").write_text(json.dumps(slim, indent=1, default=float) + "\n")

    # summary.md
    lines = [f"eVTA0 训练 {results['evta0']['train']} 条（{results['evta0']['train_failures']} 失败），验证 "
             f"{results['evta0']['eval']} 条（{results['evta0']['eval_failures']} 失败），{len(results['evta0']['tasks'])} 个任务；"
             f"选 epoch：{results['config']['select']}；输入：{','.join(results['config']['inputs'])}", ""]
    head = ("| 阈值 | 方法 | 测试组 | AUROC | AUROC 第20–80步平均 | 准确率 | 精确率 | 召回率 | 误报率 | Δt 中位数（步） "
            "| Δt>0 比例 | 报警时刻中位数 | " + " | ".join(f"AUROC@{t}" for t in AUROC_STEPS) + " |")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    f = lambda r, k: (f"{r[k]:.2f}" + (f"±{r[k + '_sd']:.2f}" if r["seeds"] > 1 else "")) if not math.isnan(r[k]) else "–"
    for r in rows:
        lines.append(f"| {r['threshold']} | {r['method']} | {r['run'].replace('smolvla_batch_', '')} "
                     f"({r['n_fail']}/{r['n']} 失败) | {f(r, 'auroc')} | {f(r, 'auroc_early')} | {f(r, 'accuracy')} "
                     f"| {f(r, 'precision')} | {f(r, 'recall')} | {f(r, 'fpr')} | {f(r, 'lead_median')} "
                     f"| {f(r, 'lead_frac_before_fail')} | {f(r, 't_warn_median_failures')} | "
                     + " | ".join(f"{r[f'auroc@{t}']:.2f}" for t in AUROC_STEPS) + " |")
    tm = results.get("timing", {})
    lines.append("")
    lines.append("阈值 eVTA0 = 在 eVTA0 验证集上选（不用 SmolVLA 的任何数据）；CV = 在同一组 SmolVLA 里用另一半 episode（奇偶编号）"
                 "的成功轨迹选。两种都要求选阈值用的成功轨迹里报警的不超过 10%。AUROC 与阈值无关，两种协议下相同。")
    lines.append("")
    lines.append("每步推理时间（" + str(tm.get("device", "")) + "，中位数）：" + "，".join(
        f"{k} {v:.2f} ms" for k, v in tm.items() if k.endswith("_ms")))
    ev_lines = []
    for meth, m in results["methods"].items():
        e = m["evta0_eval"]
        ev_lines.append(f"{meth}: AUROC {mean_std([x['auroc'] for x in e])[0]:.3f}，第20–80步平均 "
                        f"{mean_std([np.mean([x['auroc_at_step'][t] for t in EARLY_STEPS]) for x in e])[0]:.3f}，"
                        f"召回 {mean_std([x['recall'] for x in e])[0]:.2f}，误报 {mean_std([x['fpr'] for x in e])[0]:.2f}")
    lines += ["", "验证集（eVTA0 eval split）：" + "；".join(ev_lines)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    try:
        plots(out, results, tests, step_cols)
    except ImportError as e:
        print("no plots:", e)


def plots(out: Path, results: dict, tests: list[dict], step_cols: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meths = list(results["methods"])
    fig, axes = plt.subplots(1, len(tests), figsize=(4 * len(tests), 3.2), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], tests):
        for meth in meths:
            evs = results["methods"][meth]["runs"][t["run"]]
            ax.plot(AUROC_STEPS, [np.mean([e["auroc_at_step"][s] for e in evs]) for s in AUROC_STEPS], marker="o",
                    label=meth)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(t["run"].replace("smolvla_batch_", ""), fontsize=9)
        ax.set_xlabel("step t")
    axes[0][0].set_ylabel("AUROC of max p up to t")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "auroc_vs_step.png", dpi=130)
    plt.close(fig)

    singles = [t for t in tests if t["run"] != "all_runs"]
    fig, axes = plt.subplots(1, len(singles), figsize=(4 * len(singles), 3.2), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], singles):
        for k, meth in enumerate(meths):
            col = "time" if meth == "time" else f"{meth}_s0"
            for succ, ls in ((True, "--"), (False, "-")):
                cs = [step_cols[(t["run"], i["episode"])][col] for i in t["info"] if i["success"] == succ]
                if not cs:
                    continue
                T = max(len(c) for c in cs)
                mean = [np.mean([c[s] for c in cs if len(c) > s]) for s in range(T)]
                ax.plot(mean, ls=ls, color=f"C{k}", label=f"{meth} {'success' if succ else 'failure'}")
        ax.set_title(t["run"].replace("smolvla_batch_", ""), fontsize=9)
        ax.set_xlabel("step t")
    axes[0][0].set_ylabel("mean p_t (seed 0)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "risk_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (proto, key) in zip(axes, (("tau from eVTA0 eval", "runs"), ("tau by 2-fold CV in each run", "runs_cv"))):
        pooled, n_det = [], []
        for meth in meths:
            dts = []
            for t in singles:
                e = results["methods"][meth][key][t["run"]][0]          # seed 0
                tw = np.array(e["t_warn"])
                tf = np.array([i["t_fail"] for i in t["info"]])
                fail = np.array([not i["success"] for i in t["info"]])
                det = fail & (tw >= 0)
                dts.append(tf[det] - tw[det])
            x = np.concatenate(dts)
            n_det.append(len(x))
            pooled.append(x if len(x) else np.array([np.nan]))
        ax.boxplot(pooled)
        ax.set_xticks(range(1, len(meths) + 1), [f"{m}\n(n={n})" for m, n in zip(meths, n_det)])
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"detected failures, runs pooled, seed 0; {proto}", fontsize=9)
    axes[0].set_ylabel("lead time t_fail - t_warn (steps)")
    fig.tight_layout()
    fig.savefig(out / "lead_time.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
