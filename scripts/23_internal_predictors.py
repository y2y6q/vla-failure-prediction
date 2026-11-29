"""New direction (11-29), step 2: failure predictors on SmolVLA's own internal features vs on CNN features vs
training-free signals, all trained and tested on SmolVLA's own rollouts with 5-fold cross-validation by scene.

Hypothesis (SAFE, Gu et al., arXiv 2506.09937): the frozen VLA's own internal features separate rollouts that will
fail from rollouts that will succeed better than generic image features (frozen ResNet-18 of both cameras + 8-d
state, the Exp 1 input) do, with the same small heads on top. Training-free alternative (Diff-DAgger, Lee, Kang,
Kuo, arXiv 2410.14868): SmolVLA's own flow-matching loss on the chunk it just generated rises out of distribution.

Data. Every episode of the full undisturbed runs that 22_vla_internal_signals.py processed (default / A / B / C / D,
three seeds each, 50 episodes per run), plus the 3 cm disturbance runs, which are only ever test data. All runs share
the 50 LIBERO initial scenes (episode k starts from scene k), so episodes of one scene are not independent: the folds
split by scene. Scenes are put in a fixed random order (numpy default_rng(0).permutation(50)) and cut into 5 folds
of 10. For test fold f, fold (f + 1) % 5 is the validation fold (epoch choice and threshold) and the other three
train. Each episode is therefore scored, per seed, by exactly one model that never saw its scene, and a disturbed
episode by the model whose test fold holds its scene.

Inputs per step (both z-scored with the training folds' mean / std):
  internal  SmolVLA's action-expert last hidden state, the input of action_out_proj (22's feat_meanH: mean over
            the 50 chunk positions), aggregated over the 10 Euler steps by --internal-agg (default mean) -> 720-d
  cnn       11's ResNet-18 front + wrist features and the state -> 1032-d (the same numbers Exp 1 used)

Methods (the risk p_t at step t uses only steps <= t):
  time        t / 280, a reference (failures run to the 280-step limit, successes stop early)
  fm          22's flow-matching loss of the regenerated chunk, mean over its 8 (noise, time) draws  [Diff-DAgger]
  fm_k5       min of fm over the last 5 steps, i.e. an alarm needs 5 steps in a row above tau  [Diff-DAgger's K]
  maha        Mahalanobis distance of the internal feature to the training folds' successful steps (whitened
              PCA, 64 components); uses no failure labels  [one of SAFE's baselines]
  <feat>_mlp       Exp 1's MLP (one step at a time), BCE on every step
  <feat>_safe      SAFE-MLP: the same MLP g, score s_t = sum_{tau<=t} sigmoid(g(x_tau)), loss
                   y * sum_t (t - s_t) + (1 - y) * sum_t s_t (SAFE Sec. 4.2), divided by T(T+1)/2 per episode
                   (our choice, so that the 280-step failures do not outweigh the shorter successes)
  <feat>_gru       Exp 1's GRU head (causal), BCE on every step  [SAFE-LSTM analogue]
  <feat>_tf        causal Transformer (2 layers, 4 heads, width 128, learned positions), BCE on every step
  for <feat> in internal (int_) and cnn (cnn_). Learned heads: class-balanced loss as in Exp 1, AdamW, epoch chosen
  on the validation fold by the mean AUROC at steps 20 / 40 / 60 / 80 (Exp 1's "early" rule), --seeds seeds.

Threshold (the same rule for every method): tau = the value that at most 10% of the validation fold's successful
episodes exceed (max over the episode); alarm at the first step with p_t > tau.

Metrics on all test episodes pooled (and per group, and on the disturbed runs): AUROC of max_t p_t and of
max_{s<=t} p_s at fixed steps (12's evaluate), recall / false-alarm rate at tau, lead time to the failure moment
from 08's failure_types.csv; a 95% interval for the AUROCs from a bootstrap over scenes (all episodes of a scene
are drawn together); paired differences between pre-chosen pairs of methods with the same scene bootstrap, pooled
over seeds.

    python scripts/23_internal_predictors.py --internal /scratch/$USER/vla_internal \
        --cnn /scratch/$USER/vla_features /scratch/$USER/vla_features_a40 /scratch/$USER/vla_features_a40_disturb \
              /scratch/$USER/vla_features_riskD /scratch/$USER/vla_features_sig8 \
        --out outputs/exp3_internal --scores /scratch/$USER/vla_exp3_scores
Writes metrics.json, summary.md and episodes.csv to --out; every risk curve to --scores/curves.npz.
With --save-models DIR (D', docs/plan_2026-11-29_dprime.md) it also saves every (fold, seed) MLP head with its z-score
mean / std, for 07a's online risk; e.g. --methods int_mlp --save-models /scratch/$USER/vla_exp3_models with another
--out / --scores, then compare the curves with the full run's (the seeds, folds and data are the same).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("p12", REPO / "scripts" / "12_train_predictors.py")
p12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p12)

MAX_STEPS = p12.MAX_STEPS
EARLY = p12.EARLY_STEPS
N_SCENES, N_FOLDS = 50, 5
GROUP_OF_NAS = {50: "default", 5: "A", 10: "B", 20: "C"}
HEADS = ["mlp", "safe", "gru", "tf"]
PAIRS = [("int_mlp", "cnn_mlp"), ("int_safe", "cnn_safe"), ("int_gru", "cnn_gru"), ("int_tf", "cnn_tf"),
         ("int_safe", "fm"), ("int_mlp", "fm"), ("fm", "time"), ("maha", "fm")]


# ----------------------------------------------------------------------------------------------- data
def group_of(run: str, nas) -> str:
    if "riskD" in run:
        return "D"
    return GROUP_OF_NAS[int(nas)]


def agg_internal(f: np.ndarray, how: str) -> np.ndarray:
    """f: (T, num_steps, width) -> (T, d)."""
    if how == "mean":
        return f.mean(1)
    if how == "last":
        return f[:, -1]
    if how == "first":
        return f[:, 0]
    if how == "firstlast":
        return np.concatenate([f[:, 0], f[:, -1]], axis=1)
    raise SystemExit(f"unknown --internal-agg {how}")


def find_cnn(run: str, dirs: list[Path]) -> Path:
    for d in dirs:
        p = d / f"smolvla_{run}.npz"
        if p.exists():
            return p
    raise SystemExit(f"no CNN features (11) for {run} in {[str(d) for d in dirs]}")


def load_run(run_dir: Path, cnn_dirs: list[Path], how: str) -> list[dict]:
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    if meta.get("stride", 1) != 1:
        raise SystemExit(f"{run_dir.name}: 22 ran with stride {meta['stride']}; this script needs every step")
    run, src = run_dir.name, Path(meta["run"])
    grp = group_of(run, meta["policy_n_action_steps"])
    ft_path = src / "failure_types.csv"
    ft = {int(r["episode"]): r for r in csv.DictReader(open(ft_path, encoding="utf-8"))} if ft_path.exists() else None
    with np.load(find_cnn(run, cnn_dirs)) as z:      # read each array once (NpzFile re-reads on every access)
        c = {k: z[k] for k in ("feats", "state", "start", "length", "success", "name")}
    names = [str(x) for x in c["name"]]
    eps = []
    for f in sorted(run_dir.glob("episode_*.npz")):
        z = np.load(f)
        ep = int(f.stem.split("_")[1])
        T = int(z["n_frames"])
        if not np.array_equal(z["steps"], np.arange(T)):
            raise SystemExit(f"{run} episode {ep}: steps are not 0..T-1")
        i = names.index(f"episode_{ep:03d}")
        s, n = int(c["start"][i]), int(c["length"][i])
        success = bool(z["success"])
        if n != T or bool(c["success"][i]) != success:
            raise SystemExit(f"{run} episode {ep}: CNN features have {n} steps / success {bool(c['success'][i])}, "
                             f"22 has {T} / {success}")
        cnn = np.concatenate([c["feats"][s:s + n, 0].astype(np.float32), c["feats"][s:s + n, 1].astype(np.float32),
                              c["state"][s:s + n].astype(np.float32)], axis=1)
        row = None if success or ft is None else ft.get(ep)
        tf, src_tf = p12.t_fail_for(row, T) if (success or row is not None) else (T, "no failure_types.csv row")
        eps.append({"run": run, "group": grp, "episode": ep, "scene": int(z["scene"]), "T": T, "success": success,
                    "label": int(not success), "category": "" if success or row is None else row["final_category"],
                    "t_fail": int(tf), "t_fail_source": src_tf, "disturbed": "disturb" in run,
                    "int": agg_internal(z["feat_meanH"].astype(np.float32), how), "fm": z["fm_draw"].mean(1),
                    "cnn": cnn})
    if len(eps) != 50:
        print(f"[warn] {run}: {len(eps)} episodes", flush=True)
    return eps


# ----------------------------------------------------------------------------------------------- models
class TFHead(nn.Module):
    """Causal Transformer: p_t depends on steps 0..t (padding at the end does not change earlier outputs)."""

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


def build(head: str, d_in: int) -> nn.Module:
    return {"mlp": p12.MLP, "safe": p12.MLP, "gru": p12.GRUHead, "tf": TFHead}[head](d_in)


@torch.no_grad()
def predict(model: nn.Module, xs: list[np.ndarray], device, cumulative: bool, bs: int = 64) -> list[np.ndarray]:
    model.eval()
    out = []
    for i in range(0, len(xs), bs):
        chunk = xs[i:i + bs]
        x, _ = p12.to_padded(chunk, device)
        p = torch.sigmoid(model(x))
        if cumulative:              # padding is at the end, so it never enters an earlier cumulative sum
            p = torch.cumsum(p, dim=1)
        p = p.cpu().numpy()
        out += [p[j, :len(c)] for j, c in enumerate(chunk)]
    return out


def train_head(head: str, xs_tr, ys_tr, xs_va, ys_va, d_in: int, seed: int, device, epochs: int, bs: int,
               lr: float) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(head, d_in).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n_pos = sum(ys_tr)
    cls_w = {1: len(ys_tr) / (2 * n_pos), 0: len(ys_tr) / (2 * (len(ys_tr) - n_pos))}
    rng = np.random.default_rng(seed)
    best = {"score": -1.0, "epoch": -1, "state": None}
    hist = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xs_tr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            x, m = p12.to_padded([xs_tr[j] for j in idx], device)
            y = torch.tensor([float(ys_tr[j]) for j in idx], device=device)[:, None]
            L = torch.tensor([float(len(xs_tr[j])) for j in idx], device=device)[:, None]
            w = torch.tensor([cls_w[int(ys_tr[j])] for j in idx], device=device)[:, None]
            logits = model(x)
            mf = m.float()
            if head == "safe":
                s = torch.cumsum(torch.sigmoid(logits) * mf, dim=1)
                t = torch.arange(1, x.shape[1] + 1, device=device, dtype=torch.float32)[None]
                per = (y * (t - s) + (1 - y) * s) * mf / (L * (L + 1) / 2)
            else:
                per = nn.functional.binary_cross_entropy_with_logits(logits, y.expand_as(logits),
                                                                     reduction="none") * mf / L
            loss = (per * w).sum() / len(idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        curves = predict(model, xs_va, device, head == "safe")
        sc = p12.selection_score(curves, np.array(ys_va), "early")
        hist.append({"epoch": ep, "train_loss": round(tot / len(xs_tr), 5), "val_early_auroc": round(sc, 4)})
        if sc > best["score"] + 1e-9:
            best = {"score": sc, "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "val_early_auroc": best["score"], "history": hist}


class Maha:
    """Whitened-PCA Mahalanobis distance to a set of successful steps."""

    def __init__(self, X: np.ndarray, k: int = 64, max_rows: int = 40000, seed: int = 0):
        rng = np.random.default_rng(seed)
        if len(X) > max_rows:
            X = X[rng.choice(len(X), max_rows, replace=False)]
        self.mu = X.mean(0)
        _, S, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.W = Vt[:k]
        self.var = (S[:k] ** 2) / (len(X) - 1) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) @ self.W.T
        return np.sqrt((z * z / self.var).sum(1))


# ----------------------------------------------------------------------------------------------- metrics
def scene_boot_auroc(score_sets: list[np.ndarray], labels: np.ndarray, scenes: np.ndarray, n: int = 1000,
                     seed: int = 0) -> list[np.ndarray]:
    """For each score array, n AUROCs on scene-bootstrap resamples (the same resamples for all arrays)."""
    rng = np.random.default_rng(seed)
    by_scene = {s: np.flatnonzero(scenes == s) for s in np.unique(scenes)}
    keys = np.array(sorted(by_scene))
    out = [[] for _ in score_sets]
    for _ in range(n):
        idx = np.concatenate([by_scene[s] for s in rng.choice(keys, len(keys), replace=True)])
        for k, sc in enumerate(score_sets):
            out[k].append(p12.auroc(sc[idx], labels[idx]))
    return [np.array(o) for o in out]


def early_scores(curves: list[np.ndarray]) -> np.ndarray:
    """(n_episodes, 4): max_{s<=t} p_s at t = 20, 40, 60, 80 (an episode that already ended keeps its last value).
    The "early AUROC" is the mean of the four per-step AUROCs."""
    return np.stack([np.array([c[:t].max() for c in curves]) for t in EARLY], axis=1)


def summarize(curves: list[np.ndarray], eps: list[dict], taus: np.ndarray) -> dict:
    lab = np.array([e["label"] for e in eps])
    r = p12.evaluate(curves, lab, taus, np.array([e["t_fail"] for e in eps]), boot=False)
    r.pop("t_warn", None)
    r["auroc_early"] = float(np.mean([r["auroc_at_step"][t] for t in EARLY]))
    return r


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--internal", type=Path, required=True, help="22's --out")
    ap.add_argument("--cnn", type=Path, nargs="+", required=True, help="11's --out folders (searched in order)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", help="only these run folders of --internal (default: all)")
    ap.add_argument("--internal-agg", default="mean", choices=["mean", "last", "first", "firstlast"])
    ap.add_argument("--methods", default="time,fm,fm_k5,maha," + ",".join(f"{f}_{h}" for f in ("int", "cnn")
                                                                         for h in HEADS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--save-models", type=Path, default=None,
                    help="also save every (fold, seed) MLP head (int_mlp / cnn_mlp) with its z-score stats, for 07a's "
                         "online risk (D', docs/plan_2026-11-29_dprime.md): <dir>/<method>_fold{f}_seed{s}.pt and "
                         "<dir>/index.json")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    a.scores.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = a.methods.split(",")
    t0 = time.time()

    run_dirs = sorted(d for d in a.internal.iterdir() if (d / "run_meta.json").exists())
    if a.runs:
        run_dirs = [d for d in run_dirs if d.name in set(a.runs)]
    eps = [e for d in run_dirs for e in load_run(d, a.cnn, a.internal_agg)]
    main_eps = [e for e in eps if not e["disturbed"]]
    dist_eps = [e for e in eps if e["disturbed"]]
    perm = np.random.default_rng(0).permutation(N_SCENES)
    fold_of = {int(s): i // (N_SCENES // N_FOLDS) for i, s in enumerate(perm)}
    for e in eps:
        e["fold"] = fold_of[e["scene"]]
    saved = []
    if a.save_models:
        a.save_models.mkdir(parents=True, exist_ok=True)
    print(f"[data] {len(run_dirs)} runs, {len(main_eps)} undisturbed episodes ({sum(e['label'] for e in main_eps)} "
          f"failures), {len(dist_eps)} disturbed ({sum(e['label'] for e in dist_eps)} failures); "
          f"internal {main_eps[0]['int'].shape[1]}-d ({a.internal_agg}), cnn {main_eps[0]['cnn'].shape[1]}-d; "
          f"{time.time() - t0:.0f}s", flush=True)

    allx = main_eps + dist_eps            # curves are stored in this order
    n_seeds_of = {m: (a.seeds if m.split("_")[-1] in HEADS and m.split("_")[0] in ("int", "cnn") else 1)
                  for m in methods}
    curves = {m: [[None] * len(allx) for _ in range(n_seeds_of[m])] for m in methods}
    taus = {m: [np.full(len(allx), np.nan) for _ in range(n_seeds_of[m])] for m in methods}
    train_log = []
    for f in range(N_FOLDS):
        v = (f + 1) % N_FOLDS
        tr = [e for e in main_eps if e["fold"] not in (f, v)]
        va = [e for e in main_eps if e["fold"] == v]
        te_idx = [i for i, e in enumerate(allx) if e["fold"] == f]
        te = [allx[i] for i in te_idx]
        ys_tr, ys_va = [e["label"] for e in tr], [e["label"] for e in va]
        norms = {k: p12.Normalizer(np.concatenate([e[k] for e in tr])) for k in ("int", "cnn")}
        print(f"[fold {f}] train {len(tr)} ({sum(ys_tr)} fail), val {len(va)} (fold {v}), test {len(te)}",
              flush=True)

        def put(m, s, cv, ct):
            tau = p12.choose_tau(np.array([c.max() for c, e in zip(cv, va) if not e["label"]]))
            for i, c in zip(te_idx, ct):
                curves[m][s][i] = c.astype(np.float32)
                taus[m][s][i] = tau

        for m in methods:
            if m == "time":
                put(m, 0, [np.arange(e["T"]) / MAX_STEPS for e in va], [np.arange(e["T"]) / MAX_STEPS for e in te])
            elif m == "fm":
                put(m, 0, [e["fm"] for e in va], [e["fm"] for e in te])
            elif m == "fm_k5":
                def k5(x):
                    return np.array([x[max(0, t - 4):t + 1].min() for t in range(len(x))])
                put(m, 0, [k5(e["fm"]) for e in va], [k5(e["fm"]) for e in te])
            elif m == "maha":
                mh = Maha(np.concatenate([norms["int"](e["int"]) for e in tr if not e["label"]]))
                put(m, 0, [mh(norms["int"](e["int"])) for e in va], [mh(norms["int"](e["int"])) for e in te])
            else:
                feat, head = m.split("_", 1)
                key = "int" if feat == "int" else "cnn"
                nm = norms[key]
                xs_tr = [nm(e[key]).astype(np.float32) for e in tr]
                xs_va = [nm(e[key]).astype(np.float32) for e in va]
                xs_te = [nm(e[key]).astype(np.float32) for e in te]
                for s in range(a.seeds):
                    t1 = time.time()
                    model, h = train_head(head, xs_tr, ys_tr, xs_va, ys_va, xs_tr[0].shape[1], 1000 * f + s,
                                          device, a.epochs, a.batch, a.lr)
                    put(m, s, predict(model, xs_va, device, head == "safe"),
                        predict(model, xs_te, device, head == "safe"))
                    if a.save_models and head == "mlp":
                        p = a.save_models / f"{m}_fold{f}_seed{s}.pt"
                        torch.save({"kind": "mlp", "method": m, "feature": key,
                                    "internal_agg": a.internal_agg if key == "int" else None,
                                    "d_in": int(xs_tr[0].shape[1]), "fold": f, "val_fold": v, "seed": s,
                                    "train_seed": 1000 * f + s, "best_epoch": h["best_epoch"],
                                    "val_early_auroc": h["val_early_auroc"],
                                    "val_tau": float(taus[m][s][te_idx[0]]) if te_idx else None,
                                    "state_dict": {k: t.detach().cpu() for k, t in model.state_dict().items()},
                                    "norm_mean": nm.mean.astype(np.float32), "norm_std": nm.std.astype(np.float32),
                                    "test_scenes": sorted({e["scene"] for e in te})}, p)
                        saved.append(p.name)
                    train_log.append({"method": m, "fold": f, "seed": s, "best_epoch": h["best_epoch"],
                                      "val_early_auroc": h["val_early_auroc"], "train_s": round(time.time() - t1, 1),
                                      "history": h["history"]})
                    print(f"[fold {f}] {m} seed {s}: epoch {h['best_epoch']}, val early AUROC "
                          f"{h['val_early_auroc']:.3f}, {time.time() - t1:.0f}s", flush=True)

    if a.save_models:
        (a.save_models / "index.json").write_text(json.dumps({
            "models": saved, "fold_of_scene": {str(k): v for k, v in sorted(fold_of.items())},
            "fold_rule": "numpy default_rng(0).permutation(50), cut into 5 folds of 10; test fold f, validation "
                         "fold (f + 1) % 5, the other three train",
            "internal_agg": a.internal_agg, "runs": [d.name for d in run_dirs], "seeds": a.seeds,
            "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "torch": torch.__version__, "device": str(device)},
            indent=1) + "\n", encoding="utf-8")
        print(f"[save] {len(saved)} models -> {a.save_models}", flush=True)

    # ---------------------------------------------------------------- metrics
    n_main = len(main_eps)
    subsets = {"all": list(range(n_main))}
    for g in ("default", "A", "B", "C", "D"):
        subsets[f"group_{g}"] = [i for i in range(n_main) if allx[i]["group"] == g]
    if dist_eps:
        subsets["disturbed_all"] = list(range(n_main, len(allx)))
    lab_all = np.array([e["label"] for e in allx])
    scn_all = np.array([e["scene"] for e in allx])
    res = {"config": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                      "cnn": [str(p) for p in a.cnn], "device": str(device), "torch": torch.__version__,
                      "fold_of_scene": {str(k): v for k, v in sorted(fold_of.items())}, "early_steps": EARLY,
                      "auroc_steps": p12.AUROC_STEPS, "target_fpr": p12.TARGET_FPR},
           "data": {"runs": [d.name for d in run_dirs], "undisturbed": n_main,
                    "undisturbed_failures": int(lab_all[:n_main].sum()), "disturbed": len(dist_eps),
                    "disturbed_failures": int(lab_all[n_main:].sum())},
           "methods": {}, "pairs": {}, "train_log": train_log}
    for m in methods:
        res["methods"][m] = {}
        for name, idx in subsets.items():
            if not idx or lab_all[idx].min() == lab_all[idx].max():
                continue
            per_seed = [summarize([curves[m][s][i] for i in idx], [allx[i] for i in idx], taus[m][s][idx])
                        for s in range(n_seeds_of[m])]
            entry = {"seeds": per_seed}
            for k in ("auroc", "auroc_early", "recall", "fpr", "lead_median"):
                vals = [p.get(k) for p in per_seed]
                entry[k] = p12.mean_std([x for x in vals if x is not None])
            for t in p12.AUROC_STEPS:
                entry[f"auroc@{t}"] = p12.mean_std([p["auroc_at_step"][t] for p in per_seed])
            # scene bootstrap of the final and the early AUROC (seed 0)
            fin = np.array([curves[m][0][i].max() for i in idx])
            ear = early_scores([curves[m][0][i] for i in idx])
            bs = scene_boot_auroc([fin] + [ear[:, k] for k in range(len(EARLY))], lab_all[idx], scn_all[idx], a.boot)
            entry["auroc_ci95_scene_seed0"] = [float(np.nanpercentile(bs[0], 2.5)), float(np.nanpercentile(bs[0], 97.5))]
            e_b = np.nanmean(np.stack(bs[1:]), axis=0)
            entry["auroc_early_ci95_scene_seed0"] = [float(np.nanpercentile(e_b, 2.5)),
                                                     float(np.nanpercentile(e_b, 97.5))]
            res["methods"][m][name] = entry
        print(f"[{m}] " + "; ".join(f"{k}: AUROC {v['auroc'][0]:.3f} early {v['auroc_early'][0]:.3f} "
                                    f"rec/fpr {v['recall'][0]:.2f}/{v['fpr'][0]:.2f}"
                                    for k, v in res["methods"][m].items() if k in ("all", "disturbed_all")),
              flush=True)

    # paired differences, scene bootstrap, pooled over the seeds the two methods share
    for name in [k for k in ("all", "disturbed_all") if k in subsets]:
        idx = subsets[name]
        for x, y in PAIRS:
            if x not in methods or y not in methods:
                continue
            d_fin, d_ear, point_fin, point_ear = [], [], [], []
            for s in range(max(n_seeds_of[x], n_seeds_of[y])):
                sx, sy = min(s, n_seeds_of[x] - 1), min(s, n_seeds_of[y] - 1)
                fx = np.array([curves[x][sx][i].max() for i in idx])
                fy = np.array([curves[y][sy][i].max() for i in idx])
                ex, ey = early_scores([curves[x][sx][i] for i in idx]), early_scores([curves[y][sy][i] for i in idx])
                bs = scene_boot_auroc([fx, fy] + [ex[:, k] for k in range(len(EARLY))] +
                                      [ey[:, k] for k in range(len(EARLY))], lab_all[idx], scn_all[idx], a.boot,
                                      seed=s)
                d_fin.append(bs[0] - bs[1])
                ne = len(EARLY)
                d_ear.append(np.nanmean(np.stack(bs[2:2 + ne]), 0) - np.nanmean(np.stack(bs[2 + ne:]), 0))
                lab = lab_all[idx]
                point_fin.append(p12.auroc(fx, lab) - p12.auroc(fy, lab))
                point_ear.append(np.mean([p12.auroc(ex[:, k], lab) for k in range(ne)]) -
                                 np.mean([p12.auroc(ey[:, k], lab) for k in range(ne)]))
            d_fin, d_ear = np.concatenate(d_fin), np.concatenate(d_ear)
            res["pairs"][f"{name}: {x} - {y}"] = {
                "auroc_diff": float(np.mean(point_fin)),
                "auroc_diff_ci95": [float(np.nanpercentile(d_fin, 2.5)), float(np.nanpercentile(d_fin, 97.5))],
                "auroc_early_diff": float(np.mean(point_ear)),
                "auroc_early_diff_ci95": [float(np.nanpercentile(d_ear, 2.5)), float(np.nanpercentile(d_ear, 97.5))]}

    res["elapsed_s"] = round(time.time() - t0)
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with open(a.out / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "group", "episode", "scene", "fold", "disturbed", "success", "category", "T", "t_fail",
                    "t_fail_source"] + [f"{m}_max_s0" for m in methods] + [f"{m}_tau_s0" for m in methods])
        for i, e in enumerate(allx):
            w.writerow([e["run"], e["group"], e["episode"], e["scene"], e["fold"], e["disturbed"], e["success"],
                        e["category"], e["T"], e["t_fail"], e["t_fail_source"]] +
                       [f"{curves[m][0][i].max():.5g}" for m in methods] + [f"{taus[m][0][i]:.5g}" for m in methods])
    # every curve, concatenated in the order of episodes.csv (lengths = column T)
    np.savez_compressed(a.scores / "curves.npz", lengths=np.array([e["T"] for e in allx]),
                        **{f"{m}_s{s}": np.concatenate(curves[m][s]) for m in methods for s in range(n_seeds_of[m])},
                        **{f"{m}_s{s}_tau": taus[m][s] for m in methods for s in range(n_seeds_of[m])})

    lines = ["# 实验 3：SmolVLA 内部特征 vs CNN 特征 vs 无需训练的信号（按场景 5 折交叉验证）", "",
             f"数据：{res['data']['undisturbed']} 条无扰动 episode（{res['data']['undisturbed_failures']} 条失败），"
             f"{res['data']['disturbed']} 条 3 cm 扰动 episode（{res['data']['disturbed_failures']} 条失败，只做测试）。"
             f"内部特征聚合：{a.internal_agg}；学习型方法 {a.seeds} 个种子（均值 ± 标准差）。", "",
             "| 方法 | 子集 | AUROC | AUROC 场景区间 | 第20–80步 AUROC | 早期场景区间 | 召回 | 误报 | 提前量中位数 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        for name, v in res["methods"][m].items():
            if name not in ("all", "disturbed_all"):
                continue
            lead = "–" if math.isnan(v["lead_median"][0]) else f"{v['lead_median'][0]:.0f}"
            lines.append(f"| {m} | {name} | {v['auroc'][0]:.3f} ± {v['auroc'][1]:.3f} | "
                         f"{v['auroc_ci95_scene_seed0'][0]:.2f}–{v['auroc_ci95_scene_seed0'][1]:.2f} | "
                         f"{v['auroc_early'][0]:.3f} ± {v['auroc_early'][1]:.3f} | "
                         f"{v['auroc_early_ci95_scene_seed0'][0]:.2f}–{v['auroc_early_ci95_scene_seed0'][1]:.2f} | "
                         f"{v['recall'][0]:.2f} | {v['fpr'][0]:.2f} | {lead} |")
    lines += ["", "## 各组（无扰动）第20–80步 AUROC", "", "| 方法 | " + " | ".join(("default", "A", "B", "C", "D")) + " |",
              "|---|" + "---|" * 5]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(
            f"{res['methods'][m][f'group_{g}']['auroc_early'][0]:.3f}" if f"group_{g}" in res["methods"][m] else "–"
            for g in ("default", "A", "B", "C", "D")) + " |")
    lines += ["", "## 配对差（场景自助法 95% 区间，合并种子）", "", "| 比较 | AUROC 差 | 区间 | 第20–80步差 | 区间 |",
              "|---|---|---|---|---|"]
    for k, v in res["pairs"].items():
        lines.append(f"| {k} | {v['auroc_diff']:+.3f} | {v['auroc_diff_ci95'][0]:+.3f}–{v['auroc_diff_ci95'][1]:+.3f} | "
                     f"{v['auroc_early_diff']:+.3f} | {v['auroc_early_diff_ci95'][0]:+.3f}–"
                     f"{v['auroc_early_diff_ci95'][1]:+.3f} |")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] {res['elapsed_s']}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
