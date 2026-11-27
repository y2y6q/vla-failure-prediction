"""team_plan 实验 2, group D: replan more often when the failure predictor says the risk is high.

Two parts:

1. `calibrate` (CPU, before any group D episode is run): write the config that 07a reads when
   VLA_RISK_CONFIG is set.
   - risk p_t = mean over the 5 seeds of the v2 MLP predictor (12_train_predictors.py, trained on eVTA0 only,
     inputs main + wrist camera ResNet-18 features + 8-d state). Averaging the seeds avoids choosing one seed on
     test data.
   - thresholds: per-step quantiles of p_t over the SUCCESSFUL episodes of the Exp 2 reference runs (baseline and
     groups A/B/C, read from 12's step_scores.csv.gz): tau_low = 50th percentile, tau_high = 90th percentile.
     No failure label and nothing from group D is used. (These runs use the same 50 initial states as group D, so
     the thresholds are calibrated on the target policy and scenes, like the CV protocol of 12.)
   - rule, checked at every step before SmolVLA's action queue is read (07a): with s = actions executed since the
     last SmolVLA query, the queue is cleared (forcing a new query) when s >= 5 and p_t >= tau_high, or s >= 10 and
     p_t >= tau_low; otherwise SmolVLA is queried again when the queue runs out after n_action_steps = 20 actions.
     So each chunk is executed for 5, 10 or 20 steps, as team_plan's group D describes, decided by the current risk.

2. `check` (after a group D run, needs 11's features of that run): compare the risk 07a computed online (from the
   raw frames, before video compression) with the risk recomputed offline from the recorded mp4, step by step.

    python scripts/15_risk_adaptive.py calibrate --pred outputs/exp1_predictors_v2 \
        --ckpt /scratch/$USER/vla_predictors_v2 --out outputs/exp2_risk_adaptive/risk_config.json
    python scripts/15_risk_adaptive.py check --config outputs/exp2_risk_adaptive/risk_config.json \
        --run outputs/smolvla_batch_nas20_riskD_<ts> --features /scratch/$USER/vla_features_riskD
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]
INTERVALS = {"high": 5, "low": 10, "base": 20}


def calibrate(a: argparse.Namespace) -> None:
    success = {}
    for r in csv.DictReader(open(a.pred / "episodes.csv", encoding="utf-8")):
        success[(r["run"], int(r["episode"]))] = r["success"] == "True"
    cols = [f"mlp_s{s}" for s in SEEDS]
    risk = {}                                   # (run, episode) -> list of ensemble p_t
    with gzip.open(a.pred / "step_scores.csv.gz", "rt", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in cols if c not in rd.fieldnames]
        if missing:
            raise SystemExit(f"step_scores.csv.gz has no columns {missing}")
        for r in rd:
            risk.setdefault((r["run"], int(r["episode"])), []).append(float(np.mean([float(r[c]) for c in cols])))
    if set(risk) != set(success):
        raise SystemExit("episodes.csv and step_scores.csv.gz list different episodes")
    succ_steps = np.concatenate([np.array(v) for k, v in risk.items() if success[k]])
    fail_steps = np.concatenate([np.array(v) for k, v in risk.items() if not success[k]])
    tau_low, tau_high = (float(np.quantile(succ_steps, q)) for q in (a.q_low, a.q_high))
    ckpts = [f"{a.ckpt.rstrip('/')}/mlp_seed{s}.pt" for s in SEEDS]      # paths on the machine that runs 07a

    # informational: what the rule would do on the reference runs' own risk curves (not a prediction of group D,
    # whose trajectories will differ once the replanning changes)
    def queries(curve: list[float]) -> int:
        n, s = 1, 0
        for t, p in enumerate(curve):
            if t == 0:
                continue
            s += 1
            if s >= INTERVALS["base"] or (s >= INTERVALS["high"] and p >= tau_high) or (s >= INTERVALS["low"] and p >= tau_low):
                n, s = n + 1, 0
        return n
    sim = {"success": float(np.mean([queries(v) for k, v in risk.items() if success[k]])),
           "failure": float(np.mean([queries(v) for k, v in risk.items() if not success[k]]))}
    cfg = {
        "predictor": "mean of the 5 v2 MLP seeds (12_train_predictors.py --select early), inputs main,wrist,state",
        "checkpoints": ckpts,
        "inputs": ["main", "wrist", "state"],
        "tau_low": tau_low, "tau_high": tau_high,
        "intervals": INTERVALS,
        "n_action_steps": INTERVALS["base"],
        "calibration": {
            "source": str(a.pred / "step_scores.csv.gz"),
            "runs": sorted({k[0] for k in risk}),
            "rule": f"per-step quantiles {a.q_low} / {a.q_high} of the ensemble risk over successful episodes",
            "n_success_episodes": int(sum(success[k] for k in risk)), "n_success_steps": int(len(succ_steps)),
            "share_of_failure_steps_above": {"tau_low": float((fail_steps >= tau_low).mean()),
                                             "tau_high": float((fail_steps >= tau_high).mean())},
            "share_of_success_steps_above": {"tau_low": float((succ_steps >= tau_low).mean()),
                                             "tau_high": float((succ_steps >= tau_high).mean())},
            "queries_per_episode_if_applied_to_reference_curves": sim,
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(cfg, indent=1))


def check(a: argparse.Namespace) -> None:
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("p12", REPO / "scripts" / "12_train_predictors.py")
    p12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p12)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    npz = next(a.features.glob(f"smolvla_{a.run.name}.npz"), None)
    if npz is None:
        raise SystemExit(f"no smolvla_{a.run.name}.npz in {a.features}; run 11 on the run first")
    d = p12.load_npz(npz)
    heads = []
    for path in cfg["checkpoints"]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = p12.MLP(ck["d_in"])
        m.load_state_dict(ck["state_dict"])
        heads.append((m.eval(), ck["norm_mean"], ck["norm_std"]))
    X = p12.make_inputs(d, cfg["inputs"])
    online = {}
    task_dir = next(iter(sorted((a.run / "recordings").glob("*_*"))))
    for line in open(task_dir / "risk.jsonl", encoding="utf-8"):
        r = json.loads(line)
        online[(int(r["episode"]), int(r["step"]))] = r
    diffs, rows, flips = [], [], 0
    for i, sl in enumerate(p12.traj_slices(d)):
        ep = int(str(d["name"][i]).split("_")[1])
        with torch.no_grad():
            off = np.mean([torch.sigmoid(m(torch.from_numpy((X[sl] - mu) / sd).float()[None]))[0].numpy()
                           for m, mu, sd in heads], axis=0)
        on = np.array([online[(ep, t)]["risk"] for t in range(len(off))])
        diffs.append(np.abs(on - off))
        band = lambda p: 2 if p >= cfg["tau_high"] else 1 if p >= cfg["tau_low"] else 0
        flips += sum(band(x) != band(y) for x, y in zip(on, off))
        rows.append({"episode": ep, "steps": len(off), "mean_abs_diff": float(np.abs(on - off).mean()),
                     "max_abs_diff": float(np.abs(on - off).max()), "corr": float(np.corrcoef(on, off)[0, 1])})
    alld = np.concatenate(diffs)
    res = {"run": a.run.name, "steps": int(len(alld)), "mean_abs_diff": float(alld.mean()),
           "p95_abs_diff": float(np.quantile(alld, 0.95)), "max_abs_diff": float(alld.max()),
           "steps_in_another_band": int(flips), "per_episode": rows}
    (a.run / "risk_online_vs_offline.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--pred", type=Path, required=True, help="output folder of 12 (episodes.csv, step_scores.csv.gz)")
    c.add_argument("--ckpt", required=True, help="checkpoint folder of the same 12 run (as seen by 07a)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--q-low", type=float, default=0.5)
    c.add_argument("--q-high", type=float, default=0.9)
    k = sub.add_parser("check")
    k.add_argument("--config", type=Path, required=True)
    k.add_argument("--run", type=Path, required=True)
    k.add_argument("--features", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    calibrate(a) if a.cmd == "calibrate" else check(a)


if __name__ == "__main__":
    main()
