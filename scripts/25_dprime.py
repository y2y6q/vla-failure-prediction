"""D' (docs/plan_2026-11-29_dprime.md): group D's risk-adaptive replanning, with the risk taken from SmolVLA's own
internal features (07a risk config "kind": "internal_mlp") instead of Exp 1's CNN-feature MLP.

Risk at step t of episode k: the online shadow pass (07a VLA_INTERNAL_SHADOW, raw frames) gives feat_meanH (10 Euler
steps x 720, stored as float16); its mean over the Euler steps, z-scored with the training folds' stats, goes through
23's int_mlp heads (--save-models) of the cross-validation fold whose test scenes hold scene k (episode k starts
from LIBERO initial state k), and the risk is the mean of their sigmoids. So the heads that score scene k never saw
scene k. The rule is D's (15_risk_adaptive.py): n_action_steps 20; with s = actions executed since the last SmolVLA
query, the queue is cleared when s >= 5 and risk >= tau_high, or s >= 10 and risk >= tau_low.

  config     the risk config for the calibration run (07 RISK_SHADOW=1 INTERNAL_SHADOW=1; thresholds null), from
             23's --save-models folder. --smoke-zero writes tau_low = tau_high = 0 instead (every chunk is cut after
             5 steps): only to exercise the queue-clearing code in a smoke test, never for results.
  calibrate  thresholds from the calibration run(s)' online risk (risk.jsonl), the rule 15 calibrate uses:
             tau_low / tau_high = the 50th / 90th percentile over every step of the successful episodes.
  check      after a run made with such a config: (1) recompute every step's risk offline from
             internal_shadow/episode_XXX.npz with the saved heads and compare with risk.jsonl; (2) replay the rule
             from the logged risk / since_query / queued and compare with the logged interval and decision, and the
             since_query bookkeeping; (3) queries: risk.jsonl vs the shadow npz vs model_queries; (4) the share of
             steps in each risk band and the forced queries, successes and failures apart; (5) AUROC of the online
             risk on the run's own outcomes (max over the episode, and the mean over t = 20 / 40 / 60 / 80 of
             max_{s<t}), descriptive only.

    python scripts/25_dprime.py config --models /scratch/$USER/vla_exp3_models --out outputs/exp3_dprime/risk_config_shadow.json
    python scripts/25_dprime.py calibrate --online-run outputs/smolvla_batch_nas20_riskShadow_intShadow_<ts> \
        --out outputs/exp3_dprime/risk_config_dprime.json
    python scripts/25_dprime.py check --run outputs/smolvla_batch_nas20_riskD_intShadow_<ts> \
        --out outputs/exp3_dprime/check_<run>.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
EARLY = [20, 40, 60, 80]


def load_module(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r15 = load_module("r15", "15_risk_adaptive.py")


def config(a: argparse.Namespace) -> None:
    idx = json.loads((a.models / "index.json").read_text(encoding="utf-8"))
    names = sorted(n for n in idx["models"] if n.startswith("int_mlp_"))
    folds = sorted(set(idx["fold_of_scene"].values()))
    if len(names) != len(folds) * int(idx["seeds"]):
        raise SystemExit(f"{a.models}: {len(names)} int_mlp models for {len(folds)} folds x {idx['seeds']} seeds")
    if idx["internal_agg"] != "mean":
        raise SystemExit(f"{a.models}: internal_agg {idx['internal_agg']}, 07a computes the mean over Euler steps")
    cfg = {
        "kind": "internal_mlp",
        "predictor": "23's int_mlp heads (SmolVLA action-expert last hidden state, mean over the 50 chunk positions "
                     "and the 10 Euler steps, 720-d, z-scored); for scene k the heads of the fold whose test scenes "
                     "hold k, mean of the seeds' sigmoids",
        "checkpoints": [str((a.models / n).resolve().as_posix()) for n in names],
        "fold_of_scene": idx["fold_of_scene"],
        "inputs": ["internal_feat_meanH_eulermean"],
        "tau_low": 0.0 if a.smoke_zero else None, "tau_high": 0.0 if a.smoke_zero else None,
        "intervals": r15.INTERVALS,
        "n_action_steps": r15.INTERVALS["base"],
        "models_index": {k: idx[k] for k in ("runs", "seeds", "epochs", "batch", "lr", "internal_agg", "fold_rule")},
    }
    if a.smoke_zero:
        cfg["smoke_only"] = "tau_low = tau_high = 0: every chunk is cut after 5 steps; smoke test of the code only"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items() if k != "fold_of_scene"}, indent=1))


def calibrate(a: argparse.Namespace) -> None:
    success, risk, source, ckpts = r15.risk_from_shadow_runs(a.online_run)
    rc = json.loads((a.online_run[0] / "risk_config.json").read_text(encoding="utf-8"))
    if rc.get("kind") != "internal_mlp" or rc.get("smoke_only"):
        raise SystemExit(f"{a.online_run[0].name}: not a calibration run with an internal_mlp config")
    succ_steps = np.concatenate([np.array(v) for k, v in risk.items() if success[k]])
    fail_steps = np.concatenate([np.array(v) for k, v in risk.items() if not success[k]])
    tau_low, tau_high = (float(np.quantile(succ_steps, q)) for q in (a.q_low, a.q_high))
    iv = r15.INTERVALS

    def queries(curve: list[float]) -> int:     # 15 calibrate's informational count, same code
        n, s = 1, 0
        for t, p in enumerate(curve):
            if t == 0:
                continue
            s += 1
            if s >= iv["base"] or (s >= iv["high"] and p >= tau_high) or (s >= iv["low"] and p >= tau_low):
                n, s = n + 1, 0
        return n

    cfg = {**{k: v for k, v in rc.items() if k not in ("tau_low", "tau_high", "calibration")},
           "tau_low": tau_low, "tau_high": tau_high,
           "calibration": {
               "risk_input": source, "source": [str(r) for r in a.online_run],
               "runs": sorted({k[0] for k in risk}),
               "rule": f"per-step quantiles {a.q_low} / {a.q_high} of the online risk over successful episodes",
               "n_success_episodes": int(sum(success[k] for k in risk)),
               "n_failure_episodes": int(sum(not success[k] for k in risk)),
               "n_success_steps": int(len(succ_steps)),
               "share_of_failure_steps_above": {"tau_low": float((fail_steps >= tau_low).mean()),
                                                "tau_high": float((fail_steps >= tau_high).mean())},
               "share_of_success_steps_above": {"tau_low": float((succ_steps >= tau_low).mean()),
                                                "tau_high": float((succ_steps >= tau_high).mean())},
               "queries_per_episode_if_applied_to_reference_curves": {
                   "success": float(np.mean([queries(v) for k, v in risk.items() if success[k]])),
                   "failure": float(np.mean([queries(v) for k, v in risk.items() if not success[k]]))}}}
    if cfg["checkpoints"] != ckpts:
        raise SystemExit("risk_config.json checkpoints differ between the reader and the first run")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items() if k not in ("fold_of_scene", "checkpoints")}, indent=1))


def check(a: argparse.Namespace) -> None:
    import torch

    p12 = load_module("p12", "12_train_predictors.py")
    run = a.run.resolve()
    cfg = json.loads((run / "risk_config.json").read_text(encoding="utf-8"))
    if cfg.get("kind") != "internal_mlp":
        raise SystemExit(f"{run.name}: risk_config.json is not an internal_mlp config")
    fold_of = {int(k): int(v) for k, v in cfg["fold_of_scene"].items()}
    heads = {}
    for path in cfg["checkpoints"]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = p12.MLP(int(ck["d_in"]))
        m.load_state_dict(ck["state_dict"])
        heads.setdefault(int(ck["fold"]), []).append((m.eval(), ck["norm_mean"].astype(np.float32),
                                                      ck["norm_std"].astype(np.float32)))
    td = r15.task_dir_of(run)
    eps_js = {int(e["episode"]): e for e in r15.read_jsonl(td / "episodes.jsonl")}
    shadow = bool(next(iter(eps_js.values()))["risk_shadow"])
    rows = {}
    for r in r15.read_jsonl(td / "risk.jsonl"):
        rows.setdefault(int(r["episode"]), []).append(r)
    csv_rows = {int(r["episode"]): r for r in csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8"))}
    tl, th, iv, base = cfg["tau_low"], cfg["tau_high"], cfg["intervals"], int(cfg["n_action_steps"])
    res = {"run": run.name, "risk_shadow": shadow, "tau_low": tl, "tau_high": th, "episodes": []}
    curves, labels = [], []
    for ep in sorted(csv_rows):
        T, success = int(csv_rows[ep]["n_steps"]), csv_rows[ep]["success"] == "True"
        rr = rows.get(ep, [])
        e = {"episode": ep, "success": success, "n_steps": T}
        e["rows_ok"] = [r["step"] for r in rr] == list(range(T)) and all(
            r["scene"] == ep and r["fold"] == fold_of[ep] for r in rr)
        z = np.load(td / "internal_shadow" / f"episode_{ep:03d}.npz")
        x = z["feat_meanH"].astype(np.float32).mean(1)                       # (T, 720), as 07a and 23
        with torch.no_grad():
            off = np.mean([torch.sigmoid(m(torch.from_numpy((x - mu) / sd)[None]))[0].numpy()
                           for m, mu, sd in heads[fold_of[ep]]], axis=0)
        on = np.array([r["risk"] for r in rr], dtype=np.float64)
        e["risk_offline_vs_online_max_abs"] = float(np.abs(off - on).max()) if len(on) == len(off) else None
        # the rule, replayed from the logged values (risk is logged rounded to 5 decimals: boundary = within 1e-5)
        bad, boundary = [], 0
        for i, r in enumerate(rr):
            p = r["risk"]
            need = base if th is None else (iv["high"] if p >= th else iv["low"] if p >= tl else base)
            near = th is not None and min(abs(p - th), abs(p - tl)) <= 1e-5
            boundary += int(near)
            exp_clear = (not shadow) and r["queued"] > 0 and r["since_query"] >= need
            exp_since = 0 if i == 0 else (1 if rr[i - 1]["query"] else rr[i - 1]["since_query"] + 1)
            ok = (r["interval"] == need and r["cleared"] == exp_clear and r["since_query"] == exp_since and
                  r["query"] == (r["cleared"] or r["queued"] == 0))
            if not ok and not near:
                bad.append(i)
        e["rule_mismatch_steps"] = bad[:10]
        e["rule_ok"] = not bad
        e["rule_boundary_steps"] = boundary
        e["queries"] = {"risk_jsonl": int(sum(r["query"] for r in rr)), "shadow_npz": int(z["queried"].sum()),
                        "model_queries": eps_js[ep].get("model_queries"),
                        "forced": int(sum(r["cleared"] for r in rr))}
        e["queries_ok"] = (e["queries"]["risk_jsonl"] == e["queries"]["shadow_npz"] == e["queries"]["model_queries"]
                           and np.array_equal(z["queried"], np.array([r["query"] for r in rr])))
        if th is not None:
            e["band_share"] = {"high": float((on >= th).mean()), "mid": float(((on >= tl) & (on < th)).mean()),
                               "low": float((on < tl).mean())}
        e["shadow_ms_median"] = float(np.median(z["shadow_ms"]))
        res["episodes"].append(e)
        curves.append(on)
        labels.append(int(not success))
    E = res["episodes"]
    lab = np.array(labels)
    res["all_rows_ok"] = all(e["rows_ok"] for e in E)
    res["all_rule_ok"] = all(e["rule_ok"] for e in E)
    res["all_queries_ok"] = all(e["queries_ok"] for e in E)
    res["risk_offline_vs_online_max_abs"] = max(np.inf if e["risk_offline_vs_online_max_abs"] is None
                                                else e["risk_offline_vs_online_max_abs"] for e in E)
    res["successes"] = int((lab == 0).sum())

    def mean_of(key, sub):
        v = [key(e) for e in E if sub(e)]
        return round(float(np.mean(v)), 3) if v else None

    for name, sub in (("all", lambda e: True), ("success", lambda e: e["success"]),
                      ("failure", lambda e: not e["success"])):
        res[f"per_episode_{name}"] = {
            "n": sum(1 for e in E if sub(e)),
            "model_queries": mean_of(lambda e: e["queries"]["model_queries"], sub),
            "forced_queries": mean_of(lambda e: e["queries"]["forced"], sub),
            "steps": mean_of(lambda e: e["n_steps"], sub),
            **({f"band_{b}": mean_of(lambda e, b=b: e["band_share"][b], sub) for b in ("high", "mid", "low")}
               if th is not None else {})}
    if 0 < lab.sum() < len(lab):
        res["auroc_max"] = float(p12.auroc(np.array([c.max() for c in curves]), lab))
        res["auroc_early"] = float(np.mean([p12.auroc(np.array([c[:t].max() for c in curves]), lab) for t in EARLY]))
    res["shadow_ms_median_of_episodes"] = float(np.median([e["shadow_ms_median"] for e in E]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))
    for e in E:
        if not (e["rows_ok"] and e["rule_ok"] and e["queries_ok"]):
            print(f"[problem] {json.dumps(e)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--models", type=Path, required=True, help="23's --save-models folder (as seen by 07a)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--smoke-zero", action="store_true")
    k = sub.add_parser("calibrate")
    k.add_argument("--online-run", type=Path, nargs="+", required=True)
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--q-low", type=float, default=0.5)
    k.add_argument("--q-high", type=float, default=0.9)
    h = sub.add_parser("check")
    h.add_argument("--run", type=Path, required=True)
    h.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    {"config": config, "calibrate": calibrate, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
