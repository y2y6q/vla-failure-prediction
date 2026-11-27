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

   Thresholds from the mp4 risk (`--pred`) do not fit what 07a sees online: 07a scores the raw frames, 12 scored
   frames decoded from the recorded (lossy) mp4, and the two risks differ (check below). `--online-run` instead takes
   the thresholds from 07 runs made with RISK_SHADOW=1, where 07a computes and logs the same online risk but never
   replans because of it (the same quantiles over the successful episodes' steps).

2. `check` (after a run with RISK_CONFIG, needs 11's features of that run): compare the risk 07a computed online
   (raw frames, before video compression) with the risk recomputed offline from the recorded mp4, step by step,
   plus the correlation at lags -2..2 (alignment). With RISK_SAVE_FRAMES=1 it also recomputes the risk offline from
   the saved raw frames (should equal the online risk up to GPU rounding) and reports the pixel difference between
   raw frames and decoded mp4. It also scores the predictor on the run's own success labels with 实验 1's metrics
   (early AUROC, 2-fold CV thresholds), from the online risk and from the mp4 risk.

    python scripts/15_risk_adaptive.py calibrate --pred outputs/exp1_predictors_v2 \
        --ckpt /scratch/$USER/vla_predictors_v2 --out outputs/exp2_risk_adaptive/risk_config.json
    python scripts/15_risk_adaptive.py calibrate --online-run outputs/smolvla_batch_nas20_riskShadow_<ts> \
        --out outputs/exp2_risk_adaptive/risk_config_online.json
    python scripts/15_risk_adaptive.py check --config outputs/exp2_risk_adaptive/risk_config.json \
        --run outputs/smolvla_batch_nas20_riskD_<ts> --features /scratch/$USER/vla_features_riskD
    python scripts/15_risk_adaptive.py summarize --runs outputs/smolvla_batch_nas20_risk*_<ts> \
        --out outputs/exp2_risk_adaptive

3. `summarize`: per run, VLA queries, the queries the risk rule forced (team_plan's 额外干预次数) and the share of
   steps in each risk band, for successes and failures.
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


def task_dir_of(run: Path) -> Path:
    return next(iter(sorted((run / "recordings").glob("*_*"))))


def read_jsonl(path: Path) -> list[dict]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_log(run: Path, name: str) -> Path:
    """recordings/<task>/<name> of a run (Rivanna), or the copy committed at the top of the run folder when
    recordings/ is not there (git checkout): episodes.jsonl as is, risk.jsonl as risk.jsonl.gz."""
    if (run / "recordings").is_dir():
        return task_dir_of(run) / name
    for p in (run / name, run / f"{name}.gz"):
        if p.exists():
            return p
    raise SystemExit(f"{run.name}: no recordings/ and no {name}(.gz) at the top of the run folder")


def risk_from_pred(pred: Path) -> tuple[dict, dict, str]:
    """Ensemble risk recomputed by 12 from the recorded mp4 (step_scores.csv.gz)."""
    success = {}
    for r in csv.DictReader(open(pred / "episodes.csv", encoding="utf-8")):
        success[(r["run"], int(r["episode"]))] = r["success"] == "True"
    cols = [f"mlp_s{s}" for s in SEEDS]
    risk = {}                                   # (run, episode) -> list of ensemble p_t
    with gzip.open(pred / "step_scores.csv.gz", "rt", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in cols if c not in rd.fieldnames]
        if missing:
            raise SystemExit(f"step_scores.csv.gz has no columns {missing}")
        for r in rd:
            risk.setdefault((r["run"], int(r["episode"])), []).append(float(np.mean([float(r[c]) for c in cols])))
    if set(risk) != set(success):
        raise SystemExit("episodes.csv and step_scores.csv.gz list different episodes")
    return success, risk, "mp4-decoded frames, recomputed offline by 12 (step_scores.csv.gz)"


def risk_from_shadow_runs(runs: list[Path]) -> tuple[dict, dict, str, list[str]]:
    """Risk that 07a computed online (raw frames) in RISK_SHADOW=1 runs, which never replan because of it."""
    success, risk, ckpts = {}, {}, None
    for run in runs:
        eps = {int(e["episode"]): e for e in read_jsonl(run_log(run, "episodes.jsonl"))}
        if not eps or not all(e.get("risk_shadow") is True for e in eps.values()):
            raise SystemExit(f"{run.name}: not a RISK_SHADOW=1 run (episodes.jsonl risk_shadow)")
        rc = json.loads((run / "risk_config.json").read_text(encoding="utf-8"))
        if ckpts is not None and rc["checkpoints"] != ckpts:
            raise SystemExit(f"{run.name}: other predictor checkpoints than the first run")
        ckpts = rc["checkpoints"]
        rows = {}
        for r in read_jsonl(run_log(run, "risk.jsonl")):
            rows.setdefault(int(r["episode"]), []).append(r)
        for r in csv.DictReader(open(run / "batch_episodes.csv", encoding="utf-8")):
            ep, n = int(r["episode"]), int(r["n_steps"])
            steps = [x["step"] for x in rows.get(ep, [])]
            if steps != list(range(n)):
                raise SystemExit(f"{run.name} episode {ep}: risk.jsonl has steps {steps[:3]}... for n_steps {n}")
            success[(run.name, ep)] = r["success"] == "True"
            risk[(run.name, ep)] = [float(x["risk"]) for x in rows[ep]]
    return success, risk, "raw frames, computed online by 07a in RISK_SHADOW=1 runs (risk.jsonl)", ckpts


def calibrate(a: argparse.Namespace) -> None:
    if (a.pred is None) == (not a.online_run):
        raise SystemExit("give either --pred (mp4 risk from 12) or --online-run (RISK_SHADOW=1 runs)")
    if a.pred is not None:
        if not a.ckpt:
            raise SystemExit("--pred needs --ckpt")
        success, risk, source = risk_from_pred(a.pred)
        ckpts = [f"{a.ckpt.rstrip('/')}/mlp_seed{s}.pt" for s in SEEDS]  # paths on the machine that runs 07a
        source_files = [str(a.pred / "step_scores.csv.gz")]
    else:
        success, risk, source, ckpts = risk_from_shadow_runs(a.online_run)
        source_files = [str(r) for r in a.online_run]
    succ_steps = np.concatenate([np.array(v) for k, v in risk.items() if success[k]])
    fail_steps = np.concatenate([np.array(v) for k, v in risk.items() if not success[k]])
    tau_low, tau_high = (float(np.quantile(succ_steps, q)) for q in (a.q_low, a.q_high))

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
            "risk_input": source,
            "source": source_files,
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


def load_module(name: str, fn: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def diff_stats(on: np.ndarray, off: np.ndarray, cfg: dict) -> dict:
    band = lambda p: 2 if p >= cfg["tau_high"] else 1 if p >= cfg["tau_low"] else 0
    d = np.abs(on - off)
    return {"steps": int(len(d)), "mean_abs_diff": float(d.mean()), "p95_abs_diff": float(np.quantile(d, 0.95)),
            "max_abs_diff": float(d.max()), "corr": float(np.corrcoef(on, off)[0, 1]),
            "mean_signed_diff": float((on - off).mean()),
            "steps_in_another_band": int(sum(band(x) != band(y) for x, y in zip(on, off)))}


def check(a: argparse.Namespace) -> None:
    """Online risk (risk.jsonl) vs the risk recomputed offline from the recorded mp4 (11's features), and, if the run
    was made with RISK_SAVE_FRAMES=1, vs the risk recomputed offline from the saved raw frames."""
    import torch
    p12, f11 = load_module("p12", "12_train_predictors.py"), load_module("f11", "11_extract_features.py")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    run_cfg = a.run / "risk_config.json"
    if run_cfg.exists() and json.loads(run_cfg.read_text(encoding="utf-8"))["checkpoints"] != cfg["checkpoints"]:
        raise SystemExit(f"{run_cfg} uses other checkpoints than {a.config}")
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

    def ensemble(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.mean([torch.sigmoid(m(torch.from_numpy((x - mu) / sd).float()[None]))[0].numpy()
                            for m, mu, sd in heads], axis=0)

    X = p12.make_inputs(d, cfg["inputs"])
    task_dir = task_dir_of(a.run)
    online = {}
    for r in read_jsonl(task_dir / "risk.jsonl"):
        online.setdefault(int(r["episode"]), []).append(float(r["risk"]))
    frames_dir = task_dir / "risk_frames"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = f11.build_encoder(device) if frames_dir.is_dir() else None
    on_all, mp4_all, raw_all, rows, lag = [], [], [], [], {k: ([], []) for k in (-2, -1, 0, 1, 2)}
    pix = {"front": [], "wrist": []}
    state_max_diff = 0.0
    for i, sl in enumerate(p12.traj_slices(d)):
        ep = int(str(d["name"][i]).split("_")[1])
        off = ensemble(X[sl])
        on = np.array(online[ep])
        if len(on) != len(off):
            raise SystemExit(f"episode {ep}: {len(on)} online steps but {len(off)} recorded steps")
        on_all.append(on)
        mp4_all.append(off)
        for k, (xs, ys) in lag.items():          # online p_t vs mp4 p_{t+k}: 0 should fit best if aligned
            lo, hi = max(0, -k), min(len(on), len(on) - k)
            xs.append(on[lo:hi])
            ys.append(off[lo + k:hi + k])
        row = {"episode": ep, "online_vs_mp4": diff_stats(on, off, cfg)}
        fz = frames_dir / f"episode_{ep:03d}.npz"
        if encoder is not None and fz.exists():
            z = np.load(fz)
            if list(z["step"]) != list(range(len(on))):
                raise SystemExit(f"{fz}: steps do not match the episode")
            feats = np.concatenate([f11.encode(encoder, z["front"], device).astype(np.float32),
                                    f11.encode(encoder, z["wrist"], device).astype(np.float32),
                                    z["state"].astype(np.float32)], axis=1)
            raw = ensemble(feats)
            raw_all.append(raw)
            row["online_vs_raw_offline"] = diff_stats(on, raw, cfg)
            row["raw_offline_vs_mp4"] = diff_stats(raw, off, cfg)
            ep_dir = task_dir / f"episode_{ep:03d}"
            for cam, key in (("front", f11.FRONT), ("wrist", f11.WRIST)):
                vid = sorted(ep_dir.glob(f"videos/{key}/chunk-*/file-*.mp4"))[0]
                dec = f11.read_video_rgb256(vid)
                pix[cam].append(np.abs(dec.astype(np.int16) - z[cam].astype(np.int16)).mean(axis=(1, 2, 3)))
            state_max_diff = max(state_max_diff, float(np.abs(z["state"] - d["state"][sl]).max()))
        rows.append(row)
    on_c, mp4_c = np.concatenate(on_all), np.concatenate(mp4_all)
    res = {"run": a.run.name, "online_vs_mp4": diff_stats(on_c, mp4_c, cfg),
           "lag_corr_online_t_vs_mp4_t_plus_k": {str(k): float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
                                                 for k, (xs, ys) in lag.items()}}
    if raw_all:
        if len(raw_all) != len(on_all):
            raise SystemExit(f"risk_frames for {len(raw_all)} of {len(on_all)} episodes")
        raw_c = np.concatenate(raw_all)
        res["online_vs_raw_offline"] = diff_stats(on_c, raw_c, cfg)
        res["raw_offline_vs_mp4"] = diff_stats(raw_c, mp4_c, cfg)
        res["pixel_mean_abs_diff_raw_vs_mp4_0_255"] = {c: {"mean": float(np.concatenate(v).mean()),
                                                           "max_frame": float(np.concatenate(v).max())}
                                                       for c, v in pix.items()}
        res["state_max_abs_diff_saved_vs_parquet"] = state_max_diff
    # the predictor scored on this run's own labels with 实验 1's metrics (12.evaluate, 2-fold CV thresholds), once on
    # the online raw-frame risk and once on the mp4 risk. In a group D run the risk also changed the trajectories.
    shadow = all(e.get("risk_shadow") is True for e in read_jsonl(task_dir / "episodes.jsonl"))
    labels = ~np.asarray(d["success"], bool)
    epi = [int(str(n).split("_")[1]) for n in d["name"]]
    res["predictor_on_this_run"] = {"run_kind": "shadow (risk logged, no replanning)" if shadow else
                                    "group D (risk changed the replanning)"}
    for name, curves in (("online_raw", on_all), ("mp4", mp4_all)):
        r = p12.evaluate(curves, labels, p12.cv_taus(curves, labels, epi), boot=False)
        res["predictor_on_this_run"][name] = {
            "n": r["n"], "n_fail": r["n_fail"], "auroc_final": r["auroc"],
            "auroc_early": float(np.mean([r["auroc_at_step"][t] for t in p12.EARLY_STEPS])),
            **{f"auroc@{t}": r["auroc_at_step"][t] for t in p12.EARLY_STEPS},
            "cv_accuracy": r["accuracy"], "cv_recall": r["recall"], "cv_fpr": r["fpr"]}
    res["per_episode"] = rows
    (a.run / "risk_online_vs_offline.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))


def summarize(a: argparse.Namespace) -> None:
    """Per run with RISK_CONFIG (group D or shadow): VLA queries, queries forced by the risk rule (team_plan's
    额外干预次数), share of steps in each risk band, split by success / failure."""
    out = {}
    lines = ["| 运行 | 成功 | 每条 VLA 调用 | 其中风险提前触发（全部 / 成功 / 失败） | 高 / 中 / 低风险步的比例 | 风险计算中位耗时 ms |",
             "|---|---|---|---|---|---|"]
    for run in a.runs:
        cfg = json.loads((a.config or run / "risk_config.json").read_text(encoding="utf-8"))
        eps = {int(e["episode"]): e for e in read_jsonl(run_log(run, "episodes.jsonl"))}
        rows = {}
        for r in read_jsonl(run_log(run, "risk.jsonl")):
            rows.setdefault(int(r["episode"]), []).append(r)
        shadow = all(e.get("risk_shadow") is True for e in eps.values())

        def band_share(ep_ids: list[int]) -> dict:
            rr = [r for k in ep_ids for r in rows[k]]
            n = max(1, len(rr))
            return {"high": sum(r["risk"] >= cfg["tau_high"] for r in rr) / n,
                    "mid": sum(cfg["tau_low"] <= r["risk"] < cfg["tau_high"] for r in rr) / n,
                    "low": sum(r["risk"] < cfg["tau_low"] for r in rr) / n}

        groups = {"all": sorted(eps), "success": [k for k in eps if eps[k]["success"]],
                  "failure": [k for k in eps if not eps[k]["success"]]}
        res = {"shadow": shadow, "tau_low": cfg["tau_low"], "tau_high": cfg["tau_high"],
               "episodes": len(eps), "successes": len(groups["success"]),
               "risk_ms_median": float(np.median([r["risk_ms"] for v in rows.values() for r in v]))}
        for g, ks in groups.items():
            res[g] = {"n": len(ks),
                      "mean_vla_calls": float(np.mean([eps[k]["model_queries"] for k in ks])) if ks else None,
                      "mean_forced_queries": float(np.mean([eps[k]["risk_forced_queries"] for k in ks])) if ks else None,
                      "mean_steps": float(np.mean([eps[k]["n_steps"] for k in ks])) if ks else None,
                      "band_share": band_share(ks)}
        out[run.name] = res
        f = lambda g: "–" if res[g]["mean_forced_queries"] is None else f"{res[g]['mean_forced_queries']:.2f}"
        b = res["all"]["band_share"]
        lines.append(f"| {run.name}{'（只记风险）' if shadow else ''} | {res['successes']}/{res['episodes']} "
                     f"| {res['all']['mean_vla_calls']:.2f} | {f('all')} / {f('success')} / {f('failure')} "
                     f"| {b['high']:.2f} / {b['mid']:.2f} / {b['low']:.2f} | {res['risk_ms_median']:.1f} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "risk_summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    src = f" {a.config.name} 的阈值（所有运行相同）" if a.config else "各运行自己 risk_config.json 的阈值"
    md = "\n".join(lines) + (f"\n\n高 / 中 / 低风险 = 风险 ≥ tau_high / 在两个阈值之间 / < tau_low，用{src}。"
                             "只记风险的运行不会提前触发，所以那一列是 0。\n")
    (a.out / "risk_summary.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--pred", type=Path, default=None,
                   help="output folder of 12 (episodes.csv, step_scores.csv.gz): thresholds from the mp4 risk")
    c.add_argument("--ckpt", default=None, help="with --pred: checkpoint folder of the same 12 run (as seen by 07a)")
    c.add_argument("--online-run", type=Path, nargs="+", default=[],
                   help="RISK_SHADOW=1 runs of 07: thresholds from the risk 07a computed online (raw frames); "
                        "the checkpoints are taken from their risk_config.json")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--q-low", type=float, default=0.5)
    c.add_argument("--q-high", type=float, default=0.9)
    k = sub.add_parser("check")
    k.add_argument("--config", type=Path, required=True)
    k.add_argument("--run", type=Path, required=True)
    k.add_argument("--features", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--runs", type=Path, nargs="+", required=True, help="07 runs made with RISK_CONFIG")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--config", type=Path, default=None,
                   help="thresholds for the risk bands of every run (default: each run's own risk_config.json)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    {"calibrate": calibrate, "check": check, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
