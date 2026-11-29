#!/usr/bin/env bash
# D' step 1 (docs/plan_2026-11-29_dprime.md): rerun 23 for int_mlp only with --save-models, check the rerun's curves
# against the full run's (same seeds, folds and data), then write the calibration-run config and the smoke-only config.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
mkdir -p outputs/exp3_dprime
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H nproc=$(nproc) sha23=$(sha256sum scripts/23_internal_predictors.py | cut -c1-16) sha12=$(sha256sum scripts/12_train_predictors.py | cut -c1-16) sha25=$(sha256sum scripts/25_dprime.py | cut -c1-16)"
python scripts/23_internal_predictors.py --internal /scratch/sdr3dd/vla_internal \
  --cnn /scratch/sdr3dd/vla_features /scratch/sdr3dd/vla_features_a40 /scratch/sdr3dd/vla_features_a40_disturb \
        /scratch/sdr3dd/vla_features_riskD /scratch/sdr3dd/vla_features_sig8 \
  --methods int_mlp --out outputs/exp3_dprime/int_mlp_rerun --scores /scratch/sdr3dd/vla_exp3_scores_dprime \
  --save-models /scratch/sdr3dd/vla_exp3_models > reports/dprime_save_models_"$H".log 2>&1
echo "23 rc=$? $(date -Is)"
python - <<'EOF'
import csv, json
import numpy as np
a = np.load("/scratch/sdr3dd/vla_exp3_scores/curves.npz")
b = np.load("/scratch/sdr3dd/vla_exp3_scores_dprime/curves.npz")
res = {"full": "/scratch/sdr3dd/vla_exp3_scores/curves.npz", "rerun": "/scratch/sdr3dd/vla_exp3_scores_dprime/curves.npz",
       "lengths_equal": bool(np.array_equal(a["lengths"], b["lengths"]))}
diffs = []
for s in range(3):
    for k in (f"int_mlp_s{s}", f"int_mlp_s{s}_tau"):
        same = a[k].shape == b[k].shape
        d = float(np.nanmax(np.abs(a[k] - b[k]))) if same else None
        res[k] = {"shape_equal": same, "max_abs": d}
        diffs.append(np.inf if d is None else d)
ea = list(csv.DictReader(open("outputs/exp3_internal/episodes.csv", encoding="utf-8")))
eb = list(csv.DictReader(open("outputs/exp3_dprime/int_mlp_rerun/episodes.csv", encoding="utf-8")))
res["episodes_same_order"] = [(r["run"], r["episode"]) for r in ea] == [(r["run"], r["episode"]) for r in eb]
ma = json.load(open("outputs/exp3_internal/metrics.json", encoding="utf-8"))["methods"]["int_mlp"]
mb = json.load(open("outputs/exp3_dprime/int_mlp_rerun/metrics.json", encoding="utf-8"))["methods"]["int_mlp"]
for sub in ("all", "disturbed_all"):
    res[f"auroc_early_{sub}"] = {"full": ma[sub]["auroc_early"], "rerun": mb[sub]["auroc_early"]}
    res[f"auroc_{sub}"] = {"full": ma[sub]["auroc"], "rerun": mb[sub]["auroc"]}
res["max_abs_all"] = max(diffs)
res["ok_1e-5"] = bool(res["lengths_equal"] and res["episodes_same_order"] and res["max_abs_all"] <= 1e-5)
print(json.dumps(res, indent=1))
json.dump(res, open("outputs/exp3_dprime/rerun_vs_full.json", "w", encoding="utf-8"), indent=1)
EOF
echo "compare rc=$? $(date -Is)"
ls -la /scratch/sdr3dd/vla_exp3_models
python scripts/25_dprime.py config --models /scratch/sdr3dd/vla_exp3_models --out outputs/exp3_dprime/risk_config_shadow.json
echo "config rc=$?"
python scripts/25_dprime.py config --models /scratch/sdr3dd/vla_exp3_models --smoke-zero --out outputs/exp3_dprime/risk_config_smoke_zero.json
echo "config smoke rc=$?"
echo "ALLDONE $(date -Is)"
