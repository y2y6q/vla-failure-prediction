#!/usr/bin/env bash
# Plan addendum 17:28 (docs/plan_2026-11-29_exp1_tf.md): (1) are the eVTA0 feature files of the two feature folders
# byte-identical? (2) retrain only the Transformer with the main-result settings, to measure run-to-run variation on
# the same 3090 (the first run, outputs/exp1_predictors_v2_tf/, stays the reported one). Job 23618178, course account.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
export PYTHONNOUSERSITE=1
cd ~/vla_failure_prediction
H=$(hostname -s)
echo "start $(date -Is) job=${SLURM_JOB_ID:-} host=$H sha12=$(sha256sum scripts/12_train_predictors.py | cut -c1-16)"
sha256sum /scratch/sdr3dd/vla_features/evta0_spatial.npz /scratch/sdr3dd/vla_features_sig8/evta0_spatial.npz
ls -l /scratch/sdr3dd/vla_features/evta0_spatial.npz /scratch/sdr3dd/vla_features_sig8/evta0_spatial.npz
python scripts/12_train_predictors.py --methods tf --features /scratch/sdr3dd/vla_features \
  --out outputs/exp1_predictors_v2_tf_rerun --ckpt /scratch/sdr3dd/vla_predictors_v2_tf_rerun \
  > reports/exp1_tf_rerun_"$H".log 2>&1
echo "12 rerun rc=$? $(date -Is)"
python - <<'EOF'
import csv, gzip, json
a = json.load(open("outputs/exp1_predictors_v2_tf/metrics.json"))["methods"]["tf"]
b = json.load(open("outputs/exp1_predictors_v2_tf_rerun/metrics.json"))["methods"]["tf"]
print("best epoch first", [s["best_epoch"] for s in a["seeds"]], "rerun", [s["best_epoch"] for s in b["seeds"]])
print("eVTA0 early first", [round(s["best_eval_early_auroc"], 4) for s in a["seeds"]],
      "rerun", [round(s["best_eval_early_auroc"], 4) for s in b["seeds"]])
def rows(p):
    return {(r["threshold"], r["method"], r["run"]): r for r in csv.DictReader(open(p, encoding="utf-8"))}
ra, rb = rows("outputs/exp1_predictors_v2_tf/metrics_by_run.csv"), rows("outputs/exp1_predictors_v2_tf_rerun/metrics_by_run.csv")
for k in sorted(rb):
    if k[1] != "tf":
        continue
    x, y = ra[k], rb[k]
    print(k[0], k[2].replace("smolvla_batch_", ""), " | ".join(
        f"{c} {float(x[c]):.3f} -> {float(y[c]):.3f}" for c in ("auroc_early", "auroc", "recall", "fpr", "accuracy")))
def steps(p):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        r = csv.reader(fh); h = next(r)
        return h, {(x[0], x[1], x[2]): x[3:] for x in r}
ha, sa = steps("outputs/exp1_predictors_v2_tf/step_scores.csv.gz")
hb, sb = steps("outputs/exp1_predictors_v2_tf_rerun/step_scores.csv.gz")
for s in range(5):
    c = f"tf_s{s}"
    ia, ib = ha.index(c) - 3, hb.index(c) - 3
    d = [abs(float(sa[k][ia]) - float(sb[k][ib])) for k in sa]
    print(c, "values differing", sum(x > 0 for x in d), "of", len(d), "max", round(max(d), 4), "mean", round(sum(d) / len(d), 4))
EOF
echo "RERUNDONE $(date -Is)"
