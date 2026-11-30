#!/usr/bin/env bash
# After exp1_tf_run_udc-an28-18.sh: run the reproduction check (reports/exp1_tf_compare.py, new MLP / GRU / time vs
# the committed exp1_predictors_v2* folders) and pack the four new folders, the logs and the scripts with a
# per-file SHA-256 manifest for download. Second version (17:29): also the Transformer rerun (plan addendum 17:28).
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
export PYTHONNOUSERSITE=1
cd ~/vla_failure_prediction
echo "start $(date -Is) host=$(hostname -s)"
python reports/exp1_tf_compare.py > outputs/exp1_predictors_v2_tf/reproduction_check.txt 2>&1
echo "compare rc=$?"
find outputs/exp1_predictors_v2_tf outputs/exp1_predictors_v2_tf_select_final outputs/exp1_predictors_v2_tf_no_target_task \
     outputs/exp1_predictors_v2_tf_on_signal_runs outputs/exp1_predictors_v2_tf_rerun reports/exp1_tf_compare.py \
     reports/exp1_tf_run_udc-an28-18.sh reports/exp1_tf_rerun_udc-an28-18.sh reports/exp1_tf_bundle_udc-an28-18.sh \
     reports/exp1_tf_*_udc-an28-18.log outputs/_exp1_tf.out outputs/_exp1_tf_rerun.out -type f \
  | sort | xargs sha256sum > outputs/_exp1_tf_manifest.txt
echo "files $(wc -l < outputs/_exp1_tf_manifest.txt)"
tar czf outputs/_exp1_tf_bundle.tgz $(awk '{print $2}' outputs/_exp1_tf_manifest.txt) outputs/_exp1_tf_manifest.txt
echo "tar rc=$?"
ls -l outputs/_exp1_tf_bundle.tgz
sha256sum outputs/_exp1_tf_bundle.tgz
echo "BUNDLEDONE $(date -Is)"
