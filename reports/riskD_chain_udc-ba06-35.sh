set -x
cd ~/vla_failure_prediction
J=23494678
until grep -qE '^\[done\]|Traceback|srun: error' outputs/riskShadow50_udc-ba06-35.log; do sleep 30; done
grep -qE 'Traceback|srun: error' outputs/riskShadow50_udc-ba06-35.log && { echo SHADOW-FAILED; exit 1; }
SH=$(grep '^\[done\]' outputs/riskShadow50_udc-ba06-35.log | awk '{print $2}')
[ -d "$SH" ] || { echo NO-SHADOW-DIR; exit 1; }
srun --jobid=$J --overlap -n 1 -c 2 python scripts/08_smolvla_failure_types.py --run-dir $SH > $SH/failure_types.log 2>&1 || echo FAIL-08-SH
python scripts/15_risk_adaptive.py calibrate --online-run $SH --out outputs/exp2_risk_adaptive/risk_config_online.json > outputs/exp2_risk_adaptive/calibrate_online.log 2>&1 || { echo FAIL-CAL; exit 1; }
N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp2_risk_adaptive/risk_config_online.json srun --jobid=$J --overlap -n 1 -c 4 bash scripts/07_run_smolvla_batch.sh > outputs/riskD50_udc-ba06-35.log 2>&1 || echo FAIL-D
D=$(grep '^\[done\]' outputs/riskD50_udc-ba06-35.log | awk '{print $2}')
[ -d "$D" ] || { echo NO-D-DIR; exit 1; }
srun --jobid=$J --overlap -n 1 -c 2 python scripts/08_smolvla_failure_types.py --run-dir $D > $D/failure_types.log 2>&1 || echo FAIL-08-D
srun --jobid=$J --overlap -n 1 -c 4 python scripts/11_extract_features.py --runs $SH $D --out /scratch/sdr3dd/vla_features_riskD --workers 2 > outputs/features_riskD_udc-ba06-35.log 2>&1 || echo FAIL-11
for R in $SH $D; do srun --jobid=$J --overlap -n 1 -c 2 python scripts/15_risk_adaptive.py check --config outputs/exp2_risk_adaptive/risk_config_online.json --run $R --features /scratch/sdr3dd/vla_features_riskD > $R/risk_check.log 2>&1 || echo FAIL-CHECK-$R; done
python scripts/09_compare_batches.py --ref $SH --runs $D outputs/smolvla_batch_nas20_20261126_043138 outputs/smolvla_batch_nas10_20261126_035939 outputs/smolvla_batch_nas5_20261126_041436 outputs/smolvla_batch_20261126_034050 --out outputs/exp2_risk_adaptive/compare_vs_shadow > /dev/null 2>&1 || echo FAIL-09
echo ALLDONE
