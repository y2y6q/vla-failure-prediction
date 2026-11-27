set -x
cd ~/vla_failure_prediction
J=23494678
until grep -qE '^\[done\]|Traceback|srun: error' outputs/signal_run_nas5_udc-ba06-35.log; do sleep 60; done
grep -qE 'Traceback|srun: error' outputs/signal_run_nas5_udc-ba06-35.log && { echo NAS5-FAILED; exit 1; }
N5=$(ls -d outputs/smolvla_batch_nas5_sig8_* | tail -1)
echo "nas5 run: $N5"
srun --jobid=$J --overlap -n 1 -c 2 python scripts/08_smolvla_failure_types.py --run-dir $N5 > $N5/failure_types.log 2>&1 || echo FAIL-08
srun --jobid=$J --overlap -n 1 -c 2 python scripts/11_extract_features.py --runs $N5 --out /scratch/sdr3dd/vla_features_sig8 > outputs/features_sig8_nas5_udc-ba06-35.log 2>&1 || echo FAIL-11
srun --jobid=$J --overlap -n 1 -c 4 python scripts/12_train_predictors.py --features /scratch/sdr3dd/vla_features_sig8 --out outputs/exp1_predictors_v2_on_signal_runs --ckpt /scratch/sdr3dd/vla_predictors_v2_on_signal_runs > outputs/exp1_train_on_signal_runs_udc-ba06-35.log 2>&1 || echo FAIL-12
python scripts/13_eval_signal.py --run outputs/smolvla_batch_sig8_20261126_045343=outputs/smolvla_batch_20261126_034050 --run outputs/smolvla_batch_nas20_sig8_20261126_052120=outputs/smolvla_batch_nas20_20261126_043138 --run outputs/smolvla_batch_nas10_sig8_20261126_054913=outputs/smolvla_batch_nas10_20261126_035939 --run $N5=outputs/smolvla_batch_nas5_20261126_041436 --out outputs/exp1_signal > outputs/exp1_signal_udc-ba06-35.log 2>&1 || echo FAIL-13
python scripts/14_exp1_by_failure_type.py --pred outputs/exp1_predictors_v2_on_signal_runs --signal outputs/exp1_signal --out outputs/exp1_signal/by_failure_type > /dev/null 2>&1 || echo FAIL-14
echo ALLDONE
