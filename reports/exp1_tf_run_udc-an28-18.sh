#!/usr/bin/env bash
# Exp 1 + Transformer (docs/plan_2026-11-29_exp1_tf.md): a smoke test, then the v2 recipe with --methods mlp,gru,tf
# in the four versions of Exp 1 (main, select final, no target task, signal runs), each followed by 14.
# Runs inside the 3090 job 23618178 (course account cs6501-cbx8wm-bas), one step after the other.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
export PYTHONNOUSERSITE=1
cd ~/vla_failure_prediction
H=$(hostname -s)
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
echo "start $(date -Is) job=${SLURM_JOB_ID:-} host=$H nproc=$(nproc) sha12=$(sha256sum scripts/12_train_predictors.py | cut -c1-16) sha14=$(sha256sum scripts/14_exp1_by_failure_type.py | cut -c1-16)"
F=/scratch/sdr3dd/vla_features
FS=/scratch/sdr3dd/vla_features_sig8
P=/scratch/sdr3dd/vla_predictors_v2_tf

# 1. smoke test (1 seed, 2 epochs; output on /scratch, not analysed)
python scripts/12_train_predictors.py --features $F --out /scratch/sdr3dd/exp1_tf_smoke --ckpt ${P}_smoke \
  --methods mlp,gru,tf --seeds 1 --epochs 2 > reports/exp1_tf_smoke_"$H".log 2>&1
rc=$?
echo "smoke rc=$rc $(date -Is)"
[ $rc -eq 0 ] || { echo SMOKE-FAILED; exit 1; }

run12() {   # name, then 12's arguments
  local name=$1
  shift
  python scripts/12_train_predictors.py --methods mlp,gru,tf "$@" > reports/exp1_tf_${name}_"$H".log 2>&1
  echo "12 $name rc=$? $(date -Is)"
}
run14() {   # folder, then extra arguments
  local d=$1
  shift
  python scripts/14_exp1_by_failure_type.py --pred "$d" "$@" --out "$d"/by_failure_type > /dev/null 2>&1
  echo "14 $d rc=$? $(date -Is)"
}

# 2. main result: the 4 groups of Exp 2 on this 3090 (200 episodes)
run12 main --features $F --out outputs/exp1_predictors_v2_tf --ckpt $P
run14 outputs/exp1_predictors_v2_tf
# 3. the two control versions
run12 select_final --features $F --out outputs/exp1_predictors_v2_tf_select_final --ckpt ${P}_select_final --select final
run14 outputs/exp1_predictors_v2_tf_select_final
run12 no_target_task --features $F --out outputs/exp1_predictors_v2_tf_no_target_task --ckpt ${P}_no_target_task \
  --exclude-task next_to_the_plate
run14 outputs/exp1_predictors_v2_tf_no_target_task
# 4. the signal runs (the committed MLP / GRU version was trained on the A40)
run12 on_signal_runs --features $FS --out outputs/exp1_predictors_v2_tf_on_signal_runs --ckpt ${P}_on_signal_runs
run14 outputs/exp1_predictors_v2_tf_on_signal_runs --signal outputs/exp1_signal

ls -la outputs/exp1_predictors_v2_tf*/ | head -80
echo "ALLDONE $(date -Is)"
