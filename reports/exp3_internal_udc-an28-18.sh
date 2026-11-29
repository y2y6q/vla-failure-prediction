#!/usr/bin/env bash
# Full run of 23_internal_predictors.py (Exp 3, new direction 11-29) on the 3090 job, course account.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H nproc=$(nproc) commit=$(git rev-parse --short HEAD) sha23=$(sha256sum scripts/23_internal_predictors.py | cut -c1-16) sha12=$(sha256sum scripts/12_train_predictors.py | cut -c1-16)"
python scripts/23_internal_predictors.py --internal /scratch/sdr3dd/vla_internal --cnn /scratch/sdr3dd/vla_features /scratch/sdr3dd/vla_features_a40 /scratch/sdr3dd/vla_features_a40_disturb /scratch/sdr3dd/vla_features_riskD /scratch/sdr3dd/vla_features_sig8 --out outputs/exp3_internal --scores /scratch/sdr3dd/vla_exp3_scores > reports/exp3_internal_"$H".log 2>&1
echo "ALLDONE rc=$? $(date -Is)"
