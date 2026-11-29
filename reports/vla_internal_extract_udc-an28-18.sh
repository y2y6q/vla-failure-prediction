#!/usr/bin/env bash
# 22_vla_internal_signals.py over all full recorded runs: 23 undisturbed (main clone) + 5 disturbed 3 cm (worktree), two processes on one GPU.
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
P1="outputs/smolvla_batch_20261126_034050 outputs/smolvla_batch_nas10_20261126_035939 outputs/smolvla_batch_nas10_riskShadow_20261127_035148 outputs/smolvla_batch_nas10_riskShadow_s2000_20261127_042540 outputs/smolvla_batch_nas10_riskShadow_s3000_20261127_042729 outputs/smolvla_batch_nas10_sig8_20261126_054913 outputs/smolvla_batch_nas20_20261126_043138 outputs/smolvla_batch_nas20_riskD_20261126_211743 outputs/smolvla_batch_nas20_riskD_s2000_20261127_044547 outputs/smolvla_batch_nas20_riskD_s3000_20261127_044959 outputs/smolvla_batch_nas20_riskShadow_20261126_210746 outputs/smolvla_batch_nas20_riskShadow_s2000_20261127_043612"
P2="outputs/smolvla_batch_nas20_riskShadow_s3000_20261127_043841 outputs/smolvla_batch_nas20_sig8_20261126_052120 outputs/smolvla_batch_nas5_20261126_041436 outputs/smolvla_batch_nas5_riskShadow_20261127_033951 outputs/smolvla_batch_nas5_riskShadow_s2000_20261127_041242 outputs/smolvla_batch_nas5_riskShadow_s3000_20261127_041403 outputs/smolvla_batch_nas5_sig8_20261126_201319 outputs/smolvla_batch_riskShadow_20261127_032837 outputs/smolvla_batch_riskShadow_s2000_20261127_040127 outputs/smolvla_batch_riskShadow_s3000_20261127_040132 outputs/smolvla_batch_sig8_20261126_045343 /home/sdr3dd/vla_wt_disturb/outputs/smolvla_batch_riskShadow_disturb3cm_20261127_050959 /home/sdr3dd/vla_wt_disturb/outputs/smolvla_batch_nas5_riskShadow_disturb3cm_20261127_052840 /home/sdr3dd/vla_wt_disturb/outputs/smolvla_batch_nas10_riskShadow_disturb3cm_20261127_051009 /home/sdr3dd/vla_wt_disturb/outputs/smolvla_batch_nas20_riskShadow_disturb3cm_20261127_052709 /home/sdr3dd/vla_wt_disturb/outputs/smolvla_batch_nas20_riskD_disturb3cm_20261127_053843"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H"
python scripts/22_vla_internal_signals.py --runs $P1 --out /scratch/sdr3dd/vla_internal > reports/vla_internal_extract_"$H"_p1.log 2>&1 &
python scripts/22_vla_internal_signals.py --runs $P2 --out /scratch/sdr3dd/vla_internal > reports/vla_internal_extract_"$H"_p2.log 2>&1 &
wait
echo "ALLDONE $(date -Is)"
