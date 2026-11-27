#!/bin/bash
# demo video: render on a CPU node (course allocation), then check the file with ffprobe and a full decode
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_wt_video
echo "host=$(hostname) date=$(date -Is) job=${SLURM_JOB_ID:-none} account=${SLURM_JOB_ACCOUNT:-none} commit=$(git rev-parse --short HEAD)"
sha256sum scripts/21_demo_video.py
python -V
python scripts/21_demo_video.py \
  --rec smolvla_batch_riskShadow_20261127_032837=$HOME/vla_failure_prediction/outputs/smolvla_batch_riskShadow_20261127_032837 \
  --rec smolvla_batch_riskShadow_disturb3cm_20261127_050959=$HOME/vla_wt_disturb/outputs/smolvla_batch_riskShadow_disturb3cm_20261127_050959 \
  --rec smolvla_batch_nas20_riskD_disturb3cm_20261127_053843=$HOME/vla_wt_disturb/outputs/smolvla_batch_nas20_riskD_disturb3cm_20261127_053843 \
  --out outputs/demo_video
ffprobe -v error -show_entries stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames -show_entries format=duration,size -of default=noprint_wrappers=1 outputs/demo_video/demo_video.mp4
ffmpeg -v error -i outputs/demo_video/demo_video.mp4 -f null - && echo "full decode ok"
echo "done $(date -Is)"
