#!/usr/bin/env bash
# 2-episode smoke test of the online internal-signal shadow (07 INTERNAL_SHADOW=1), seed 1000, checkpoint default.
set -uo pipefail
cd ~/vla_failure_prediction
H=$(hostname -s)
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H sha07a=$(sha256sum scripts/07a_eval_one_recording_per_episode.py | cut -c1-16) sha07=$(sha256sum scripts/07_run_smolvla_batch.sh | cut -c1-16) sha22=$(sha256sum scripts/22_vla_internal_signals.py | cut -c1-16)"
N_EPISODES=2 INTERNAL_SHADOW=1 bash scripts/07_run_smolvla_batch.sh > reports/internal_shadow_smoke_"$H".log 2>&1
echo "ALLDONE rc=$? $(date -Is)"
