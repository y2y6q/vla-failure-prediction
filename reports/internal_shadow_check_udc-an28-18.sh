#!/usr/bin/env bash
# Checks of the shadow smoke run: offline 22 with --batch 1 on its two episodes, then 24 (online vs offline, replay vs 034050).
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
R=outputs/smolvla_batch_intShadow_20261129_095447
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H sha22=$(sha256sum scripts/22_vla_internal_signals.py | cut -c1-16) sha24=$(sha256sum scripts/24_internal_shadow_check.py | cut -c1-16)"
grep -E 'FAIL|WARN' $R/summarize.log || echo 'summarize: no FAIL/WARN lines'
python scripts/22_vla_internal_signals.py --runs $R --episodes 0 1 --batch 1 --check --out /scratch/sdr3dd/vla_internal_shadowcheck > reports/internal_shadow_offline22_"$H".log 2>&1
echo "22 rc=$? $(date -Is)"
python scripts/24_internal_shadow_check.py --run $R --offline /scratch/sdr3dd/vla_internal_shadowcheck --ref outputs/smolvla_batch_20261126_034050 --out outputs/exp3_shadow_check/shadow_smoke_check.json > reports/internal_shadow_check_"$H".log 2>&1
echo "ALLDONE rc=$? $(date -Is)"
