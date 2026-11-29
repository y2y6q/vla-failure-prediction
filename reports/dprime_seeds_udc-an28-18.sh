#!/usr/bin/env bash
# D' optional part (docs/plan_2026-11-29_dprime.md, 运行, last paragraph): seeds 2000 and 3000, C' and D' each, on
# the same 3090 job as seed 1000 (the A6000 job was still pending). D' uses the thresholds calibrated on seed 1000's
# C' (outputs/exp3_dprime/risk_config_dprime.json), as group D's seeds 2000 / 3000 used seed 1000's.
# Waits until the seed-1000 chain (dprime_step2.sh) has finished and its D' check passed. The two seeds run at the
# same time (the two C' runs, then the two D' runs), so their wall times and shadow ms are not comparable with the
# seed-1000 runs, which ran alone. Every run gets 25 check with the same gate as seed 1000; then 08 for all four runs
# and 09 per seed with that seed's C' as the reference.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
O=outputs/exp3_dprime
L=outputs/_dprime_step2.out
echo "waiting for the seed-1000 chain $(date -Is)"
until grep -q -E '^(ALLDONE|STOP)' "$L"; do sleep 60; done
grep -q '^ALLDONE' "$L" || { echo "seed-1000 chain stopped: $(grep '^STOP' "$L")"; exit 1; }
grep -q '^GATE PASS outputs/exp3_dprime/check_dprime.json' "$L" || { echo "seed-1000 D' check did not pass"; exit 1; }
[ -f $O/risk_config_dprime.json ] || { echo "no $O/risk_config_dprime.json"; exit 1; }
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H nproc=$(nproc) $(grep Cpus_allowed_list /proc/self/status) sha07a=$(sha256sum scripts/07a_eval_one_recording_per_episode.py | cut -c1-16) sha07=$(sha256sum scripts/07_run_smolvla_batch.sh | cut -c1-16) sha25=$(sha256sum scripts/25_dprime.py | cut -c1-16) config_dprime=$(sha256sum $O/risk_config_dprime.json | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
gate() {   # $1 = 25 check json
python - "$@" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
ok = bool(c["all_rows_ok"] and c["all_rule_ok"] and c["all_queries_ok"] and c["risk_offline_vs_online_max_abs"] <= 1e-4)
print("GATE", "PASS" if ok else "FAIL", sys.argv[1],
      f"rows {c['all_rows_ok']} rule {c['all_rule_ok']} queries {c['all_queries_ok']} risk diff {c['risk_offline_vs_online_max_abs']:.2e}", flush=True)
sys.exit(0 if ok else 1)
EOF
}
one() {   # $1 = seed, $2 = cprime | dprime
  if [ "$2" = cprime ]; then
    SEED=$1 N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_shadow.json RISK_SHADOW=1 INTERNAL_SHADOW=1 \
      bash scripts/07_run_smolvla_batch.sh > reports/dprime_$2_s$1_"$H".log 2>&1
  else
    SEED=$1 N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_dprime.json INTERNAL_SHADOW=1 \
      bash scripts/07_run_smolvla_batch.sh > reports/dprime_$2_s$1_"$H".log 2>&1
  fi
  echo "$2 s$1 rc=$? $(date -Is)"
}
runof() {  # $1 = seed, $2 = riskShadow | riskD
  ls -d outputs/smolvla_batch_nas20_$2_intShadow_s$1_* 2>/dev/null | sort | tail -1
}
checkrun() {  # $1 = run, $2 = name for the json
  grep -E 'FAIL|WARN' "$1/summarize.log" || echo "$1 summarize: no FAIL/WARN lines"
  python scripts/25_dprime.py check --run "$1" --out $O/check_$2.json > $O/check_$2.log 2>&1
  echo "25 $2 rc=$?"
  gate $O/check_$2.json || echo "$2 check FAIL"
}
left_s() {  # seconds left in this Slurm job
  squeue -h -j "$SLURM_JOB_ID" -o %L | python -c "
import sys
s = sys.stdin.read().strip(); d = 0
if '-' in s:
    d, s = s.split('-'); d = int(d)
p = [int(x) for x in s.split(':')]
while len(p) < 3:
    p.insert(0, 0)
print(d * 86400 + p[0] * 3600 + p[1] * 60 + p[2])"
}
for k in cprime dprime; do
  if [ $k = dprime ]; then   # start the D' pair only if it can finish: 1.3 x the C' pair's time + 10 min
    left=$(left_s)
    echo "job time left ${left}s, C' pair took ${dur}s"
    if [ "$left" -lt $(( dur * 13 / 10 + 600 )) ]; then echo "SKIP the D' pair (not enough job time)"; break; fi
  fi
  t0=$(date +%s)
  one 2000 $k &
  one 3000 $k &
  wait
  dur=$(( $(date +%s) - t0 ))
  t=$([ $k = cprime ] && echo riskShadow || echo riskD)
  for s in 2000 3000; do
    r=$(runof $s $t)
    [ -n "$r" ] || { echo "no $k s$s run folder"; continue; }
    echo "${k}_s$s=$r"
    checkrun "$r" ${k}_s$s
  done
done
for s in 2000 3000; do
  C=$(runof $s riskShadow); D=$(runof $s riskD)
  for d in "$C" "$D"; do
    [ -n "$d" ] && { python scripts/08_smolvla_failure_types.py --run-dir "$d" > "$d/failure_types.log" 2>&1 || echo "FAIL-08 $d"; }
  done
  [ -n "$C" ] && [ -n "$D" ] && python scripts/09_compare_batches.py --ref "$C" --runs "$D" --out $O/compare_vs_cprime_s$s \
    > $O/compare_vs_cprime_s$s.log 2>&1
  echo "09 s$s rc=$?"
done
echo "ALLDONE $(date -Is)"
