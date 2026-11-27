#!/usr/bin/env bash
# docs/plan_2026-11-27.md, steps 1 and 3, on A40 job 23494678 (udc-ba06-35, CPUs 24-31). Started from the login node:
#   setsid nohup bash reports/plan1127_chain_udc-ba06-35.sh > outputs/plan1127_chain_udc-ba06-35.log 2>&1 < /dev/null &
# Every run uses the online risk config: groups default / A / B / C only log the risk (RISK_SHADOW=1), D replans by it.
# Step 1: seed 1000, default, A (nas5), B (nas10), one after another, alone on the GPU, with the same `srun -n 1 -c 4`
#         as groups C and D (CPUs 24-27), so the seconds per episode can be compared with C and D.
# Step 3: seeds 2000 and 3000, five groups each, as two streams at the same time, pinned to CPUs 24-27 and 28-31
#         (`srun -c 4` alone gives every step CPUs 24-27, and taskset cannot leave a step's CPUs, so each stream takes
#         all 8 and taskset keeps it on its half). Seconds from these runs are not compared.
# Then: 08 auto labels for the step 3 runs only (step 1 failures are labelled blind first, plan step 2),
#       11 features and 15 check for all 13 new runs.
set -x
cd ~/vla_failure_prediction
J=${J:-23494678}
H=udc-ba06-35
CFG=outputs/exp2_risk_adaptive/risk_config_online.json
FEAT=/scratch/sdr3dd/vla_features_a40
[ -f "$CFG" ] || { echo "NO-CONFIG $CFG"; exit 1; }

one () {  # one <seed> <group> <list file> <command prefix...>: one 50-episode run of 07; prints its folder
  local seed=$1 g=$2 list=$3; shift 3
  local log=outputs/plan1127_s${seed}_${g}_$H.log
  local e=(SEED=$seed RISK_CONFIG=$CFG)
  case $g in
    default) e+=(RISK_SHADOW=1) ;;
    A) e+=(N_ACTION_STEPS=5 RISK_SHADOW=1) ;;
    B) e+=(N_ACTION_STEPS=10 RISK_SHADOW=1) ;;
    C) e+=(N_ACTION_STEPS=20 RISK_SHADOW=1) ;;
    D) e+=(N_ACTION_STEPS=20) ;;
    *) echo "BAD-GROUP $g"; return 1 ;;
  esac
  env "${e[@]}" "$@" bash scripts/07_run_smolvla_batch.sh > "$log" 2>&1 || echo "FAIL-07 $log"
  local d
  d=$(grep '^\[done\]' "$log" | awk '{print $2}')
  [ -n "$d" ] && [ -d "$d" ] || { echo "NO-DONE $log"; return 1; }
  echo "$d" >> "$list"
  echo "RUN seed=$seed group=$g -> $d"
}

S1=outputs/_plan1127_step1_runs.txt
S3=outputs/_plan1127_step3_runs.txt
: > $S1
: > $S3

date -Is
for g in default A B; do
  one 1000 $g $S1 srun --jobid=$J --overlap -n 1 -c 4
done
echo STEP1-RUNS-DONE
date -Is

stream () {  # stream <seed> <cpus>
  local seed=$1 cpus=$2
  for g in default A B C D; do
    one $seed $g $S3 srun --jobid=$J --overlap -n 1 -c 8 taskset -c $cpus
  done
}
stream 2000 24-27 &
sleep 5
stream 3000 28-31 &
wait
echo STEP3-RUNS-DONE
date -Is

for d in $(cat $S3); do
  srun --jobid=$J --overlap -n 1 -c 2 python scripts/08_smolvla_failure_types.py --run-dir "$d" > "$d/failure_types.log" 2>&1 || echo "FAIL-08 $d"
done
echo STEP3-08-DONE

ALL=$(cat $S1 $S3)
srun --jobid=$J --overlap -n 1 -c 8 python scripts/11_extract_features.py --runs $ALL --out $FEAT --workers 4 \
  > outputs/features_plan1127_$H.log 2>&1 || echo FAIL-11
for d in $ALL; do
  srun --jobid=$J --overlap -n 1 -c 2 python scripts/15_risk_adaptive.py check --config $CFG --run "$d" --features $FEAT \
    > "$d/risk_check.log" 2>&1 || echo "FAIL-CHECK $d"
done
date -Is
echo ALLDONE
