#!/usr/bin/env bash
# docs/plan_2026-11-27.md item 4 (Exp 2 condition 2: bowl moved 3 cm when the arm approaches) on A40 job 23494678
# (udc-ba06-35, CPUs 24-31, ends 07:11). Runs from the git worktree ~/vla_wt_disturb (the code with DISTURB_CM), because
# the item 1-3 chain (reports/plan1127_chain_udc-ba06-35.sh) is still running from ~/vla_failure_prediction on the
# older commit. Started from the login node:
#   cd ~/vla_wt_disturb && setsid nohup bash reports/plan1127_step4_chain_udc-ba06-35.sh \
#     > ~/vla_failure_prediction/outputs/plan1127_step4_chain_udc-ba06-35.log 2>&1 < /dev/null &
# 1. wait for STEP3-RUNS-DONE in the item 1-3 chain's log (its 10 runs keep their two-stream setup). That chain then
#    goes on with 08, 11 and 15 check for its own 13 runs at the same time as item 4 here; it was started from another
#    login node and cannot be stopped from this one, so the CPUs are shared, and item 4's seconds are not compared;
# 2. item 4: five groups, seed 1000, 50 episodes, DISTURB_CM=3 (R = 10 cm, checked in the smoke runs); default / A / B /
#    C only log the risk (RISK_SHADOW=1), D replans by it; two streams pinned to CPUs 24-27 (default, A) and 28-31
#    (B, C, D);
# 3. 08 auto labels and 18 checks (+ frame sheets of episodes 0 and 1) for the five runs;
# 4. 11 features (into their own folder: 11 rewrites features_meta.json, and the other chain's 11 may be writing the
#    shared one) and 15 check for the five runs, as far as the job's time goes.
set -x
W=~/vla_wt_disturb
M=~/vla_failure_prediction
cd $W
J=${J:-23494678}
H=udc-ba06-35
CFG=outputs/exp2_risk_adaptive/risk_config_online.json
FEAT=/scratch/sdr3dd/vla_features_a40_disturb
OLD=$M/outputs/plan1127_chain_$H.log
[ -f "$CFG" ] || { echo "NO-CONFIG $CFG"; exit 1; }
git --no-pager log --oneline -1
date -Is
until grep -q '^STEP3-RUNS-DONE' "$OLD"; do sleep 20; done
date -Is

S4=$M/outputs/_plan1127_step4_runs.txt
: > $S4
one () {  # one <group> <command prefix...>: one 50-episode item-4 run of 07; prints its folder
  local g=$1; shift
  local log=$M/outputs/plan1127_d3_${g}_$H.log
  local e=(SEED=1000 RISK_CONFIG=$CFG DISTURB_CM=3)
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
  echo "$d" >> $S4
  echo "RUN item4 group=$g -> $d"
}
stream () {  # stream <cpus> <groups...>
  local cpus=$1; shift
  for g in "$@"; do
    one $g srun --jobid=$J --overlap -n 1 -c 8 taskset -c $cpus
  done
}
stream 24-27 default A &
sleep 5
stream 28-31 B C D &
wait
echo STEP4-RUNS-DONE
date -Is

for d in $(cat $S4); do
  srun --jobid=$J --overlap -n 1 -c 2 python scripts/08_smolvla_failure_types.py --run-dir "$d" \
    > "$d/failure_types.log" 2>&1 || echo "FAIL-08 $d"
  srun --jobid=$J --overlap -n 1 -c 2 python scripts/18_disturb_check.py --run "$d" --frames 0 --frames 1 \
    > "$d/disturb_check.log" 2>&1 || echo "FAIL-18 $d"
  grep -m1 '"all_ok"' "$d/disturb_check.log"
done
echo STEP4-CHECKS-DONE
date -Is

srun --jobid=$J --overlap -n 1 -c 8 python scripts/11_extract_features.py --runs $(cat $S4) --out $FEAT --workers 4 \
  > $M/outputs/features_plan1127_disturb_$H.log 2>&1 || echo FAIL-11
date -Is
for d in $(cat $S4); do
  srun --jobid=$J --overlap -n 1 -c 2 python scripts/15_risk_adaptive.py check --config $CFG --run "$d" --features $FEAT \
    > "$d/risk_check.log" 2>&1 || echo "FAIL-CHECK $d"
done
date -Is
echo ALLDONE
