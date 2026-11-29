#!/usr/bin/env bash
# D' steps 2-7 (docs/plan_2026-11-29_dprime.md), one after another on the 3090 job:
#   smoke 1: calibration config (thresholds null), RISK_SHADOW=1, 2 episodes; checks 07b, 24 (bookkeeping, replay vs
#            the 11-26 3090 nas20 run, report only), 25 check
#   smoke 2: smoke-only config (tau 0, every chunk cut after 5 steps), rule on, 2 episodes; 07b, 25 check, forced > 0
#   C':      calibration run, 50 episodes, only if both smoke tests pass; 25 check; 25 calibrate
#   D':      50 episodes with the calibrated config, only if C' passes its check; 25 check
#   then 08 auto labels for C' and D', 09 with C' as the reference.
# Every gate prints GATE PASS / GATE FAIL; a failed gate stops the chain.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd ~/vla_failure_prediction
H=$(hostname -s)
O=outputs/exp3_dprime
echo "start $(date -Is) job=$SLURM_JOB_ID host=$H nproc=$(nproc) $(grep Cpus_allowed_list /proc/self/status) sha07a=$(sha256sum scripts/07a_eval_one_recording_per_episode.py | cut -c1-16) sha07=$(sha256sum scripts/07_run_smolvla_batch.sh | cut -c1-16) sha22=$(sha256sum scripts/22_vla_internal_signals.py | cut -c1-16) sha24=$(sha256sum scripts/24_internal_shadow_check.py | cut -c1-16) sha25=$(sha256sum scripts/25_dprime.py | cut -c1-16)"
runs() { ls -d outputs/smolvla_batch_* | sort; }
newrun() { comm -13 <(echo "$1") <(runs); }
stop() { echo "STOP: $1 $(date -Is)"; exit 1; }
summ() { grep -E 'FAIL|WARN' "$1/summarize.log" || echo "summarize: no FAIL/WARN lines"; ! grep -q FAIL "$1/summarize.log"; }
gate() {   # $1 = 25 check json, $2 = 24 check json or -, $3 = 1 if forced queries must occur
python - "$@" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
ok = bool(c["all_rows_ok"] and c["all_rule_ok"] and c["all_queries_ok"] and c["risk_offline_vs_online_max_abs"] <= 1e-4)
msg = [f"rows {c['all_rows_ok']} rule {c['all_rule_ok']} queries {c['all_queries_ok']} risk diff {c['risk_offline_vs_online_max_abs']:.2e}"]
if sys.argv[2] != "-":
    b = json.load(open(sys.argv[2]))
    ok = ok and bool(b["all_bookkeeping_ok"])
    msg.append(f"24 bookkeeping {b['all_bookkeeping_ok']} replay {b.get('all_replay_same_success_and_steps')}")
if sys.argv[3] == "1":
    f = sum(e["queries"]["forced"] for e in c["episodes"])
    ok = ok and f > 0
    msg.append(f"forced {f}")
print("GATE", "PASS" if ok else "FAIL", sys.argv[1], "; ".join(msg), flush=True)
sys.exit(0 if ok else 1)
EOF
}

# ---- smoke 1: calibration config, log only
B=$(runs)
N_EPISODES=2 N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_shadow.json RISK_SHADOW=1 INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh > reports/dprime_smoke_shadow_"$H".log 2>&1
echo "smoke1 rc=$? $(date -Is)"
S1=$(newrun "$B"); [ -n "$S1" ] || stop "no smoke 1 run folder"
echo "S1=$S1"
summ "$S1" || stop "smoke 1 summarize FAIL"
python scripts/24_internal_shadow_check.py --run "$S1" --offline /scratch/sdr3dd/vla_internal_none \
  --ref outputs/smolvla_batch_nas20_20261126_043138 --out $O/smoke_shadow_24.json > $O/smoke_shadow_24.log 2>&1
echo "24 rc=$?"
python scripts/25_dprime.py check --run "$S1" --out $O/smoke_shadow_25.json > $O/smoke_shadow_25.log 2>&1
echo "25 rc=$?"
gate $O/smoke_shadow_25.json $O/smoke_shadow_24.json 0 || stop "smoke 1"

# ---- smoke 2: smoke-only config, rule on
B=$(runs)
N_EPISODES=2 N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_smoke_zero.json INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh > reports/dprime_smoke_rule_"$H".log 2>&1
echo "smoke2 rc=$? $(date -Is)"
S2=$(newrun "$B"); [ -n "$S2" ] || stop "no smoke 2 run folder"
echo "S2=$S2"
summ "$S2" || stop "smoke 2 summarize FAIL"
python scripts/24_internal_shadow_check.py --run "$S2" --offline /scratch/sdr3dd/vla_internal_none \
  --out $O/smoke_rule_24.json > $O/smoke_rule_24.log 2>&1
echo "24 rc=$?"
python scripts/25_dprime.py check --run "$S2" --out $O/smoke_rule_25.json > $O/smoke_rule_25.log 2>&1
echo "25 rc=$?"
gate $O/smoke_rule_25.json $O/smoke_rule_24.json 1 || stop "smoke 2"

# ---- C': calibration run, 50 episodes
B=$(runs)
N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_shadow.json RISK_SHADOW=1 INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh > reports/dprime_cprime_"$H".log 2>&1
echo "cprime rc=$? $(date -Is)"
C=$(newrun "$B"); [ -n "$C" ] || stop "no C' run folder"
echo "C=$C"
summ "$C" || stop "C' summarize FAIL"
python scripts/25_dprime.py check --run "$C" --out $O/check_cprime.json > $O/check_cprime.log 2>&1
echo "25 rc=$?"
gate $O/check_cprime.json - 0 || stop "C' check"
python scripts/25_dprime.py calibrate --online-run "$C" --out $O/risk_config_dprime.json > $O/calibrate.log 2>&1
echo "calibrate rc=$?"
[ -f $O/risk_config_dprime.json ] || stop "no D' config"

# ---- D': 50 episodes
B=$(runs)
N_ACTION_STEPS=20 RISK_CONFIG=$O/risk_config_dprime.json INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh > reports/dprime_dprime_"$H".log 2>&1
echo "dprime rc=$? $(date -Is)"
D=$(newrun "$B"); [ -n "$D" ] || stop "no D' run folder"
echo "D=$D"
summ "$D" || echo "D' summarize FAIL (continuing to the checks)"
python scripts/25_dprime.py check --run "$D" --out $O/check_dprime.json > $O/check_dprime.log 2>&1
echo "25 rc=$?"
gate $O/check_dprime.json - 0 || echo "D' check FAIL"

# ---- labels and comparison
for d in "$C" "$D"; do
  python scripts/08_smolvla_failure_types.py --run-dir "$d" > "$d/failure_types.log" 2>&1 || echo "FAIL-08 $d"
done
python scripts/09_compare_batches.py --ref "$C" --runs "$D" --out $O/compare_vs_cprime > $O/compare_vs_cprime.log 2>&1
echo "09 rc=$?"
echo "ALLDONE $(date -Is)"
