#!/usr/bin/env bash
# Collect the D' results (docs/plan_2026-11-29_dprime.md) into repo paths, then one tar.gz for download.
# Run folders go without recordings/; episodes.jsonl and risk.jsonl are copied to the top of each run folder
# (risk.jsonl as risk.jsonl.gz), as for the 11-26 D run, so 09 / 15 / 25 calibrate can read them from a git checkout.
# The fold MLP heads (.pt) stay on /scratch (weights do not go into git); their index.json and SHA-256 come along.
set -euo pipefail
cd ~/vla_failure_prediction
# SKIP_SEEDS=1: seed 1000 only (while the seeds 2000 / 3000 runs are still going), into dprime_bundle_s1000.tar.gz
N=dprime_bundle; [ "${SKIP_SEEDS:-0}" = 1 ] && N=dprime_bundle_s1000
B=/scratch/sdr3dd/$N
H=udc-an28-18
L=outputs/_dprime_step2.out
grep -q '^ALLDONE' "$L" || { echo "chain not finished (no ALLDONE in $L)"; exit 1; }
rm -rf "$B"
mkdir -p "$B/outputs" "$B/reports"
rsync -a outputs/exp3_dprime "$B/outputs/"
cp /scratch/sdr3dd/vla_exp3_models/index.json "$B/outputs/exp3_dprime/models_index.json"
(cd /scratch/sdr3dd/vla_exp3_models && sha256sum *.pt) > "$B/outputs/exp3_dprime/models_sha256.txt"
for k in S1 S2 C D; do
  r=$(grep "^$k=" "$L" | tail -1 | cut -d= -f2)
  [ -n "$r" ] && [ -d "$r" ] || { echo "no run folder for $k"; exit 1; }
  echo "$k $r"
  rsync -a --exclude recordings "$r" "$B/outputs/"
  t=$(ls -d "$r"/recordings/*_*/ | head -1)
  cp "$t/episodes.jsonl" "$B/$r/episodes.jsonl"
  gzip -9 -n -c "$t/risk.jsonl" > "$B/$r/risk.jsonl.gz"
done
cp reports/dprime_save_models_$H.log reports/dprime_smoke_shadow_$H.log reports/dprime_smoke_rule_$H.log \
   reports/dprime_cprime_$H.log reports/dprime_dprime_$H.log "$B/reports/"
cp /scratch/sdr3dd/dprime_step1.sh "$B/reports/dprime_step1_$H.sh"
cp outputs/_dprime_step1.out "$B/reports/dprime_step1_${H}_launcher.log"
cp /scratch/sdr3dd/dprime_step2.sh "$B/reports/dprime_step2_$H.sh"
cp "$L" "$B/reports/dprime_step2_${H}_launcher.log"
LS=outputs/_dprime_seeds.out   # seeds 2000 / 3000 (dprime_seeds.sh), when that was started
if [ -f "$LS" ] && [ "${SKIP_SEEDS:-0}" != 1 ]; then
  grep -q '^ALLDONE' "$LS" || { echo "seeds chain not finished (no ALLDONE in $LS)"; exit 1; }
  for r in $(grep -E '^(cprime|dprime)_s[0-9]+=' "$LS" | cut -d= -f2); do
    echo "seeds $r"
    rsync -a --exclude recordings "$r" "$B/outputs/"
    t=$(ls -d "$r"/recordings/*_*/ | head -1)
    cp "$t/episodes.jsonl" "$B/$r/episodes.jsonl"
    gzip -9 -n -c "$t/risk.jsonl" > "$B/$r/risk.jsonl.gz"
  done
  cp reports/dprime_cprime_s*_$H.log reports/dprime_dprime_s*_$H.log "$B/reports/" 2>/dev/null || echo "some seed logs missing"
  cp /scratch/sdr3dd/dprime_seeds.sh "$B/reports/dprime_seeds_$H.sh"
  cp "$LS" "$B/reports/dprime_seeds_${H}_launcher.log"
fi
cp /scratch/sdr3dd/dprime_bundle.sh "$B/reports/dprime_bundle_$H.sh"
cd "$B"
grep -rIl -i -E 'hf_[A-Za-z0-9]{20,}|token=|password|secret' . || echo "secret scan: no hits"
find . -type f | LC_ALL=C sort | xargs sha256sum > /scratch/sdr3dd/${N}_files.sha256
tar -czf /scratch/sdr3dd/$N.tar.gz -C "$B" .
sha256sum /scratch/sdr3dd/$N.tar.gz
ls -la /scratch/sdr3dd/$N.tar.gz
find . -type f | wc -l
du -sh . outputs/* reports
echo BUNDLE_DONE
