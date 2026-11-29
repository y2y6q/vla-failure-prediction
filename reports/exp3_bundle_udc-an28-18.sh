#!/usr/bin/env bash
# Collect the Exp 3 results, the shadow smoke run and their logs into repo paths, then one tar.gz for download.
set -euo pipefail
cd ~/vla_failure_prediction
B=/scratch/sdr3dd/exp3_bundle
H=udc-an28-18
rm -rf "$B"
mkdir -p "$B/outputs/exp3_internal/extract_meta" "$B/outputs/exp3_shadow_check" "$B/reports"
cp outputs/exp3_internal/summary.md outputs/exp3_internal/metrics.json outputs/exp3_internal/episodes.csv "$B/outputs/exp3_internal/"
for d in /scratch/sdr3dd/vla_internal/*/; do
  cp "$d/run_meta.json" "$B/outputs/exp3_internal/extract_meta/$(basename "$d").json"
done
cp outputs/exp3_shadow_check/shadow_smoke_check.json "$B/outputs/exp3_shadow_check/"
cp /scratch/sdr3dd/vla_internal_shadowcheck/check.json "$B/outputs/exp3_shadow_check/offline22_check.json"
if [ -f /scratch/sdr3dd/vla_internal_smoke/check.json ]; then
  cp /scratch/sdr3dd/vla_internal_smoke/check.json "$B/outputs/exp3_internal/smoke22_check.json"
else
  echo "no /scratch/sdr3dd/vla_internal_smoke/check.json"
fi
rsync -a --exclude recordings outputs/smolvla_batch_intShadow_20261129_095447 "$B/outputs/"
cp reports/exp3_internal_$H.log reports/internal_shadow_smoke_$H.log reports/internal_shadow_offline22_$H.log \
   reports/internal_shadow_check_$H.log reports/vla_internal_extract_${H}_p1.log reports/vla_internal_extract_${H}_p2.log \
   "$B/reports/"
cp outputs/_run22.sh "$B/reports/vla_internal_extract_$H.sh"
cp outputs/_run22.out "$B/reports/vla_internal_extract_${H}_launcher.log"
cp /scratch/sdr3dd/run23.sh "$B/reports/exp3_internal_$H.sh"
cp outputs/_run23.out "$B/reports/exp3_internal_${H}_launcher.log"
cp /scratch/sdr3dd/smoke_shadow.sh "$B/reports/internal_shadow_smoke_$H.sh"
cp outputs/_smoke_shadow.out "$B/reports/internal_shadow_smoke_${H}_launcher.log"
cp /scratch/sdr3dd/shadow_check.sh "$B/reports/internal_shadow_check_$H.sh"
cp outputs/_shadow_check.out "$B/reports/internal_shadow_check_${H}_launcher.log"
cp outputs/_smoke22.log "$B/reports/vla_internal_smoke22_$H.log"
cp outputs/_smoke23.log "$B/reports/exp3_smoke23_$H.log"
cp outputs/_aborted_cpu0_smolvla_batch_intShadow_20261129_094910/run_meta.txt \
   "$B/reports/internal_shadow_smoke_${H}_aborted_cpu0_run_meta.txt"
cp /scratch/sdr3dd/exp3_bundle.sh "$B/reports/exp3_bundle_$H.sh"
cd "$B"
grep -rIl -i -E 'hf_[A-Za-z0-9]{20,}|token=|password|secret' . || echo "secret scan: no hits"
find . -type f | sort | xargs sha256sum > /scratch/sdr3dd/exp3_bundle_files.sha256
tar -czf /scratch/sdr3dd/exp3_bundle.tar.gz -C "$B" .
sha256sum /scratch/sdr3dd/exp3_bundle.tar.gz
ls -la /scratch/sdr3dd/exp3_bundle.tar.gz
find . -type f | wc -l
du -sh .
echo BUNDLE_DONE
