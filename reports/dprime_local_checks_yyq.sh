#!/usr/bin/env bash
# Local checks and comparisons after the D' bundle is copied into the repo (run from the repo root, Git Bash).
#   1. 25 calibrate again on the downloaded C' folder (top-level risk.jsonl.gz): thresholds must equal Rivanna's.
#   2. 09 C' -> D' again with the local 09 (group labels now say D' / internal-feature risk): every number must
#      equal Rivanna's compare_vs_cprime (made with the old labels); then compare_vs_cprime is rewritten with the new
#      labels.
#   3. 09 with C' as reference over D', the 3090 nas20 run and the A40 C / D runs (secondary, cross-GPU).
#   4. 09 with the A40 D run as reference over D' and C' (the plan's secondary comparison; two factors differ).
# Everything printed goes to outputs/exp3_dprime/local_checks.log.
set -euo pipefail
export PYTHONIOENCODING=utf-8
R=${1:?the extracted bundle folder}   # Rivanna's compare_vs_cprime is taken from there, not from outputs/
S=/c/Users/lenovo/AppData/Local/Temp/claude/ebb6075ed82e457a/4e8a2288-1fec-46f4-9cd2-4a91937f5c58/scratchpad/dprime_local
rm -rf "$S"; mkdir -p "$S"
O=outputs/exp3_dprime
exec > >(tee "$O/local_checks.log") 2>&1
echo "local checks $(date -Is) repo $(git rev-parse --short HEAD) sha09=$(sha256sum scripts/09_compare_batches.py | cut -c1-16) sha25=$(sha256sum scripts/25_dprime.py | cut -c1-16)"
L=reports/dprime_step2_udc-an28-18_launcher.log
C=$(grep '^C=' "$L" | tail -1 | cut -d= -f2)
D=$(grep '^D=' "$L" | tail -1 | cut -d= -f2)
echo "C'=$C D'=$D"
A40C=outputs/smolvla_batch_nas20_riskShadow_20261126_210746
A40D=outputs/smolvla_batch_nas20_riskD_20261126_211743
N3090=outputs/smolvla_batch_nas20_20261126_043138
echo "== 1. calibrate again"
python scripts/25_dprime.py calibrate --online-run "$C" --out "$S/risk_config_dprime_local.json" > "$S/calibrate_local.log"
python - "$S/risk_config_dprime_local.json" "$O/risk_config_dprime.json" <<'EOF'
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
for k in ("tau_low", "tau_high"):
    print(k, a[k], b[k], "same" if a[k] == b[k] else "DIFFERENT")
ca, cb = dict(a["calibration"]), dict(b["calibration"])
ca.pop("source"); cb.pop("source")
print("calibration block (without the source paths):", "same" if ca == cb else "DIFFERENT")
rest = lambda c: {k: v for k, v in c.items() if k not in ("tau_low", "tau_high", "calibration")}
print("rest of the config:", "same" if rest(a) == rest(b) else "DIFFERENT")
EOF
echo "== 2. 09 C' -> D' again"
cp -r "$R/outputs/exp3_dprime/compare_vs_cprime" "$S/compare_vs_cprime_rivanna"
python scripts/09_compare_batches.py --ref "$C" --runs "$D" --out "$S/c09" > "$S/c09.log"
python - "$S/c09/comparison.json" "$S/compare_vs_cprime_rivanna/comparison.json" <<'EOF'
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
ra, rb = ([{k: v for k, v in r.items() if k != "group"} for r in x["rows"]] for x in (a, b))
print("rows without the group label, local vs Rivanna:", "same" if ra == rb else "DIFFERENT")
print("labels local:", [r["group"] for r in a["rows"]], "Rivanna:", [r["group"] for r in b["rows"]])
EOF
python scripts/09_compare_batches.py --ref "$C" --runs "$D" --out "$O/compare_vs_cprime" > "$O/compare_vs_cprime_local.log"
echo "== 3. C' as reference over D', 3090 nas20, A40 C, A40 D"
python scripts/09_compare_batches.py --ref "$C" --runs "$D" "$N3090" "$A40C" "$A40D" \
  --out "$O/compare_all_vs_cprime" > "$O/compare_all_vs_cprime.log"
echo "== 4. A40 D as reference over D', C'"
python scripts/09_compare_batches.py --ref "$A40D" --runs "$D" "$C" \
  --out "$O/compare_vs_a40_d" > "$O/compare_vs_a40_d.log"
LS=reports/dprime_seeds_udc-an28-18_launcher.log
if [ -f "$LS" ]; then
  echo "== 5. seeds 2000 / 3000: 09 per seed again, then rewritten with the new labels"
  for s in 2000 3000; do
    CS=$(grep "^cprime_s$s=" "$LS" | cut -d= -f2); DS=$(grep "^dprime_s$s=" "$LS" | cut -d= -f2)
    echo "seed $s: C'=$CS D'=$DS"
    python scripts/09_compare_batches.py --ref "$CS" --runs "$DS" --out "$S/c09_s$s" > "$S/c09_s$s.log"
    python - "$S/c09_s$s/comparison.json" "$R/outputs/exp3_dprime/compare_vs_cprime_s$s/comparison.json" <<'EOF'
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
ra, rb = ([{k: v for k, v in r.items() if k != "group"} for r in x["rows"]] for x in (a, b))
print("rows without the group label, local vs Rivanna:", "same" if ra == rb else "DIFFERENT")
EOF
    python scripts/09_compare_batches.py --ref "$CS" --runs "$DS" --out "$O/compare_vs_cprime_s$s" > "$O/compare_vs_cprime_s${s}_local.log"
  done
  echo "== 6. 16 over the three seeds (C' counts as C, D' as D; only D vs C applies)"
  python scripts/16_compare_groups.py --runs "$C" $(grep '^cprime_s' "$LS" | cut -d= -f2) "$D" $(grep '^dprime_s' "$LS" | cut -d= -f2) \
    --out "$O/multiseed" > "$O/multiseed.log"
  for s in 2000 3000; do echo "-- compare_vs_cprime_s$s"; cat "$O/compare_vs_cprime_s$s/comparison.md"; done
  echo "-- multiseed"; cat "$O/multiseed/report.md"
fi
for d in compare_vs_cprime compare_all_vs_cprime compare_vs_a40_d; do echo "-- $d"; cat "$O/$d/comparison.md"; done
echo LOCAL_DONE
