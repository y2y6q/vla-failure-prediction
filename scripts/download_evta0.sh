#!/usr/bin/env bash
# Download the eVTA0 LIBERO-Spatial HDF5 files used in this project and verify their SHA256.
# Works in Git Bash (Windows), WSL and Linux. Resumes partial downloads (curl -C -).
#
# Usage (run from the repo root):
#   bash scripts/download_evta0.sh            # plate task only (main task, 2.3 GB)
#   bash scripts/download_evta0.sh all        # plate + cookie-box tasks (5.2 GB)
set -euo pipefail

BASE="https://huggingface.co/datasets/notmuch2/eVTA0_datasets/resolve/main/data/libero/libero_spatial"
OUT="data/evta0/libero_spatial"
mkdir -p "$OUT"

# name|sha256|bytes  (hashes checked against the files downloaded on 2026-11-07)
FILES=(
  "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5|a17e9137c53c83ba77de7d6a246205dedf2b9e3821dd27db27f629ba59c98bcf|2304643178"
)
if [[ "${1:-}" == "all" ]]; then
  FILES+=(
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_data.hdf5|cd18b4ce8e653452e6d2a6948ea67b82796a2eb4e1556233642c3b66e3724e32|2902839091"
  )
fi

for entry in "${FILES[@]}"; do
  IFS='|' read -r name sha bytes <<< "$entry"
  path="$OUT/$name"
  echo "== $name ($bytes bytes)"
  if [[ -f "$path" && "$(stat -c %s "$path")" == "$bytes" ]]; then
    echo "   already downloaded, checking hash"
  else
    curl -L --fail -C - -o "$path" "$BASE/$name"
  fi
  got=$(sha256sum "$path" | cut -d' ' -f1)
  if [[ "$got" == "$sha" ]]; then
    echo "   SHA256 OK"
  else
    echo "   SHA256 MISMATCH: expected $sha, got $got" >&2
    exit 1
  fi
done
echo "done: files are in $OUT"
