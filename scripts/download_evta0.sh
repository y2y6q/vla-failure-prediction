#!/usr/bin/env bash
# Download the eVTA0 LIBERO-Spatial HDF5 files used in this project and verify their SHA256.
# Works in Git Bash (Windows), WSL and Linux. Resumes partial downloads (curl -C -).
#
# Usage (run from the repo root):
#   bash scripts/download_evta0.sh            # plate task only (main task, 2.3 GB)
#   bash scripts/download_evta0.sh all        # plate + cookie-box tasks (5.2 GB)
#   bash scripts/download_evta0.sh spatial    # all 10 LIBERO-Spatial tasks (23.7 GB): training data of team_plan 实验 1
#   EVTA0_DIR=/scratch/$USER/evta0/libero_spatial bash scripts/download_evta0.sh spatial   # somewhere with more space
# Only LIBERO-Spatial is ever downloaded; never fetch the whole eVTA0 dataset (135 GB, AGENTS.md).
set -euo pipefail

BASE="https://huggingface.co/datasets/notmuch2/eVTA0_datasets/resolve/main/data/libero/libero_spatial"
OUT="${EVTA0_DIR:-data/evta0/libero_spatial}"
mkdir -p "$OUT"

# name|sha256|bytes. The plate and cookie-box hashes were checked against the files downloaded on 2026-11-07;
# the other eight are the LFS sha256 and size from the Hugging Face API
# (api/datasets/notmuch2/eVTA0_datasets/tree/main/data/libero/libero_spatial, read 2026-11-26), which also lists
# the same hashes for the two files above.
PLATE="pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5|a17e9137c53c83ba77de7d6a246205dedf2b9e3821dd27db27f629ba59c98bcf|2304643178"
COOKIE="pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_data.hdf5|cd18b4ce8e653452e6d2a6948ea67b82796a2eb4e1556233642c3b66e3724e32|2902839091"
OTHER_SPATIAL=(
  "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_data.hdf5|1bc99fa12cc543d608fb1ebe7620410bb4e6eff928d495f4dcb99330fbaaf260|1327580377"
  "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_data.hdf5|3f51b6634b0ee8bdbebcc6f2b83487465016105d1e5692c22b29338d2d02b6d6|1800119832"
  "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_data.hdf5|d88a6201b720e3d929ef5a808b58dbe6dd7527e8e1180342a81f772cf1d53335|2318908533"
  "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate_data.hdf5|e1866cb5c30461a234185ba3e9f55550e2ba8d5a76b3264da801ffb5c96c2e63|1674471401"
  "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_data.hdf5|40cecb7076841faa5e833e675fff51bb8f2c53bc0e5775579a26cb58c0bc5c28|2240282035"
  "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate_data.hdf5|53933ee23f5c790bff387eec101dee22c0f3a8c4e41d4ab57c1e952434580155|3703332946"
  "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_data.hdf5|b6942fa99b709226c7dfacf065ab34b6b45a2940dda039bbfdde1b3eda835a9c|2097268732"
  "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate_data.hdf5|a38e35dbbcf717dd1ede3048dc8696a3f73c821676acb6966a55758894435860|3350280484"
)

case "${1:-}" in
  "") FILES=("$PLATE") ;;
  all) FILES=("$PLATE" "$COOKIE") ;;
  spatial) FILES=("$PLATE" "$COOKIE" "${OTHER_SPATIAL[@]}") ;;
  *) echo "unknown option '$1' (use nothing, all or spatial)" >&2; exit 2 ;;
esac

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
echo "done: ${#FILES[@]} file(s) in $OUT"
