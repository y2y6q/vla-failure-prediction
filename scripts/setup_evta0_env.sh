#!/usr/bin/env bash
# Environment for the eVTA0 baseline (team_plan 实验 1 "eVTA0（4B）"; docs/plan_2026-11-27.md item 5). Kept apart from
# the lerobot env: eVTA0's code pins torch 2.6.0, transformers 5.8.0, peft 0.19.1, accelerate 1.13.0
# (evta0/requirements.txt in github.com/duowuyms/eVTA0). Added on top: torchvision 0.21.0 (the build that goes with
# torch 2.6.0; Qwen3-VL's processors may need it) and opencv (to decode our mp4 the same way as 11).
# Downloads, nothing else:
#   - the eVTA0 code (git clone; the commit is printed),
#   - only the LIBERO reward-model adapter, notmuch2/eVTA0_models reward_model/libero/checkpoint_adapter.pth
#     (132 MB; not the four 8.5 GB pi0.5 policies in the same repo, and no eVTA0 data),
#   - the base model it loads, Qwen/Qwen3-VL-4B-Instruct (public, not gated).
# Run on a login node (no GPU needed), logging to reports/:
#   bash scripts/setup_evta0_env.sh 2>&1 | tee reports/setup_evta0_$(hostname -s).log
set -euo pipefail
# Keep ~/.local out: on Rivanna it holds packages of other projects (CUDA 13 wheels, torch-geometric, mpmath, ...).
# Without this, pip counts them as installed and leaves them out of the env, and python puts them ahead of the env.
# Run the env with PYTHONNOUSERSITE=1 as well.
export PYTHONNOUSERSITE=1
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/evta0}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
REPO_DIR="${REPO_DIR:-$HOME/vla_work/eVTA0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
echo "date=$(date -Is) host=$(hostname -s) ENV_PREFIX=$ENV_PREFIX HF_HOME=$HF_HOME REPO_DIR=$REPO_DIR"

source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
[ -d "$REPO_DIR" ] || git clone https://github.com/duowuyms/eVTA0.git "$REPO_DIR"
echo "eVTA0 code commit: $(git -C "$REPO_DIR" rev-parse HEAD)"
cat "$REPO_DIR/evta0/requirements.txt"

[ -d "$ENV_PREFIX" ] || conda create -y -p "$ENV_PREFIX" python=3.11
conda activate "$ENV_PREFIX"
pip install --no-input torch==2.6.0 torchvision==0.21.0 --index-url "$TORCH_INDEX"
pip install --no-input transformers==5.8.0 peft==0.19.1 accelerate==1.13.0 "numpy>=1.26" "scipy>=1.11" \
  "scikit-learn>=1.3" "pandas>=2.0" "Pillow>=10.0" "h5py>=3.10" "pyarrow>=14.0" "PyYAML>=6.0" "tqdm>=4.66" opencv-python-headless

python - <<'EOF'
from huggingface_hub import hf_hub_download, snapshot_download
print("base:", snapshot_download("Qwen/Qwen3-VL-4B-Instruct"))
print("adapter:", hf_hub_download("notmuch2/eVTA0_models", "reward_model/libero/checkpoint_adapter.pth"))
EOF

PYTHONPATH="$REPO_DIR/evta0" python - <<'EOF'
import sys, torch, torchvision, transformers, peft, accelerate, cv2
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda build", torch.version.cuda,
      "transformers", transformers.__version__, "peft", peft.__version__, "accelerate", accelerate.__version__,
      "torchvision", torchvision.__version__, "cv2", cv2.__version__)
from evta0.model import EVTA0  # imports only; the model is built on a GPU node
print("evta0.model import ok")
EOF
pip check
pip freeze > "$PROJ/reports/pip_freeze_evta0_$(hostname -s).txt"
du -sh "$ENV_PREFIX" "$HF_HOME" 2>/dev/null || true
echo "[done] eVTA0 env $ENV_PREFIX"
