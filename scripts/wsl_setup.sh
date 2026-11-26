#!/usr/bin/env bash
# Set up LeRobot + LIBERO + SmolVLA inside WSL2 Ubuntu.
# Follows https://huggingface.co/docs/lerobot/installation and /libero (read 2026-11-07).
# Not run yet: WSL2 is not installed on this machine.
#
# Usage (inside WSL, from the project dir on /mnt/e):
#   bash scripts/wsl_setup.sh 2>&1 | tee reports/wsl_setup.log
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$HOME/vla_work}"          # keep conda + lerobot clone on ext4, not /mnt/e (much faster)
mkdir -p "$WORK"

# --- system packages (build tools from LeRobot troubleshooting; GL/OSMesa libs for MuJoCo rendering) ---
sudo apt-get update
sudo apt-get install -y git wget build-essential cmake pkg-config python3-dev \
    libgl1 libegl1 libosmesa6 libglib2.0-0 libevdev-dev

# --- miniforge (LeRobot recommended env manager) ---
if [ ! -d "$HOME/miniforge3" ]; then
  wget -O "$WORK/miniforge.sh" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "$WORK/miniforge.sh" -b -p "$HOME/miniforge3"
fi
source "$HOME/miniforge3/etc/profile.d/conda.sh"

conda env list | grep -q '^lerobot ' || conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge          # required for torchcodec when torch < 2.10
conda install -y evdev -c conda-forge           # docs: needed when installing LeRobot inside WSL

# --- LeRobot from source (pinned to the commit we cloned; recorded below) ---
if [ ! -d "$WORK/lerobot" ]; then
  git clone https://github.com/huggingface/lerobot.git "$WORK/lerobot"
fi
cd "$WORK/lerobot"
LEROBOT_COMMIT="$(git rev-parse HEAD)"

# Driver 546.30 only supports CUDA 12.3; default Linux wheels are CUDA 13 (need >= 580.65).
# Docs: install from the cu126 index first, torchcodec from the CPU index.
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
pip install --index-url https://download.pytorch.org/whl/cpu torchcodec
pip install -e ".[smolvla,libero]"
pip install h5py pandas matplotlib

# --- record versions ---
mkdir -p "$PROJ/reports"
{
  echo "lerobot_commit=$LEROBOT_COMMIT"
  python -c "import sys,torch;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
  python -c "import lerobot;print('lerobot',getattr(lerobot,'__version__','?'))"
  python -c "import mujoco;print('mujoco',mujoco.__version__)"
} | tee "$PROJ/reports/versions_wsl.txt"
pip freeze > "$PROJ/reports/pip_freeze_wsl.txt"
conda list --export > "$PROJ/reports/conda_list_wsl.txt"
python "$PROJ/scripts/00_env_check.py"
echo "[done] setup finished; lerobot at $WORK/lerobot ($LEROBOT_COMMIT)"
