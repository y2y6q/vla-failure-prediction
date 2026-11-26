#!/usr/bin/env bash
# Install LeRobot + LIBERO + SmolVLA on Linux (WSL2 Ubuntu, a lab GPU server, or Rivanna) and record versions.
# Follows https://huggingface.co/docs/lerobot/installation and /libero (read 2026-11-07).
# Ran without errors on Rivanna (udc-an28-18, RTX 3090, 2026-11-26; log in reports/setup_udc-an28-18.log).
# Not yet run on WSL2 or a lab server. If a step fails, keep the log and report the error; do not swap
# the model, the task or the data to make it pass.
#
# Usage (from the repo root; on Rivanna run it inside a GPU job, not on a login node):
#   bash scripts/setup_linux.sh 2>&1 | tee "reports/setup_$(hostname -s).log"
#
# Options (environment variables, all optional):
#   WORK=...         where the LeRobot clone goes (default ~/vla_work). Use a Linux disk, not /mnt/e (much faster).
#   CONDA_DIR=...    conda install to use, or to create with Miniforge if missing (default ~/miniforge3)
#   ENV_NAME=...     conda env name (default lerobot; 02_run_smolvla_once.sh reads the same variable)
#   SKIP_APT=1       skip apt-get. It is also skipped when apt-get or sudo is missing, or when sudo would
#                    need a password and nobody is at the terminal.
#   TORCH_INDEX=...  PyTorch wheel index (default .../whl/cu126, see the note below; .../whl/cpu without a GPU)
#   LEROBOT_REF=...  LeRobot commit or branch (default d490e47 = lerobot 0.7.1, the version our scripts were
#                    written against; LEROBOT_REF=main for the newest code)
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$HOME/vla_work}"
CONDA_DIR="${CONDA_DIR:-$HOME/miniforge3}"
ENV_NAME="${ENV_NAME:-lerobot}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
LEROBOT_REF="${LEROBOT_REF:-d490e472a5d1a207cfe0255caaaf74b6d66e4656}"
HOST="$(hostname -s 2>/dev/null || hostname)"
mkdir -p "$WORK"
echo "[setup] PROJ=$PROJ WORK=$WORK CONDA_DIR=$CONDA_DIR ENV_NAME=$ENV_NAME"
echo "[setup] TORCH_INDEX=$TORCH_INDEX LEROBOT_REF=$LEROBOT_REF HOST=$HOST"

# --- system packages (build tools from LeRobot troubleshooting; GL/OSMesa libs for MuJoCo rendering) ---
APT_PKGS=(git wget build-essential cmake pkg-config python3-dev libgl1 libegl1 libosmesa6 libglib2.0-0 libevdev-dev)
if [ "${SKIP_APT:-0}" = 1 ]; then
  echo "[skip] apt-get (SKIP_APT=1)"
elif ! command -v apt-get >/dev/null; then
  echo "[skip] apt-get not found (not Debian/Ubuntu). If a later step fails on a missing library, ask the admin for the equivalents of: ${APT_PKGS[*]}"
elif [ "$(id -u)" = 0 ]; then
  apt-get update && apt-get install -y "${APT_PKGS[@]}"
elif command -v sudo >/dev/null && { [ -t 0 ] || sudo -n true 2>/dev/null; }; then
  sudo apt-get update && sudo apt-get install -y "${APT_PKGS[@]}"
else
  echo "[skip] no usable sudo. If a later step fails on a missing library, ask the admin for: ${APT_PKGS[*]}"
fi

# --- conda (Miniforge is the env manager LeRobot recommends) ---
if [ ! -f "$CONDA_DIR/etc/profile.d/conda.sh" ]; then
  URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  if command -v wget >/dev/null; then wget -O "$WORK/miniforge.sh" "$URL"; else curl -L --fail -o "$WORK/miniforge.sh" "$URL"; fi
  bash "$WORK/miniforge.sh" -b -p "$CONDA_DIR"
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

conda env list | grep -q "^$ENV_NAME " || conda create -y -n "$ENV_NAME" python=3.12
conda activate "$ENV_NAME"
conda install -y ffmpeg -c conda-forge          # required for torchcodec when torch < 2.10
conda install -y evdev -c conda-forge           # docs: needed when installing LeRobot inside WSL; harmless elsewhere

# --- LeRobot from source at a fixed commit, so every teammate gets the same code ---
if [ ! -d "$WORK/lerobot/.git" ]; then
  git clone https://github.com/huggingface/lerobot.git "$WORK/lerobot"
fi
cd "$WORK/lerobot"
git fetch --quiet origin || echo "[warn] git fetch failed; using the commits already in $WORK/lerobot"
git checkout --quiet "$LEROBOT_REF"
LEROBOT_COMMIT="$(git rev-parse HEAD)"

# The default Linux torch wheels are built for CUDA 13 and need NVIDIA driver >= 580.65. Our laptop driver
# (546.30) only supports CUDA 12.3, so, following the LeRobot docs, torch comes from the cu126 index first
# and torchcodec from the CPU index. Check `nvidia-smi` on your machine and change TORCH_INDEX if needed.
pip install --index-url "$TORCH_INDEX" torch torchvision
pip install --index-url https://download.pytorch.org/whl/cpu torchcodec
pip install -e ".[smolvla,libero]"
pip install h5py pandas matplotlib

# --- record versions (file names carry the host name so teammates' machines do not overwrite each other) ---
mkdir -p "$PROJ/reports"
{
  echo "host=$HOST"
  echo "lerobot_commit=$LEROBOT_COMMIT"
  python -c "import sys,torch;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
  python -c "import lerobot;print('lerobot',getattr(lerobot,'__version__','?'))"
  python -c "import mujoco;print('mujoco',mujoco.__version__)"
} | tee "$PROJ/reports/versions_$HOST.txt"
pip freeze > "$PROJ/reports/pip_freeze_$HOST.txt"
conda list --export > "$PROJ/reports/conda_list_$HOST.txt"
python "$PROJ/scripts/00_env_check.py"
echo "[done] setup finished; lerobot at $WORK/lerobot ($LEROBOT_COMMIT)"
echo "[next] conda activate $ENV_NAME && python scripts/01_list_libero_tasks.py && bash scripts/02_run_smolvla_once.sh"
