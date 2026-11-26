#!/usr/bin/env bash
# Run frozen lerobot/smolvla_libero once on the target LIBERO-Spatial task with the official
# lerobot-eval entry point (no training, success condition = LIBERO's own).
# Run on Linux after scripts/setup_linux.sh and scripts/01_list_libero_tasks.py.
#
#   bash scripts/02_run_smolvla_once.sh            # seed defaults to 1000
#   SEED=7 bash scripts/02_run_smolvla_once.sh
#   MUJOCO_GL=osmesa bash scripts/02_run_smolvla_once.sh   # if EGL rendering fails
# CONDA_DIR / ENV_NAME default to the same values as setup_linux.sh (~/miniforge3, lerobot).
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-lerobot}"
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
fi

TASK_ID="$(python -c "import json;print(json.load(open('$PROJ/reports/libero_spatial_tasks.json'))['target_task_id'])")"
[ "$TASK_ID" != "None" ] || { echo "target task not found; run 01_list_libero_tasks.py"; exit 1; }
SEED="${SEED:-1000}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"     # docs default for headless; fall back to osmesa if EGL fails in WSL
RUN="$PROJ/outputs/smolvla_run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"

{
  echo "date=$(date -Is) MUJOCO_GL=$MUJOCO_GL TASK_ID=$TASK_ID SEED=$SEED"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || echo "nvidia-smi not available"
} | tee "$RUN/run_meta.txt"

lerobot-eval \
  --policy.path=lerobot/smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids="[$TASK_ID]" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --seed="$SEED" \
  --eval.recording="${RECORD:-true}" \
  --output_dir="$RUN" \
  2>&1 | tee "$RUN/lerobot_eval.log"
# --rename_map is copied from the checkpoint's own train_config.json (huggingface.co/lerobot/smolvla_libero):
# the env names its cameras image (agentview) / image2 (wrist), the policy expects camera1 / camera2.
# Without it lerobot-eval stops with "Checkpoint feature missing from the simulator ... camera1"
# (seen on Rivanna 2026-11-26).
# --eval.recording=true (LeRobot main@d490e47, lerobot_eval.py:884) writes a local LeRobotDataset of
# every step (observation, action, next.success, next.done) to $RUN/recordings, which the failure
# classifier needs; it is not pushed anywhere because recording_repo_id is unset. With recording on,
# the separate $RUN/videos render is skipped; camera videos live inside the recorded dataset.
# Whether observation.state is captured for LIBERO must be checked at runtime (02b prints the files).
# RECORD=false gives the plain official run with $RUN/videos/.../eval_episode_0.mp4 instead.

python "$PROJ/scripts/02b_postprocess_run.py" --run-dir "$RUN"
