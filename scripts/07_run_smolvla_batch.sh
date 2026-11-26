#!/usr/bin/env bash
# Run frozen lerobot/smolvla_libero for many episodes on the target LIBERO-Spatial task, record every
# episode, and summarize success / failure (team_plan: "再试跑 50 条看失败率").
# Same settings as 02_run_smolvla_once.sh (official lerobot-eval, LIBERO's own success check, EGL rendering,
# the checkpoint's own rename_map). Differences: --eval.n_episodes, and lerobot-eval is started through
# 07a_eval_one_recording_per_episode.py, which only gives each episode its own recording folder
# (LeRobot 0.7.1 cannot record more than one batch into one folder; see the docstring there).
#
#   bash scripts/07_run_smolvla_batch.sh                      # 50 episodes, seed 1000
#   N_EPISODES=10 SEED=2000 bash scripts/07_run_smolvla_batch.sh
#
# Episode k uses LIBERO initial state k (the suite has 50 per task) and seed SEED+k. Seed 1000 makes
# episode 0 the same setup as the single run of 02_run_smolvla_once.sh.
# On Rivanna, run it inside the GPU job, e.g. from a login node:
#   setsid nohup srun --jobid=<id> --overlap bash scripts/07_run_smolvla_batch.sh > <log> 2>&1 < /dev/null &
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
N_EPISODES="${N_EPISODES:-50}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
RUN="$PROJ/outputs/smolvla_batch_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"

{
  echo "date=$(date -Is) host=$(hostname -s) MUJOCO_GL=$MUJOCO_GL TASK_ID=$TASK_ID SEED=$SEED N_EPISODES=$N_EPISODES"
  echo "slurm_job=${SLURM_JOB_ID:-none} repo_commit=$(git -C "$PROJ" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  python -c "import lerobot,torch;print('lerobot',getattr(lerobot,'__version__','?'),'torch',torch.__version__)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || echo "nvidia-smi not available"
} | tee "$RUN/run_meta.txt"

python "$PROJ/scripts/07a_eval_one_recording_per_episode.py" \
  --policy.path=lerobot/smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids="[$TASK_ID]" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 \
  --eval.n_episodes="$N_EPISODES" \
  --seed="$SEED" \
  --eval.recording=true \
  --output_dir="$RUN" \
  2>&1 | tee "$RUN/lerobot_eval.log"

# COMPARE_RUN=outputs/smolvla_run_... (optional): an earlier single run with the same SEED; 07b then checks that
# episode 0 starts from the same frame.
python "$PROJ/scripts/07b_summarize_batch.py" --run-dir "$RUN" ${COMPARE_RUN:+--compare-run "$COMPARE_RUN"} \
  2>&1 | tee "$RUN/summarize.log"
echo "[done] $RUN"
