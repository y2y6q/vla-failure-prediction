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
#   N_ACTION_STEPS=10 bash scripts/07_run_smolvla_batch.sh    # replan every 10 steps (team_plan Exp 2, groups A/B/C)
#   N_ACTION_STEPS=10 SIGNAL_SAMPLES=8 bash scripts/07_run_smolvla_batch.sh   # same, plus the training-free signal
#   N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp2_risk_adaptive/risk_config.json bash scripts/07_run_smolvla_batch.sh
#                                                             # group D: every 5/10/20 steps depending on the risk
#   N_ACTION_STEPS=20 RISK_CONFIG=... RISK_SHADOW=1 bash scripts/07_run_smolvla_batch.sh
#                                                             # log the same risk, never replan because of it
#   DISTURB_CM=3 N_ACTION_STEPS=10 bash scripts/07_run_smolvla_batch.sh   # Exp 2 condition 2: move the bowl 3 cm
#   INTERNAL_SHADOW=1 bash scripts/07_run_smolvla_batch.sh    # also log SmolVLA's internal signals (new direction)
#
# N_ACTION_STEPS: how many actions of each predicted chunk are executed before SmolVLA looks again
# (--policy.n_action_steps, as in LeRobot's own LIBERO docs for pi05). Unset = the checkpoint's own value,
# which for lerobot/smolvla_libero is 50 = its whole chunk (config.json: chunk_size 50, n_action_steps 50).
# It changes how often the frozen model is queried, not its weights.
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
EXTRA=()
TAG=""
if [ -n "${N_ACTION_STEPS:-}" ]; then
  EXTRA+=("--policy.n_action_steps=$N_ACTION_STEPS")
  TAG="nas${N_ACTION_STEPS}_"
fi
# SIGNAL_SAMPLES=K (K >= 2): also record the training-free signal (spread of K extra action samples per query) to
# recordings/<task>/signals.jsonl; the executed actions do not change (see 07a's docstring).
if [ -n "${SIGNAL_SAMPLES:-}" ] && [ "$SIGNAL_SAMPLES" != "0" ]; then
  export VLA_SIGNAL_SAMPLES="$SIGNAL_SAMPLES"
  TAG="${TAG}sig${SIGNAL_SAMPLES}_"
fi
# RISK_CONFIG=<json from 15_risk_adaptive.py calibrate>: team_plan Exp 2 group D, replan sooner when the failure
# predictor's risk is high (see 07a's docstring). Needs N_ACTION_STEPS equal to the config's n_action_steps (20),
# except with RISK_SHADOW=1 (risk logged only), which works with any N_ACTION_STEPS or the checkpoint default.
# RISK_SHADOW=1: compute and log the same risk but never replan because of it (calibration runs).
# RISK_SAVE_FRAMES=1: also save the frames the risk was computed from (a few episodes only; for 15 check).
if [ -n "${RISK_CONFIG:-}" ]; then
  [ -f "$RISK_CONFIG" ] || { echo "RISK_CONFIG $RISK_CONFIG not found"; exit 1; }
  export VLA_RISK_CONFIG="$(cd "$(dirname "$RISK_CONFIG")" && pwd)/$(basename "$RISK_CONFIG")"
  export VLA_RISK_SHADOW="${RISK_SHADOW:-0}" VLA_RISK_SAVE_FRAMES="${RISK_SAVE_FRAMES:-0}"
  if [ "$VLA_RISK_SHADOW" = "1" ]; then TAG="${TAG}riskShadow_"; else TAG="${TAG}riskD_"; fi
elif [ "${RISK_SHADOW:-0}" = "1" ] || [ "${RISK_SAVE_FRAMES:-0}" = "1" ]; then
  echo "RISK_SHADOW / RISK_SAVE_FRAMES need RISK_CONFIG"; exit 1
fi
# DISTURB_CM=3: team_plan Exp 2 condition 2, move the bowl 3 cm when the gripper comes within DISTURB_RADIUS m
# (default 0.10) of it (see 07a's docstring). DISTURB_CM=0 only logs when the move would happen. DISTURB_TRACE=1 also
# logs every step's gripper / bowl position. The LIBERO env then runs in this process (--eval.use_async_envs=false),
# because 07a moves the bowl in its simulation.
if [ -n "${DISTURB_CM:-}" ]; then
  export VLA_DISTURB_CM="$DISTURB_CM" VLA_DISTURB_RADIUS="${DISTURB_RADIUS:-0.10}" VLA_DISTURB_TRACE="${DISTURB_TRACE:-0}"
  EXTRA+=("--eval.use_async_envs=false")
  TAG="${TAG}disturb${DISTURB_CM}cm_"
elif [ -n "${DISTURB_RADIUS:-}" ] || [ "${DISTURB_TRACE:-0}" = "1" ]; then
  echo "DISTURB_RADIUS / DISTURB_TRACE need DISTURB_CM"; exit 1
fi
# INTERNAL_SHADOW=1: new direction (11-29), also log SmolVLA's own internal signals at every step (hidden states of
# the action expert and the flow-matching loss, as 22 computes them offline) to recordings/<task>/internal_shadow/;
# the executed actions do not change (see 07a's docstring). INTERNAL_NLOSS: loss draws per step (default 8).
if [ "${INTERNAL_SHADOW:-0}" = "1" ]; then
  export VLA_INTERNAL_SHADOW=1 VLA_INTERNAL_NLOSS="${INTERNAL_NLOSS:-8}"
  TAG="${TAG}intShadow_"
elif [ -n "${INTERNAL_NLOSS:-}" ]; then
  echo "INTERNAL_NLOSS needs INTERNAL_SHADOW=1"; exit 1
fi
# seeds other than 1000 go into the folder name, so runs of several seeds started in the same second cannot collide
[ "$SEED" = "1000" ] || TAG="${TAG}s${SEED}_"
RUN="$PROJ/outputs/smolvla_batch_${TAG}$(date +%Y%m%d_%H%M%S)"
[ ! -e "$RUN" ] || { echo "$RUN already exists"; exit 1; }
mkdir -p "$RUN"
[ -z "${RISK_CONFIG:-}" ] || cp "$VLA_RISK_CONFIG" "$RUN/risk_config.json"

{
  echo "date=$(date -Is) host=$(hostname -s) MUJOCO_GL=$MUJOCO_GL TASK_ID=$TASK_ID SEED=$SEED N_EPISODES=$N_EPISODES N_ACTION_STEPS=${N_ACTION_STEPS:-checkpoint default} SIGNAL_SAMPLES=${SIGNAL_SAMPLES:-0} RISK_CONFIG=${RISK_CONFIG:-none} RISK_SHADOW=${RISK_SHADOW:-0} RISK_SAVE_FRAMES=${RISK_SAVE_FRAMES:-0} DISTURB_CM=${DISTURB_CM:-none} DISTURB_RADIUS=${VLA_DISTURB_RADIUS:-none} DISTURB_TRACE=${DISTURB_TRACE:-0} INTERNAL_SHADOW=${INTERNAL_SHADOW:-0} INTERNAL_NLOSS=${VLA_INTERNAL_NLOSS:-none}"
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
  ${EXTRA[@]+"${EXTRA[@]}"} \
  2>&1 | tee "$RUN/lerobot_eval.log"

# COMPARE_RUN=outputs/smolvla_run_... (optional): an earlier single run with the same SEED; 07b then checks that
# episode 0 starts from the same frame.
python "$PROJ/scripts/07b_summarize_batch.py" --run-dir "$RUN" ${COMPARE_RUN:+--compare-run "$COMPARE_RUN"} \
  2>&1 | tee "$RUN/summarize.log"
echo "[done] $RUN"
