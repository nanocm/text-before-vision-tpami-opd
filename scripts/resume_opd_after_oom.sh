#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-Text-Before-Vision-ExpertKnowledge-OPD-Qwen2.5-VL-7B-hw1-retry}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/${EXPERIMENT_NAME}}"
TRAIN_LOG="${TRAIN_LOG:-${OUTPUT_ROOT}.resume.train.log}"

echo "[$(date -Is)] waiting for local hw1 NPU devices to become idle"
while [[ "$(npu-smi info 2>/dev/null | grep -Ec '^\|[[:space:]]+[0-7][[:space:]]+[01][[:space:]]+\|[[:space:]]+[0-9]+[[:space:]]+\|')" != "0" ]]; do
  sleep 60
done
echo "[$(date -Is)] local hw1 NPU devices are idle"

env \
  EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  GPU_MEMORY_UTILIZATION=0.35 \
  MAX_PROMPT_LENGTH=3072 \
  MAX_MODEL_LEN=3584 \
  PPO_MINI_BATCH_SIZE=8 \
  "${PYTHON}" -c 'import sys; print(sys.version)'

env \
  EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  GPU_MEMORY_UTILIZATION=0.35 \
  MAX_PROMPT_LENGTH=3072 \
  MAX_MODEL_LEN=3584 \
  PPO_MINI_BATCH_SIZE=8 \
  bash "${PROJECT_ROOT}/scripts/run_text_before_vision_opd.sh" >"${TRAIN_LOG}" 2>&1 &
TRAIN_PID=$!
echo "[$(date -Is)] resumed training PID ${TRAIN_PID}, log ${TRAIN_LOG}"

env TRAIN_PID="${TRAIN_PID}" EXP_DIR="${OUTPUT_ROOT}" \
  bash "${PROJECT_ROOT}/scripts/watch_train_finish_and_eval.sh" &
WATCH_PID=$!
echo "[$(date -Is)] evaluation watcher PID ${WATCH_PID}"

set +e
wait "${TRAIN_PID}"
TRAIN_STATUS=$?
set -e
wait "${WATCH_PID}" || true
exit "${TRAIN_STATUS}"
