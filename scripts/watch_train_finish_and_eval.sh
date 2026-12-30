#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
TRAIN_PID="${TRAIN_PID:-511061}"
EXP_DIR="${EXP_DIR:-${PROJECT_ROOT}/outputs/Text-Before-Vision-ExpertKnowledge-OPD-Qwen2.5-VL-7B-hw1-single}"
CKPT_ROOT="${EXP_DIR}/checkpoints"
OUT_DIR="${PROJECT_ROOT}/outputs/xlrs_bench/final"
MERGED="${EXP_DIR}/huggingface_final"
WATCH_LOG="${EXP_DIR}/watch_finish.log"
HW2_HOST="${HW2_HOST:-hw2}"
mkdir -p "${OUT_DIR}"
exec >>"${WATCH_LOG}" 2>&1
echo "[$(date -Is)] watcher started for PID ${TRAIN_PID}"
if [[ "${SKIP_TRAIN_WAIT:-0}" == "1" ]]; then
  echo "[$(date -Is)] training completion was supplied by the caller"
else
  while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 60; done
  echo "[$(date -Is)] training process exited"
fi
LATEST="$(find "${CKPT_ROOT}" -mindepth 2 -maxdepth 2 -type d -name actor -printf "%h\n" | sort -V | tail -1)"
if [[ -z "${LATEST}" ]]; then echo "No FSDP checkpoint found"; exit 2; fi
echo "[$(date -Is)] latest checkpoint ${LATEST}"
TARGET_DIR="${MERGED}" bash "${PROJECT_ROOT}/scripts/merge_checkpoint.sh" "${LATEST}"
echo "[$(date -Is)] waiting for any local partial evaluation to finish"
while pgrep -f "eval/run_xlrs_passk.py" >/dev/null 2>&1; do
  sleep 60
done
pkill -f "vllm.entrypoints.openai.api_server.*--port 8000" >/dev/null 2>&1 || true
echo "[$(date -Is)] waiting for ${HW2_HOST} to become idle before evaluation"
while [[ "$(ssh -o BatchMode=yes "${HW2_HOST}" "/usr/local/bin/npu-smi info 2>/dev/null | grep -Ec '^\\|[[:space:]]+[0-7][[:space:]]+[01][[:space:]]+\\|[[:space:]]+[0-9]+[[:space:]]+\\|'" || true)" != "0" ]]; do
  sleep 60
done
echo "[$(date -Is)] ${HW2_HOST} is idle"
MODEL_PATH="${MERGED}" OUT_DIR="${OUT_DIR}" SERVED_MODEL_NAME=Text-Before-Vision-Qwen2.5-VL \
  bash "${PROJECT_ROOT}/scripts/run_xlrs_four_server_eval.sh"
echo "[$(date -Is)] XLRS accuracy and Pass@k evaluation completed"
