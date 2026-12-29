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
mkdir -p "${OUT_DIR}"
exec >>"${WATCH_LOG}" 2>&1
echo "[$(date -Is)] watcher started for PID ${TRAIN_PID}"
while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] training process exited"
LATEST="$(find "${CKPT_ROOT}" -mindepth 2 -maxdepth 2 -type d -name actor -printf "%h\n" | sort -V | tail -1)"
if [[ -z "${LATEST}" ]]; then echo "No FSDP checkpoint found"; exit 2; fi
echo "[$(date -Is)] latest checkpoint ${LATEST}"
TARGET_DIR="${MERGED}" bash "${PROJECT_ROOT}/scripts/merge_checkpoint.sh" "${LATEST}"
MODEL_PATH="${MERGED}" OUT_DIR="${OUT_DIR}" SERVED_MODEL_NAME=Text-Before-Vision-Qwen2.5-VL \
  bash "${PROJECT_ROOT}/scripts/run_xlrs_dual_eval.sh"
echo "[$(date -Is)] XLRS accuracy and Pass@k evaluation completed"
