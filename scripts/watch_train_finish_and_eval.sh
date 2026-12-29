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
SERVER_LOG="${OUT_DIR}/vllm_server.log"
mkdir -p "${OUT_DIR}"
exec >>"${WATCH_LOG}" 2>&1
echo "[$(date -Is)] watcher started for PID ${TRAIN_PID}"
while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] training process exited"
LATEST="$(find "${CKPT_ROOT}" -mindepth 2 -maxdepth 2 -type d -name actor -printf "%h\n" | sort -V | tail -1)"
if [[ -z "${LATEST}" ]]; then echo "No FSDP checkpoint found"; exit 2; fi
echo "[$(date -Is)] latest checkpoint ${LATEST}"
TARGET_DIR="${MERGED}" bash "${PROJECT_ROOT}/scripts/merge_checkpoint.sh" "${LATEST}"
MODEL_PATH="${MERGED}" PORT=8000 MAX_MODEL_LEN=4608 GPU_MEMORY_UTILIZATION=0.5 SERVED_MODEL_NAME=Text-Before-Vision-Qwen2.5-VL bash "${PROJECT_ROOT}/scripts/run_vllm_ascend_server.sh" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
trap "kill ${SERVER_PID} 2>/dev/null || true" EXIT
for i in $(seq 1 120); do if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then break; fi; sleep 10; done
curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
"${PYTHON}" "${PROJECT_ROOT}/eval/run_xlrs_openai.py" --questions "${PROJECT_ROOT}/outputs/xlrs_bench/questions.jsonl" --image-root "${PROJECT_ROOT}/outputs/xlrs_bench/images" --out "${OUT_DIR}" --api-base http://127.0.0.1:8000/v1 --model Text-Before-Vision-Qwen2.5-VL --workers 2 --timeout 600
echo "[$(date -Is)] XLRS evaluation completed"
