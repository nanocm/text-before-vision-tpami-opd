#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH must point to the merged Hugging Face model}"
MODEL_NAME="${SERVED_MODEL_NAME:-Text-Before-Vision-Qwen2.5-VL}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/outputs/xlrs_bench/final}"
HW2_HOST="${HW2_HOST:-hw2}"
HW2_PROJECT_ROOT="${HW2_PROJECT_ROOT:-${PROJECT_ROOT}}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
HW2_PORT="${HW2_PORT:-8001}"
PASSK_SAMPLES="${PASSK_SAMPLES:-32}"
EVAL_WORKERS="${EVAL_WORKERS:-16}"

mkdir -p "${OUT_DIR}/xlrs" "${OUT_DIR}/passk"
LOCAL_LOG="${OUT_DIR}/vllm_hw1.log"
HW2_LOG="${OUT_DIR}/vllm_hw2.log"

MODEL_PATH="${MODEL_PATH}" PORT="${LOCAL_PORT}" MAX_MODEL_LEN=4608 GPU_MEMORY_UTILIZATION=0.5 TENSOR_PARALLEL_SIZE=8 SERVED_MODEL_NAME="${MODEL_NAME}" \
  bash "${PROJECT_ROOT}/scripts/run_vllm_ascend_server.sh" >"${LOCAL_LOG}" 2>&1 &
LOCAL_SERVER_PID=$!

ssh "${HW2_HOST}" "cd '${HW2_PROJECT_ROOT}' && MODEL_PATH='${MODEL_PATH}' PORT='${HW2_PORT}' MAX_MODEL_LEN=4608 GPU_MEMORY_UTILIZATION=0.5 TENSOR_PARALLEL_SIZE=8 SERVED_MODEL_NAME='${MODEL_NAME}' bash scripts/run_vllm_ascend_server.sh" >"${HW2_LOG}" 2>&1 &
REMOTE_SSH_PID=$!

cleanup() {
  kill "${LOCAL_SERVER_PID}" 2>/dev/null || true
  kill "${REMOTE_SSH_PID}" 2>/dev/null || true
  ssh "${HW2_HOST}" "pkill -f 'vllm.entrypoints.openai.api_server.*--port ${HW2_PORT}'" >/dev/null 2>&1 || true
}
trap cleanup EXIT

wait_ready() {
  local url="$1"
  for _ in $(seq 1 180); do
    if curl -fsS "${url}/models" >/dev/null 2>&1; then return 0; fi
    sleep 10
  done
  echo "Server did not become ready at ${url}" >&2
  return 1
}

wait_ready_remote() {
  for _ in $(seq 1 180); do
    if ssh -o BatchMode=yes "${HW2_HOST}" "curl -fsS http://127.0.0.1:${HW2_PORT}/v1/models >/dev/null 2>&1"; then
      return 0
    fi
    sleep 10
  done
  echo "Server did not become ready on ${HW2_HOST}:127.0.0.1:${HW2_PORT}" >&2
  return 1
}

wait_ready "http://127.0.0.1:${LOCAL_PORT}/v1"
wait_ready_remote

run_shard() {
  local shard="$1"
  local endpoint="$2"
  local log="$3"
  "${PYTHON}" "${PROJECT_ROOT}/eval/run_xlrs_passk.py" \
    --api-base "${endpoint}" --model "${MODEL_NAME}" --out "${OUT_DIR}/xlrs" \
    --samples 1 --temperature 0 --workers "${EVAL_WORKERS}" --shard-index "${shard}" --shard-count 2 \
    >"${log}" 2>&1 &
  echo $!
}

XLRS_LOG0="${OUT_DIR}/xlrs_hw1.log"
XLRS_LOG1="${OUT_DIR}/xlrs_hw2.log"
XLRS_PID0="$(run_shard 0 http://127.0.0.1:${LOCAL_PORT}/v1 "${XLRS_LOG0}")"
ssh "${HW2_HOST}" "cd '${HW2_PROJECT_ROOT}' && '${PYTHON}' '${PROJECT_ROOT}/eval/run_xlrs_passk.py' --api-base http://127.0.0.1:${HW2_PORT}/v1 --model '${MODEL_NAME}' --out '${OUT_DIR}/xlrs' --samples 1 --temperature 0 --workers '${EVAL_WORKERS}' --shard-index 1 --shard-count 2" >"${XLRS_LOG1}" 2>&1 &
XLRS_REMOTE_PID=$!
wait "${XLRS_PID0}"
wait "${XLRS_REMOTE_PID}"
"${PYTHON}" "${PROJECT_ROOT}/eval/score_xlrs.py" --inputs "${OUT_DIR}/xlrs/predictions_shard_00.jsonl" "${OUT_DIR}/xlrs/predictions_shard_01.jsonl" --out "${OUT_DIR}/xlrs/score.json"

run_passk_shard() {
  local shard="$1"
  local endpoint="$2"
  local log="$3"
  "${PYTHON}" "${PROJECT_ROOT}/eval/run_xlrs_passk.py" \
    --api-base "${endpoint}" --model "${MODEL_NAME}" --out "${OUT_DIR}/passk" \
    --samples "${PASSK_SAMPLES}" --temperature 0.7 --workers "${EVAL_WORKERS}" --shard-index "${shard}" --shard-count 2 \
    >"${log}" 2>&1 &
  echo $!
}

PASSK_LOG0="${OUT_DIR}/passk_hw1.log"
PASSK_LOG1="${OUT_DIR}/passk_hw2.log"
PASSK_PID0="$(run_passk_shard 0 http://127.0.0.1:${LOCAL_PORT}/v1 "${PASSK_LOG0}")"
ssh "${HW2_HOST}" "cd '${HW2_PROJECT_ROOT}' && '${PYTHON}' '${PROJECT_ROOT}/eval/run_xlrs_passk.py' --api-base http://127.0.0.1:${HW2_PORT}/v1 --model '${MODEL_NAME}' --out '${OUT_DIR}/passk' --samples '${PASSK_SAMPLES}' --temperature 0.7 --workers '${EVAL_WORKERS}' --shard-index 1 --shard-count 2" >"${PASSK_LOG1}" 2>&1 &
PASSK_REMOTE_PID=$!
wait "${PASSK_PID0}"
wait "${PASSK_REMOTE_PID}"
"${PYTHON}" "${PROJECT_ROOT}/eval/score_xlrs.py" --inputs "${OUT_DIR}/passk/predictions_shard_00.jsonl" "${OUT_DIR}/passk/predictions_shard_01.jsonl" --out "${OUT_DIR}/passk/score.json"

echo "XLRS and Pass@k evaluation completed under ${OUT_DIR}"
