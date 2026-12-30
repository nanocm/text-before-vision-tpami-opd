#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH must point to the merged Hugging Face model}"
MODEL_NAME="${SERVED_MODEL_NAME:-Text-Before-Vision-Qwen2.5-VL}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/outputs/xlrs_bench/final}"
HW2_HOST="${HW2_HOST:-hw2}"
HW2_PROJECT_ROOT="${HW2_PROJECT_ROOT:-${PROJECT_ROOT}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
EVAL_WORKERS="${EVAL_WORKERS:-64}"
PASSK_SAMPLES="${PASSK_SAMPLES:-32}"
QUESTION_COUNT="$(wc -l < "${PROJECT_ROOT}/outputs/xlrs_bench/questions.jsonl")"

mkdir -p "${OUT_DIR}/xlrs" "${OUT_DIR}/passk"
SERVER_PIDS=()
REMOTE_SERVER_PIDS=()
LOCAL_PIDS=()
REMOTE_PIDS=()

cleanup() {
  for pid in "${SERVER_PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
  ssh "${HW2_HOST}" "pkill -f 'vllm.entrypoints.openai.api_server.*--port 8001' 2>/dev/null || true; pkill -f 'vllm.entrypoints.openai.api_server.*--port 8003' 2>/dev/null || true" >/dev/null 2>&1 || true
}
trap cleanup EXIT

start_local_server() {
  local port="$1"
  local visible="$2"
  local log="$3"
  ASCEND_RT_VISIBLE_DEVICES="${visible}" MODEL_PATH="${MODEL_PATH}" PORT="${port}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
    GPU_MEMORY_UTILIZATION=0.5 TENSOR_PARALLEL_SIZE=4 SERVED_MODEL_NAME="${MODEL_NAME}" \
    bash "${PROJECT_ROOT}/scripts/run_vllm_ascend_server.sh" >"${log}" 2>&1 &
  SERVER_PIDS+=("$!")
}

start_remote_server() {
  local port="$1"
  local visible="$2"
  local log="$3"
  ssh "${HW2_HOST}" "cd '${HW2_PROJECT_ROOT}' && ASCEND_RT_VISIBLE_DEVICES='${visible}' MODEL_PATH='${MODEL_PATH}' PORT='${port}' MAX_MODEL_LEN='${MAX_MODEL_LEN}' GPU_MEMORY_UTILIZATION=0.5 TENSOR_PARALLEL_SIZE=4 SERVED_MODEL_NAME='${MODEL_NAME}' bash scripts/run_vllm_ascend_server.sh" >"${log}" 2>&1 &
  REMOTE_SERVER_PIDS+=("$!")
}

wait_local_ready() {
  local port="$1"
  for _ in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then return 0; fi
    sleep 10
  done
  return 1
}

wait_remote_ready() {
  local port="$1"
  for _ in $(seq 1 180); do
    if ssh -o BatchMode=yes "${HW2_HOST}" "curl -fsS http://127.0.0.1:${port}/v1/models >/dev/null 2>&1"; then return 0; fi
    sleep 10
  done
  return 1
}

expected_records() {
  local samples="$1"
  local shard="$2"
  local shard_count="$3"
  local total=$((QUESTION_COUNT * samples))
  echo $(((total + shard_count - shard - 1) / shard_count))
}

prediction_complete() {
  local path="$1"
  local expected="$2"
  [[ -s "${path}" ]] && [[ "$(wc -l < "${path}")" -eq "${expected}" ]]
}

run_local() {
  local endpoint="$1"
  local shard="$2"
  local samples="$3"
  local temperature="$4"
  local output="$5"
  local log="$6"
  "${PYTHON}" "${PROJECT_ROOT}/eval/run_xlrs_passk.py" --api-base "${endpoint}" --model "${MODEL_NAME}" \
    --out "${output}" --samples "${samples}" --temperature "${temperature}" --workers "${EVAL_WORKERS}" \
    --shard-index "${shard}" --shard-count 4 >"${log}" 2>&1 &
  LOCAL_PIDS+=("$!")
}

run_remote() {
  local endpoint="$1"
  local shard="$2"
  local samples="$3"
  local temperature="$4"
  local output="$5"
  local log="$6"
  ssh "${HW2_HOST}" "'${PYTHON}' '${PROJECT_ROOT}/eval/run_xlrs_passk.py' --api-base '${endpoint}' --model '${MODEL_NAME}' --out '${output}' --samples '${samples}' --temperature '${temperature}' --workers '${EVAL_WORKERS}' --shard-index '${shard}' --shard-count 4" >"${log}" 2>&1 &
  REMOTE_PIDS+=("$!")
}

start_local_server 8000 0,1,2,3 "${OUT_DIR}/vllm_hw1a.log"
start_local_server 8002 4,5,6,7 "${OUT_DIR}/vllm_hw1b.log"
start_remote_server 8001 0,1,2,3 "${OUT_DIR}/vllm_hw2a.log"
start_remote_server 8003 4,5,6,7 "${OUT_DIR}/vllm_hw2b.log"
wait_local_ready 8000
wait_local_ready 8002
wait_remote_ready 8001
wait_remote_ready 8003

run_eval_group() {
  local samples="$1"
  local temperature="$2"
  local output="$3"
  local prefix="$4"
  local expected
  expected="$(expected_records "${samples}" 0 4)"
  if ! prediction_complete "${output}/predictions_shard_00.jsonl" "${expected}"; then
    run_local http://127.0.0.1:8000/v1 0 "${samples}" "${temperature}" "${output}" "${OUT_DIR}/${prefix}_hw1a.log"
  fi
  if ! prediction_complete "${output}/predictions_shard_01.jsonl" "${expected}"; then
    run_local http://127.0.0.1:8002/v1 1 "${samples}" "${temperature}" "${output}" "${OUT_DIR}/${prefix}_hw1b.log"
  fi
  if ! prediction_complete "${output}/predictions_shard_02.jsonl" "${expected}"; then
    run_remote http://127.0.0.1:8001/v1 2 "${samples}" "${temperature}" "${output}" "${OUT_DIR}/${prefix}_hw2a.log"
  fi
  if ! prediction_complete "${output}/predictions_shard_03.jsonl" "${expected}"; then
    run_remote http://127.0.0.1:8003/v1 3 "${samples}" "${temperature}" "${output}" "${OUT_DIR}/${prefix}_hw2b.log"
  fi
  for pid in "${LOCAL_PIDS[@]}"; do wait "${pid}"; done
  for pid in "${REMOTE_PIDS[@]}"; do wait "${pid}"; done
  LOCAL_PIDS=()
  REMOTE_PIDS=()
  "${PYTHON}" "${PROJECT_ROOT}/eval/score_xlrs.py" \
    --inputs "${output}/predictions_shard_00.jsonl" "${output}/predictions_shard_01.jsonl" \
    "${output}/predictions_shard_02.jsonl" "${output}/predictions_shard_03.jsonl" \
    --out "${output}/score.json"
}

run_eval_group 1 0 "${OUT_DIR}/xlrs" xlrs
run_eval_group "${PASSK_SAMPLES}" 0.7 "${OUT_DIR}/passk" passk
echo "Four-server XLRS and Pass@k evaluation completed under ${OUT_DIR}"
