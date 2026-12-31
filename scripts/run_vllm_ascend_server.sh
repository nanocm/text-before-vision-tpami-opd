#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
MODEL_PATH="${MODEL_PATH:-${HOME}/wfx/models/initiacms/Text-Before-Vision/huggingface_merged}"
DRY_RUN="${DRY_RUN:-0}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.25}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Text-Before-Vision-Qwen2.5-VL}"
ENABLE_TOOLS="${ENABLE_TOOLS:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Python interpreter not found: ${PYTHON}" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model config not found: ${MODEL_PATH}/config.json" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/model.safetensors.index.json" && ! -f "${MODEL_PATH}/pytorch_model.bin.index.json" \
  && ! -f "${MODEL_PATH}/model.safetensors" && ! -f "${MODEL_PATH}/pytorch_model.bin" ]]; then
  echo "Hugging Face weight index not found under ${MODEL_PATH}." >&2
  echo "Export the selected Text-Before-Vision checkpoint to Hugging Face format before starting the server." >&2
  exit 1
fi

MODEL_PATH="${MODEL_PATH}" "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

model_path = Path(os.environ["MODEL_PATH"])
index_path = next(
    (candidate for candidate in (model_path / "model.safetensors.index.json", model_path / "pytorch_model.bin.index.json") if candidate.is_file()),
    None,
)
if index_path is None:
    single_file = next(
        (candidate for candidate in (model_path / "model.safetensors", model_path / "pytorch_model.bin") if candidate.is_file()),
        None,
    )
    if single_file is None:
        raise SystemExit("model weights disappeared while checking the model")
    raise SystemExit(0)
index = json.loads(index_path.read_text(encoding="utf-8"))
missing = sorted({name for name in index.get("weight_map", {}).values() if not (model_path / name).is_file()})
if missing:
    raise SystemExit(f"Missing weight shards under {model_path}: {missing}")
PY

PYTHON_ENV_ROOT="$(cd "$(dirname "${PYTHON}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PYTHON_ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
export VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-npu}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

SERVER_ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --trust-remote-code
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --enforce-eager
)
if [[ "${TENSOR_PARALLEL_SIZE}" != "1" ]]; then
  SERVER_ARGS+=(--tensor-parallel-size "${TENSOR_PARALLEL_SIZE}")
fi
if [[ "${ENABLE_TOOLS}" == "1" ]]; then
  SERVER_ARGS+=(--enable-auto-tool-choice --tool-call-parser qwen3_xml)
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'DRY_RUN=1, server command:'
  printf ' %q' "${PYTHON}" -m vllm.entrypoints.openai.api_server "${SERVER_ARGS[@]}" "$@"
  printf '\n'
  exit 0
fi

exec "${PYTHON}" -m vllm.entrypoints.openai.api_server "${SERVER_ARGS[@]}" "$@"
