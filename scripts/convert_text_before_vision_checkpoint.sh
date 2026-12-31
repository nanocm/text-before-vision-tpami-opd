#!/usr/bin/env bash

set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-${HOME}/wfx/models/initiacms/Text-Before-Vision}"
TARGET_DIR="${TARGET_DIR:-${MODEL_ROOT}/huggingface_merged}"
DEEPEYES_ROOT="${DEEPEYES_ROOT:-}"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"

if [[ -z "${DEEPEYES_ROOT}" ]]; then
  echo "Set DEEPEYES_ROOT to a local DeepEyes checkout containing scripts/model_merger.py." >&2
  exit 1
fi
MERGER="${DEEPEYES_ROOT}/scripts/model_merger.py"
if [[ ! -f "${MERGER}" ]]; then
  echo "DeepEyes model merger not found: ${MERGER}" >&2
  exit 1
fi
if [[ ! -d "${MODEL_ROOT}/huggingface" ]]; then
  echo "Text-Before-Vision metadata directory not found: ${MODEL_ROOT}/huggingface" >&2
  exit 1
fi
if ! compgen -G "${MODEL_ROOT}/model_world_size_8_rank_*.pt" >/dev/null; then
  echo "No downloaded Text-Before-Vision rank checkpoints found under ${MODEL_ROOT}." >&2
  exit 1
fi

mkdir -p "${TARGET_DIR}"
echo "Converting FSDP rank checkpoints from ${MODEL_ROOT} to ${TARGET_DIR}."
"${PYTHON}" "${MERGER}" \
  --backend fsdp \
  --hf_model_path "${MODEL_ROOT}/huggingface" \
  --local_dir "${MODEL_ROOT}" \
  --target_dir "${TARGET_DIR}"

echo "Conversion completed. Use ${TARGET_DIR} as the Text-Before-Vision SFT+Agentic-RLVR/GRPO Hugging Face model path after running the preflight checker."

"${PYTHON}" - <<PY
from pathlib import Path
import shutil

source = Path("${MODEL_ROOT}/huggingface")
target = Path("${TARGET_DIR}")
for name in (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "chat_template.json",
):
    path = source / name
    if path.is_file():
        shutil.copy2(path, target / name)
PY

echo "Tokenizer and processor metadata copied to ${TARGET_DIR}."
