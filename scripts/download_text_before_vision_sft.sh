#!/usr/bin/env bash

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${HOME}/wfx/models/initiacms/Text-Before-Vision}"
HF_REPO="${HF_REPO:-initiacms/Text-Before-Vision}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python interpreter not found: ${PYTHON}" >&2
  exit 1
fi
mkdir -p "${MODEL_DIR}"

export HF_ENDPOINT
export HF_HOME="${HF_HOME:-${HOME}/wfx/cache/text_before_vision_opd/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://10.20.8.2:3128}"
export HTTP_PROXY="${HTTP_PROXY:-http://10.20.8.2:3128}"

echo "Downloading public Text-Before-Vision rank checkpoints into ${MODEL_DIR}."
echo "This script only downloads files. It does not convert weights or start training."

for rank in 0 1 2 3 4 5 6 7; do
  "${PYTHON}" -m huggingface_hub.cli.hf download "${HF_REPO}" \
    "model_world_size_8_rank_${rank}.pt" \
    --repo-type model \
    --local-dir "${MODEL_DIR}" \
    --max-workers 1
done

echo "Download completed. Export the rank checkpoints to Hugging Face format before using them as OPD model paths."
