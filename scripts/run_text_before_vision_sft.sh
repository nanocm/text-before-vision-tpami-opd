#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="/root/wfx/envs/text-before-vision"
CONFIG="${PROJECT_ROOT}/sft/base.yaml"
SMOKE="${SMOKE:-0}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="${ENV_ROOT}/bin:$PATH"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export HCCL_CONNECT_TIMEOUT=120
export ASCEND_LAUNCH_BLOCKING=0

if [[ "${SMOKE}" == "1" ]]; then
  CONFIG="${PROJECT_ROOT}/sft/smoke.yaml"
fi

exec env FORCE_TORCHRUN=1 NPROC_PER_NODE=8 "${ENV_ROOT}/bin/llamafactory-cli" train "${CONFIG}" "$@"
