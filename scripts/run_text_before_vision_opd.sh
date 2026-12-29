#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python}"
MODEL_ROOT="${MODEL_ROOT:-${HOME}/wfx/models}"
DATA_FILE="${OPD_TRAIN_FILE:-${HOME}/wfx/datasets/initiacms/Text-Before-Vision/rl/geollava8k_size12k_all_threads_resized.parquet}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${MODEL_ROOT}/Qwen/Qwen2.5-VL-7B-Instruct}"
STUDENT_PATH="${STUDENT_PATH:-${MODEL_ROOT}/initiacms/Text-Before-Vision/huggingface_merged}"
STUDENT_BASE_PATH="${STUDENT_BASE_PATH:-${BASE_MODEL_PATH}}"
TEACHER_PATH="${TEACHER_PATH:-${BASE_MODEL_PATH}}"
TEACHER_EXPERT_PATH="${TEACHER_EXPERT_PATH:-${STUDENT_PATH}}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
ROLLOUT_N="${ROLLOUT_N:-1}"
LR="${LR:-2e-6}"
LAMBDA_EXK="${LAMBDA_EXK:-0.5}"
DELTA_CLIP_C="${DELTA_CLIP_C:-10.0}"
ETA="${ETA:-1.0}"
ETA_MODE="${ETA_MODE:-fixed}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
TRAINER_N_GPUS_PER_NODE="${TRAINER_N_GPUS_PER_NODE:-8}"
TRAINER_NNODES="${TRAINER_NNODES:-${NNODES:-1}}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-False}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-Text-Before-Vision-ExpertKnowledge-OPD-Qwen2.5-VL-7B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/${EXPERIMENT_NAME}}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-${OUTPUT_ROOT}/rollouts}"
PREFLIGHT_OUTPUT="${PREFLIGHT_OUTPUT:-${OUTPUT_ROOT}/preflight.json}"
CACHE_ROOT="${CACHE_ROOT:-${HOME}/wfx/cache/text_before_vision_opd}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python interpreter not found: ${PYTHON}" >&2
    exit 1
fi

PYTHON_ENV_ROOT="$(cd "$(dirname "${PYTHON}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PYTHON_ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
export VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-npu}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
unset VLLM_ATTENTION_BACKEND
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-eth0}"
export PYTHONBUFFERED=1
export TOKENIZERS_PARALLELISM=false
ulimit -c 0

mkdir -p "${OUTPUT_ROOT}" "${ROLLOUT_DATA_DIR}" "${CACHE_ROOT}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${CACHE_ROOT}/datasets"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/transformers"

echo "Running read-only model and data preflight before the launch command."
PREFLIGHT_ARGS=( \
    --model-path "${STUDENT_PATH}" \
    --student-base-path "${STUDENT_BASE_PATH}" \
    --teacher-path "${TEACHER_PATH}" \
    --teacher-expert-path "${TEACHER_EXPERT_PATH}" \
    --data "${DATA_FILE}" \
    --output "${PREFLIGHT_OUTPUT}" \
)
if [[ "${PREFLIGHT_ALLOW_MISSING_MODELS:-0}" == "1" ]]; then
    PREFLIGHT_ARGS+=(--allow-missing-models)
fi
"${PYTHON}" "${PROJECT_ROOT}/scripts/prepare_text_before_vision_opd.py" "${PREFLIGHT_ARGS[@]}"

if [[ "${TRAINER_NNODES}" -gt 1 ]]; then
    echo "Multi-node mode (${TRAINER_NNODES} nodes): run the dynamic-address and cross-node HCCL preflight before launching."
else
    echo "Single-node mode (${TRAINER_NNODES} node): no cross-node HCCL preflight is required."
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1, stopping before the training entry point."
    exit 0
fi

set -- "$@"
exec "${PYTHON}" -m verl.trainer.main_ppo --config-name vgs_opd \
    data.train_files="[\"${DATA_FILE}\"]" \
    data.val_files="[]" \
    data.filter_overlong_prompts=False \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.truncation=error \
    data.shuffle=True \
    data.trust_remote_code=True \
    data.return_multi_modal_inputs=True \
    data.image_key=images \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    +data.cache_dir="${CACHE_ROOT}/verl" \
    data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path="${STUDENT_PATH}" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=eager \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}" \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${PROJECT_ROOT}/configs/image_zoom_in_tool.yaml" \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_MODEL_LEN}" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.policy_loss.loss_mode=vgs_opd \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.actor.self_distillation.full_logit_distillation=True \
    actor_rollout_ref.actor.self_distillation.distillation_topk=100 \
    actor_rollout_ref.actor.self_distillation.distillation_add_tail=True \
    actor_rollout_ref.actor.self_distillation.is_clip=2.0 \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.student_base_path="${STUDENT_BASE_PATH}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.teacher_path="${TEACHER_PATH}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.teacher_expert_path="${TEACHER_EXPERT_PATH}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.lambda_exk="${LAMBDA_EXK}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.delta_clip_c="${DELTA_CLIP_C}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.eta_mode="${ETA_MODE}" \
    actor_rollout_ref.actor.self_distillation.expert_knowledge.eta="${ETA}" \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=False \
    reward_model.enable=False \
    reward_model.use_reward_loop=False \
    critic.model.path="${STUDENT_PATH}" \
    custom_reward_function.path=null \
    trainer.project_name=Text-Before-Vision \
    trainer.group_name="${EXPERIMENT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.logger='["console","tensorboard"]' \
    trainer.n_gpus_per_node="${TRAINER_N_GPUS_PER_NODE}" \
    trainer.nnodes="${TRAINER_NNODES}" \
    trainer.save_freq=100 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    trainer.default_local_dir="${OUTPUT_ROOT}/checkpoints" \
    trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
    trainer.device=npu \
    trainer.use_legacy_worker_impl=enable \
    "$@"
