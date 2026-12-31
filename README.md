# Text-Before-Vision Expert-Knowledge OPD

这份目录是 Text-Before-Vision 的 TPAMI 扩展验证代码。它在 verl fork 中加入了四模型 expert-knowledge OPD，训练学生模型时同时使用预 SFT 学生、预 SFT 教师和后 SFT 教师的 log-prob。

## 本机路径与运行环境

项目代码只放在当前工作目录。公共模型和数据使用共享目录中的路径。推荐使用已经包含 Ascend 版 vLLM、`torch-npu`、Ray、Hydra 和 tensordict 的 `text-before-vision-eval` 环境。OPD fork 的 `requirements.txt` 来自 CUDA 版本的上游 verl，不能直接覆盖 Ascend 环境中的 PyTorch。

```bash
cd /workspace/mnt/wangfengxiang/text/vision_opd
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/lib:${LD_LIBRARY_PATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

`run_text_before_vision_opd.sh` 已包含这些设置，并使用 `VLLM_TARGET_DEVICE=npu`。当前验证通过的训练参数是单机 8 卡、`GPU_MEMORY_UTILIZATION=0.5`、`USE_REMOVE_PADDING=False`、`ROLLOUT_N=1`、训练 batch 8 和最大 rollout 长度 4608。默认 `trainer.nnodes=1`，单机 8 卡仍会使用本机卡间 HCCL 通信，但不需要 hw2 地址或跨节点 HCCL gather 预检。只有设置 `TRAINER_NNODES>1` 进行多机训练时，才需要按 `~/wfx/quickstart.md` 动态确认节点地址并按 `~/wfx/QA.md` 完成跨节点 HCCL 检查。

actor 与冻结模块的 FSDP `model_dtype` 显式设为 `bfloat16`，参数和优化器 offload 已打开，用于控制每卡峰值显存。

## GPU 资源

默认配置使用单机 8 张 Ascend 910（`trainer.nnodes=1`、`trainer.n_gpus_per_node=8`）。训练 worker 在这 8 张卡上共置可训练的 SFT-only student、冻结的 Qwen2.5-VL base student、冻结的 Qwen2.5-VL base teacher 和冻结的 SFT-only teacher expert，四个模型都通过 FSDP 分片，不需要额外 GPU 部署教师或基座模型。训练内置的 vLLM rollout 也使用同一资源池，`tensor_model_parallel_size=1`，并通过 `free_cache_engine=True` 在训练和 rollout 之间释放缓存。正式运行记录的 allocator 峰值约 52.21 GB，单卡 HBM 使用量约 36–40 GB。hw1 训练期间需要独占这 8 张卡。

当前配置使用 GRPO，关闭 KL loss、critic 和 reward model，因此不会额外占用 critic、reference policy 或 reward model 的 GPU。`scripts/run_vllm_ascend_server.sh` 是评测时的独立 OpenAI 兼容服务，只有在与训练并行启动时才需要另行安排 GPU。设置 `TRAINER_NNODES=2` 后才会扩展到双机 16 卡，并需要跨节点 HCCL 检查。

Hugging Face、datasets 和 verl 的缓存默认写入 `~/wfx/cache/text_before_vision_opd`，避免使用只读的 `/root/.cache`。可通过 `CACHE_ROOT` 改到同一共享存储下的其他缓存目录。

## 模型与数据

## 当前实验阶段判定

正式 TPAMI 主实验已经按原始 Qwen2.5-VL → SFT → OPD 流程完成。SFT 从原始 Qwen2.5-VL 开始，使用 `text_en_cot` 和 `geollava_superrs` 数据。OPD 的 student 和 teacher expert 都从本次 SFT-only checkpoint 初始化，base student 和 base teacher 都保持为原始 Qwen2.5-VL。

正式 SFT checkpoint 位于 `outputs/Text-Before-Vision-SFT-Qwen2.5-VL-7B-hw1`。正式 OPD checkpoint 位于 `outputs/Text-Before-Vision-SFT-ExpertKnowledge-OPD-Qwen2.5-VL-7B-hw1/checkpoints/global_step_1509`，合并后的 Hugging Face 目录位于同一实验目录的 `huggingface_final`。

旧目录 `Text-Before-Vision-ExpertKnowledge-OPD-Qwen2.5-VL-7B-hw1-retry` 仍保留。它从原论文 SFT+GRPO checkpoint 开始，属于 exploratory 运行，不能与本节正式结果混用。

训练需要四个 Hugging Face 格式的模型目录。

| 角色 | 默认路径 | 状态 |
| --- | --- | --- |
| 可训练 Text-Before-Vision student | `outputs/Text-Before-Vision-SFT-Qwen2.5-VL-7B-hw1` | 本次从原始 Qwen2.5-VL 重新训练得到的 SFT-only checkpoint |
| 冻结 base student | `~/wfx/models/Qwen/Qwen2.5-VL-7B-Instruct` | Text-Before-Vision recipe 之前的 Qwen2.5-VL base，本机已有完整 5 shard 权重 |
| 冻结 base teacher | `~/wfx/models/Qwen/Qwen2.5-VL-7B-Instruct` | 与 base student 使用同一 Qwen2.5-VL base |
| 冻结 Text-Before-Vision teacher expert | `outputs/Text-Before-Vision-SFT-Qwen2.5-VL-7B-hw1` | 与正式 student 的初始 checkpoint 相同，代表本次 SFT-only expert 状态 |

Text-Before-Vision 仓库中的 `model_world_size_8_rank_*.pt` 是原论文 SFT+Agentic RLVR/GRPO 产出的 8 路分布式 checkpoint，不能直接作为 `AutoModel` 的 Hugging Face 目录。它们已经使用原项目的 DeepEyes FSDP merger 导出到 `huggingface_merged`，并复制了 tokenizer 和 processor metadata。当前 `verl.model_merger` 对 Qwen2.5-VL 的 Megatron 合并未实现，因此保留了原项目的 DeepEyes merger。

公开 rank 文件的下载入口是 [download_text_before_vision_sft.sh](/workspace/mnt/wangfengxiang/text/vision_opd/scripts/download_text_before_vision_sft.sh)。它只下载文件，不转换权重，也不启动训练。当前 8 个 rank 已通过 Proxy1 下载完成。需要使用 Proxy1 续传时执行 [download_text_before_vision_sft_proxy1.py](/workspace/mnt/wangfengxiang/text/vision_opd/scripts/download_text_before_vision_sft_proxy1.py)。

Proxy1 分段续传入口是 [download_text_before_vision_sft_proxy1.py](/workspace/mnt/wangfengxiang/text/vision_opd/scripts/download_text_before_vision_sft_proxy1.py)。它使用 Range 请求和 `.part` 文件，可在中断后恢复。

```bash
/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python \
  scripts/download_text_before_vision_sft_proxy1.py \
  --model-dir ~/wfx/models/initiacms/Text-Before-Vision \
  --proxy http://127.0.0.1:17890
```

原项目使用 DeepEyes 的 FSDP merger 导出 Hugging Face 权重。本目录提供 [convert_text_before_vision_checkpoint.sh](/workspace/mnt/wangfengxiang/text/vision_opd/scripts/convert_text_before_vision_checkpoint.sh)，用于在未来重新下载 checkpoint 时复现转换。

SFT 使用 `sft/dataset_info.json` 中登记的 148,777 条纯文本 CoT 样本和 12,228 条 GeoLLaVA 样本。OPD 使用 `~/wfx/datasets/initiacms/Text-Before-Vision/rl/geollava8k_size12k_all_threads_resized.parquet` 中的 12,078 条记录，每条记录含 `prompt`、JPEG `bytes`、图像路径和奖励字段。读取优先使用内嵌 bytes，不依赖原数据中的 `/home/chenmingshuo-p/...` 路径。

先执行只读前置检查。

```bash
/workspace/mnt/wangfengxiang/envs/text-before-vision-eval/bin/python \
  scripts/prepare_text_before_vision_opd.py --allow-missing-models
```

检查结果会写入 `outputs/preflight/text_before_vision_opd.json`。补齐四个模型后去掉 `--allow-missing-models`，模型检查才会通过。

## 工具调用配置

数据中的 prompt 使用 `image_zoom_in_tool` 的 XML 工具调用格式。启动脚本启用 `tool_agent`、多轮 rollout 和 `configs/image_zoom_in_tool.yaml`，因此 rollouts 会执行图像裁剪并把工具返回图像放回对话。Qwen2.5-VL 使用模型自带 chat template，不再强制套用 qwen35 模板。

`ImageZoomInTool` 已补上缺省 schema。没有显式传入 schema 时也能初始化工具。

## 启动入口

脚本会先执行模型、数据和运行时检查。检查失败会直接退出，不会启动 Ray、vLLM 或训练进程。

```bash
DRY_RUN=1 PREFLIGHT_ALLOW_MISSING_MODELS=1 bash scripts/run_text_before_vision_opd.sh
```

真正启动前需要确认四个模型路径，并完成本地模型、数据和运行时 preflight。默认的单机 8 卡配置不需要双机 HCCL 检查。只有设置 `TRAINER_NNODES>1` 时，才需要按 `~/wfx/quickstart.md` 动态设置节点地址，并通过 HCCL 标量 `all_reduce` 与跨节点 `all_gather_into_tensor` 预检。当前默认路径已经通过本地模型和数据检查。`QA.md` 记录的 hw2 HCCN 网关问题只影响使用 hw2 的多机配置。

兼容旧入口的 `scripts/run_expert_knowledge_opd.sh` 只是转发到本机脚本。当前已完成静态检查、5 项 CPU OPD 数学断言、processor 和数据前置检查、完整 Hydra 配置解析、vLLM rollout、OPD loss 反向和 optimizer step 验证。当前 retry 训练运行在 hw1 单机 8 卡，日志位于 `outputs/Text-Before-Vision-ExpertKnowledge-OPD-Qwen2.5-VL-7B-hw1-retry.train.log`。

如果单步在 actor backward 阶段触发 NPU OOM，`scripts/resume_opd_after_oom.sh` 会等待 hw1 空闲，从最近的完整 checkpoint 自动恢复，并将 rollout 显存比例调为 0.35、最大 prompt 长度调为 3072、最大模型长度调为 3584。PPO mini-batch 保持为 8，因为 verl 会按 8 卡归一化全局 mini-batch。

## 测试与评测入口

模型导出为 Hugging Face 格式后，可用 [run_vllm_ascend_server.sh](/workspace/mnt/wangfengxiang/text/vision_opd/scripts/run_vllm_ascend_server.sh) 启动 Qwen2.5-VL 的 OpenAI 兼容服务。该脚本会先检查权重 index 和全部 shard，只在显式执行时启动服务，默认把 vLLM-Ascend 显存比例限制为 0.25。

```bash
MODEL_PATH=~/wfx/models/initiacms/Text-Before-Vision/huggingface_merged \
  bash scripts/run_vllm_ascend_server.sh
```

需要测试 XML 工具调用时加上 `ENABLE_TOOLS=1`，服务会启用 `qwen3_xml` parser。

XLRS-Bench-lite 已在 `outputs/xlrs_bench/` 完成 3,080 题、1,494 张图像的冻结 manifest 和图像提取。正式 OPD 模型已在 hw1、hw3、hw4 各启动两个 TP=4 的 vLLM-Ascend 服务，使用六个 shard 并行完成 XLRS accuracy 和原仓库协议的 Pass@k。hw2 当时由高优先级实验占用，因此保持未使用。结果位于 `outputs/xlrs_bench/formal_opd_sft_only_6server/`。XLRS accuracy 的 micro accuracy 为 `0.4142857143`，Pass@1 为 `0.32421875`，Pass@2 为 `0.4934279430`，Pass@4 为 `0.6810152424`，Pass@8 为 `0.8363668154`，Pass@16 为 `0.9260390715`，Pass@32 为 `0.9642857143`。
