代码主要实现一个多教师的OPD方法，其核心思想类似 Decomposed On-Policy Distillation for Vision-Language Reasoning: Steering  Gradients for Visual Grounding.  
首先介绍 Decomposed On-Policy Distillation for Vision-Language Reasoning: Steering  Gradients for Visual Grounding 这篇文章。这篇文章认为视觉多模态模型在进行OPD时，文本的流畅性和文本和视觉的关联性有可能是两个不相关的优化目标，而单独优化文本和视觉的关联性会提升模型解决视觉问题的能力。具体来说，定义图片$I$、文本问题$x$、rollout结果为$\tau$，学生模型为$p^\theta_s$，建模的概率分布$p^\theta_s(\tau|I, x)$可以分解为文本先验部分$p^\theta_s(\tau|x)$和图像似然部分 $\text{log}(p^\theta_s(\tau|I, x))-\text{log}(p^\theta_s(\tau|x))$。  
代码实现部分，其核心包括如下步骤：  
1. 给定图片-文本数据集和待训练的学生模型，进行一轮rollout。
2. 将带图片的问题与结果通过学生模型，同时并行提供一个把图片Mask掉的输入，分别得到一组概率$\text{log}(p^\theta_s(\tau|I, x))$和$\text{log}(\text{stop\_gradient}(p^\theta_s(\tau|x)))$;
3. 将带图片的问题与结果通过教师模型（教师模型定义为$q_t$），同时并行提供一个把图片Mask掉的输入，分别得到一组概率$\text{log}(q_t(\tau|I, x))$和$\text{log}(q_t(\tau|x))$;
4. 计算一个辅助分布$\text{log}(q^*_t(\tau|I, x))=\text{log}(p_s^\theta(\tau|x))+\text{log}(q_t(\tau|I, x))-\text{log}(q_t(\tau|x))$。辅助分布表示了“在教师模型提供视觉似然辅助的情况下，学生模型在当前图片、文本输入下应当给出的概率分布”。
5. 计算视觉辅助损失 $\ell_\text{vis}=D_{KL}(p^\theta_s(\tau|I, x)||q^*_t(\tau|I, x))$
6. 计算文本辅助损失 $\ell_\text{lang}=D_{KL}(p^\theta_s(\tau|x)||q_t(\tau|x))$
7. 计算标准OPD损失 $\ell_\text{opd}=D_{KL}(p^\theta_s(\tau|I, x)||q_t(\tau|I, x))$
8. 数值稳定性处理：辅助分布中的增量项 $\text{log}(q_t(\tau|I, x))-\text{log}(q_t(\tau|x))$ 在 $q_t(\tau|x)$ 接近0的token上可能出现数值爆炸，需要在计算 $q^*_t$ 之前对该增量做截断，即$\Delta_\text{vis}=\text{clip}\Big(\text{log}(q_t(\tau|I, x))-\text{log}(q_t(\tau|x)),\ -c,\ c\Big)
$其中 $c$ 为一个固定的截断阈值（例如10左右，需要结合实际的log-prob量级做调整），再用截断后的 $\Delta_\text{vis}$ 替代原始增量项参与 $q^*_t$ 的构造。
9. 梯度范数归一化：由于叠加 $\ell_\text{vis}$、$\ell_\text{lang}$ 会改变总损失的梯度模长，等价于隐式改变了学习率，因此在反传前需要引入归一化系数 $\eta$，使得叠加后的梯度模长与仅使用 $\ell_\text{opd}$ 时保持一致：
$\eta=\frac{\|\nabla_\theta \ell_\text{opd}\|_2}{\|\nabla_\theta(\ell_\text{opd}+\gamma\,\ell_\text{vis}+\lambda\,\ell_\text{lang})\|_2}$实际反传的总损失为 $\eta\cdot(\ell_\text{opd}+\gamma\,\ell_\text{vis}+\lambda\,\ell_\text{lang})$。考虑到每步都计算梯度范数会带来额外开销，可以像原论文一样，在训练初期离线统计 $\eta$ 随 $\gamma,\lambda$ 变化的取值并固定为常数使用。
10. 最终优化目标是三个损失的加权求和，按上述方式做数值截断和梯度归一化后再反传。  

在我的实验中，我希望使用类似的框架解决遥感领域视觉模型强化学习任务中专家知识微调对强化学习的影响，让模型能更好地调用放大图像、切片图像等工具，更好地分析超高分辨率的遥感图像。  
这类任务中，首先需要使用遥感领域的地球科学专业文本对通用的视觉模型进行SFT以注入专家知识，之后使用OPD进行toll calling能力的强化。  
这里的 OPD 扩展从原论文已经完成 SFT+Agentic RLVR/GRPO 的 Text-Before-Vision checkpoint 继续训练。通用 Qwen2.5-VL base 与原论文专家 checkpoint 之间的知识变化可能影响工具调用过程，例如统计某山区农田面积时，原有视觉先验可能放大平原地块，而遥感专家知识要求同时考虑山上梯田。我们希望通过“Text-Before-Vision recipe 注入前后模型的变化”消除这类先验影响。这需要4个模型，分别是 recipe 注入前的学生模型$p^	heta_s$、原论文 Text-Before-Vision checkpoint 初始化的学生模型$p^	heta_{s,k}$、recipe 注入前的教师模型$q_t$、原论文 Text-Before-Vision checkpoint 初始化的教师模型$q_{t,k}$。
具体来说，我考虑这种实现方法。为便于叙述，定义图片$I$、文本问题$x$、rollout结果为$\tau$，代码实现部分如下：  
1. 给定图片-文本数据集和待训练的学生模型$p^\theta_{s,k}$，进行一轮rollout。
2. 将带图片的问题通过学生模型$p^\theta_{s,k}$，得到一组概率$\text{log}(p^\theta_{s,k}(\tau|I, x))$;
3. 将带图片的问题通过Qwen2.5-VL base student$p^\theta_{s}$，得到一组概率$\text{log}(p^\theta_{s}(\tau|I,x))$;
4. 将带图片的问题通过教师模型$q_{t,k}$，得到一组概率$\text{log}(q_{t,k}(\tau|I,x))$;
5. 将带图片的问题通过微调前的教师模型$q_{t}$，得到一组概率$\text{log}(q_{t}(\tau|I,x))$;
6. 数值稳定性处理：专家知识增量 $\text{log}(q_{t,k}(\tau|I, x))-\text{log}(q_t(\tau|I, x))$ 在 $q_t(\tau|I,x)$ 接近0的token上（例如教师微调前后对某个token的判断发生剧烈变化时）容易出现数值爆炸，需要在构造 $q^*_t$ 之前对其做截断：$\Delta_K=\text{clip}\Big(\text{log}(q_{t,k}(\tau|I, x))-\text{log}(q_t(\tau|I, x)),\ -c,\ c\Big)$
   其中 $c$ 为固定阈值，与第一部分的截断阈值可以分开调节。
7. 计算一个辅助分布 $\text{log}(q^*_t(\tau|I, x))=\text{log}(\text{stop\_gradient}(p^\theta_{s}(\tau|I,x)))+\Delta_K$，其中 $p^\theta_s$ 为冻结、不参与训练的Qwen2.5-VL base student，此处同样需要显式 stop-gradient（虽然 $p^\theta_s$ 本身不更新，但仍建议在代码里显式 detach，避免因为共享计算图或未来重构导致意外的梯度泄漏）。
8. 计算专家知识辅助损失 $\ell_\text{exk}=D_{KL}(p^\theta_{s,k}(\tau|I, x)||q^*_t(\tau|I, x))$
9. 计算标准OPD损失 $\ell_\text{opd}=D_{KL}(p^\theta_{s,k}(\tau|I, x)||q_{t,k}(\tau|I, x))$
10. 梯度范数归一化：与第一部分同理，引入归一化系数 $\eta_K$，使叠加 $\ell_\text{exk}$ 之后的梯度模长与仅使用 $\ell_\text{opd}$ 时保持一致：$
    \eta_K=\frac{\|\nabla_\theta \ell_\text{opd}\|_2}{\|\nabla_\theta(\ell_\text{opd}+\lambda_K\,\ell_\text{exk})\|_2}
$。实际反传的总损失为 $\eta_K\cdot(\ell_\text{opd}+\lambda_K\,\ell_\text{exk})$。同样可以在训练初期离线统计该比值随 $\lambda_K$ 变化的取值并固定为常数使用，避免每步都重新计算梯度范数带来的额外开销。
11. 最终优化目标是两个损失按上述方式做数值截断和梯度归一化后的加权求和。  

## 本机适配记录

当前需要区分两个实验阶段。`initiacms/Text-Before-Vision` 是原论文 SFT+Agentic RLVR/GRPO 后的最终模型。已经完成的本机 OPD run 从这个最终模型初始化 student，并把它作为 teacher expert，因此是 OPD-after-SFT+GRPO 探索性结果。若 TPAMI 主实验要求 OPD-after-SFT，必须取得单独的 SFT-only checkpoint，并将 `STUDENT_PATH` 与 `TEACHER_EXPERT_PATH` 同时切换到该 checkpoint 后重新训练。当前共享目录没有 SFT-only 权重。

当前源码运行在 `/workspace/mnt/wangfengxiang/text/vision_opd`，模型和数据仍放在共享目录 `~/wfx/models` 与 `~/wfx/datasets`。推荐使用 `/workspace/mnt/wangfengxiang/envs/text-before-vision-eval`，其中包含 `torch 2.7.1`、`torch-npu 2.7.1`、`transformers 4.57.1`、`vllm-ascend 0.11.0rc3`、Ray、Hydra 和 tensordict。源码的 CUDA requirements 不能直接安装到 Ascend 环境。

Text-Before-Vision 的 Qwen2.5-VL 模型配置是 `Qwen2_5_VLForConditionalGeneration`。本适配使用模型自带 chat template，保留数据中 `<image>` 占位符和工具调用文本。`scripts/run_text_before_vision_opd.sh` 默认启用 `tool_agent`、多轮 rollout 以及 `configs/image_zoom_in_tool.yaml`。`ImageZoomInTool` 增加了缺省 schema，避免工具配置省略 schema 时初始化失败。

训练入口需要四个 Hugging Face 格式模型目录。当前完整的 `Qwen2.5-VL-7B-Instruct` 可用于加载和 processor 验证，Text-Before-Vision 的 8 个 rank checkpoint 已下载并通过 SHA256 校验。仓库里的 `model_world_size_8_rank_*.pt` 不能直接交给 `AutoModel`，已经使用原项目的 DeepEyes FSDP merger 导出到 `huggingface_merged`。

原项目的导出步骤使用 DeepEyes 的 `scripts/model_merger.py`。8 个 rank 文件已经完成转换，`scripts/convert_text_before_vision_checkpoint.sh` 保留用于未来重新导出。

运行只读检查：

```bash
cd /workspace/mnt/wangfengxiang/text/vision_opd
source /usr/local/Ascend/ascend-toolkit/set_env.sh
DRY_RUN=1 bash scripts/run_text_before_vision_opd.sh
```

检查器会扫描 12,078 条 RL parquet 记录、验证 JPEG bytes、用 Qwen2.5-VL processor 处理首条图像，并检查四个模型的 shard 完整性。入口将 actor 和冻结模块的 FSDP `model_dtype` 设为 `bfloat16`，同时开启参数和优化器 offload。`PREFLIGHT_ALLOW_MISSING_MODELS=1 DRY_RUN=1` 可在模型权重尚未补齐时只做数据和运行时验证。当前已通过 OPD 数学断言、完整 Hydra 配置解析、vLLM rollout、OPD loss 反向和 optimizer step 验证。正式训练已在 hw1 单机 8 卡运行。

训练入口把 Hugging Face、datasets 和 verl cache 放在 `~/wfx/cache/text_before_vision_opd`，避免默认的只读缓存目录。

默认资源配置是单机 8 张 Ascend 910。训练 worker 将可训练 student、三个冻结 OPD 模型和训练内置 vLLM rollout 共置在这 8 张卡上，冻结模型使用 FSDP 分片和参数 offload，不需要额外 GPU 部署模型。实测完整更新峰值约 48 GB allocator 显存，不能与同一批 hw1 卡上的高优先级实验并行运行。当前 GRPO 配置关闭 KL loss、critic 和 reward model。只有把 `TRAINER_NNODES` 设置为大于 1 时才会使用多机资源。

默认配置是单机 8 卡（`trainer.nnodes=1`）。FSDP 仍使用本机卡间 HCCL 通信，正式训练前只需通过本地模型、数据和运行时 preflight，不需要 hw2 地址或跨节点 HCCL gather。只有设置 `TRAINER_NNODES>1` 进行多机训练时，才必须按 `~/wfx/quickstart.md` 动态设置节点地址，并按 `~/wfx/QA.md` 先通过 HCCL 标量 all-reduce 与跨节点 all-gather。当前 QA 记录的 hw2 HCCN 网关缺失只阻塞涉及 hw2 的多机配置。

测试侧提供 `scripts/run_vllm_ascend_server.sh` 和 `eval/run_eval.sh`。前者要求 原论文 SFT+Agentic RLVR/GRPO checkpoint已经导出为 Hugging Face 格式，后者使用 OpenAI 兼容 API 做 benchmark 推理和评分。两者都只在显式执行时运行。

XLRS-Bench-lite 已由 eval/prepare_xlrs_bench.py 在 outputs/xlrs_bench/ 生成 3,080 题和 1,494 张图像的冻结评测输入。训练完成后使用 scripts/run_xlrs_four_server_eval.sh 在 hw1、hw2 各启动两个 TP=4 的独立 vLLM-Ascend 服务，绑定每节点的 0–3 和 4–7 卡，使用四个 shard 并行完成 XLRS accuracy 和 Pass@k。runner 复现上游的 image_zoom_in_tool XML 多轮裁剪交互。Pass@k 默认每题采样 32 次，按原仓库的无偏估计输出 pass@1、pass@2、pass@4、pass@8、pass@16、pass@32。四个服务之间只传递 OpenAI 兼容 HTTP 请求，不建立 HCCL communicator。

单步若在 actor backward 阶段触发 NPU OOM，可使用 scripts/resume_opd_after_oom.sh。它会等待 hw1 空闲，从最近的完整 checkpoint 恢复，并使用较低的 rollout 显存比例、最大 prompt 长度 3072 和最大模型长度 3584。PPO mini-batch 保持为 8，以满足 8 卡归一化要求。
