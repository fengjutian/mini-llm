# mini-llm 开发路线图

![mini-llm 里程碑](assets/diagrams/roadmap.svg)

_图：mini-llm 里程碑。从左到右展示本章核心概念之间的数据流与依赖关系。_

![路边的石制里程碑与指示牌](assets/images/roadmap-milestone.jpg)

_图：里程碑原本就是路边的石头：刻着到下一站的距离，提醒行人已经走了多远、还有多远。Roadmap 里的 Milestone 借用的正是这个意象——每个阶段都要有可验证的产物，而不只是日期。图片：Dave.Dunford，[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Milestone_in_Llanystumdwy.jpg)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。_

## 项目范围（2026-12 修订）

本仓库的代码只做两件事：**训练语言模型**与**推理/服务**。围绕这两件事的
Tensor、Autograd、NN、模型结构、数据、checkpoint、CLI、HTTP 服务、trace
属于范围；其余能力即使 `docs/` 中有概念文档，也不进入代码规划。

明确不在范围（文档保留作背景阅读，不排期、不实现）：

- Agent / 规划 / 工具调用 / 多智能体 / 分布式 Agent（`AGENT_*`、
  `PLANNING_ENGINE`、`MULTI_AGENT_*`、`DISTRIBUTED_AGENT_ENGINE`、
  `WORKFLOW_ENGINE`、`PROTOCOL_ENGINE`、`RUNTIME_ENGINE` 等）；
- 记忆、知识图谱、认知架构、上下文工程、决策/约束/因果推理
  （`MEMORY_ARCHITECTURE`、`KNOWLEDGE_ARCHITECTURE`、`COGNITIVE_ARCHITECTURE`、
  `CONTEXT_ENGINE`、`DECISION_ENGINE`、`CONSTRAINT_ENGINE`、
  `CAUSAL_REASONING_ENGINE` 等）；
- 多模态、VLA、具身智能、机器人、空间智能、仿真、世界模型
  （`MULTIMODAL_*`、`VLA_ENGINE`、`EMBODIED_*`、`ROBOTICS_ENGINE`、
  `SPATIAL_INTELLIGENCE_ENGINE`、`SIMULATION_ENGINE`、`WORLD_MODEL_*`）；
- 安全/可信验证、自我改进、Meta-Controller、统一运行时与系统集成
  （`SECURITY_ENGINE`、`TRUST_VERIFICATION_ENGINE`、`SELF_IMPROVEMENT_ENGINE`、
  `META_CONTROLLER*`、`UNIFIED_AI_RUNTIME_ENGINE`、`SYSTEM_INTEGRATION_ENGINE`）；
- 生产级分布式训练与前沿规模模型。

判断标准：一个需求如果不能用 `train` / `generate` / `serve` / checkpoint /
评测中的任一条路径验收，就不属于本项目。

## Milestone 0 — 可运行骨架（已完成）

![路线图的七个里程碑，每一级都建立在上一级之上](assets/diagrams/roadmap-capability-stages.svg)

_图：路线图的七个里程碑，每一级都建立在上一级之上。_


- [x] Cargo workspace
- [x] CPU Tensor
- [x] Add / MatMul / ReLU / Softmax
- [x] Scaled dot-product attention
- [x] CLI demo
- [x] 基础测试
- [x] PRD / 架构文档

## Milestone 1 — Autograd（已完成）

- [x] Tensor 节点与计算图
- [x] backward 机制
- [x] Add / Mul / MatMul 梯度
- [x] ReLU / Softmax / CrossEntropy 梯度
- [x] finite-difference 梯度检查

实现位于 `crates/mini-llm-autograd`：

- `TensorValue` 包装计算图节点，记录 op 名称、父节点和 backward 闭包；
- `backward()` 先做拓扑排序，再按逆序累积梯度，共享子表达式会正确相加；
- 额外支持 `sub` / `transpose` / `scale` / `add_scalar` / `powf` / `sum` /
  `mean` / `mse`，以及 NumPy 风格的右对齐广播（梯度通过 `sum_to` 还原）；
- `crates/mini-llm-autograd/tests/gradients.rs` 用中心差分校验每个算子；
- 演示命令：`cargo run -p mini-llm-cli -- autograd`（计算图 + 梯度）和
  `cargo run -p mini-llm-cli -- train-line`（手写 SGD 拟合直线）。

当前限制：仅 `f32`、单线程、无原地更新、无 `no_grad`、无高阶梯度。

## Milestone 2 — Neural Network Basics（已完成）

- [x] Linear
- [x] Embedding
- [x] LayerNorm
- [x] SGD / AdamW
- [x] XOR 与小型分类任务

实现位于 `crates/mini-llm-nn`：

- `Linear`（`y = xW + b`，Xavier 初始化，可选 bias）、`Embedding`（行 gather，
  重复 token 的梯度会累加）、`LayerNorm`（由 autograd 原语组合而成，反向传播
  自动推导）、`Relu` / `Tanh` / `Sigmoid`、`Sequential` 容器；
- `Sgd`（可选 momentum）与 `AdamW`（解耦权重衰减 + 偏差修正），通过
  `TensorValue::set_value` 原地更新参数；
- 确定性 `Rng`（xorshift64*），相同 seed 得到相同的初始化；
- 测试覆盖形状、LayerNorm 归一化性质、Embedding 梯度散射、SGD/AdamW 数值、
  XOR 端到端收敛；
- 演示命令：`cargo run -p mini-llm-cli -- xor` 与
  `cargo run -p mini-llm-cli -- classify`。

## Milestone 3 — Tiny GPT（已完成）

![路线图以可运行、可测试的里程碑逐步构建完整 mini-llm。](assets/diagrams/roadmap-milestones.svg)

_图：路线图以可运行、可测试的里程碑逐步构建完整 mini-llm。_

- [x] 字符级 Tokenizer
- [x] 数据批处理
- [x] Causal Attention
- [x] Transformer Decoder
- [x] Language Modeling Loss
- [x] 训练循环与 checkpoint
- [x] 文本生成

实现拆分：

- `mini-llm-data`：`CharTokenizer`（按码点排序、确定性的字符表）与
  `TextDataset`（随机窗口采样，target 右移一位，显式 `batch_at` 便于测试）；
- `mini-llm-model`：`CausalSelfAttention`（按 head 切片，块对角 causal mask）、
  `Mlp`、`TransformerBlock`（pre-norm + 残差）、`TinyGpt`
  （token/position embedding → blocks → final norm → lm head）；
- `mini-llm-train`：`Trainer`（采样、前向、反向、AdamW 更新、评估）与
  自描述的二进制 checkpoint（配置 + 字符表 + 全部参数）；
- 命令行：`train [steps]` 在 420 字符的内置语料上训练约 6 万参数的模型，
  `generate [prompt] [tokens] [temp]` 加载 checkpoint 采样；
- 测试覆盖：causal mask 不泄漏未来 token、不同样本不互相注意、梯度到达全部参数、
  训练可复现且 loss 下降、checkpoint 往返与损坏检测。

为了让纯标量 kernel 在 debug 构建下可用，workspace 的 `[profile.dev]` 与
`[profile.test]` 设为 `opt-level = 2`。

## Milestone 4 — Modern LLM（已完成）

- [x] RoPE
- [x] RMSNorm
- [x] SwiGLU
- [x] GQA
- [x] KV Cache
- [x] MoE

实现要点：

- `mini-llm-tensor`：`rope_rotate(head_dim, positions, base)` 按 head 内
  `(2i, 2i+1)` 配对旋转，负位置即逆旋转；`mini-llm-autograd` 的 `rope`
  正是用它做反向传播，梯度已通过有限差分校验。
- `mini-llm-nn`：`RmsNorm`（无均值中心、无 bias）、`SwiGlu`
  （`W2(SiLU(W1x) ⊙ W3x)`）、`Moe`（router + 多个 SwiGLU 专家，top-k 门控；
  默认稀疏 dispatch，只计算被路由到的专家，`forward_dense` 保留稠密参考）。
- `mini-llm-model`：`ModelConfig` 新增 `num_kv_heads`、`norm`、`position`、
  `feed_forward`、`num_experts`；`ModelConfig::modern()` 组合
  RMSNorm + RoPE + SwiGLU + GQA。
- KV Cache：`AttentionCache` / `BlockCache` 保存每层每头的历史 K/V，
  `generate()` 每步只前向一个 token；支持 batch 行与 GQA 共享 KV，缓存超过
  `max_seq_len` 时淘汰最旧位置；`generate_uncached()` 保留整窗重算作为对照，
  测试断言两者贪心解码完全一致。
- checkpoint 从 v2 开始记录现代架构开关；v3 增加训练状态，v4 增加 tokenizer
  标签，v5 增加参数 dtype。v1 文件仍可读取并回退到经典架构。

已知限制：RoPE 超出训练上下文后质量下降；批量生成在不等长 prompt 时依赖
padding + mask。

## Milestone 5 — Training Recipes（已完成）

- [x] Pretraining
- [x] SFT / Loss Masking
- [x] LoRA
- [x] DPO
- [x] GRPO toy environment

实现拆分：

- `mini-llm-autograd`：`log_softmax_rows`、`log_sigmoid`、`sum_rows_keepdim`、
  `cross_entropy_weighted`（权重 0 即掩码，损失按权重和归一化），全部有有限差分校验。
- `mini-llm-data`：`Dataset` trait、`Batch.weights`、`SftDataset`、
  `CharTokenizer::encode_supervised`（prompt 掩码、response 监督）。
- `mini-llm-train`：`Trainer<D: Dataset>` 支持带权批次；`recipes` 模块提供
  `sequence_log_prob`、`dpo_loss`、`grpo_loss`。
- `mini-llm-nn`：`LoraLinear`——冻结 base、只把低秩 A/B 报告给优化器。
- CLI：`sft`、`lora`、`dpo`、`grpo` 四个可运行的配方演示。

已知限制：DPO/GRPO 演示使用玩具策略（单个 Linear），没有真正的多步环境；
SFT 语料仅用于展示掩码机制。

## Milestone 6 — Accelerated & Observable

- [x] Candle backend
- [x] CPU/GPU parity tests
- [x] Training event protocol
- [x] Attention / activation / logits capture
- [x] React Research Studio

实现拆分：

- `mini-llm-trace`：`Event`（RunStarted / Step / Tensor / Checkpoint /
  RunCompleted / RunFailed）、`EventSink`、`MemorySink`、`JsonlSink`；
- `mini-llm-model`：`TinyGpt::forward_traced` 返回每个 layer、每个 head 的
  注意力矩阵（`AttentionRecord`），形状 `[batch*seq, batch*seq]`；
- `mini-llm-train`：`Trainer::train_observed` 在训练循环中发出结构化事件；
- `mini-llm-backend`：`Backend` trait，`CpuBackend` 始终可用，
  `CandleBackend` 由 `candle` feature 启用；`tests/parity.rs` 对比 CPU 与
  Candle 的矩阵乘法（容差 1e-4）；
- CLI：`trace` 命令训练 30 步并把事件、注意力矩阵与 logits 写入
  `traces/<run_id>.jsonl`；
- CLI：`watch-trace` 跟随最新的轨迹文件，把每一行作为 SSE `data:` 帧推给
  订阅者（`GET /trace`，默认 8090，允许跨域），训练还在写就能看；
- Research Studio：`web/src/pages/studio.astro` + React 岛
  `ResearchStudio.tsx`，读取轨迹后渲染损失曲线、每个 layer/head 的注意力
  热力图与最后一个位置的 logits，支持拖入自己的 `.jsonl`，也支持订阅
  `watch-trace` 的 SSE 流（`?live=<url>` 或页面按钮）。

说明：

- 所谓 "CPU/GPU parity" 当前是「本仓库 CPU kernel vs Candle CPU 后端」的
  数值一致性；Candle 的 `Device::Cuda` 可用同一接口接入，但需要 GPU 环境。
- Candle 依赖较重，默认不编译：
  `cargo test -p mini-llm-backend --features candle`。
- Studio 是纯静态页面，不训练模型：`pnpm build` / `pnpm dev` 前会执行
  `bundle-trace.mjs`，把 `traces/` 里最新的 run 打包成示例（`traces/` 被
  git 忽略时自动跳过，保留已提交的样例）。想看正在进行的 run，另起
  `watch-trace` 并点“连接实时”；静态快照与实时流是两条独立通路。

设备抽象（Milestone 8，已删除）：

- 早期版本维护了独立的 `DeviceTensor` / 设备 tape / 设备优化器与 `device-train`
  CLI；为避免教学模型、自动微分和训练循环各维护两份实现，该实现已删除。
- `mini-llm-backend` 现在只保留 kernel 后端接缝（`lib.rs`：`CpuBackend` +
  feature-gated `CandleBackend`）和 parity 测试；训练与推理都走同一条
  `Tensor -> TensorValue -> TinyGpt -> Trainer` 路径。
- 使用 `--backend candle` 时仍运行同一个 `TinyGpt` 与 `Trainer`，仅把矩阵乘法、
  softmax、RMSNorm 等 kernel 路由到 Candle。


## Milestone 7 — Training Loop Hardening（已完成）

- [x] Warmup + cosine learning-rate schedule
- [x] Global gradient-norm clipping
- [x] Held-out validation split and `eval` command
- [x] Resumable checkpoints (step, RNG, Adam moments)
- [x] Gradient accumulation (`--accum N`)
- [x] File corpus loading (`--corpus PATH`)
- [x] Byte-level BPE tokenizer (`--bpe --vocab N`) and checkpoint v4 tokenizer tag
- [x] O(n log n) BPE encoding (linked list + min-heap)
- [x] SFT with either tokenizer (`Tokenizer::encode_supervised`, `sft --bpe`)
- [x] Temperature / top-k / top-p sampling (`Sampling`, `generate --top-k/--top-p`)
- [x] `sft --accum N` and cached BPE merge ranks
- [x] CI: fmt, clippy, tests, Candle parity and site build
- [x] Batched generation (`generate --batch N`, causal-mask isolation)
- [x] Batched KV cache (`generate_batch_cached`, padding masked per position,
  unequal prompts supported with RoPE)
- [x] Sparse MoE dispatch (`gather_rows` + `scatter_add_rows`, dense reference)
- [x] Scoped `no_grad` inference mode (generation stops recording graphs)
- [x] Dependency-free HTTP inference server (`serve --addr`, `GET /health`,
  `POST /generate`, SSE streaming via `"stream": true`, one connection at a time
  because the model is not `Send`)
- [x] SafeTensors weight exchange (`export-safetensors` / `import-safetensors`):
  Hugging Face-style tensor names, architecture metadata, legacy name fallback,
  config/tokenizer sidecars, and a self-contained `--bundle DIR` directory that
  imports without a template checkpoint
- [x] LoRA fine-tuning on Tiny GPT (`lora-train`, `generate --lora`):
  frozen base (attention Q/V + dense/gated/MoE-expert FFN), adapters in SafeTensors,
  metadata records rank/scale, lora-merge folds them back into a
  native checkpoint; optional f16 adapters; both HTTP servers accept --lora;
  native checkpoints reject unmerged LoRA models
- [x] Fused attention (`fused_attention`): Q·Kᵀ + scale + mask + softmax + P·V in
  one graph node with analytic backward; `masked_softmax_rows` covers traced reads;
  `cargo bench -p mini-llm-autograd --bench attention` compares both paths
- [x] Async `mini-llm-server` (axum/tokio): bounded queue, true streaming SSE,
  `/metrics` (latency / queue wait / throughput), optional `--api-key`,
  `--rate-limit N` (429), `--timeout SECS`, disconnect cancellation
- [x] Decode fast path: direct dot + fused output projection (~29%), AVX2 dot
  (~9%), optional `generate --int8` weights (memory-only; decode measured slower)
- [x] 3-D batched kernels (`matmul_batched`, `softmax_rows_batched`, `head_major`,
  `expand_kv`) with analytic backward; batched attention measured slower at the
  current model size, kept as experimental API
- [x] Stop sequences in both servers and the CLI (`--stop`, `"stop"`), with
  token-wise matching and trimming; `generate --chat` applies the instruction
  prompt template
- [x] KV-cache eviction past `max_seq_len` (`AttentionCache::evict_front`) so long
  cached generations match the recomputed window, plus `generate --uncached`
  for comparison
- [x] Server worker pool (`--workers N`, round-robin, queue capacity
  `queue × workers`) and rolling `POST /reload` behind the API key

实现拆分：

- `mini-llm-train`：`LrSchedule`（Constant / WarmupCosine）、`Trainer::with_schedule`、
  `Trainer::with_grad_clip`、`evaluate_on`、`state` / `restore_state`；
  `StepReport` 增加 `learning_rate` 与 `grad_norm`。
- checkpoint：v3 在参数之后追加 `step`、`rng_state`、`optimizer_step` 与
  Adam 一阶/二阶矩；v4 追加 tokenizer 标签；v5 追加参数 dtype（f32/f16）。
  `save_training_checkpoint` / `load_training_checkpoint` 向后兼容旧版本。
- CLI：`train` 使用 90/10 划分、每 50 步报告验证损失、`--resume` 续训；
  新增 `eval` 命令复算验证损失。

测试：调度形状、裁剪上界、以及「续训一步与不中断运行逐位相同」。

## Milestone 8 — CUDA 训练（开发中）

目标：在 NVIDIA GPU 上跑完与 CPU **相同的** `TinyGpt` 训练流程，而不是只把
个别 kernel 丢给 GPU。

### 现状与结论

- `mini-llm-backend` 的 `CandleBackend` 每次调用都把两个操作数复制到设备、
  算完再把结果复制回 CPU。作为 CPU/Candle 数值对照没问题，但用于 CUDA 训练
  时每个 matmul 都有 2 次 H2D + 1 次 D2H，反向再来一遍，传输会吃掉收益，
  通常比 CPU 更慢。
- 因此不能把 `--backend candle` 简单换成 `Device::Cuda` 就宣称支持 CUDA 训练。
  必须让**参数、激活和梯度都驻留显存**。

### 方案（2026-12 修订）：独立的 candle 训练路径

最初计划把 `Tensor` 存储改成 `Cpu | Cuda`，在原算子内部分派。启动后发现两个
阻塞点：

- `Tensor::data() -> &[f32]` 被约 275 处调用（优化器、checkpoint、CLI 都会直接
  读写缓冲区），改成设备驻留会连带改完所有这些调用点；
- autograd 的 ReLU / Tanh / Sigmoid / CrossEntropy 反向使用了 `map(closure)`
  和手写循环，任意 Rust 闭包无法下发到 GPU，等于重写整个反向层。

因此改为新增 feature-gated 的 `mini-llm-candle`：用 candle 重新表达同一个
`TinyGpt` 前向，反向交给 candle 的 autograd。它与 CPU 路径共享 tokenizer、
数据、CLI 和 native checkpoint（保存前把权重写回 CPU 模型），并用 parity 测试
约束两份实现。CPU 教学实现保持原样。

支持范围：RMSNorm / LayerNorm、RoPE / learned positions、SwiGLU / ReLU、
MHA / GQA、`dropout == 0`。MoE、LoRA、dropout 暂不支持，会返回明确错误。

### 分阶段

- [x] M8.1 candle CPU 设备冒烟：`mini-llm-candle` 编译并跑通 forward；CUDA Toolkit 尚未安装，`Device::Cuda` 待实机验证。
- [x] M8.2 前向算子：embedding、线性层、LayerNorm/RMSNorm、RoPE、causal softmax、GQA 扩展、SwiGLU/ReLU。
- [x] M8.3 反向传播：使用 candle autograd，梯度与 CPU 实现逐参数对照（最大误差约 3e-6）。
- [x] M8.4 训练：自实现 AdamW（便于导出 moments）+ warmup/cosine；native checkpoint 双向转换，并写入 `step` / `rng_state` / Adam 一阶二阶矩；CPU `train --resume` 与 `--device candle --resume` 都可续训对方产出的 checkpoint。
- [x] M8.5 CLI：`train --device candle|cuda`、`generate --device candle|cuda`；未开 feature 时给出构建提示。
- [x] M8.6 生成与梯度 parity：greedy 生成、逐参数梯度、checkpoint 状态往返均有测试。
- [ ] M8.7 CUDA 实机验收：安装 CUDA Toolkit 12.x 后跑 `--features cuda --device cuda`，记录 loss 曲线、steps/s 与 checkpoint 往返。步骤见 [CUDA_TRAINING.md](CUDA_TRAINING.md)。

本机参考（Windows，`hidden 128 / 3 layers / 8 heads / 4 kv heads / block 128 /
batch 8`，753k 参数，字符级）：candle CPU 设备约 0.8 s/step，教学 CPU 路径约
3.7 s/step（含进程启动，仅作量级参考）。CUDA 的数字要等 M8.7。

### 风险

- 本机 GPU 为 RTX 500 Ada Laptop（4 GB 显存，sm_89）：小模型够用，但 batch
  和上下文不能无限加。
- 当前没有 GPU CI，CUDA parity 只能本地或自托管执行；默认 CI 仍只跑 CPU。
- 小于 1M 参数的模型在 GPU 上可能受 kernel launch 和边界传输限制，加速比
  有限；M8.7 先测基线，再决定是否继续优化。

## Milestone 9 — Candle 功能对齐（进行中）

目标：让 `--device candle|cuda` 与 CPU 路径功能对齐，而不只是能跑预训练。

- [x] KV-cached 增量解码（`forward_step` + `CandleCache`，prefill 与整窗 forward 对齐）
- [x] 采样参数：temperature / top-k / top-p / repetition penalty
- [x] stop 序列与 `--chat` 模板
- [x] batch prompts（同长度，共用一次前向）
- [x] `eval --device candle|cuda`
- [x] residual dropout（训练开启、评测/生成关闭）
- [x] f16 checkpoint（`--f16`）
- [x] early stopping（`--early-stop N`，每 50 步验证并保留最佳 checkpoint）
- [x] 梯度累积（`--accum N`，与 CPU 一样先求和再除 N、再裁剪）
- [x] MoE 前向与训练（dense-equivalent top-k，与 CPU `forward_dense` 对齐）
- [x] SFT（带 loss mask 的加权交叉熵，`sft --device candle`，复用同一套 instruction 数据）
- [x] LoRA（Q/V + FFN 适配器；`lora-train --device candle` 训练后合并回 native checkpoint）
- [x] DPO / GRPO（candle 版跑真实 `TinyGpt`：preference log-prob / 组内采样 + reward，而非 CPU 的单层玩具）
- [x] safetensors 导出：candle 写出的就是 native checkpoint，现有 `export-safetensors` 直接可用
- [x] `serve --device candle|cuda`（CLI 的阻塞式 HTTP server；异步 `mini-llm-server` 仍只跑 CPU）

## Definition of Done

每个 milestone 至少需要：
1. 可运行示例。
2. 单元测试或集成测试。
3. 文档说明算法和张量形状。
4. 明确列出当前限制。
5. 可复现的命令行运行方式。
