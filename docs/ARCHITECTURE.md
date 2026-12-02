# mini-llm 系统架构

![mini-llm 分层架构](assets/diagrams/architecture.svg)

_图：mini-llm 分层架构。从左到右展示本章核心概念之间的数据流与依赖关系。_

## 1. 架构原则

- Rust-first，核心功能不依赖 Python。
- CPU 教学实现作为数值参考实现。
- 加速后端可替换，不把模型逻辑绑定到 Candle。
- 模型、训练器、数据集、后端分层。
- Inspector 通过显式 Trace / Hook / Event 获取数据，避免默认复制所有中间张量。
- 小步演进，先保证可测试，再追求性能。

## 2. 逻辑架构

![一张手绘的建筑立面蓝图](assets/images/architecture-blueprint.jpg)

_图：蓝图用一组正交视图把一栋建筑拆成结构、开口、屋面等几层，任何一层单独看都不足以施工。架构文档承担同样的职责——让读者在不读完全部代码的前提下，看清分层、依赖方向和边界。图片：Alice Trythall Washburn，[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Blueprint_of_elevation_by_Alice_Trythall_Washburn.jpg)，公有领域。_

```text
CLI / Astro Research Studio
            |
     Application Layer
            |
  Experiment / Training / Inference
            |
       Model Interface
            |
  Tensor & Operator Abstraction
       /                    \
 Educational CPU        Accelerated Backend
   Vec<f32>                  Candle
       \                    /
        Kernel backend seam
```

## 3. Workspace crate 责任

| Crate | 责任 | 不应负责 |
|---|---|---|
| mini-llm-tensor | CPU Tensor、逐元素算子、矩阵 kernel、广播 | 训练任务管理 |
| mini-llm-random | 确定性 RNG（xorshift64\*）与初始化采样 | 模型结构、数据加载 |
| mini-llm-autograd | 计算图、反向传播、梯度累积 | 优化器状态、模型结构 |
| mini-llm-nn | Linear / Embedding / Norm / SwiGlu / MoE / 优化器 | 具体任务与数据加载 |
| mini-llm-data | 字符 / byte-level BPE tokenizer、窗口批采样、SFT 数据集 | 模型结构与训练 |
| mini-llm-train | 训练循环（泛型于 `LanguageModel`）、checkpoint 序列化、DPO/GRPO 配方 | 模型定义、UI |
| mini-llm-model | 模型配置、Attention / Block / TinyGpt、`LanguageModel` 抽象、注意力捕获 | 文件持久化、UI |
| mini-llm-trace | 训练事件协议、JSONL sink、张量记录 | 训练逻辑、模型结构 |
| mini-llm-backend | `Backend` 抽象、CPU 参考实现、可选 Candle | 实验业务规则 |
| mini-llm-server | axum/tokio HTTP、worker 池、SSE、metrics、热重载 | 核心算法实现 |
| mini-llm-cli | 命令行应用（每个命令一个模块） | 核心算法实现 |

模块划分原则：每个 library crate 的 `lib.rs` 只做模块声明与 re-export；一个文件
只承担一个职责。例如 tensor 拆成 `error` / `broadcast` / `tensor` / `matrix`，
autograd 拆成 `graph` / `value` / `ops::{arith, activation, shape}`，
nn 拆成「每层一个文件 + `module` + `error`」。

## 4. Tensor 设计

教学 Tensor 使用连续 row-major `Arc<Vec<f32>>` 存储。共享缓冲让 `Tensor::clone`
是 O(1)（引用计数），因为 autograd 每次访问节点值都会 clone；若用独占 `Vec`，
这一步会退化成与张量大小成正比的内存拷贝。

不变量：

- `shape` 的维度乘积必须等于 `data.len()`。
- 标量可用空 shape 表示。
- 二维矩阵是训练与推理的主路径；3-D `[H, rows, head_dim]` 张量用于批量注意力
  实验（`matmul_batched` / `softmax_rows_batched` / `head_major` / `expand_kv`）。
- f16 仅用于 checkpoint 与 LoRA adapter 存储，int8（`Q8Matrix`）是内存占用实验，
  计算仍以 f32 累加。
- 非法维度通过 `Result` 返回错误。
- 逐元素算子采用 NumPy 风格的右对齐广播：维度相等或其中一个为 1 时兼容，
  否则返回 `ShapeMismatch`；反向传播用 `sum_to` 把梯度归约回原形状。
- 矩阵乘法在 work ≥ 1M 次乘加时按行切块，交给 rayon 的常驻线程池执行
  （每次调用不再 spawn 线程），每线程约 4 个块以平衡负载；线程数上限为
  `min(核数, work / 2M)`，避免中等矩阵过度订阅。每个线程内一次累积 4 个输出
  行，使 `right` 的一行只加载一次、复用四次。每个输出元素的累加顺序与串行
  版本一致，因此结果逐位相同，训练可复现；小矩阵仍在调用线程上串行计算。

Autograd 只依赖 tensor：节点保存 `value`、`requires_grad`、可选 `grad`、
父节点以及一个 `Fn(&Tensor) -> Vec<Tensor>` 的 backward 闭包。图按需构建，
没有全局 tape；`backward()` 每次做拓扑排序，因此共享子表达式会正确累积梯度。

## 5. Attention 数据约定

训练和整段前向把 `[batch, seq, hidden]` 摊平成 `[batch*seq, hidden]`；mask 是
`[batch*seq, batch*seq]` 的块对角 causal mask，因此第 i 个样本只能看到同一样本
中位于它之前的 token。

- Q/K/V 由输入线性投影得到：Q 有 `num_heads * head_dim` 列，K/V 有
  `num_kv_heads * head_dim` 列。GQA 时 `num_kv_heads < num_heads`，每
  `num_heads / num_kv_heads` 个 query head 共享一个 KV head。
- 逐头切片后按 `Q × Kᵀ / sqrt(head_dim)` 打分，加 causal mask，逐行 Softmax，
  再乘 V；每个 head 的输出投影回 `head_dim` 列并累加，最后加输出 bias。
- RoPE 在打分前旋转 Q/K 的每一对 `(2i, 2i+1)` 分量；`ModelConfig::position`
  也可选择可学习的位置 embedding。
- `fused_attention` 把 Q·Kᵀ、缩放、mask、softmax 与 P·V 合成一个计算图节点，
  反向闭包解析求导；traced 路径另外计算 masked-softmax 权重用于可视化。
- 解码时每层维护 `AttentionCache`（每 batch、每 KV head 的 K/V），
  `forward_step` 每次只前向一个新 token；缓存长度超过 `max_seq_len` 时从头部
  淘汰最旧的位置，`generate_uncached` 保留整窗重算作为数值对照。
- `forward_batched` 是 `[H, rows, head_dim]` 的批量实验路径，数值与逐头循环
  等价，但在当前模型规模上更慢，默认仍走逐头循环。

## 6. 训练与可观测性设计

训练循环通过 `mini-llm-trace` 发布结构化事件：

- `RunStarted`
- `Step`
- `Tensor`
- `Checkpoint`
- `RunCompleted`
- `RunFailed`

`Trainer::train_observed` 把事件交给任意 `EventSink`；`JsonlSink` 每个事件写一行
JSON，`MemorySink` 供测试和进程内读取。大张量不通过实时连接高频传输：注意力
权重与 logits 先写入 JSONL（`Tensor` 事件），Web 侧再由 Research Studio 读取
或按需降采样展示。

## 7. 持久化约定

- 模型权重与配置：自描述的二进制 checkpoint（`MINILLM1`，当前 v5）内嵌配置、
  tokenizer、参数 dtype 与可选训练状态。
- 训练状态：step、RNG state 与 Adam 一阶/二阶矩写入同一 checkpoint，`--resume`
  可逐位续训。
- LoRA adapter：独立 SafeTensors 文件，记录 rank/scale；`lora-merge` 折回原生
  checkpoint，原生 checkpoint 拒绝未合并的 LoRA 模型。
- 交换格式：`export-safetensors` 可写 weights-only 文件或自包含 bundle
  （`config.json` / `tokenizer.json` / `model.safetensors`）。
- 实验元数据：JSONL trace；数据集仍由用户指定路径并记录来源。

## 8. 依赖方向

![Workspace 保持从应用层到模型层、再到张量与后端的单向依赖。](assets/diagrams/architecture-dependency-layers.svg)

_图：Workspace 保持从应用层到模型层、再到张量与后端的单向依赖。_

![crate 之间的依赖方向](assets/diagrams/architecture-crate-dependencies.svg)

_图：crate 之间的依赖方向。依赖只能向下，反向引用会在编译期形成循环。_

具体边：

- `tensor -> ∅`
- `random -> tensor`（初始化采样需要构造 Tensor）
- `autograd -> tensor`
- `nn -> autograd + random + tensor`
- `data -> random`（只复用 `Rng`，不再依赖 nn）
- `model -> nn + autograd + random + tensor`
- `train -> model + data + nn + autograd + tensor + trace`
- `trace -> ∅`（纯事件与序列化类型）
- `backend -> tensor`（可选 `candle` feature）
- `cli -> model + data + nn + train + trace + autograd + tensor`
- `server -> model + train + data + nn`（axum/tokio 接入层，不反向依赖 CLI）

本次重构去掉了 `data -> nn` 这条反向依赖：`Rng` 下沉到 `mini-llm-random`，
数据层不再把整个 autograd 栈带进依赖树。`trace` 与 `backend` 是叶子依赖，
不反向依赖训练或模型。

边界与扩展：

- Research Studio 消费 `traces/*.jsonl`，不需要改动训练代码。
- `Backend` seam 目前覆盖 matmul、softmax 与 RMSNorm；新增 kernel 只改
  `mini-llm-backend` 与 autograd 的调用点。
- autograd 通过 `backend::with_backend(Arc<dyn Backend>, ...)` 在作用域内把
  `matmul`（前向与反向闭包）和 `softmax_rows`（前向）交给指定 backend；选择是
  线程本地且可嵌套，默认仍是 CPU 参考实现。CLI 通过 `--backend candle` 选择
  Candle（需以 `--features candle` 构建）。
- `model` 不应反向依赖 `cli`、`server` 或 UI。
