# 设备训练已统一

项目曾维护独立的 `DeviceTensor`、设备反向图和设备优化器。该实现现已移除，避免教学模型、自动微分和训练循环各维护两份。

现在只有一条训练链路：

```text
Tensor -> TensorValue -> TinyGpt -> Trainer
```

`mini-llm-backend` 只保留 kernel backend 接口。使用 `--backend candle` 时，仍然运行同一个 `TinyGpt` 与 `Trainer`，仅将矩阵乘法、Softmax 和 RMSNorm 等 kernel 路由到 Candle。

```bash
cargo run -p mini-llm-cli --features candle -- train --backend candle
```

这种结构优先保证算法透明、梯度路径唯一以及 CPU/Candle 结果可比较。

注意：`--backend candle` 当前固定使用 `Device::Cpu`，每次 kernel 调用都会在
CPU 与设备之间复制张量，因此它不是 CUDA 训练。

真正的 GPU 训练走另一条命令：`--device candle|cuda`。实现位于
`mini-llm-candle`：它用 candle 重新表达同一个 `TinyGpt`，反向交给 candle
autograd，并与 CPU 路径共享 tokenizer、数据、CLI 和 native checkpoint。`candle`
是 candle 的 CPU 设备（无需 CUDA，用于冒烟和 parity）；`cuda` 需要安装 CUDA
Toolkit 并启用 `--features cuda`。方案与验收状态见
[ROADMAP.md](ROADMAP.md) 的“Milestone 8 — CUDA 训练”。
