# CUDA 训练启用指南

`mini-llm-candle` 默认在 candle 的 CPU 设备上编译和运行，不需要 CUDA。
真正跑 GPU 需要打开 `cuda` feature，而 candle 0.11 会在构建期调用 `nvcc`
编译 CUDA kernel，因此必须先安装 CUDA Toolkit。

当前开发机的状态（2026-12）：

- GPU：NVIDIA RTX 500 Ada Laptop，4 GB 显存，sm_89
- 驱动：596.36（支持 CUDA 13.2 运行时）
- CUDA Toolkit：**未安装**（`nvcc` 不在 PATH，`C:\Program Files\NVIDIA GPU
  Computing Toolkit\CUDA` 不存在）

## 1. 安装前置

1. **CUDA Toolkit 12.x**（例如 12.6）。candle 0.11 的 `cudarc` 走 CUDA 12；
   驱动 596.36 可以运行 CUDA 12 的运行时，不需要降级驱动。
   - 安装时勾选 CUDA Runtime、Development components（含 `nvcc`）。
   - 默认路径 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x`。
2. **MSVC 生成工具**（Rust MSVC toolchain 已有则通常已满足）。
3. 确认：

```powershell
nvcc --version
echo $env:CUDA_PATH
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

## 2. 构建与验证

```powershell
# 只编译 candle 的 CUDA 后端（第一次会编译 CUDA kernels，比较慢）
cargo check -p mini-llm-candle --features cuda

# 设备解析应该能打开 GPU；不要求 GPU 的 parity 测试仍然在 CPU 设备上跑
cargo test -p mini-llm-candle
cargo test -p mini-llm-cli --features cuda

# 真实 GPU 训练（小模型，确认 loss 下降并保存 checkpoint）
cargo run -p mini-llm-cli --features cuda -- train 100 `
  --device cuda --hidden 64 --layers 2 --block 64 --batch 4 `
  --corpus examples/corpus.txt --output checkpoints/cuda-smoke.bin

# 用同一份 checkpoint 生成（native 格式，CPU 侧也能读）
cargo run -p mini-llm-cli --features cuda -- generate "The little" 16 0.3 `
  --device cuda --checkpoint checkpoints/cuda-smoke.bin
```

预期输出包含：

```text
Tiny GPT on Cuda(0)
  model: ... params | layers=2 hidden=64 ...
  step    1  loss  ...
checkpoint saved to checkpoints/cuda-smoke.bin (with optimizer state)
```

## 3. 验收清单（对应 ROADMAP M8.7）

- [ ] `--device cuda` 打开的是 `Cuda(0)`，不是静默回退 CPU
      （代码使用 `Device::new_cuda(0)`，打不开会直接报错）。
- [ ] 小模型训练 100 步 loss 下降。
- [ ] checkpoint 能在 CPU 侧 `train --resume` 继续（`step` / Adam moments
      已写入文件）。
- [ ] 记录同配置下 CUDA 与 CPU 的 steps/s（只记录，不承诺倍数）。

## 4. 常见问题

- **`nvcc` 找不到**：Toolkit 未安装，或 `CUDA_PATH` / PATH 未刷新；重开终端。
- **`CUDA driver version is insufficient`**：驱动太旧；本机 596.36 不会遇到。
- **编译通过但 `--device cuda` 报 “cannot open CUDA device 0”**：驱动或权限
  问题；先在 PowerShell 跑 `nvidia-smi` 确认 GPU 可见。
- **4 GB 显存 OOM**：减小 `--batch`、`--block`、`--hidden`；candle 路径目前
  没有梯度累积和 KV-cached 生成，显存主要花在激活上。
- **CI**：默认 CI 不装 CUDA Toolkit，`--feature-powerset` 会排除 `cuda`
  feature；GPU 验收需要本地或自托管机器。

## 5. 当前支持范围

支持：RMSNorm / LayerNorm、RoPE / learned positions、SwiGLU / ReLU、
MHA / GQA、residual dropout、AdamW + warmup/cosine + 全局梯度裁剪、
early stopping、梯度累积、f32/f16 checkpoint、双向续训、KV-cached 生成、
top-k/top-p/repetition penalty/stop/chat、batch prompts、`eval --device`、
SFT（loss mask）、MoE（`--experts N`）、LoRA（`lora-train --device candle`，
训练后合并）、DPO/GRPO（真实 TinyGpt）、`serve --device candle|cuda`（CLI
server）、safetensors 导出（复用 CPU 命令）。

暂不支持：异步 `mini-llm-server` 的 GPU 后端；candle DPO/GRPO 的数据仍是
内置/合成的小样本，不是完整偏好数据集。
