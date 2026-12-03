# mini-llm 语料与数据准备指南

本文回答一个很具体的问题：**这个项目能吃什么语料、去哪里找、怎么转成它能吃的格式。**

结论先行：mini-llm 没有流式加载、没有分片、没有数据清洗。`train --corpus` 会把整份文本一次性读进内存，切成 token，再按 90/10 划分训练集与验证集。因此**语料体积直接决定了能不能跑起来**，这比"语料质量"更早成为约束。

配套的配方与实测数字见 [TRAINING_RECIPES.md](TRAINING_RECIPES.md)，训练参数与踩坑见 README 的 Quick start。

## 1. 语料规模上限（实测）

在本项目当前实现下，用两份真实语料测得的成本：

| 语料 | tokenizer | 加载 + 建词表 | 峰值内存 | token 数 | 压缩率 |
| --- | --- | --- | --- | --- | --- |
| 莎士比亚 1.1 MB | byte-BPE 512 | 7.4 s | ~0.2 GB | 57 万 | 2.0 字符/token |
| TinyStories 22.5 MB | byte-BPE 512 | **132 s** | **1.15 GB** | 928 万 | 2.42 字符/token |
| TinyStories 22.5 MB | char | **3.2 s** | 371 MB | 2250 万 | 1 字符/token |

瓶颈是 `BpeTokenizer::train`（`crates/mini-llm-data/src/bpe.rs`），成本近似线性：**约 6 秒 / MB，约 50 MB 内存 / MB**。

| 语料大小 | BPE 建表耗时 | 峰值内存 | 可用性 |
| --- | --- | --- | --- |
| ≤ 10 MB | < 1 分钟 | < 0.6 GB | 舒服 |
| 50 MB | ~5 分钟 | ~2.5 GB | 可行 |
| 100 MB | ~10 分钟 | ~5 GB | 勉强 |
| 200 MB | ~20 分钟 | ~10 GB | 危险 |
| 300 MB+ | 半小时以上 | OOM 边缘 | 不建议 |

字符级便宜得多（22 MB 只需 3 秒 / 371 MB），相同内存下能撑到 200–300 MB。

两点容易踩的细节：

- `--resume` 会从 checkpoint 复用词表、**跳过建词表**，但仍然会重新把整份语料 encode 一遍，所以 22 MB 的语料每次续训仍要付十几秒。
- token 以 `usize` 存储，且 `split_tokens` 会克隆出训练/验证两份，因此 token 数组的常驻开销约为 `8 字节 × token 数 × 3`。

## 2. 英文预训练语料

| 语料 | 规模 | 适合什么 | 获取方式 |
| --- | --- | --- | --- |
| TinyShakespeare | 1.1 MB | 冒烟测试，字符级经典 | 仓库脚本已下载 |
| TinyStories（valid 分片） | 22 MB | **本项目甜点区**：句法干净、结构重复 | 仓库脚本已下载；全集 2.1 GB |
| Simple English Wikipedia | ~250 MB dump | 词表覆盖广、句子短 | Wikimedia dumps |
| WikiText-2 / WikiText-103 | ~12 MB / ~500 MB | 标准 perplexity 基准，便于横向比较 | `Salesforce/wikitext` |
| enwik8 / text8 | 100 MB / 100 MB | 字符级基准的经典选择 | mattmahoney.net |
| PG-19 | ~11 GB | 长文档建模（需先抽样） | `deepmind/pg19` |
| Cosmopedia v2 | 合成教科书，约 25 B token | 高质量合成语料 | `HuggingFaceTB/cosmopedia` |
| FineWeb-Edu `sample-10BT` | ~26 GB | 通用英文教育语料，质量最高 | `HuggingFaceFW/fineweb-edu` |
| SlimPajama-6B | ~13 GB | 去重多源混合 | `cerebras/SlimPajama-6B` |
| OpenWebText | ~38 GB | 网页语料对照 | `Skylion007/openwebtext` |

后四项对当前实现只能"先落地成 txt，再截断到 30–50 MB"。

## 3. 中文语料

**关键结论：中文请用字符级 tokenizer，不要用 `--bpe --vocab 512`。**

汉字在 UTF-8 下占 3 字节，常用字有 3000–6000 个。512 词的 byte-level BPE 几乎建不出完整汉字，压缩率极差；而字符级中文每个字恰好 1 token，信息密度反而高于英文字符级。合理的 BPE 中文词表要到 8k–32k，这超出了本项目当前的定位。

| 语料 | 规模 | 备注 |
| --- | --- | --- |
| 中华古诗词 `chinese-poetry` | ~100 MB | **最适合字符级小模型**：短句、押韵、结构强，几百 KB 就能出效果 |
| 中文维基百科 `zhwiki` dump | ~2.5 GB bz2 | 抽 20–50 MB 当通用语料，词表覆盖好 |
| THUCNews | ~1.5 GB | 新闻语料，句式规整（仅研究用途） |
| 人民日报（GitHub 镜像） | ~100 MB | 单一句式，适合观察过拟合 |
| CLUECorpusSmall | ~13 GB | 需自行抽样 |
| Chinese FineWeb-Edu（`opencsg`） | 189 GB | 只能 streaming 抽样 |
| SkyPile-150B / WuDao / Wanjuan / CCI | 百 GB 到 TB | 需申请，且多限制商用，本项目规模用不上 |

中文的量级建议：**5–20 MB 就足够**跑出像样的字符级模型（约 500–2000 万汉字）。字符数即 token 数，`--hidden 96 --layers 3 --block 64` 是比较稳的起点。

## 4. 代码与数学语料

| 语料 | 规模 | 说明 |
| --- | --- | --- |
| `bigcode/the-stack-smol` | ~1 GB | 多语言代码小样本，抽 10 MB 够用 |
| `codeparrot/codeparrot-clean` | ~10 GB | Python 单语言 |
| `HuggingFaceTB/python-edu` | 数十 GB | 教育质量过滤的 Python |
| GSM8K / MetaMathQA | 小 | 数学推理，**只能用于 SFT** |

代码语料的坑：BPE 在代码上压缩率不错，但 `--block 48/64` 装不下一个函数，模型学到的多半是缩进、括号与关键字模式。

## 5. 指令微调语料（SFT）

`--jsonl` 的格式是每行一个对象：`{"prompt": "...", "response": "..."}`。

| 语料 | 规模 | 有中文 |
| --- | --- | --- |
| `tatsu-lab/alpaca` | 52 k | — |
| `databricks/databricks-dolly-15k` | 15 k | 部分 |
| `OpenAssistant/oasst1` | 多语言对话树 | 有 |
| `HuggingFaceH4/ultrachat_200k` | 200 k | — |
| `allenai/tulu-3-sft-mixture` | 混合 | — |
| `BAAI/COIG`、`m-a-p/COIG-CQIA` | 中文指令集 | 是 |
| `YeungNLP/firefly-train-1.1M` | 1.1 M | 是 |
| `BelleGroup/train_0.5M_CN` | 0.5 M | 是 |
| `llamafactory/alpaca_gpt4_data_zh` | 48 k | 是 |

**先别急着下载。** `sft` 的 `BLOCK_SIZE = 32` 是写死的常量（`crates/mini-llm-cli/src/commands/sft.rs`），而 `encode_supervised` 不做截断，窗口会在问答对中间切开，把训练信号切碎。当前 SFT 实际只适合"短问答演示"。要做真实指令微调，需要先把 block、词表上限与输出路径参数化。

## 6. 偏好数据（DPO / GRPO）

`Anthropic/hh-rlhf`、`openbmb/UltraFeedback` 这类数据**目前接不上**：`dpo` / `grpo` 命令使用硬编码的玩具策略（单个 `Linear` / bandit），没有数据加载路径。接入前需要先实现 `PreferenceDataset`。

## 7. 下载与转换

`--corpus` 只认 `.txt` 与 `.md`（传目录时按文件名排序读取这两类），所以 Hugging Face 数据集必须先落地成纯文本。

```powershell
pip install -U datasets huggingface_hub
```

### 7.1 单文件直接下载

```powershell
hf download roneneldan/TinyStories --repo-type dataset --include "*.txt" --local-dir datasets/tinystories
```

### 7.2 流式读取、边写边截断（推荐）

这是控制内存的关键：不要整包下载，也不要整包加载。

```python
# scripts/to_txt.py  用法: python to_txt.py <repo> <config> <输出.txt> <目标MB>
from datasets import load_dataset
import itertools
import sys

repo, config, out, max_mb = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])

ds = load_dataset(repo, config, split="train", streaming=True)
limit = max_mb * 1024 * 1024
written = 0

with open(out, "w", encoding="utf-8") as f:
    for row in itertools.cycle(ds):          # 语料不足时循环补齐
        text = row.get("text") or row.get("content") or ""
        if not text.strip():
            continue
        text = text + "\n<|endoftext|>\n"     # 文档分隔符，避免跨文档污染
        f.write(text)
        written += len(text.encode())
        if written >= limit:
            break

print(f"{out}: {written / 1024 / 1024:.1f} MB")
```

```powershell
python scripts/to_txt.py HuggingFaceFW/fineweb-edu sample-10BT datasets/fineweb-30mb.txt 30
python scripts/to_txt.py Salesforce/wikitext wikitext-103-raw-v1 datasets/wikitext-100mb.txt 100
```

### 7.3 中文古诗词

```powershell
git clone --depth 1 https://github.com/chinese-poetry/chinese-poetry datasets/chinese-poetry
```

```python
import glob
import json

with open("datasets/poetry.txt", "w", encoding="utf-8") as f:
    for path in glob.glob("datasets/chinese-poetry/全唐诗/*.json"):
        for poem in json.load(open(path, encoding="utf-8")):
            f.write("".join(poem["paragraphs"]) + "\n")
```

### 7.4 SFT 转换

```python
import json

with open("datasets/sft.jsonl", "w", encoding="utf-8") as f:
    for row in json.load(open("alpaca_data.json", encoding="utf-8")):
        prompt = row["instruction"] + ("\n" + row["input"] if row["input"] else "") + "\n###\n"
        response = row["output"][:30]        # BLOCK_SIZE = 32 的硬限制，先截短
        f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
```

### 7.5 开始训练

```powershell
# 英文 BPE
cargo run --release -p mini-llm-cli -- train 20000 --bpe --vocab 512 `
  --hidden 128 --layers 3 --heads 8 --kv-heads 4 --block 128 `
  --batch 8 --lr 0.003 --early-stop 3 `
  --corpus datasets/tinystories-valid.txt --output checkpoints/demo-bpe-h128.bin

# 中文字符级
cargo run -p mini-llm-cli -- train 3000 --hidden 96 --layers 3 --block 64 `
  --batch 4 --lr 0.003 --early-stop 3 `
  --corpus datasets/poetry.txt --output checkpoints/poetry.bin
```

## 8. 选语料的六条实操建议

1. **文档之间必须加分隔符。** 本项目只是把文本拼接起来，不加 `<|endoftext|>` 之类标记，模型会学出"上一篇结尾接下一篇开头"的伪关联。
2. **先打乱再训练。** 验证集固定取语料**尾部 10%**，语料若按来源排序，验证集就是单一领域，loss 会失真。
3. **字符级词表等于语料里出现过的字符集合。** 词表外的字符在各条路径上表现不同：`generate` 会**静默丢弃**它们（全被丢光时退化成 token `0`），而 `train` / `eval` 直接报 `UnknownCharacter` 错误退出。多语言或生僻字混杂的语料要么清洗，要么接受这个不对称。
4. **许可逐个核对。** TinyShakespeare、TinyStories、古诗词基本可用；THUCNews 仅限研究；WuDao、CCI、Wanjuan 需申请且多限制商用；网页抓取类（C4、FineWeb）注意 ODC-By 等条款。
5. **小而干净胜过大而脏。** 22 MB 的 TinyStories 能到验证 loss 2.396，800 MB 混杂网页不会更好——这个规模下模型学的是分布形状，不是知识量。
6. **训练与评估必须用同一份 `--corpus`。** `eval` 会用 checkpoint 里的词表重新 encode 语料，词表对不上会直接报错退出。

## 9. 三个推荐组合

| 目标 | 语料 | 要点 | 预期 |
| --- | --- | --- | --- |
| 5 分钟验证流程 | `tinyshakespeare.txt`（已有） | 字符级，`train 800 --lr 0.003` | loss 明显下降即可 |
| 半天出可读英文 | TinyStories 22 MB（已有） | 见第 7.5 节配方 | 87 万参数，验证 loss 约 2.4 |
| 中文小模型 | 古诗词切 10 MB，或中文维基切 20 MB | **字符级**，`--hidden 96 --layers 3 --block 64`；实测见第 10 节 | 学到句式与版式，验证 loss 约 2.9–3.5（越干净越低） |

## 10. 实测案例：用本仓库中文文档训练字符级模型

这是在一个真实中文语料上跑通字符级全流程的记录，数字来自本机 CPU。

### 10.1 造语料

中文语料不好就地取材，于是直接用本仓库 `docs/` 下的 56 篇中文文档。它们带 Markdown 与 LaTeX 脚手架，而字符级分词器会把每个 `\`、`|` 都当成 token，所以必须先清洗：

```powershell
python scripts/build-zh-corpus.py
# kept lines   : 15,381
# total chars  : 306,019
#   CJK shares : 77.6%
# distinct     : 1515 (CJK 1407)
# output       : datasets/zh/docs-corpus.txt (0.75 MB)
```

脚本做四件事：去掉围栏代码块、图片行与 LaTeX 块；展开行内代码与链接（保留链接文字）；只保留汉字占比 ≥ 50% 且至少 6 个汉字的行；去重（文档里重复的图注很多）。输出强制用 LF 换行——Windows 的 CRLF 会悄悄把 `\r` 塞进词表。

### 10.2 训练

```powershell
cargo run --release -p mini-llm-cli -- train 3000 --hidden 96 --layers 3 `
  --heads 6 --kv-heads 3 --block 64 --batch 4 --lr 0.003 --dropout 0.05 `
  --early-stop 8 `
  --corpus datasets/zh/docs-corpus.txt --output checkpoints/zh-char.bin
```

| 项目 | 结果 |
| --- | --- |
| 语料 | 306,019 字符，词表 1516（汉字 1407） |
| 模型 | 709,920 参数（3 层 / hidden 96 / block 64） |
| 步速 | 90–370 ms/step，平均约 0.14 s |
| 训练 | 1700 步早停（patience 8），约 7 分钟 |
| 验证 loss | 5.83（step 50）→ **2.9205**（step 1700） |
| 换算 | 2.92 / ln2 ≈ **4.21 bits/字符**，每字符困惑度 ≈ 18.5 |

### 10.3 采样（`--temperature 0.4 --top-k 20 --repetition-penalty 1.2`）

```text
智能体如何理解世界，再根据来源。
但要注意：模型只考虑真实环境中的基本变化。
假设计算图像、行动控制和执行结构化。
- 任务失败。
- 多个人类型。
- 第一步可以表示为什么？
- 检查代码。
- 物体是否正确定性。
```

结论：**学到了"技术文档体"的版式与搭配**——列表符号、冒号、`模型 / 任务 / 状态 / 约束 / 表示` 这类词的共现都对，但句子之间没有真语义。70 万参数 + 30 万字符就是这个上限，与 `--temperature` 无关。

### 10.4 这次踩到的四个坑

1. **`eval` 的 block 写死 48，训练是 64**：`eval` 报 3.0195，训练日志报 2.9205。两个数不可比，看收敛以训练日志为准。
2. **`generate` 会静默丢弃词表外字符**：prompt 里塞 emoji 不会报错，直接被过滤后继续生成；而 `train` / `eval` 遇到同样情况会报 `UnknownCharacter` 退出。
3. **语料清洗比训练步数更重要**：第一版语料（728k 字符，含 LaTeX 残留）跑 600 步就把 `- \：` 这种模板背了下来，损失曲线看着还行、输出全是噪声。
4. **自动早停很容易"早"**：小语料上验证 loss 抖动大，`--early-stop 3` 会在 step 450 就停（最优 3.0081）；同样的语料用 `--early-stop 8` 能跑到 1700 步拿到 2.9205。小语料建议耐心值给到 6–10。

## 11. 已知限制

- 没有流式 / 分片 / 打包（packing）加载，语料上限受内存约束。
- 没有去重、语言识别、质量过滤；语料质量完全由使用者负责。
- 只有字符级与 byte-level BPE 两种词表，不支持导入 Hugging Face tokenizer。
- 预训练只接受纯文本，JSONL 必须先转成 txt；SFT 只接受短问答对。
- 偏好数据（DPO / GRPO）没有数据通路，仍是玩具策略。
- 语料只为 CPU 标量实现服务：想训练真正的大语料模型，需要先补上流式加载与 GPU 路径。
