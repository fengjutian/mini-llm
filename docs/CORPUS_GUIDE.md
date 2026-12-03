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

[chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) 把每个朝代存成编号 JSON 文件。仓库里的脚本会按需下载、缓存、抽取成"标题 作者 + 正文"的纯文本，并按字符频次剪枝：

```powershell
# 默认 10 MB 原始语料 -> min-freq 20 剪枝
python scripts/build-poetry-corpus.py
#   min-freq 20: dropped 9,056 poems, kept 24,257
#   poems 24,257 | chars 2,291,208 (6.10 MB) | distinct 4470 (CJK 4433)

# 想要更小的词表（更快、更省参数）
python scripts/build-poetry-corpus.py --min-freq 50 --out datasets/zh/poetry-3k.txt
#   chars 1,344,155 | distinct 3329
```

为什么必须剪枝：`全唐诗` 单独就有 1 万多个不同汉字，绝大多数只出现一次；`lm_head` 与 `embedding` 不共享权重，`2 × 词表 × hidden` 会直接吃掉小模型的全部容量。`--min-freq 20` 丢掉 27% 的诗，却把词表从 10703 压到 4470。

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
2. **先打乱再训练。** 验证集固定取语料**尾部 10%**，语料若按来源排序，验证集就是单一领域，loss 会失真。实测：诗词语料按"宋词→…→全唐诗"顺序拼接时，验证集几乎全是全唐诗，打乱后验证 loss 从 5.0574 降到 4.9379（第 10.7 节）。`scripts/build-poetry-corpus.py --shuffle 7` 就是干这个的。
3. **字符级词表等于语料里出现过的字符集合。** 词表外的字符在各条路径上表现不同：`generate` 会**静默丢弃**它们（全被丢光时退化成 token `0`），而 `train` / `eval` 直接报 `UnknownCharacter` 错误退出。多语言或生僻字混杂的语料要么清洗，要么接受这个不对称。
4. **许可逐个核对。** TinyShakespeare、TinyStories、古诗词基本可用；THUCNews 仅限研究；WuDao、CCI、Wanjuan 需申请且多限制商用；网页抓取类（C4、FineWeb）注意 ODC-By 等条款。
5. **小而干净胜过大而脏。** 22 MB 的 TinyStories 能到验证 loss 2.396，800 MB 混杂网页不会更好——这个规模下模型学的是分布形状，不是知识量。
6. **训练与评估必须用同一份 `--corpus`。** `eval` 会用 checkpoint 里的词表重新 encode 语料，词表对不上会直接报错退出。

## 9. 三个推荐组合

| 目标 | 语料 | 要点 | 预期 |
| --- | --- | --- | --- |
| 5 分钟验证流程 | `tinyshakespeare.txt`（已有） | 字符级，`train 800 --lr 0.003` | loss 明显下降即可 |
| 半天出可读英文 | TinyStories 22 MB（已有） | 见第 7.5 节配方 | 87 万参数，验证 loss 约 2.4 |
| 中文小模型 | 古诗词（`scripts/build-poetry-corpus.py`）或中文维基切 20 MB | **字符级**，`--hidden 96 --layers 3 --block 64`；实测见第 10 节 | 形式像词/诗，验证 loss 5.0–5.6（词表约 4.5k） |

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

1. **（已修复）`eval` 的 block 曾写死 48。** 早期 `eval` 用固定的 48 字符窗口去评估一个 `--block 64` 训练的模型，报 3.0195，而训练日志是 2.9205——两个数不可比。现在 `eval` 从 checkpoint 读自己的 `max_seq_len`，并用与训练相同的 20-batch 预算，所以 `eval` 的数字可以直接和训练日志对照；`--block N` 仍可把窗口**改短**做对照，**改长会被拒绝**（位置表按 `max_seq_len` 分配，超出长度跑不了）。
2. **`generate` 会静默丢弃词表外字符**：prompt 里塞 emoji 不会报错，直接被过滤后继续生成；而 `train` / `eval` 遇到同样情况会报 `UnknownCharacter` 退出。
3. **语料清洗比训练步数更重要**：第一版语料（728k 字符，含 LaTeX 残留）跑 600 步就把 `- \：` 这种模板背了下来，损失曲线看着还行、输出全是噪声。
4. **自动早停很容易"早"**：小语料上验证 loss 抖动大，`--early-stop 3` 会在 step 450 就停（最优 3.0081）；同样的语料用 `--early-stop 8` 能跑到 1700 步拿到 2.9205。小语料建议耐心值给到 6–10。（同一处还有个已修掉的坑：早停期间用 10 个 batch 估的"最优值"，最终却拿 20 个 batch 的估计去比，噪声会让最后那步的权重覆盖掉更优的 checkpoint——`poetry-char.bin` 就因此停在 step 3800 而不是记录的 step 2200。现在两处都用 20 个 batch。）

### 10.5 实测案例二：古诗词字符级

语料来自 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（宋词 / 元曲 / 诗经 / 楚辞 / 蒙学 / 全唐诗），由 `scripts/build-poetry-corpus.py` 抽取并按字符频次剪枝。

| 项目 | 原始 | `--min-freq 20` |
| --- | --- | --- |
| 诗/词篇数 | 33,313 | 24,257（-27%） |
| 字符数 | 3,793,732（10.03 MB） | 2,291,208（6.10 MB） |
| 词表 | 10,703 | **4,470**（汉字 4,433） |

```powershell
cargo run --release -p mini-llm-cli -- train 4000 --hidden 96 --layers 3 `
  --heads 6 --kv-heads 3 --block 64 --batch 4 --lr 0.003 --dropout 0.05 `
  --early-stop 8 --corpus datasets/zh/poetry.txt --output checkpoints/poetry-char.bin

# 第一次跑在 step 1600 被早停（最优 5.5764 @1200），续训把 loss 又压了一截
cargo run --release -p mini-llm-cli -- train 4500 --resume --early-stop 12 `
  --corpus datasets/zh/poetry.txt --output checkpoints/poetry-char.bin
```

| 指标 | 结果 |
| --- | --- |
| 模型 | 1,277,280 参数 |
| 其中 embedding + lm_head | 858,432（**67%**，因为 `2 × 4471 × 96` 且不共享权重） |
| 步速 | 约 0.16 s/step |
| 训练 | 1600 步（约 4 分钟）+ 续训 600 步（约 2 分钟）后早停 |
| 验证 loss | 6.73（step 50）→ 5.5764（step 1200）→ **5.0574**（step 2200） |
| 换算 | 5.06 / ln2 ≈ **7.3 bits/字符** |

采样（`--temperature 0.5 --top-k 30 --repetition-penalty 1.05`）：

```text
静夜思 李白
一枝花底，一时秋日，天涯一笑。
江南风月，一点翠微清。

点绛唇 赵长卿
小山无语，不似一天仙。
翠鬟轻润。
柳梢轻，风雨湿，花下风流。
```

```text
好事近 辛弃疾
天上一枝。
画剑新郎，怕花影、月明烟水。
风卷翠屏，更醉天边，万年无寐。
玉箫秋色，江山一曲，花影轻飘。
```

**这次的结论和案例一相反**：词牌名（`好事近`、`鹧鸪天`、`满庭芳`）、五言/七言的字数节奏、`花影 / 玉箫 / 东风 / 月明 / 春愁` 这类意象搭配全都成立，形式上已经"像词"；但词表从 1516 涨到 4470 后，**2/3 的参数花在了 embedding 与输出层上**，压缩率反而变差（7.3 bits/字符 vs 案例一的 4.2），语义也更飘。

三条可直接照做的经验：

1. **古诗词的字符级成本被严重低估**。想保住小模型容量，要么 `--min-freq 50`（词表 3329，语料 1.34 M 字符），要么把 `--hidden` 提到 128、层数提到 4 来抵消词表膨胀。
2. **验证 loss 不能跨语料/跨词表比**。5.06 和案例一的 2.92 差了一倍多，主要来自词表大小与语料难度，不是模型变差。
3. **诗词上早停更容易误判**。第一次在 1600 步就停，`--resume` 续训到 2200 步又降了 0.5；诗词、对联这类强结构语料建议耐心值 12–16，或者干脆不早停、只靠 cosine 退火收尾。

### 10.6 两个对照实验（都是负结果）

**实验 A：剪枝更狠 + 模型加宽**。用 `--min-freq 50` 的语料（1,344,155 字符，词表 3,329）配 `--hidden 128 --layers 4`（1,842,816 参数）：

| 配置 | 语料 | 词表 | 参数 | 最优验证 loss | bits/字符 |
| --- | --- | --- | --- | --- | --- |
| 案例二（96×3） | 2.29 M 字符 | 4,470 | 1,277,280 | **5.0574** | **7.30** |
| 实验 A（128×4） | 1.34 M 字符 | 3,330 | 1,842,816 | 5.4816 | 7.91 |

参数多了 44%，bits/字符反而更差。两个原因：语料被剪掉 27% 后更小（1.34 M vs 2.29 M），以及**瓶颈不在模型容量**——在 `block 64` 截断与数据量上。加宽模型只能更快地背下训练集，不会让 validator 更好看。步速也从 0.16 s 升到 0.36 s（慢 2.2 倍）。

**实验 B：同一份诗词语料上，byte-BPE 到底比 char 级省多少？** 只测建表与切词，不训练：

| tokenizer | 词表 | 语料切出 token 数 | 字符/token | 建表耗时 |
| --- | --- | --- | --- | --- |
| char 级 | 4,470 | 2,291,209 | 1.000 | ~2 s |
| byte-BPE | 2,000 | 2,234,228 | 0.976 | 280 s |
| byte-BPE | 4,000 | 1,853,411 | **1.234** | 539 s |

结论很干脆：**中文语料上，BPE 不值得。** 词表开到 4,000 只把序列缩短 19%（0.81 token/字符），代价是 9 分钟建表、以及"部分字符是整字、部分退化成 2–3 个字节"的不一致切分；而此时的词表规模（4,000）和字符级（4,470）几乎一样，省不下任何 embedding 参数。

英文的结论正好相反：byte-BPE `--vocab 512` 在同一套代码上做到 2.42 字符/token，序列缩短 2.4 倍。所以**按语言选 tokenizer**：

- 英文 / 代码 / 多语言混合 → `--bpe`
- 中文（尤其诗词、文言）→ 字符级

### 10.7 继续调 `block`、打乱、剪枝：全都没有用

在案例二的基线上又做了三组对照（同一份诗词语料，同一套 `96×3`，除非另注）：

| 实验 | block | 语料 | 参数 | 步数 | 最优 val | bits/字符 |
| --- | --- | --- | --- | --- | --- | --- |
| 案例二（基线） | 64 | 原序 | 1.28 M | 2200 | 5.0574 | 7.30 |
| C：`--block 128` | 128 | 原序 | 1.28 M | 2050 | 5.0846 | 7.34 |
| D：`--shuffle 7` | 64 | 打乱 | 1.28 M | 2000 | **4.9379** | **7.12** |
| A：剪枝 + 128×4 | 64 | min-freq 50 | 1.84 M | 1450 | 5.4816 | 7.91 |

**C（block 128）没有用。** 预期"看到完整一首词就能显著降 loss"，实测反而略差（5.0846 vs 5.0574），步时还翻倍。原因：训练窗口是**随机切片**，一个 128 字符窗口经常是"一首词 + 下一首的片段"，并没有对齐到词的边界；而且输出层（4470×96）本来就吃掉了 2/3 参数，上下文再长也没人消费。

**D（打乱）有一点用，但不是魔法。** 5.0574 → 4.9379，约 0.12 nats（2.4%），零额外算力。收益来自修掉一个测量偏差：语料按"宋词→元曲→诗经→楚辞→蒙学→全唐诗"顺序拼接，而训练器固定取**尾部 10%** 作验证集，于是验证集几乎全是全唐诗与蒙学——等于在测跨朝代迁移，不是在测拟合。打乱后验证集变成同分布。

**A（剪枝 + 加宽）是负结果**，见上一节。

四组结果全部落在 **7.1–7.9 bits/字符**这个窄带里，说明瓶颈不在这三个旋钮上。真正卡住的是两件事：

1. **embedding 与输出层吃掉 67% 的参数**（`2 × 4470 × 96`）。想给 Transformer 腾容量，就得压词表：`--min-freq 50` 配 `--hidden 96`（而不是 128），或对中文改用更大的 `--block` 就本末倒置了。
2. **语料只有 2.29 M 字符**。`全唐诗` 全集（133 MB JSON）抽出来约 30 MB 文本，是当前语料的 13 倍——这大概是唯一可能带来台阶式下降的改动。

一句话：`--block` 不是瓶颈，**同分布验证集 + 更多数据 + 更小词表**才是下一步该动的。

### 10.8 实测案例三：4 倍数据（全唐诗全集，9.2 M 字符）

上一节的结论是"去加数据"，那就把它做完：跳过 10 MB 上限，直接拉全唐诗全部 286 个 JSON 文件，再截到 32 MB JSON。

```powershell
python scripts/build-poetry-corpus.py --only 全唐诗 --target-mb 32 `
  --min-freq 30 --shuffle 7 --out datasets/zh/tang-10m.txt
#   131,692 首 | 9,217,781 字符 (24.48 MB) | 词表 5763

cargo run --release -p mini-llm-cli -- train 6000 --hidden 96 --layers 3 `
  --heads 6 --kv-heads 3 --block 64 --batch 4 --lr 0.003 --dropout 0.05 `
  --early-stop 12 --corpus datasets/zh/tang-10m.txt --output checkpoints/tang-char.bin

# 早停在 2700 步就把 6000 步的预算浪费了，续训跑满
cargo run --release -p mini-llm-cli -- train 6000 --resume --early-stop 40 `
  --corpus datasets/zh/tang-10m.txt --output checkpoints/tang-char.bin
```

| 配置 | 语料 | 词表 | 参数 | 有效步数 | 最优 val | bits/字符 |
| --- | --- | --- | --- | --- | --- | --- |
| 案例 D（基线） | 2.29 M 字符 | 4,470 | 1.28 M | 2000 | 4.9379 | 7.12 |
| 案例三（只用前半段） | 9.22 M 字符 | 5,764 | 1.53 M | 2100 | 5.1043 | 7.36 |
| 案例三（跑满 6000 步） | 9.22 M 字符 | 5,764 | 1.53 M | 5050 | **4.8044** | **6.93** |

**关键发现：数据量单独没用，必须和步数一起加。**

- 同样只跑到 2100 步，4 倍数据反而更差（5.1043 vs 4.9379）——每个 token 记住的更新次数变少了，语料更杂也更难。
- 把步数从 2100 拉到 5050（多付约 2.3 倍算力），才换来 bits/字符 7.12 → 6.93，**只有 2.7%**。
- 早停再一次坑人：`--early-stop 12` 在 2700 步就停了，而那时 cosine 还停在 2.2e-3，根本没退火完。**大语料上不要用早停**，直接跑满、让 LR 退到最小。

采样质量确实上了一个台阶（全唐诗是**繁体**，所以输出也是繁体）：

```text
贈趙仲之 楊萬里
春風滿地如何人，一笑風雲正莫飛。
誰得無時歸去處，老年今日不知家。

送劉山居 梅堯臣
一夜秋風月，山居白玉枝。
一笑一枝頂，雲根不肯開。
```

```text
和陶叔吳  其二 王灼
西湖萬里客中遊，天上雲陰又白頭。
山下青溪深處裏，老人猶到一枝花。
```

顺带验证了 §10.4 第 2 条：用简体 prompt `苏轼的诗词` 时，除 `的` 以外的字全被静默过滤，模型退化成从单个 `的` 继续写——不报错，只是开始瞎编。跨简繁使用同一个 checkpoint 时尤其要注意这一点。

代价与收益对照：**4 倍数据 + 2.3 倍算力换 2.7% 的 bits/字符**，但主观质量提升远比这个数字明显（从"像词"到"像某位诗人的某一首"）。这也说明 bits/字符 不是唯一的评价维度，只是最便宜的那个。

## 11. 已知限制

- 没有流式 / 分片 / 打包（packing）加载，语料上限受内存约束。
- 没有去重、语言识别、质量过滤；语料质量完全由使用者负责。
- 只有字符级与 byte-level BPE 两种词表，不支持导入 Hugging Face tokenizer。
- 预训练只接受纯文本，JSONL 必须先转成 txt；SFT 只接受短问答对。
- 偏好数据（DPO / GRPO）没有数据通路，仍是玩具策略。
- 语料只为 CPU 标量实现服务：想训练真正的大语料模型，需要先补上流式加载与 GPU 路径。
