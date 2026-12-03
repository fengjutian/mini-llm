# mini-llm

**A Rust-native learning and research platform for understanding, training, inspecting, and experimenting with small language models.**

mini-llm is inspired by the educational approach of MiniMind, but is designed as an independent Rust-first project. The initial goal is not to compete with production LLM frameworks. It is to make the mechanisms behind modern language models understandable, executable, measurable, and extensible.

## Project principles

1. **Learn from first principles:** begin with transparent CPU tensor operations and build toward neural networks.
2. **Separate learning from acceleration:** keep a small educational CPU backend while adding an accelerated backend later.
3. **Make experiments reproducible:** configurations, seeds, datasets, metrics, and checkpoints should be traceable.
4. **Make internals observable:** expose tensors, activations, attention maps, logits, gradients, and training events.
5. **Keep architecture modular:** model definitions must not be tightly coupled to a specific compute backend.

## Current status

This repository is a working learning stack, not a production framework:

- Rust Cargo workspace
- CPU tensor foundation with shape validation, broadcasting, addition, matrix multiplication, ReLU, and softmax
- `mini-llm-autograd`: a reverse-mode autodiff engine (computation graph, reverse topological backward pass, gradient accumulation)
- `mini-llm-nn`: `Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, `SwiGlu`, `Moe`, activations, `Sequential`, SGD and AdamW
- `mini-llm-random`: seeded xorshift64\* RNG and Xavier/normal initialization
- `mini-llm-model`: causal multi-head / grouped-query attention with optional RoPE, a configurable pre-norm block, KV-cache generation, and `TinyGpt`
- `mini-llm-data`: character and byte-level BPE tokenizers, plus next-token window sampling
- `mini-llm-train`: training loop generic over `LanguageModel` and `Dataset`, plus a self-describing binary checkpoint format
- `mini-llm-trace`: structured training events (JSONL) and tensor capture
- `mini-llm-backend`: `Backend` seam with a CPU reference and an optional Candle implementation
- CLI demos: hand-checked gradients, linear regression, XOR, a 2D classifier, MoE routing, and Tiny GPT training plus text generation
- `mini-llm-server`: axum/tokio HTTP front end with a worker pool, SSE streaming, metrics, optional API key / rate limit / timeout, and rolling hot reload
- Astro site in `web/`: twelve interactive concept lessons plus the repository docs
- Product requirements, architecture, roadmap, server, and engine design documents in `docs/`, plus a corpus and data-preparation guide in [docs/CORPUS_GUIDE.md](docs/CORPUS_GUIDE.md)

The tensor implementation is deliberately simple: `f32` plus an `Arc`-backed
`Vec<f32>`, scalar loops, with large matrix products split across cores. It is an
educational baseline, not a high-performance library. GPU acceleration is an
optional candle training path (see [Candle / CUDA training](#candle--cuda-training));
higher-order gradients remain future work. The codebase is scoped to training and
inference/serving — the agent, memory, multimodal, embodied, and world-model
documents under `docs/` are background material, not roadmap items.

## Quick start

Requirements: Rust stable toolchain.

```bash
cargo test
cargo run -p mini-llm-cli -- demo
cargo run -p mini-llm-cli -- inspect-config
cargo run -p mini-llm-cli -- autograd    # graph + gradients for y = wx + b
cargo run -p mini-llm-cli -- train-line  # fit y = 2x - 1 with manual SGD
cargo run -p mini-llm-cli -- xor         # Linear + Tanh MLP trained with AdamW
cargo run -p mini-llm-cli -- classify    # softmax + cross-entropy on two blobs
cargo run -p mini-llm-cli -- moe         # mixture-of-experts routing
cargo run -p mini-llm-cli -- train       # modern Tiny GPT (RMSNorm/RoPE/SwiGLU/GQA)
cargo run -p mini-llm-cli -- train 200 --corpus examples/corpus.txt   # train on a text file
cargo run -p mini-llm-cli -- train 200 --dropout 0.1   # residual dropout
cargo run -p mini-llm-cli -- train 200 --early-stop 3  # keep the best checkpoint
cargo run -p mini-llm-cli -- train 200 --hidden 64 --layers 3 --block 64
cargo run -p mini-llm-cli -- train 200 --f16        # half-precision checkpoint
cargo run -p mini-llm-cli -- generate "The" 20 0.8 --seed 7
cargo run -p mini-llm-cli -- generate "User: hello" 16 0.2 --checkpoint checkpoints/sft.bin
cargo run -p mini-llm-cli -- train 200 --bpe --vocab 300 --corpus examples/corpus.txt
cargo run -p mini-llm-cli -- train 200 --resume   # continue from the saved step
cargo run -p mini-llm-cli -- eval        # validation loss of the saved checkpoint
# Candle training path (CPU device works without CUDA; see the section below)
cargo run -p mini-llm-cli --features candle -- train 50 --device candle --output checkpoints/candle.bin
cargo run -p mini-llm-cli --features candle -- generate "The" 20 0.3 --device candle --checkpoint checkpoints/candle.bin
cargo run -p mini-llm-cli --features cuda -- train 50 --device cuda   # needs the CUDA toolkit
cargo run -p mini-llm-cli -- generate "The little language model learns " 14 0.3
cargo run -p mini-llm-cli -- generate "The " 20 0.8 --top-k 20 --top-p 0.9 --repetition-penalty 1.2
cargo run -p mini-llm-cli -- sft         # supervised fine-tuning with prompt masking
cargo run -p mini-llm-cli -- sft 200 --jsonl examples/instructions.jsonl
cargo run -p mini-llm-cli -- lora        # adapt a frozen classifier with low-rank adapters
cargo run -p mini-llm-cli -- dpo         # preference optimization on a toy policy
cargo run -p mini-llm-cli -- grpo        # group relative policy optimization bandit
cargo run -p mini-llm-cli -- trace       # training events + attention capture (JSONL)
cargo run -p mini-llm-cli -- watch-trace # stream the newest trace as SSE (127.0.0.1:8090)
cargo run -p mini-llm-cli -- serve      # HTTP inference on 127.0.0.1:8080
cargo run -p mini-llm-cli -- export-safetensors --output checkpoints/tiny-gpt.safetensors
cargo run -p mini-llm-cli -- import-safetensors --input checkpoints/tiny-gpt.safetensors
cargo run --release -p mini-llm-cli -- bench  # kernel + training micro-benchmarks
```

`train` writes `checkpoints/tiny-gpt.bin`; `generate` loads it and samples with
the KV cache. A full 800-step run takes roughly 20 seconds on a laptop CPU.

`serve` is a dependency-free blocking HTTP server:

```bash
cargo run -p mini-llm-cli -- serve --addr 127.0.0.1:8080 [--lora checkpoints/tiny-gpt.lora.safetensors]
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The ","tokens":16,"temperature":0.7,"top_k":20}'
```

It handles one connection at a time (the model owns `Rc`-based tensors and is not
`Send`), parses the small JSON body by hand, and returns `{"text": "..."}`. Use it
for local demos, not as a production server.

Set `"stream": true` to receive server-sent events instead of one JSON blob; the
server generates token by token through the KV cache:

```bash
printf '%s' '{"prompt":"The ","tokens":12,"stream":true}' > /tmp/req.json
curl -s -N -X POST http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' --data-binary @/tmp/req.json
# data: {"token":"s"}
# data: {"token":"a"}
# data: [DONE]
```

### Async server (`mini-llm-server`)

The `mini-llm-server` crate is the tokio/axum variant: a bounded job queue, SSE
events (`event: token` / `event: done`) and counters.

```bash
cargo run -p mini-llm-server -- --addr 127.0.0.1:8080 \
  --checkpoint checkpoints/tiny-gpt.bin --queue 32 [--lora PATH] [--api-key TOKEN] [--rate-limit N] [--timeout SECS]
curl -s http://127.0.0.1:8080/metrics
# {"uptime_seconds":13,"ready":true,"queue_capacity":32,"generate_requests":1,
#  "tokens_generated":6,"errors":0,"rejected":0,
#  "latency_ms_mean":1.0,"latency_ms_p50":1,"latency_ms_p95":1,"latency_samples":1,
#  "queue_ms_mean":0.0,"queue_ms_p95":0,"queue_waits_samples":1,
#  "tokens_per_second":0.46,"tokens_per_second_60s":0.4}
```

`GET /health` reports `ready`/`loading`, `GET /metrics` the counters above, and
`POST /generate` streams `event: token` frames until `event: done` (true
streaming: tokens are sent as they are sampled, and a dropped client stops
generation). The CLI `serve` command stays as the dependency-free
single-connection version.

With `--api-key TOKEN`, `POST /generate` requires `x-api-key: TOKEN` (or
`Authorization: Bearer TOKEN`) and returns 401 otherwise; `/health` and
`/metrics` stay open. `--rate-limit N` allows N requests per minute per key
(or `x-forwarded-for`) and returns 429 beyond it; TLS is expected to terminate in
front of the server (nginx example in docs/SERVER.md).

`--workers N` runs N independent model copies behind one HTTP front end and
dispatches requests round-robin. The bundled zero-dependency client
(`cargo run --release -p mini-llm-server --example loadtest -- ADDR 8 4 128`)
measured 8.3k tokens/s with one worker and 24.3k tokens/s with four on this
machine (8 concurrent clients, 32 requests, 128 tokens each). `POST /reload`
(with `--api-key`) rolling-reloads every worker's checkpoint and optional LoRA.

### SafeTensors exchange

`export-safetensors --output PATH` writes weights-only SafeTensors with Hugging Face-style
names (`model.embed_tokens.weight`, `model.layers.0.self_attn.q_proj.weight`, ...)
and records `format`, `parameter_count`, `vocab_size`, `num_layers`,
`hidden_size` and `max_seq_len` in the file metadata. Pass `--f16` to store F16
weights (about half the file; imports convert back to f32). It also writes two
sidecars next to the weights. Alternatively, `--bundle DIR` writes a
self-contained directory with conventional names:

- `config.json`: architecture fields (`vocab_size`, `hidden_size`,
  `num_layers`, `num_heads`, `num_kv_heads`, `max_seq_len`, `norm`, `position`,
  `feed_forward`, `num_experts`, `dropout`);
- `tokenizer.json`: `{"kind":"char","characters":...}` or
  `{"kind":"bpe","merges":[[a,b],...]}`.
- `model.safetensors`: the named model weights.

`mini_llm_train::load_hf_bundle` reconstructs the model and tokenizer without a
native checkpoint template.

`import-safetensors` loads the weights into the architecture and tokenizer of an
existing native checkpoint (`--checkpoint` acts as the template). With
`--bundle DIR` it instead reconstructs both from the directory written by
`export-safetensors --bundle DIR`, so no template is needed. Legacy
`model.parameter.NNNNN` names still load, so older exports import unchanged.

The training loop includes what a real run needs:

- **Warmup + cosine schedule** (`LrSchedule::WarmupCosine`), printed per step
  together with the current learning rate.
- **Global gradient-norm clipping** (`Trainer::with_grad_clip`); the reported
  `|g|` is post-clip.
- **Held-out validation loss** — the corpus is split 90/10, validation runs every
  50 steps and once at the end with the same 20-batch budget, and `eval`
  reproduces the number from the checkpoint: it takes the window length from the
  checkpoint's own `max_seq_len` rather than a hard-coded default, so a model
  trained with `--block 128` is scored on 128-token windows. `--block N` shortens
  the window for experiments; asking for a longer one is rejected, because the
  positional table is sized by `max_seq_len`.
- **Exact resumption** — the version-3 checkpoint also stores the step counter,
  RNG state and Adam first/second moments, so `--resume` continues the same run
  instead of restarting the optimizer. A test asserts that a resumed step is
  bit-identical to the uninterrupted one.
- **Gradient accumulation** — `--accum N` (`train` and `sft`) averages N
  micro-batches before one optimizer update, trading time for a larger effective
  batch (`batch_size × N`); a test checks that accumulating two identical batches
  matches a plain single-batch step.
- **Model shape and seed flags** — `--hidden`, `--layers`, `--heads`,
  `--kv-heads`, `--block`, `--experts` and `--seed` override the demo
  configuration; an invalid shape exits with the configuration error instead of
  panicking.
- **Checkpoint location** — `--output PATH` writes (and `--resume` reads) that
  file instead of `checkpoints/tiny-gpt.bin`, so experiments such as a
  two-expert MoE run can sit next to the default checkpoint.
- **Best checkpoint and early stopping** — validation loss is evaluated every
  50 steps; with `--early-stop N` the checkpoint is rewritten on every
  improvement and training stops after `N` evaluations without one, leaving the
  best model on disk instead of the last one.
- **Any UTF-8 text corpus** — `--corpus PATH` builds the vocabulary from that
  file instead of the built-in paragraph; the checkpoint records the vocabulary,
  so `generate` works from it and `eval --corpus PATH` reproduces the held-out
  number. `--corpus` can be repeated or point at a directory (its `.txt`/`.md`
  files are concatenated in sorted order). `examples/corpus.txt` is a small
  pangram corpus to try.
- **Character or byte-level BPE tokenizer** — `--bpe --vocab N` learns `N` byte
  merges from the corpus (default 512) instead of one token per character. BPE
  covers every byte, so unknown characters never fail; the checkpoint tags which
  tokenizer it used (format version 4) and `generate`/`eval` decode accordingly.
  Encoding keeps the sequence in a linked list and candidates in a min-heap, so
  it is O(n log n) rather than rescanning per merge.

Character-level and BPE are not just an encoding detail; on the same 20k-step
run (hidden 64, 2 layers, block 48, TinyShakespeare) they trade quality for
simplicity:

| tokenizer | params | wall time | val loss (per token) | ≈ bits/char | samples |
| --- | --- | --- | --- | --- | --- |
| char (vocab 65) | 133k | 330 s | 1.754 | ≈ 2.53 | misspelled pseudo-words |
| byte BPE (vocab 512) | 190k | 396 s | 3.260 | ≈ 2.40 | real words, punctuation, names like `DUKE VINCENTIO:` |

Per-token losses are not comparable across vocabularies; the bits/char column
divides each loss by the measured ~1.96 tokens/char compression ratio (window
counts on the identical corpus). Use BPE when generated text quality matters,
and character level when the lesson is the tokenizer itself: 65 ids are trivial
to print, inspect and hand-check.

### A story-writing recipe that works

Training on the full TinyStories validation split (22 MB) with BPE and batch 8
reaches a usable story model in under an hour on CPU:

```bash
# 874k-parameter model (hidden 128, 3 layers, GQA 4), batch 8, block 128
cargo run -p mini-llm-cli -- train 20000 --bpe --vocab 512 \
  --hidden 128 --layers 3 --heads 8 --kv-heads 4 --block 128 \
  --batch 8 --lr 0.003 --early-stop 3 \
  --corpus datasets/tinystories-valid.txt \
  --output checkpoints/demo-bpe-h128.bin

# sample (repetition penalty keeps greedy from looping)
cargo run -p mini-llm-cli -- generate "Once upon a time" 200 0.7 \
  --repetition-penalty 1.1 --seed 2 --checkpoint checkpoints/demo-bpe-h128.bin
```

Measured: 873,856 parameters, best validation loss **2.396** at step 1,200,
49 minutes wall time, and samples such as:

```text
Once upon a time, a big truck in the cat named Sally. She had a big rock.
The dog saw Bob was bravely and sorry to his house. The bird said, "Thank you,
Tim! Can you help me pack your ball more giant?"
```

Reference points on the same data: a 190k model reaches 2.566, lowering the
learning rate to 1e-3 makes it worse (2.707), and 40k steps without early
stopping overfits (validation climbs from 3.1 back to 6.7). `--batch` and
`--lr` are the knobs that matter here; early stopping saves the best checkpoint.

What this recipe still does not fix:

- **Early stop fires around 1.2k steps**, so more steps at the current schedule do
  not help by themselves; longer warmup or a lower peak learning rate is untested
  here and may or may not move the plateau.
- **Scaling up has diminishing returns and real cost.** `hidden 192 / 4 layers`
  would be roughly 3–5× the compute of the 874k model, putting one run in the
  multi-hour range, with no guarantee of a large loss drop.
- **The text is still imperfect**: grammar slips (`was bravely and sorry`),
  invented words (`guitart`), and greedy decoding loops without a repetition
  penalty.
- **Validation numbers are not comparable across tokenizers** (char-level 1.30 vs
  BPE 2.37); compare bits per character instead.
- The demo corpus is the 22 MB TinyStories validation split, so improvements may
  not transfer to other domains.

## Autograd engine

`crates/mini-llm-autograd` implements reverse-mode differentiation on top of the
tensor engine. Every operation records its inputs and a closure that maps the
upstream gradient to the gradients of those inputs; `backward()` walks the graph
in reverse topological order and accumulates gradients into the leaves that
require them.

```rust
use mini_llm_autograd::TensorValue;

let x = TensorValue::constant(vec![2.0], vec![1, 1]).unwrap();
let w = TensorValue::parameter(vec![3.0], vec![1, 1]).unwrap();
let b = TensorValue::parameter(vec![1.0], vec![1]).unwrap();
let target = TensorValue::constant(vec![10.0], vec![1]).unwrap();

let y = x.matmul(&w).unwrap().add(&b).unwrap();
let loss = y.sub(&target).unwrap().powf(2.0).unwrap().mean().unwrap();

loss.backward().unwrap();
assert!((w.grad().unwrap().data()[0] + 12.0).abs() < 1e-4); // dL/dw = -12
assert!((b.grad().unwrap().data()[0] + 6.0).abs() < 1e-4);  // dL/db = -6
```

Supported operations: `add`, `sub`, `mul`, `matmul`, `transpose`, `relu`, `tanh`,
`sigmoid`, `softmax_rows`, `scale`, `add_scalar`, `powf`, `sum`, `mean`,
`mean_rows_keepdim`, `gather_rows`, `scatter_add_rows`, `mse`, and
`cross_entropy`. Binary operations follow NumPy-style right-aligned
broadcasting, and gradients are summed back to the original shape. Every analytic
gradient is verified against central finite differences in
`crates/mini-llm-autograd/tests/gradients.rs`.

Inference can skip graph construction:

```rust
use mini_llm_autograd::{no_grad, TensorValue};

let x = TensorValue::constant(vec![1.0, 2.0], vec![1, 2]).unwrap();
let y = no_grad::with_no_grad(|| x.scale(2.0)).unwrap();
assert!(!y.requires_grad());
```

The flag is thread-local, nestable and restored on drop; `TinyGpt::generate*`
uses it internally, so sampling no longer allocates graph nodes.

Known limitations: `f32` only, no higher-order gradients, and only `matmul`
(plus element-wise buffers of 256K+ values) is parallel. Smaller element-wise
ops and softmax stay on the calling thread: `benches/kernels.rs` measures both,
and at model sizes rayon scheduling cost more than the work. `no_grad::with_no_grad`
provides a scoped inference mode, which generation uses internally.

## Neural network building blocks

`crates/mini-llm-nn` adds the pieces needed to train small models. Parameters are
`TensorValue` handles updated in place, so modules only need `&self` in `forward`
and optimizers can mutate them between steps.

```rust
use mini_llm_nn::{AdamW, Linear, Module, Optimizer, Rng, Sequential, Tanh};

let mut rng = Rng::new(42); // deterministic initialization
let model = Sequential::new(vec![
    Box::new(Linear::new(2, 8, &mut rng).unwrap()),
    Box::new(Tanh),
    Box::new(Linear::new(8, 1, &mut rng).unwrap()),
]);

let parameters = model.parameters();
let mut optimizer = AdamW::new(0.02);

// forward -> loss -> backward -> step -> zero_grad
```

| Piece | Notes |
| --- | --- |
| `Linear` | `y = xW + b`, Xavier-uniform weights, optional bias |
| `Embedding` | row gather; repeated tokens accumulate gradient in the table |
| `LayerNorm` / `RmsNorm` | composed from autograd primitives, so backprop is automatic |
| `SwiGlu` | `W2(SiLU(W1x) ⊙ W3x)` gated feed-forward |
| `Moe` | top-k router over SwiGLU experts (sparse dispatch) |
| `LoraLinear` | frozen base + trainable low-rank `A`/`B` adapters |
| `Relu` / `Tanh` / `Sigmoid` | stateless activation modules |
| `Sequential` | chains modules and concatenates their parameters |
| `Dropout` | inverted dropout, disabled in `mode::with_eval` |
| `Sgd` / `AdamW` | momentum SGD and AdamW with decoupled weight decay |

`Rng` is a seeded xorshift64\* generator, so the same seed reproduces the same
initialization. Normalization, embedding lookups, SwiGLU shapes, MoE routing,
optimizer updates and XOR convergence are covered in
`crates/mini-llm-nn/tests/modules.rs`.

Known limitations: attention runs one head at a time. The per-head hot path is a
single graph node (`fused_attention`: Q·Kᵀ, scale, mask, softmax, P·V) with an
analytic backward, and the affine projection stays fused (`matmul_add_bias`),
but there is no batched 3-D kernel and no flash-style online softmax, so the
`[seq, seq]` score matrix is still materialized per head.

`cargo bench -p mini-llm-autograd --bench attention` compares the fused node with
the unfused composition (forward + backward, head dim 64) at three sizes:

| Benchmark | fused | unfused |
| --- | --- | --- |
| `seq64_dim64` | 348.6 µs | 375.7 µs |
| `heads8_seq64` | 2.74 ms | 2.91 ms |
| `seq256_dim64` | 3.6–5.4 ms | 3.4–13.6 ms |

Small and multi-head shapes show a consistent ~6–7% gain. At `seq=256` the
measurements were load-dependent and overlapped, so no reliable conclusion is
claimed there; the structural win is deterministic (6 graph nodes instead of 11
for the per-head attention subgraph).

## Tiny GPT

`mini-llm-model` contains a decoder-only Transformer that trains end to end on a
CPU:

```text
tokens ──► token embedding ─┐
                            ├─► [+ position embedding] ─► block × N ─► norm ─► lm head ─► logits
positions ─► RoPE / embed ──┘
```

Each block is pre-norm with residual connections, and the parts are selectable
through `ModelConfig`:

```text
x = x + Attn(Norm(x))          # Norm: LayerNorm | RMSNorm
x = x + FFN(Norm(x))           # FFN: ReLU-MLP | SwiGLU | top-k MoE
```

| Switch | Options | Default in `ModelConfig::modern()` |
| --- | --- | --- |
| `norm` | `LayerNorm`, `RmsNorm` | `RmsNorm` |
| `position` | `Learned`, `Rope` | `Rope` |
| `feed_forward` | `Relu`, `SwiGlu` | `SwiGlu` |
| `num_kv_heads` | any divisor of `num_heads` | half the query heads (GQA) |
| `num_experts` | `1` = dense, `>1` = MoE per block | `1` |
| `dropout` | residual-branch dropout probability, `0.0` disables | `0.0` |

Attention flattens the batch to `[batch·seq, hidden]` and applies a **block-diagonal
causal mask** of shape `[batch·seq, batch·seq]`, so a token can attend only to
earlier tokens of its own sample. With GQA several query heads share one
key/value head; the KV projections shrink accordingly.

Generation uses a per-layer KV cache: `generate()` feeds one token at a time and
appends to `AttentionCache` instead of recomputing the window.
`generate_uncached()` is kept as the reference path, and a test asserts that both
produce identical greedy tokens for both the classic and the modern stack.

`cargo bench -p mini-llm-model --bench generate` compares the two end to end:
32 new tokens on the default model take about 2.6–2.9 ms with the cache versus
19–23 ms without (roughly 7–8×, about 11–12k versus ~1.5k tokens/s on this CPU).

Decode has its own fast path: inside `no_grad` (what generation uses),
`forward_step` evaluates the single query row directly — dot products over the
cached keys, a stable softmax, and a fused output projection — instead of building
the regular autograd nodes. The autograd path is still used whenever gradients are
enabled. An A/B run of the benchmark with the fast path disabled measured 3.6–3.8 ms
for the same 32 tokens, so the fast path is worth roughly 25–30%.

The per-position dot product (`q · k`) uses an AVX2 + FMA kernel when the CPU
reports both features, with a portable scalar fallback; the choice is cached after
the first call. A/B measurement: 3.47 ms versus 3.82 ms for 32 decoded tokens
(about 9%), and `cargo bench -p mini-llm-tensor --bench kernels -- simd_dot` shows
1.4× at head_dim 16 and ~4.9× at length 256.

### Measured experiments, including the ones that lost

Numbers below are from this machine (hidden 64, 2 layers, block 48 for the training
rows). They are recorded so the same ground is not covered twice:

| change | measurement | kept? |
| --- | --- | --- |
| fused attention node (`fused_attention`) | 6 vs 11 graph nodes; 348.6 vs 375.7 µs at seq 64 | yes |
| decode fast path (direct dot + fused projection) | 3.67 → 2.61 ms for 32 tokens (~29%) | yes |
| AVX2 + FMA dot product | 3.82 → 3.47 ms for 32 tokens (~9%); 1.4–4.9× on the kernel | yes |
| zero-copy + rayon `matmul_batched` | 2.7× at `8×1×64×64`, 1.67× at `8×32×64×64` | primitives kept |
| batched attention over heads | 26.5 vs 7.8 ms/step — slower | no, experimental API |
| direct head-major projection write | 1.08 ms vs 70.8 µs — 15× slower | no, experimental API |
| SIMD axpy for the output projection | 3.32 vs 3.09 ms — slower | no, kernel kept for experiments |
| int8 weights (Q8Matrix) | payload 4× smaller, error ≤ scale/2 | primitives kept |
| int8 matvec (scalar → AVX2) | 2.11 → 0.96 µs at 64×64, parity with f32 (0.96 µs) at 4× smaller weights | kernel kept |
| int8 decode (generate --int8) | 3.21 vs 2.95 ms for 32 tokens — slower at hidden 64 | memory-only option |

The batched attention numbers come from temporarily switching the default path;
both variants produced the same loss (2.2941), so the gap is pure overhead from
layout copies and 3-D broadcast/softmax backward. The model keeps the per-head
loop; `forward_batched` remains available for larger shapes.

Both `generate` and `POST /generate` accept stop sequences (`--stop TEXT`,
repeatable, or `"stop": ["..."]` in the request): generation ends as soon as the
encoded stop appears in the generated tail, and the stop tokens are not returned.
For example `generate "ROMEO:" 120 0 --stop "the"` returns just the prefix before
the first `the`.

`generate --chat` wraps the prompt as `### User:\n{prompt}\n### Assistant:\n`
before encoding, which matches instruction-tuned checkpoints that were trained
with that delimiter; it is a CLI convenience only (the HTTP servers take the
prompt verbatim).

Long generations slide: once the KV cache exceeds `max_seq_len`, the oldest
positions are evicted (`AttentionCache::evict_front`), which keeps cached
generation numerically identical to recomputing the window. Before that fix,
cached decoding kept growing the context and drifted into unreadable text past
the trained block size. `--uncached` runs the reference path (recompute the
whole window every step) for comparison; it is slower but useful when debugging.

`--batch N` also honours `--stop`; that path reuses the cached batch generator,
which trims each row after generation instead of stopping a row early, because
all rows share one batched forward pass. The model API mirrors this:
`generate_batch_with_stops` stops per sequence, while
`generate_batch_cached_with_stops` truncates afterwards.

`--stream` prints each token as it is decoded (calling
`TinyGpt::generate_streaming`, whose callback runs inside the decode loop and can
return `false` to stop). Streaming is skipped when `--stop` or `--batch N` is
used, since both need to buffer before deciding what to print.

The training stack:

| Crate | Role |
| --- | --- |
| `mini-llm-data` | `CharTokenizer` (sorted, deterministic vocabulary), `BpeTokenizer` (byte-level merges) and `TextDataset` (random windows, targets shifted by one) |
| `mini-llm-train` | `Trainer<M: LanguageModel, D: Dataset>` (sample → forward → cross-entropy → backward → AdamW), LR schedule, gradient clipping, validation loss, checkpoint save/load with resumable state |

Checkpoints are a dependency-free little-endian format (version 5 adds the
parameter dtype, version 4 the tokenizer tag, version 3 the training state;
older versions still load):

```text
magic "MINILLM1" | version u32 | dtype u32 (0 = f32, 1 = f16) | 10 config u32s
tokenizer_kind u32 (0 = char, 1 = BPE)
  char: vocab_size u32 | vocab_size × (char as u32)
  bpe:  merge_count u32 | merge_count × (left u32, right u32)
parameter_count u32 | parameter_count × { rank u32 | dims | data (f32 or f16) }
has_state u32 (1 = the training state follows)
  step u32 | rng_state u64 | optimizer_step u32
  first_moments, second_moments: count u32 | count × { len u32 | f32 data }
```

`train --f16` writes f16 parameters, which roughly halves the weight bytes;
training and inference still compute in f32, and loading dequantizes back to
f32 (so a resumed f16 run sees slightly rounded weights).

A 420-character corpus, 31-character vocabulary, 2 layers, 4 heads (2 KV heads),
hidden size 32 and a 48-token context give a ~34k-parameter model. After 800
steps (about 20 s) it continues the corpus verbatim inside its context:

```text
prompt: The little language model learns
output: The little language model learns one character
```

Known limitations: MoE dispatch is sparse (only experts with assigned rows run;
`forward_dense` keeps a dense reference for parity tests) and RoPE generation
degrades past the trained context. Sampling supports temperature, top-k, top-p
and repetition penalty (`Sampling`, exposed as
`generate --top-k/--top-p/--repetition-penalty`).
`generate_batch_cached` keeps one KV-cache row per sequence and updates them in
a single batched step. With RoPE it accepts unequal prompt lengths by
right-padding and masking the padding out of attention; learned position
embeddings require equal lengths. `generate_batch` handles unequal lengths
without a cache.

> Note: because the kernels are scalar loops, the workspace sets
> `[profile.dev] opt-level = 2`. Without it the Tiny GPT demo is roughly an order
> of magnitude slower.

## Training recipes

Milestone 5 adds the supervised and preference-optimization recipes on top of the
same autograd engine.

| Recipe | Building blocks | Demo output |
| --- | --- | --- |
| Pretraining | `TextDataset` + `cross_entropy` | Tiny GPT (see above) |
| SFT / loss masking | `Dataset`, `Batch.weights`, `cross_entropy_weighted`, `SftDataset` | prompt masked, losses fall to ~0.002 |
| LoRA | `LoraLinear` (frozen base, rank-4 adapters) | 54% → 100% on the new task, base weights unchanged |
| DPO | `sequence_log_prob`, `log_sigmoid`, `dpo_loss` | margin −1.0 → +9.7, chosen prob 0.99 |
| GRPO | `grpo_loss` (group-normalized advantage) | P(target arm) 0.15 → 0.998 |

Loss masking is a weighted cross-entropy: a weight of `0.0` removes a position
from both the loss and its gradient, and the loss is normalized by the weight
sum. `batch.weights` carries the mask through the trainer, so SFT and
pretraining share one training loop.

```rust
use mini_llm_data::{Tokenizer, SftDataset};
use mini_llm_model::{ModelConfig, TinyGpt};
use mini_llm_nn::Rng;
use mini_llm_train::{TrainConfig, Trainer};

let tokenizer = Tokenizer::from(CharTokenizer::from_text(corpus)); // or a BpeTokenizer
let (tokens, weights) = tokenizer.encode_supervised(prompt, response)?;
let dataset = SftDataset::new(tokens, weights, block_size)?;
let mut trainer = Trainer::new(model, dataset, TrainConfig::default());
trainer.train(400, |_| {})?;
```

`Tokenizer::encode_supervised` works for both vocabularies, so SFT can run with a
BPE checkpoint; `cargo run -p mini-llm-cli -- sft --bpe` exercises that path.

SFT can train on instruction data instead of the built-in dialogue:

```bash
cargo run -p mini-llm-cli -- sft 200 --jsonl examples/instructions.jsonl
```

Each line is a flat `{"prompt": "...", "response": "..."}` object (comments and
blank lines are skipped, unknown string fields are ignored). The parser is in
`mini-llm-data` and has no JSON dependency; malformed lines fail with the line
number.

`LoraLinear` starts as the identity update (`B = 0`) and reports only `A` and
`B` from `parameters()`, so an optimizer that receives `model.parameters()`
leaves the base weights untouched — the LoRA demo asserts this explicitly.

The same adapters work on Tiny GPT:

```bash
# fine-tune adapters on top of a frozen checkpoint (only A/B are trainable)
cargo run -p mini-llm-cli -- lora-train 100 --corpus datasets/tinyshakespeare.txt \
  --lora-rank 4 --lr 0.01 --output checkpoints/tiny-gpt.lora.safetensors

# sample with the adapters applied; base weights stay in the checkpoint
# (rank and scale are read from the adapter file)
cargo run -p mini-llm-cli -- generate "The " 12 0.7 --seed 7 \
  --lora checkpoints/tiny-gpt.lora.safetensors

# or fold the adapter into a single full-weight checkpoint
cargo run -p mini-llm-cli -- lora-merge --lora checkpoints/tiny-gpt.lora.safetensors \
  --output checkpoints/tiny-gpt-merged.bin
```

`TinyGpt::with_lora` wraps the attention Q/V projections and the FFN projections
(gate/up/down, up/down for the ReLU MLP, or each MoE expert), so 10 adapters per
layer in the default model and 12 more per MoE layer. `parameters()` then returns
only the adapters (the base stays frozen), and the adapters are written as a small
SafeTensors file instead of the full checkpoint; `lora-train --f16` stores the
adapters as half precision (about half the bytes, loaded back as f32).
`lora-merge` folds them back into a native checkpoint, and native checkpoints
intentionally reject unmerged LoRA models so the two formats cannot be confused.
Both servers accept `--lora PATH` to serve a checkpoint with adapters applied.

## Candle / CUDA training

`mini-llm-candle` re-expresses the same `TinyGpt` with candle tensors, so the
weights of a native checkpoint can be trained on a GPU. It is the accelerated
sibling, not a replacement: the CPU stack stays the reference, and parity tests
compare logits, gradients and the checkpoint round trip.

```bash
# CPU device with candle kernels — works without CUDA, useful as a smoke test
cargo run -p mini-llm-cli --features candle -- train 200 --device candle
cargo run -p mini-llm-cli --features candle -- train 50 --device candle --resume
cargo run -p mini-llm-cli --features candle -- generate "The" 20 0.3 --device candle

# NVIDIA GPU; requires CUDA Toolkit 12.x (nvcc) and the `cuda` feature
cargo run -p mini-llm-cli --features cuda -- train 200 --device cuda
```

Supported: RMSNorm or LayerNorm, RoPE or learned positions, SwiGLU or ReLU,
MHA or GQA, residual dropout, AdamW with warmup+cosine and global gradient-norm
clipping (1.0, matching the CPU default), f32/f16 checkpoints, KV-cached
generation with top-k/top-p/repetition penalty/stop/chat and batch prompts,
`eval --device`, early stopping, gradient accumulation, SFT with loss masking
(`sft --device candle`), MoE (`--experts N`, dense-equivalent top-k), and LoRA
(`lora-train --device candle`: Q/V + FFN adapters, merged into a native
checkpoint), `serve --device candle|cuda` for the blocking CLI server, and real
DPO/GRPO over `TinyGpt` (`dpo`/`grpo --device candle`) instead of the CPU
single-layer toy policies. Checkpoints use the same `.bin` format: the candle path
writes trained weights back through the CPU model before saving, and also writes
the Adam moments, step and RNG state. `train --resume` therefore works in both
directions — CPU continues a candle run, and `--device candle --resume` continues
a CPU run. `generate`, `eval` and the servers read candle checkpoints unchanged.

Tests: `cargo test -p mini-llm-candle` covers forward parity, per-parameter
gradient parity, greedy generation parity, optimizer-state checkpoint round trip
and a loss-decreasing training step. CI builds the crate on the CPU device; the
CUDA device needs a machine with the toolkit installed. Step-by-step setup,
validation commands and troubleshooting live in
[docs/CUDA_TRAINING.md](docs/CUDA_TRAINING.md).

## Observability and backends

`mini-llm-trace` defines a small event protocol; `Trainer::train_observed` emits
`RunStarted`, one `Step` per update, and `RunCompleted` (or `RunFailed`) to any
`EventSink`. `JsonlSink` writes one JSON object per line, which is enough for a
UI to tail:

```json
{"run":"run-1795482837097","event":"step","step":1,"loss":4.017231,"elapsed_ms":3.620,"t_ms":4.038}
```

`TinyGpt::forward_traced` returns the logits plus one `AttentionRecord` per
layer and head, so attention maps can be captured after training:

```rust
let (logits, records) = model.forward_traced(&tokens, 1)?;
for record in &records {
    // record.layer, record.head, record.weights.shape() == [seq, seq]
}
```

The `trace` command trains for 30 steps, captures 8 attention matrices and the
logits of one batch, saves a checkpoint, and writes everything to
`traces/<run_id>.jsonl`:

```text
model: 19464 params | 30 steps | sink: traces/run-1795482837097.jsonl
captured 8 attention matrices (seq 16) and logits 16x31
layer 0 head 0: mean max attention 0.424
wrote 42 events to traces/run-1795482837097.jsonl
```

For acceleration, `mini-llm-backend` defines a `Backend` seam. `CpuBackend`
always works; `CandleBackend` is behind a feature flag and is compared against the
reference kernels by `tests/parity.rs`. The trait covers matrix multiplication,
row-wise softmax and RMS normalization; backends that do not override a kernel
fall back to the CPU implementation.

```bash
cargo test -p mini-llm-backend               # CPU reference checks
cargo test -p mini-llm-backend --features candle   # CPU vs Candle (tolerance 1e-4)
```

The parity suite currently compares the in-repo CPU kernels with Candle's CPU
device; `Device::Cuda` can be passed to `CandleBackend::new` where a GPU is
available. Candle 0.11 keeps softmax in `candle-nn`, so the backend composes it
from `max_keepdim` / `exp` / `sum_keepdim` rather than pulling in that crate.

Autograd ops can be routed through a backend for a scoped region:

```rust
use std::sync::Arc;
use mini_llm_autograd::backend::with_backend;
use mini_llm_backend::CandleBackend;

let logits = with_backend(Arc::new(CandleBackend::cpu()), || {
    model.forward(&tokens, 1)
})?;
```

The selection is thread-local and restored when the closure returns (even on
panic), and the default remains the CPU reference. Both the forward pass and the
`matmul` backward closures call through the backend, so wrapping a whole
`forward + backward` step accelerates both directions; softmax is forward-only.

From the CLI, build once with the feature and pass the flag:

```bash
cargo run --features candle -p mini-llm-cli -- train 200 --backend candle
cargo run --features candle -p mini-llm-cli -- generate "the " 64 --backend candle
```

Without the feature, `--backend candle` exits with a message telling you to
rebuild; `--backend cpu` (the default) always works. Candle on the CPU device is
a correctness/smoke path (it hops through a host copy per kernel); the speedup
comes from `CandleBackend::new(Device::Cuda)` where a GPU is available.

## Performance notes

`cargo run --release -p mini-llm-cli -- bench` prints the numbers this project is
optimized against. Timings are the best of three rounds of ten iterations, which
removes most of the background-load noise on a laptop:

```text
matmul  64x64 x64 :     0.02 ms  27754.8 MFLOP/s
matmul 128x128x128:     0.21 ms  19795.7 MFLOP/s
matmul 256x256x256:     0.36 ms  92943.4 MFLOP/s
forward (hidden  32, block 16, batch 4):     2.03 ms   1.6 MB alloc
forward (hidden 128, block 32, batch 4):    16.14 ms  10.0 MB alloc
forward (hidden 256, block 32, batch 4):    32.29 ms  18.1 MB alloc
forward (hidden 512, block 32, batch 4):    71.48 ms  35.0 MB alloc
train step (hidden  32, block 16, batch 2):  2.84 ms   2.0 MB alloc
train step (hidden 128, block 32, batch 2): 26.00 ms  16.6 MB alloc
train step (hidden 256, block 32, batch 2): 80.23 ms  41.9 MB alloc
generate 32 tokens (KV cache):                5.27 ms
clone 1024x1024 (4 MB shared buffer):        0.087 us
```

Even with best-of-three, values still move with background load: `matmul 256³`
has measured 0.36–0.45 ms and the 512-wide forward 53–72 ms on the same machine.
Compare a change against the previous run on the same machine rather than across
machines.

Design choices behind those numbers:

- **Large matmuls run row-parallel on a rayon pool.** Products above ~1M
  multiply-adds are split into row chunks that rayon schedules on a persistent
  worker pool, so a matmul pays no thread-spawn cost. The chunk count is four per
  thread and the thread count is capped by `work / 2M`, so medium matrices do not
  oversubscribe. Each output element keeps its original accumulation order, so
  results are bit-identical to the sequential kernel (covered by a test) and
  training stays reproducible. Below the threshold everything stays on the
  calling thread. Four-row register blocking means each row of `right` is loaded
  once and reused four times. An eight-row variant was tried and rejected: the
  extra accumulators spill and it showed no consistent gain.
- **Tensor buffers are `Arc<Vec<f32>>`.** Cloning a tensor is a refcount bump
  (~0.08 µs for 4 MB) instead of a copy. The autograd engine clones node values
  on every op, so this turns an O(size) cost into O(1).
- **KV cache appends in place.** `Tensor::append_row` grows the shared buffer with
  `Arc::make_mut`, so a decode step costs O(1) amortized instead of copying the
  whole cache. The GQA path also appends one row per key/value head and shares it
  across its query heads; previously it appended once per query head, doubling
  the cache and the attention work.
- **The causal mask is cached per `(batch, seq)`.** Training reuses the same
  shape every step, so the `[N, N]` mask is built once instead of per forward.
- **Optimizers update parameters in place.** `Trainer::step` drops the graph
  after `backward()` (that graph is what keeps parameter buffers shared), then
  `AdamW`/`Sgd` call `TensorValue::update_value`, which mutates the buffer via
  `Arc::make_mut`. The allocation counter in `bench` shows the effect
  (18.7 → 16.7 MB per step at hidden 128); wall-clock time at this scale is
  compute-bound, so the gain is not visible there.
- **f16 storage prototype.** `F16Matrix` keeps weights as half-precision and
  accumulates in f32; the bench reports `f16 matmul 256³` with a max absolute
  error around 5e-4. On this CPU the scalar dequantization makes it slower than
  the parallel f32 kernel (about 9–17 vs 35–68 GFLOP/s), so the model does not use
  it; only the checkpoint writer stores f16. A real speedup needs F16C /
  AVX512-FP16 conversion or device kernels.
- **matmul keeps i-k-j ordering.** A transposed dot-product variant was measured
  ~4× slower (3.7 vs 15.8 GFLOP/s) at these sizes because the inner loop stops
  vectorizing, so it is deliberately not used. The comment in
  `crates/mini-llm-tensor/src/matrix.rs` records the experiment.
- **`Trainer` caches parameter handles.** Collecting parameters walks the graph;
  doing it once at construction removes a per-step allocation.
- **Softmax reuses one scratch row** instead of allocating a `Vec` per row.
- Scaling the benchmark to hidden 256/512 shows allocation stays proportional to
  activations (35.5 MB for a 512-wide forward) while time grows faster
  (187 ms), i.e. the model is compute-bound rather than allocator-bound. That is
  why a per-step workspace buffer is not implemented yet: it would trim a
  minority of the allocation volume without changing the runtime. The numbers
  above are the baseline to revisit when a real model size is in play.
- The tiny demo model is dominated by per-op overhead and graph bookkeeping, not
  floating-point work, so micro-optimizing kernels further has diminishing
  returns until the model grows.

## Web site (Astro)

`web/` contains a static Astro site whose goal is to make the concepts behind the
code easier to grasp:

- `/learn` — twelve interactive lessons: tensor shape and strides, softmax,
  attention, causal masking, the KV cache, RoPE, normalization, SwiGLU, MoE
  routing, sampling, one optimizer step, and autograd
- `/studio` — the Research Studio: load a JSONL trace and inspect the loss curve,
  every attention head and the final logits
- `/docs` — the Markdown files in `docs/`, rendered with LaTeX support
- `/docs` is also a searchable **knowledge map**: four knowledge tracks
  (implementation, cognition, planning/learning, agents) plus project design,
  numbered parts, per-document reading time, extracted knowledge points, and
  prev/next navigation

The site is a presentation layer only; it does not train or run the model. The
`docs/*.md` files remain the single source of truth: `web/scripts/sync-docs.mjs`
discovers them, adds the frontmatter (including series position and reading
time), strips the duplicated H1, and normalizes the escaped LaTeX dialect used in
those documents. New documents appear automatically.

The Research Studio is a React island (`client:load`) that consumes the trace
protocol. It ships with `web/src/data/sample-trace.json` (produced by
`cargo run -p mini-llm-cli -- trace`; `pnpm build` re-bundles the newest
`traces/*.jsonl` and silently keeps the committed sample when there is none) and
accepts any `.jsonl` written by the same command via the file picker.

For a run that is still training, `cargo run -p mini-llm-cli -- watch-trace`
tails the newest trace and exposes it as `GET /trace` (`text/event-stream`,
CORS-open, default `127.0.0.1:8090`). Click “连接实时” on `/studio`, or open
`/studio?live=http://127.0.0.1:8090/trace`; the loss curve, attention chips and
logits refresh as the JSONL grows.

Requirements: Node.js 22+ and pnpm.

```bash
cd web
pnpm install
pnpm dev      # http://localhost:4321
pnpm build    # static output in web/dist
```

### Deploying to Netlify

The repository ships a
[`netlify.toml`](netlify.toml) that points Netlify at the
`web/` base directory, runs `pnpm run build`, and publishes `web/dist` with
`NODE_VERSION=22`. Netlify's file configuration overrides the UI build settings,
so connect the repository and leave the build fields empty (or set Base directory
to `web`), then trigger a deploy.

For a one-off deploy without Git integration:

```bash
cd web
pnpm build
npx netlify deploy --prod --dir=dist
```

Or drag the generated `web/dist` folder onto <https://app.netlify.com/drop>.
`SITE_URL` is optional on Netlify: the build reads Netlify's own `URL` variable
for canonical and Open Graph tags.

## Workspace

```text
mini-llm/
├── Cargo.toml
├── docs/                  # design docs (PRD, architecture, roadmap, engines)
├── crates/
│   ├── mini-llm-tensor/   # CPU tensor: error, broadcast, tensor, matrix kernels
│   ├── mini-llm-random/   # deterministic RNG and initialization sampling
│   ├── mini-llm-autograd/ # graph, value and ops (arith / activation / shape)
│   ├── mini-llm-nn/       # one file per layer + module trait + optimizers
│   ├── mini-llm-data/     # char/BPE tokenizers and batch sampling
│   ├── mini-llm-model/    # config, attention, blocks, Tiny GPT
│   ├── mini-llm-train/    # training loop and checkpoints
│   ├── mini-llm-trace/    # event protocol, JSONL sink, tensor records
│   ├── mini-llm-backend/  # Backend seam + optional Candle backend
│   ├── mini-llm-candle/   # candle TinyGpt training path + native checkpoint bridge
│   ├── mini-llm-server/   # axum/tokio worker pool, SSE, hot reload
│   └── mini-llm-cli/      # dispatch in main.rs + one module per command
└── web/                  # Astro concept site and rendered docs
```

Dependencies point upwards only: `cli -> train -> model -> nn -> autograd -> tensor`,
while `data` depends on `random` (not on `nn`), and `random` only needs `tensor`.
`trace` is dependency-free, `train` emits events into it, `backend` is a
standalone parity seam, and `server` is a binary-only HTTP adapter over
`model` / `train` / `data` / `nn`. Every library crate's `lib.rs` is limited to
module declarations and re-exports.

## Compute backends

> The former parallel `DeviceTensor` training stack has been retired. The
> educational `Tensor -> TensorValue -> TinyGpt -> Trainer` path stays the
> reference. Candle now has two roles: a per-kernel seam (`--backend candle`)
> and an optional full training path (`--device candle|cuda`).

- `cpu-edu`: first-principles CPU implementation for learning and correctness.
- `candle` (feature-gated): the accelerated seam in `mini-llm-backend`; parity
  with the reference kernel is checked in `crates/mini-llm-backend/tests/parity.rs`.
- `candle-train` (`mini-llm-candle`, feature `candle`): a candle re-expression of
  TinyGpt with candle autograd, sharing tokenizer, data, CLI and native
  checkpoints with the CPU path; parity is checked in `crates/mini-llm-candle`.
- The former device-resident stack (`DeviceTensor`, `DeviceValue`, `DeviceAdamW`,
  `device-train` and its examples) has been removed. `mini-llm-backend` now
  contains only the Candle seam in `lib.rs`, and the CLI has no `device-train`
  command.

## Continuous integration

`.github/workflows/ci.yml` runs these jobs on every push and pull request:

- **fmt / clippy / test**: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`;
- **candle backend parity**: `cargo test -p mini-llm-backend --features candle`;
- **MSRV 1.85**: `cargo check --workspace --all-targets`;
- **feature combinations**: `cargo hack check --workspace --feature-powerset --exclude-features cuda`;
- **dependency policy**: `cargo deny check` and `cargo audit`;
- **benchmark compile gate**: `cargo bench -p mini-llm-tensor --bench kernels --no-run`;
- **docs site**: `pnpm install --frozen-lockfile && pnpm run build`.

The same commands can be run locally; `cargo test --workspace` is the quickest
gate before committing.

## Non-goals for v0.1

- Training frontier-scale models
- Replacing PyTorch, Candle, Burn, or llama.cpp
- Production distributed training
- A complete multimodal stack
- Agent frameworks, tool calling, planning, or memory systems
- Embodied AI, robotics, VLA, or world-model engines
- Claiming that next-token prediction alone proves a model has a grounded world model

## License

Apache-2.0. See `LICENSE`.
