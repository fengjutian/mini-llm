//! Tiny GPT training with configurable shape, schedule, clipping, validation,
//! best-checkpoint tracking and exact resumption.
//!
//! Model dimensions come from flags (`--hidden`, `--layers`, `--heads`,
//! `--kv-heads`, `--block`), data from `--corpus` (file, directory or several
//! paths), and training from `--seed`, `--dropout`, `--accum`, `--early-stop`.

use std::time::Instant;

use mini_llm_data::{BpeTokenizer, CharTokenizer, TextDataset, Tokenizer};
use mini_llm_model::{ModelConfig, TinyGpt};
use mini_llm_nn::Rng;
use mini_llm_train::{
    load_training_checkpoint, save_training_checkpoint, save_training_checkpoint_f16,
    EarlyStopping, LrSchedule, TrainConfig, Trainer,
};

use super::{corpus_text, parse_accumulation, parse_early_stop, CHECKPOINT_PATH};

const BATCH_SIZE: usize = 2;
const DEFAULT_STEPS: usize = 800;
pub(crate) const WARMUP_STEPS: usize = 40;
const GRAD_CLIP: f32 = 1.0;
pub(crate) const VALIDATION_FRACTION: f32 = 0.1;
/// Batches per validation call. The periodic check, the early-stop decision and
/// the final report all use this count: with two different counts a noisier
/// estimate can look "better", and the last (worse) weights then overwrite the
/// best checkpoint. 20 batches of 2 windows is ~2.5k characters, which costs
/// well under 1% of wall time and matches what `eval` uses by default.
const VALIDATION_BATCHES: usize = 20;

/// Model dimensions and seed, all overridable from the command line.
pub(crate) struct ModelShape {
    pub(crate) hidden: usize,
    pub(crate) layers: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) block: usize,
    pub(crate) experts: usize,
    pub(crate) seed: u64,
}

pub fn run(arguments: &[String]) {
    if let Some(device) = super::device_arg(arguments) {
        super::candle_train(arguments, &device);
        return;
    }
    let shape = parse_shape(arguments);
    let resume = arguments.iter().any(|argument| argument == "--resume");
    let use_bpe = arguments.iter().any(|argument| argument == "--bpe");
    let f16 = arguments.iter().any(|argument| argument == "--f16");
    let vocab_size = parse_vocab_size(arguments);
    let dropout = parse_dropout(arguments);
    let accumulation = parse_accumulation(arguments);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(3e-3);
    let batch = parse_usize(arguments, "--batch")
        .unwrap_or(BATCH_SIZE)
        .max(1);
    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_STEPS);
    let output = super::value(arguments, "--output").unwrap_or_else(|| CHECKPOINT_PATH.to_string());

    let (text, corpus_label) = corpus_text(arguments);

    let resumed = if resume {
        match load_training_checkpoint(&output) {
            Ok((model, tokenizer, state)) => {
                println!("  resumed {output} at step {}", state.step);
                Some((model, tokenizer, state))
            }
            Err(error) => {
                println!("  cannot resume ({error}); starting a fresh run");
                None
            }
        }
    } else {
        None
    };

    let (tokenizer, model, restored_state) = match resumed {
        Some((model, tokenizer, state)) => (tokenizer, model, Some(state)),
        None => {
            let tokenizer: Tokenizer = if use_bpe {
                Tokenizer::from(BpeTokenizer::train(&text, vocab_size))
            } else {
                Tokenizer::from(CharTokenizer::from_text(&text))
            };
            let model = build_model(tokenizer.vocab_size(), dropout, &shape);
            (tokenizer, model, None)
        }
    };
    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(error) => {
            eprintln!("the checkpoint vocabulary cannot encode `{corpus_label}`: {error}");
            eprintln!("start a fresh run (without --resume) or pass a compatible --corpus");
            std::process::exit(2);
        }
    };
    let block = model.config().max_seq_len;
    let minimum = 2 * (block + 1);
    if tokens.len() < minimum {
        eprintln!("`{corpus_label}` is too short: need at least {minimum} tokens");
        std::process::exit(2);
    }

    let (train_tokens, validation_tokens) = split_tokens(&tokens, VALIDATION_FRACTION, block);
    let train_dataset = TextDataset::new(train_tokens, block).expect("train dataset");
    let validation_dataset =
        TextDataset::new(validation_tokens, block).expect("validation dataset");

    print_model_summary(
        &model,
        &tokenizer,
        &text,
        &corpus_label,
        tokens.len(),
        steps,
        batch,
    );

    let config = TrainConfig {
        steps,
        batch_size: batch,
        learning_rate,
        weight_decay: 0.01,
        seed: shape.seed,
    };
    let mut trainer = Trainer::new(model, train_dataset, config)
        .with_schedule(LrSchedule::WarmupCosine {
            warmup_steps: WARMUP_STEPS,
            min_ratio: 0.1,
        })
        .with_grad_clip(GRAD_CLIP)
        .with_accumulation_steps(accumulation);
    println!(
        "  effective batch: {} windows ({} x {})",
        batch * accumulation,
        BATCH_SIZE,
        accumulation
    );

    if let Some(state) = restored_state {
        trainer
            .restore_state(&state)
            .expect("restore training state");
        println!(
            "  resumed from step {} (optimizer step {})",
            state.step, state.optimizer_step
        );
    }

    let mut last_loss = f32::NAN;
    let early_stop = parse_early_stop(arguments);
    let mut stopper = EarlyStopping::new(early_stop);
    let mut best_validation = f32::INFINITY;
    let mut best_step = 0usize;

    for step in 1..=steps {
        let started = Instant::now();
        last_loss = trainer.step().expect("training step");
        if step == 1 || step % 10 == 0 {
            println!(
                "  step {:>4}  loss {:>7.4}  lr {:>8.6}  |g| {:>6.3}  {:>6.1} ms/step",
                step,
                last_loss,
                trainer.learning_rate(),
                trainer.last_grad_norm(),
                started.elapsed().as_secs_f32() * 1_000.0
            );
        }
        if step % 50 == 0 {
            let validation = trainer
                .evaluate_on(&validation_dataset, VALIDATION_BATCHES)
                .expect("validation");
            println!("    validation loss after step {step}: {validation:.4}");

            if stopper.observe(validation) {
                best_validation = validation;
                best_step = step;
                save_state(&output, trainer.model(), &tokenizer, &trainer.state(), f16);
                if early_stop > 0 {
                    println!("    new best validation loss; checkpoint updated");
                }
            } else if stopper.should_stop() {
                println!(
                    "    early stopping after {} evaluations without improvement",
                    early_stop
                );
                break;
            }
        }
    }
    let validation = trainer
        .evaluate_on(&validation_dataset, VALIDATION_BATCHES)
        .expect("validation");
    println!("  final sampled loss: {last_loss:.4}");
    println!("  final validation loss: {validation:.4}");
    if early_stop > 0 {
        println!(
            "  best validation loss: {best_validation:.4} at step {best_step} (patience {early_stop})"
        );
    }

    print_sample(trainer.model(), &tokenizer, &text);
    if early_stop == 0 || validation < best_validation {
        persist(&output, trainer.model(), &tokenizer, &trainer.state(), f16);
    } else {
        println!();
        println!("best checkpoint kept: step {best_step}, validation {best_validation:.4}");
    }
}

pub(crate) fn split_tokens(
    tokens: &[usize],
    fraction: f32,
    block: usize,
) -> (Vec<usize>, Vec<usize>) {
    let split = ((tokens.len() as f32) * (1.0 - fraction)) as usize;
    let split = split.clamp(block + 1, tokens.len().saturating_sub(block + 1));
    (tokens[..split].to_vec(), tokens[split..].to_vec())
}

/// Reads a `--name N` / `--name=N` integer flag.
fn parse_usize(arguments: &[String], name: &str) -> Option<usize> {
    let prefix = format!("{name}=");
    for (index, argument) in arguments.iter().enumerate() {
        if argument == name {
            return arguments.get(index + 1).and_then(|next| next.parse().ok());
        }
        if let Some(rest) = argument.strip_prefix(&prefix) {
            return rest.parse().ok();
        }
    }
    None
}

/// Reads a `--name N` / `--name=N` integer flag as `u64`.
fn parse_u64(arguments: &[String], name: &str) -> Option<u64> {
    parse_usize(arguments, name).map(|value| value as u64)
}

pub(crate) fn parse_shape(arguments: &[String]) -> ModelShape {
    ModelShape {
        hidden: parse_usize(arguments, "--hidden").unwrap_or(32),
        layers: parse_usize(arguments, "--layers").unwrap_or(2),
        heads: parse_usize(arguments, "--heads").unwrap_or(4),
        kv_heads: parse_usize(arguments, "--kv-heads").unwrap_or(2),
        block: parse_usize(arguments, "--block").unwrap_or(48),
        experts: parse_usize(arguments, "--experts").unwrap_or(1).max(1),
        seed: parse_u64(arguments, "--seed").unwrap_or(7),
    }
}

/// Reads `--dropout P`; defaults to 0.0 (disabled).
pub(crate) fn parse_dropout(arguments: &[String]) -> f32 {
    let mut value: Option<f32> = None;
    for (index, argument) in arguments.iter().enumerate() {
        if argument == "--dropout" {
            value = arguments.get(index + 1).and_then(|next| next.parse().ok());
        } else if let Some(rest) = argument.strip_prefix("--dropout=") {
            value = rest.parse().ok();
        }
    }
    value.unwrap_or(0.0).clamp(0.0, 1.0)
}

/// Reads `--vocab N` for BPE training; defaults to 512 tokens.
pub(crate) fn parse_vocab_size(arguments: &[String]) -> usize {
    let mut value = None;
    for (index, argument) in arguments.iter().enumerate() {
        if argument == "--vocab" {
            value = arguments.get(index + 1).and_then(|next| next.parse().ok());
        } else if let Some(rest) = argument.strip_prefix("--vocab=") {
            value = rest.parse().ok();
        }
    }
    value.unwrap_or(512).max(257)
}

pub(crate) fn build_model(vocab_size: usize, dropout: f32, shape: &ModelShape) -> TinyGpt {
    let mut config = ModelConfig::modern(vocab_size);
    config.dropout = dropout;
    config.hidden_size = shape.hidden;
    config.num_layers = shape.layers;
    config.num_heads = shape.heads;
    config.num_kv_heads = shape.kv_heads;
    config.max_seq_len = shape.block;
    config.num_experts = shape.experts;
    let mut rng = Rng::new(shape.seed);
    TinyGpt::new(config, &mut rng).unwrap_or_else(|error| {
        eprintln!("invalid model shape: {error}");
        std::process::exit(2);
    })
}

fn print_model_summary(
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    text: &str,
    corpus_label: &str,
    tokens: usize,
    steps: usize,
    batch: usize,
) {
    let config = model.config();
    let tokenizer_kind = if tokenizer.as_bpe().is_some() {
        "byte-level BPE"
    } else {
        "character"
    };
    println!("Tiny GPT, {tokenizer_kind} level (modern stack)");
    println!(
        "  corpus: {corpus_label} ({} chars), vocab {}, {} training windows ({} held out)",
        text.chars().count(),
        tokenizer.vocab_size(),
        tokens.saturating_sub(config.max_seq_len),
        (tokens as f32 * VALIDATION_FRACTION) as usize
    );
    println!(
        "  model: {} params | layers={} hidden={} heads={} kv_heads={} block={}",
        model.num_parameters(),
        config.num_layers,
        config.hidden_size,
        config.num_heads,
        config.num_kv_heads,
        config.max_seq_len
    );
    println!(
        "  architecture: norm={:?} position={:?} ffn={:?} experts={}",
        config.norm, config.position, config.feed_forward, config.num_experts
    );
    println!(
        "  optimizer: AdamW | batch={batch} | steps={steps} | warmup={WARMUP_STEPS} | clip={GRAD_CLIP} | dropout={:.2}",
        config.dropout
    );
    println!();
}

fn print_sample(model: &TinyGpt, tokenizer: &Tokenizer, text: &str) {
    // Use the corpus prefix so the prompt is always in the vocabulary.
    let prompt_text: String = text.chars().take(24).collect();
    let prompt = match tokenizer.encode(&prompt_text) {
        Ok(prompt) if !prompt.is_empty() => prompt,
        _ => vec![0],
    };
    let mut sampler = Rng::new(99);
    let generated = model
        .generate(&prompt, 14, 0.3, &mut sampler)
        .expect("generate");
    println!();
    println!("--- sample (KV-cached, within the trained context) ---");
    println!("{}", tokenizer.decode(&generated).expect("decode"));
}

fn persist(
    path: &str,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    state: &mini_llm_train::TrainingState,
    f16: bool,
) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent).ok();
    }
    save_state(path, model, tokenizer, state, f16);
    println!();
    println!("checkpoint saved to {path}");
}

/// Saves with f32 or f16 parameter storage.
fn save_state(
    path: &str,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    state: &mini_llm_train::TrainingState,
    f16: bool,
) {
    let result = if f16 {
        save_training_checkpoint_f16(path, model, tokenizer, state)
    } else {
        save_training_checkpoint(path, model, tokenizer, state)
    };
    result.expect("save checkpoint");
}

fn parse_f32(arguments: &[String], name: &str) -> Option<f32> {
    let prefix = format!("{name}=");
    for (index, argument) in arguments.iter().enumerate() {
        if argument == name {
            return arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok());
        }
        if let Some(rest) = argument.strip_prefix(&prefix) {
            return rest.parse().ok();
        }
    }
    None
}
