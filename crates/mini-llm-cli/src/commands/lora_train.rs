//! Fine-tunes LoRA adapters on a frozen Tiny GPT checkpoint.
//!
//! Only the attention Q/V adapters are trainable; the base weights are loaded
//! from `--checkpoint` and never updated. The adapters are written to
//! `--output` (SafeTensors) instead of a native checkpoint.

use mini_llm_data::TextDataset;
use mini_llm_nn::Rng;
use mini_llm_train::{save_lora_adapters, save_lora_adapters_f16, TrainConfig, Trainer};

use super::{checkpoint_path, corpus_text};

pub fn run(arguments: &[String]) {
    if let Some(device) = super::device_arg(arguments) {
        super::candle_lora_train(arguments, &device);
        return;
    }
    let steps = arguments
        .first()
        .and_then(|value| value.parse().ok())
        .unwrap_or(200usize);
    let checkpoint = checkpoint_path(arguments);
    let rank = parse_usize(arguments, "--lora-rank").unwrap_or(8).max(1);
    let alpha = parse_f32(arguments, "--lora-alpha").unwrap_or(rank as f32);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(0.01);
    let block = parse_usize(arguments, "--block").unwrap_or(32).max(2);
    let batch = parse_usize(arguments, "--batch").unwrap_or(4).max(1);
    let seed = parse_usize(arguments, "--seed").unwrap_or(7) as u64;
    let f16 = arguments.iter().any(|argument| argument == "--f16");
    let output = super::value(arguments, "--output")
        .unwrap_or_else(|| "checkpoints/tiny-gpt.lora.safetensors".into());

    let (model, tokenizer) = match mini_llm_train::load_checkpoint(&checkpoint) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("cannot load {checkpoint}: {error}");
            eprintln!("run `cargo run -p mini-llm-cli -- train` first");
            std::process::exit(1);
        }
    };
    let mut rng = Rng::new(seed);
    let model = match model.with_lora(rank, alpha, &mut rng) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("cannot add LoRA adapters: {error}");
            std::process::exit(1);
        }
    };
    if model.config().vocab_size != tokenizer.vocab_size() {
        eprintln!("checkpoint vocabulary mismatch");
        std::process::exit(1);
    }

    let (text, label) = corpus_text(arguments);
    // Drop characters the checkpoint tokenizer never saw.
    let text: String = match tokenizer.as_char() {
        Some(char_tokenizer) => text
            .chars()
            .filter(|character| char_tokenizer.characters().contains(character))
            .collect(),
        None => text,
    };
    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(error) => {
            eprintln!("cannot encode {label}: {error}");
            std::process::exit(1);
        }
    };
    if tokens.len() <= block {
        eprintln!("{label} is too short: need at least {} tokens", block + 1);
        std::process::exit(1);
    }
    let dataset = TextDataset::new(tokens, block).expect("LoRA dataset");
    println!(
        "LoRA rank {rank}, alpha {alpha}: {} trainable adapter tensors over {label}",
        model.parameters().len()
    );

    let config = TrainConfig {
        steps,
        batch_size: batch,
        learning_rate,
        weight_decay: 0.0,
        seed,
    };
    let mut trainer = Trainer::new(model, dataset, config);
    let mut last = 0.0f32;
    for step in 1..=steps {
        last = match trainer.step() {
            Ok(loss) => loss,
            Err(error) => {
                eprintln!("training step failed: {error}");
                std::process::exit(1);
            }
        };
        if step == 1 || step % 25 == 0 {
            println!("  step {step:>4}  loss {last:.4}");
        }
    }
    let saved = if f16 {
        save_lora_adapters_f16(&output, trainer.model())
    } else {
        save_lora_adapters(&output, trainer.model())
    };
    if let Err(error) = saved {
        eprintln!("cannot write {output}: {error}");
        std::process::exit(1);
    }
    println!("saved LoRA adapters -> {output} (final loss {last:.4})");
}

fn parse_usize(arguments: &[String], name: &str) -> Option<usize> {
    super::value(arguments, name).and_then(|value| value.parse().ok())
}

fn parse_f32(arguments: &[String], name: &str) -> Option<f32> {
    super::value(arguments, name).and_then(|value| value.parse().ok())
}
