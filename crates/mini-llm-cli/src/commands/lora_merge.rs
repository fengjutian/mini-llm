//! Merges LoRA adapters into a native (full-weight) checkpoint.
//!
//! `W' = W + (alpha / rank) * A B` is folded into the attention Q/V weights,
//! then the model is written as a normal checkpoint, so no adapter file is
//! needed at inference time.

use std::path::PathBuf;

use mini_llm_nn::Rng;

use super::{checkpoint_path, value};

pub fn run(arguments: &[String]) {
    let checkpoint = checkpoint_path(arguments);
    let Some(lora) = value(arguments, "--lora").map(PathBuf::from) else {
        eprintln!("usage: lora-merge --lora PATH [--checkpoint BASE] [--output PATH]");
        std::process::exit(2);
    };
    let metadata = mini_llm_train::read_lora_metadata(&lora).ok();
    let rank = value(arguments, "--lora-rank")
        .and_then(|entry| entry.parse().ok())
        .or_else(|| metadata.map(|(rank, _)| rank))
        .unwrap_or(8usize)
        .max(1);
    let alpha = value(arguments, "--lora-alpha")
        .and_then(|entry| entry.parse().ok())
        .or_else(|| metadata.map(|(_, scale)| scale * rank as f32))
        .unwrap_or(rank as f32);
    let output = value(arguments, "--output")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("checkpoints/tiny-gpt-merged.bin"));

    let (model, tokenizer) = match mini_llm_train::load_checkpoint(&checkpoint) {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("cannot load {checkpoint}: {error}");
            std::process::exit(1);
        }
    };
    let mut rng = Rng::new(7);
    let model = match model.with_lora(rank, alpha, &mut rng) {
        Ok(model) => model,
        Err(error) => {
            eprintln!("cannot add LoRA adapters: {error}");
            std::process::exit(1);
        }
    };
    if let Err(error) = mini_llm_train::load_lora_adapters(&lora, &model) {
        eprintln!("cannot load adapters {}: {error}", lora.display());
        std::process::exit(1);
    }
    let model = match model.merged() {
        Ok(model) => model,
        Err(error) => {
            eprintln!("cannot merge adapters: {error}");
            std::process::exit(1);
        }
    };
    if let Some(parent) = output.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!("cannot create {}: {error}", parent.display());
            std::process::exit(1);
        }
    }
    if let Err(error) = mini_llm_train::save_checkpoint(&output, &model, &tokenizer) {
        eprintln!("cannot write {}: {error}", output.display());
        std::process::exit(1);
    }
    println!(
        "merged {} + {} (rank {rank}) -> {}",
        checkpoint,
        lora.display(),
        output.display()
    );
}
