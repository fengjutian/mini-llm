//! Candle-backed training and generation (`--device candle|cuda`).
//!
//! `candle` runs on the CPU device with candle kernels and is the parity/smoke
//! target on machines without a CUDA toolkit. `cuda` needs a build with the
//! `cuda` feature and a working NVIDIA driver.

use std::time::Instant;

use mini_llm_candle::{
    device_from_name, load_native, save_native_with_state, CandleGpt, CandleTrainer,
};
use mini_llm_data::{BpeTokenizer, CharTokenizer, Dataset, TextDataset, Tokenizer};
use mini_llm_nn::Rng;
use mini_llm_train::{load_training_checkpoint, LrSchedule};

use super::train::{
    build_model, parse_dropout, parse_shape, parse_vocab_size, split_tokens, VALIDATION_FRACTION,
    WARMUP_STEPS,
};
use super::{checkpoint_path, corpus_text, value};

const DEFAULT_OUTPUT: &str = "checkpoints/tiny-gpt-cuda.bin";
const DEFAULT_PROMPT: &str = "The little language model learns ";
const DEFAULT_TOKENS: usize = 14;
const DEFAULT_TEMPERATURE: f32 = 0.3;

pub fn train(arguments: &[String], device_name: &str) {
    let shape = parse_shape(arguments);
    let use_bpe = arguments.iter().any(|argument| argument == "--bpe");
    let vocab_size = parse_vocab_size(arguments);
    let dropout = parse_dropout(arguments);
    let accumulation = super::parse_accumulation(arguments);
    if accumulation != 1 {
        eprintln!("note: --accum is not implemented on the candle path yet; using 1");
    }

    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(800);
    let batch = parse_usize(arguments, "--batch").unwrap_or(2).max(1);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(3e-3);
    let output = value(arguments, "--output").unwrap_or_else(|| DEFAULT_OUTPUT.to_string());

    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };

    let (text, corpus_label) = corpus_text(arguments);

    let resumed = if arguments.iter().any(|argument| argument == "--resume") {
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

    let (tokenizer, template, mut trainer, start_step, mut rng, block) = match resumed {
        Some((model, tokenizer, state)) => {
            let block = model.config().max_seq_len;
            let candle = match CandleGpt::from_tinygpt(&model, &device) {
                Ok(candle) => candle,
                Err(error) => fail(&error.to_string()),
            };
            let mut trainer = match CandleTrainer::new(candle, learning_rate as f64) {
                Ok(trainer) => trainer,
                Err(error) => fail(&error.to_string()),
            };
            if let Err(error) = trainer.restore_state(&state) {
                fail(&format!("cannot restore optimizer state: {error}"));
            }
            let rng = Rng::resume(state.rng_state);
            (tokenizer, model, trainer, state.step, rng, block)
        }
        None => {
            let tokenizer: Tokenizer = if use_bpe {
                Tokenizer::from(BpeTokenizer::train(&text, vocab_size))
            } else {
                Tokenizer::from(CharTokenizer::from_text(&text))
            };
            let template = build_model(tokenizer.vocab_size(), dropout, &shape);
            let block = template.config().max_seq_len;
            let candle = match CandleGpt::from_tinygpt(&template, &device) {
                Ok(candle) => candle,
                Err(error) => fail(&error.to_string()),
            };
            let trainer = match CandleTrainer::new(candle, learning_rate as f64) {
                Ok(trainer) => trainer,
                Err(error) => fail(&error.to_string()),
            };
            let rng = Rng::new(shape.seed ^ 0x5eed_5eed);
            (tokenizer, template, trainer, 0, rng, block)
        }
    };

    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(error) => fail(&format!("cannot encode `{corpus_label}`: {error}")),
    };
    if tokens.len() < 2 * (block + 1) {
        fail(&format!(
            "`{corpus_label}` is too short: need at least {} tokens",
            2 * (block + 1)
        ));
    }

    let (train_tokens, validation_tokens) = split_tokens(&tokens, VALIDATION_FRACTION, block);
    let train_dataset = match TextDataset::new(train_tokens, block) {
        Ok(dataset) => dataset,
        Err(error) => fail(&error.to_string()),
    };
    let validation_dataset = TextDataset::new(validation_tokens, block).ok();

    let config = template.config().clone();
    println!("Tiny GPT on {:?}", trainer.model().device());
    println!(
        "  corpus: {corpus_label} ({} chars), vocab {}, {} training windows",
        text.chars().count(),
        tokenizer.vocab_size(),
        train_dataset.num_windows()
    );
    println!(
        "  model: {} params | layers={} hidden={} heads={} kv_heads={} block={}",
        template.num_parameters(),
        config.num_layers,
        config.hidden_size,
        config.num_heads,
        config.num_kv_heads,
        config.max_seq_len
    );
    println!(
        "  optimizer: AdamW | batch={batch} | steps={steps} | warmup={WARMUP_STEPS} | dropout={:.2}",
        config.dropout
    );
    if start_step > 0 {
        println!("  continuing from step {start_step}; running {steps} more");
    }
    println!();

    let schedule = LrSchedule::WarmupCosine {
        warmup_steps: WARMUP_STEPS,
        min_ratio: 0.1,
    };
    let total_steps = start_step + steps;
    let mut last_loss = f32::NAN;

    for offset in 1..=steps {
        let step = start_step + offset;
        let started = Instant::now();
        let schedule_lr = schedule.learning_rate(learning_rate, step, total_steps);
        trainer.set_learning_rate(schedule_lr as f64);
        let batch_data = match train_dataset.sample_batch(batch, &mut rng) {
            Ok(batch) => batch,
            Err(error) => fail(&error.to_string()),
        };
        last_loss = match trainer.train_step(&batch_data.inputs, &batch_data.targets, batch) {
            Ok(loss) => loss,
            Err(error) => fail(&error.to_string()),
        };
        if offset == 1 || step % 10 == 0 {
            println!(
                "  step {:>4}  loss {:>7.4}  lr {:>8.6}  {:>6.1} ms/step",
                step,
                last_loss,
                schedule_lr,
                started.elapsed().as_secs_f32() * 1_000.0
            );
        }
        if let Some(validation) = &validation_dataset {
            if step % 100 == 0 {
                let mut validation_rng = Rng::new(step as u64);
                match validation.sample_batch(batch, &mut validation_rng) {
                    Ok(batch_data) => {
                        match trainer
                            .model()
                            .loss(&batch_data.inputs, &batch_data.targets, batch)
                        {
                            Ok(loss) => {
                                if let Ok(value) = loss.to_scalar::<f32>() {
                                    println!("    validation loss after step {step}: {value:.4}");
                                }
                            }
                            Err(error) => fail(&error.to_string()),
                        }
                    }
                    Err(error) => fail(&error.to_string()),
                }
            }
        }
    }

    println!("  final sampled loss: {last_loss:.4}");
    let state = trainer.training_state(rng.state());
    match save_native_with_state(&output, trainer.model(), template, &tokenizer, &state) {
        Ok(()) => println!("checkpoint saved to {output} (with optimizer state)"),
        Err(error) => fail(&error.to_string()),
    }
}

pub fn generate(arguments: &[String], device_name: &str) {
    let mut positional = Vec::new();
    let mut seed = 2024u64;
    let mut index = 0;
    while index < arguments.len() {
        let argument = &arguments[index];
        if argument == "--seed" {
            seed = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(seed);
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--seed=") {
            seed = rest.parse().unwrap_or(seed);
            index += 1;
        } else if argument == "--checkpoint" || argument == "--device" {
            index += 2;
        } else if argument.starts_with("--checkpoint=") || argument.starts_with("--device=") {
            index += 1;
        } else if argument.starts_with("--") {
            // Top-k/top-p/batch and friends are not implemented on the candle
            // path yet; skip the flag (and its value) instead of treating it as
            // part of the prompt.
            index += if argument.contains('=') { 1 } else { 2 };
        } else {
            positional.push(argument.clone());
            index += 1;
        }
    }

    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let path = checkpoint_path(arguments);
    let (model, tokenizer) = match load_native(&path, &device) {
        Ok(loaded) => loaded,
        Err(error) => fail(&error.to_string()),
    };

    let prompt_text = positional
        .first()
        .map(String::as_str)
        .unwrap_or(DEFAULT_PROMPT);
    let count = positional
        .get(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_TOKENS);
    let temperature = positional
        .get(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_TEMPERATURE);

    let prompt = match tokenizer.encode(prompt_text) {
        Ok(prompt) if !prompt.is_empty() => prompt,
        _ => vec![0],
    };
    let mut rng = Rng::new(seed);
    let generated = match model.generate(&prompt, count, temperature, &mut rng) {
        Ok(generated) => generated,
        Err(error) => fail(&error.to_string()),
    };
    match tokenizer.decode(&generated) {
        Ok(text) => print!("{text}"),
        Err(error) => fail(&error.to_string()),
    }
}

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

fn parse_f32(arguments: &[String], name: &str) -> Option<f32> {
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

fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}
