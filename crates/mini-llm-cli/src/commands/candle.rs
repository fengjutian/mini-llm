//! Candle-backed training and generation (`--device candle|cuda`).
//!
//! `candle` runs on the CPU device with candle kernels and is the parity/smoke
//! target on machines without a CUDA toolkit. `cuda` needs a build with the
//! `cuda` feature and a working NVIDIA driver.

use std::time::Instant;

use mini_llm_candle::{
    device_from_name, load_native, save_native, save_native_with_state, save_native_with_state_f16,
    CandleGpt, CandleTrainer,
};
use mini_llm_data::{BpeTokenizer, CharTokenizer, Dataset, TextDataset, Tokenizer};
use mini_llm_nn::Rng;
use mini_llm_train::{load_training_checkpoint, LrSchedule, TrainingState};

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
    let early_stop = super::parse_early_stop(arguments);

    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(800);
    let batch = parse_usize(arguments, "--batch").unwrap_or(2).max(1);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(3e-3);
    let f16 = arguments.iter().any(|argument| argument == "--f16");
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
            trainer.set_accumulation(accumulation);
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
            let mut trainer = match CandleTrainer::new(candle, learning_rate as f64) {
                Ok(trainer) => trainer,
                Err(error) => fail(&error.to_string()),
            };
            trainer.set_accumulation(accumulation);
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
    let mut best_validation = f32::INFINITY;
    let mut best_step = 0usize;
    let mut without_improvement = 0usize;
    let mut saved_best = false;

    for offset in 1..=steps {
        let step = start_step + offset;
        let started = Instant::now();
        let schedule_lr = schedule.learning_rate(learning_rate, step, total_steps);
        trainer.set_learning_rate(schedule_lr as f64);
        for _ in 0..accumulation {
            let batch_data = match train_dataset.sample_batch(batch, &mut rng) {
                Ok(batch) => batch,
                Err(error) => fail(&error.to_string()),
            };
            if let Err(error) =
                trainer.accumulate_step(&batch_data.inputs, &batch_data.targets, batch)
            {
                fail(&error.to_string());
            }
        }
        last_loss = match trainer.commit_step() {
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
            if step % 50 == 0 {
                let value = match evaluate(trainer.model(), validation, batch, 20) {
                    Ok(value) => value,
                    Err(error) => fail(&error),
                };
                println!("    validation loss after step {step}: {value:.4}");
                if value < best_validation {
                    best_validation = value;
                    best_step = step;
                    without_improvement = 0;
                    let state = trainer.training_state(rng.state());
                    if let Err(error) = persist(
                        &output,
                        trainer.model(),
                        &tokenizer,
                        &state,
                        shape.seed,
                        f16,
                    ) {
                        fail(&error);
                    }
                    saved_best = true;
                    println!("    new best validation loss; checkpoint updated");
                } else {
                    without_improvement += 1;
                    if early_stop > 0 && without_improvement >= early_stop {
                        println!(
                            "    early stopping after {early_stop} evaluations without improvement"
                        );
                        break;
                    }
                }
            }
        }
    }

    println!("  final sampled loss: {last_loss:.4}");
    if early_stop == 0 || !saved_best {
        let state = trainer.training_state(rng.state());
        if let Err(error) = persist(
            &output,
            trainer.model(),
            &tokenizer,
            &state,
            shape.seed,
            f16,
        ) {
            fail(&error);
        }
        println!("checkpoint saved to {output} (with optimizer state)");
    } else {
        println!("best checkpoint kept: step {best_step}, validation {best_validation:.4}");
    }
}

pub fn generate(arguments: &[String], device_name: &str) {
    let mut positional = Vec::new();
    let mut stops: Vec<String> = Vec::new();
    let mut seed = 2024u64;
    let mut top_k = None;
    let mut top_p = None;
    let mut repetition_penalty = 1.0f32;
    let mut batch = 1usize;
    let mut chat = false;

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
        } else if argument == "--top-k" {
            top_k = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok());
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--top-k=") {
            top_k = rest.parse().ok();
            index += 1;
        } else if argument == "--top-p" {
            top_p = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok());
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--top-p=") {
            top_p = rest.parse().ok();
            index += 1;
        } else if argument == "--repetition-penalty" {
            repetition_penalty = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(repetition_penalty);
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--repetition-penalty=") {
            repetition_penalty = rest.parse().unwrap_or(repetition_penalty);
            index += 1;
        } else if argument == "--batch" {
            batch = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(batch)
                .max(1);
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--batch=") {
            batch = rest.parse().unwrap_or(batch).max(1);
            index += 1;
        } else if argument == "--stop" {
            if let Some(value) = arguments.get(index + 1) {
                stops.push(value.clone());
            }
            index += 2;
        } else if let Some(rest) = argument.strip_prefix("--stop=") {
            stops.push(rest.to_string());
            index += 1;
        } else if argument == "--chat" {
            chat = true;
            index += 1;
        } else if argument == "--checkpoint" || argument == "--device" {
            index += 2;
        } else if argument.starts_with("--checkpoint=") || argument.starts_with("--device=") {
            index += 1;
        } else if argument.starts_with("--") {
            // Flags without candle support here (`--stream`, `--uncached`,
            // `--int8`, `--lora`, ...) are skipped instead of being read as
            // prompt text.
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
    let prompt_text = if chat {
        format!("### User:\n{prompt_text}\n### Assistant:\n")
    } else {
        prompt_text.to_string()
    };
    let count = positional
        .get(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_TOKENS);
    let temperature = positional
        .get(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_TEMPERATURE);

    let filtered: String = match tokenizer.as_char() {
        Some(char_tokenizer) => prompt_text
            .chars()
            .filter(|character| char_tokenizer.characters().contains(character))
            .collect(),
        None => prompt_text.clone(),
    };
    let prompt = if filtered.is_empty() {
        vec![0]
    } else {
        match tokenizer.encode(&filtered) {
            Ok(prompt) => prompt,
            Err(error) => fail(&error.to_string()),
        }
    };
    let stop_sequences: Vec<Vec<usize>> = stops
        .iter()
        .filter_map(|stop| tokenizer.encode(stop).ok())
        .filter(|tokens| !tokens.is_empty())
        .collect();
    let sampling = mini_llm_model::Sampling {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
    };

    let prompts = vec![prompt; batch];
    let mut rng = Rng::new(seed);
    let generated =
        match model.generate_batch_cached(&prompts, count, sampling, &mut rng, &stop_sequences) {
            Ok(generated) => generated,
            Err(error) => fail(&error.to_string()),
        };
    for (index, tokens) in generated.iter().enumerate() {
        let text = match tokenizer.decode(tokens) {
            Ok(text) => text,
            Err(error) => fail(&error.to_string()),
        };
        let text = match stops.iter().filter_map(|stop| text.find(stop)).min() {
            Some(position) => &text[..position],
            None => &text,
        };
        if batch > 1 {
            println!("  [{index}] {text}");
        } else {
            println!("{text}");
        }
    }
}

pub fn eval(arguments: &[String], device_name: &str) {
    let batches = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(20)
        .max(1);
    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let path = checkpoint_path(arguments);
    let (model, tokenizer) = match load_native(&path, &device) {
        Ok(loaded) => loaded,
        Err(error) => fail(&error.to_string()),
    };
    let trained_block = model.config().max_seq_len;
    let block = parse_usize(arguments, "--block")
        .unwrap_or(trained_block)
        .clamp(2, trained_block);

    let (text, corpus_label) = corpus_text(arguments);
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
    let (_, validation_tokens) = split_tokens(&tokens, VALIDATION_FRACTION, block);
    let dataset = match TextDataset::new(validation_tokens, block) {
        Ok(dataset) => dataset,
        Err(error) => fail(&error.to_string()),
    };

    let batch_size = 2usize;
    let mut rng = Rng::new(1);
    let mut total = 0.0f64;
    let mut counted = 0usize;
    for _ in 0..batches {
        let batch = match dataset.sample_batch(batch_size, &mut rng) {
            Ok(batch) => batch,
            Err(error) => fail(&error.to_string()),
        };
        let loss = match model.loss(&batch.inputs, &batch.targets, batch_size) {
            Ok(loss) => loss,
            Err(error) => fail(&error.to_string()),
        };
        let value = match loss.to_scalar::<f32>() {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        total += value as f64 * batch.active_positions() as f64;
        counted += batch.active_positions();
    }
    if counted == 0 {
        fail("no validation positions were evaluated");
    }
    println!("  checkpoint: {path}");
    println!("  device: {:?}", model.device());
    println!("  corpus: {corpus_label}, block {block}");
    println!("  validation loss: {:.4}", total / counted as f64);
}

fn evaluate(
    model: &CandleGpt,
    dataset: &TextDataset,
    batch_size: usize,
    batches: usize,
) -> Result<f32, String> {
    let mut rng = Rng::new(7);
    let mut total = 0.0f64;
    let mut counted = 0usize;
    for _ in 0..batches {
        let batch = dataset
            .sample_batch(batch_size, &mut rng)
            .map_err(|error| error.to_string())?;
        let loss = model
            .loss(&batch.inputs, &batch.targets, batch_size)
            .map_err(|error| error.to_string())?;
        let value = loss.to_scalar::<f32>().map_err(|error| error.to_string())?;
        total += value as f64 * batch.active_positions() as f64;
        counted += batch.active_positions();
    }
    if counted == 0 {
        return Err("no validation positions were evaluated".to_string());
    }
    Ok((total / counted as f64) as f32)
}

fn persist(
    path: &str,
    model: &CandleGpt,
    tokenizer: &Tokenizer,
    state: &TrainingState,
    seed: u64,
    f16: bool,
) -> Result<(), String> {
    let template = mini_llm_candle::cpu_template(model, seed).map_err(|error| error.to_string())?;
    if f16 {
        save_native_with_state_f16(path, model, template, tokenizer, state)
            .map_err(|error| error.to_string())
    } else {
        save_native_with_state(path, model, template, tokenizer, state)
            .map_err(|error| error.to_string())
    }
}

pub fn sft(arguments: &[String], device_name: &str) {
    use mini_llm_data::SftDataset;
    use mini_llm_model::{ModelConfig, TinyGpt};
    use mini_llm_train::EarlyStopping;

    use super::sft::{
        build_supervised_data, build_validation_dataset, load_pairs, split_pairs, BATCH_SIZE,
        BLOCK_SIZE, DROPOUT, EVAL_EVERY,
    };

    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(400);
    let accumulation = super::parse_accumulation(arguments);
    let early_stop = super::parse_early_stop(arguments);
    let use_bpe = arguments.iter().any(|argument| argument == "--bpe");

    let (pairs, source) = load_pairs(arguments);
    let (train_pairs, validation_pairs) = split_pairs(&pairs);
    let corpus: String = pairs
        .iter()
        .map(|(prompt, response)| format!("{prompt}{response}"))
        .collect();
    let tokenizer: Tokenizer = if use_bpe {
        Tokenizer::from(BpeTokenizer::train(&corpus, 300))
    } else {
        Tokenizer::from(CharTokenizer::from_text(&corpus))
    };

    let (tokens, weights, repeats) = build_supervised_data(&tokenizer, &train_pairs);
    let supervised = weights.iter().filter(|weight| **weight > 0.0).count();
    let dataset = match SftDataset::new(tokens, weights, BLOCK_SIZE) {
        Ok(dataset) => dataset,
        Err(error) => fail(&error.to_string()),
    };
    let validation = build_validation_dataset(&tokenizer, &validation_pairs);

    let mut config = ModelConfig::modern(tokenizer.vocab_size());
    config.hidden_size = 32;
    config.max_seq_len = BLOCK_SIZE;
    config.dropout = DROPOUT;
    let template = match TinyGpt::new(config, &mut Rng::new(11)) {
        Ok(model) => model,
        Err(error) => fail(&error.to_string()),
    };
    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let candle = match CandleGpt::from_tinygpt(&template, &device) {
        Ok(candle) => candle,
        Err(error) => fail(&error.to_string()),
    };
    let mut trainer = match CandleTrainer::new(candle, 3e-3) {
        Ok(trainer) => trainer,
        Err(error) => fail(&error.to_string()),
    };
    trainer.set_accumulation(accumulation);
    let mut rng = Rng::new(5);

    println!(
        "SFT with loss masking on {:?} ({source}, {} tokenizer)",
        trainer.model().device(),
        if use_bpe { "BPE" } else { "char" }
    );
    println!(
        "  train: {} pairs x {repeats} | {} supervised tokens | vocab {}",
        train_pairs.len(),
        supervised,
        tokenizer.vocab_size()
    );
    println!(
        "  model: {} params | block {BLOCK_SIZE} | batch {BATCH_SIZE} x {accumulation} | steps {steps}",
        template.num_parameters()
    );
    if validation.is_none() {
        println!("  note: held-out split is too short to evaluate");
    }
    println!();

    let schedule = LrSchedule::WarmupCosine {
        warmup_steps: (steps / 10).max(1),
        min_ratio: 0.1,
    };
    let mut stopper = EarlyStopping::new(early_stop);
    let mut best_loss = f32::INFINITY;
    let mut best_step = 0usize;
    let mut stopped_early = false;
    let mut last = f32::NAN;

    for step in 1..=steps {
        let started = Instant::now();
        let schedule_lr = schedule.learning_rate(3e-3, step, steps);
        trainer.set_learning_rate(schedule_lr as f64);
        for _ in 0..accumulation {
            let batch = match dataset.sample_batch(BATCH_SIZE, &mut rng) {
                Ok(batch) => batch,
                Err(error) => fail(&error.to_string()),
            };
            if let Err(error) = trainer.accumulate_step_weighted(
                &batch.inputs,
                &batch.targets,
                &batch.weights,
                BATCH_SIZE,
            ) {
                fail(&error.to_string());
            }
        }
        last = match trainer.commit_step() {
            Ok(loss) => loss,
            Err(error) => fail(&error.to_string()),
        };
        if step == 1 || step % 10 == 0 {
            println!(
                "  step {:>3}  masked loss {:>7.4}  lr {:>8.6}  {:>5.1} ms/step",
                step,
                last,
                schedule_lr,
                started.elapsed().as_secs_f32() * 1_000.0
            );
        }
        if step % EVAL_EVERY == 0 {
            if let Some(validation) = &validation {
                let loss = match evaluate_sft(trainer.model(), validation, 10) {
                    Ok(loss) => loss,
                    Err(error) => fail(&error),
                };
                println!("    held-out masked loss after step {step}: {loss:.4}");
                if stopper.observe(loss) {
                    best_loss = loss;
                    best_step = step;
                    let state = trainer.training_state(rng.state());
                    if let Err(error) = persist(
                        super::SFT_CHECKPOINT_PATH,
                        trainer.model(),
                        &tokenizer,
                        &state,
                        11,
                        false,
                    ) {
                        fail(&error);
                    }
                    if early_stop > 0 {
                        println!(
                            "    new best; checkpoint updated -> {}",
                            super::SFT_CHECKPOINT_PATH
                        );
                    }
                } else if stopper.should_stop() {
                    println!(
                        "    early stopping after {early_stop} evaluations without improvement"
                    );
                    stopped_early = true;
                    break;
                }
            }
        }
    }

    println!("  final masked loss: {last:.4}");
    if let Some(validation) = &validation {
        let loss = match evaluate_sft(trainer.model(), validation, 20) {
            Ok(loss) => loss,
            Err(error) => fail(&error),
        };
        println!("  final held-out masked loss: {loss:.4}");
        let keep_best = stopped_early || (early_stop > 0 && loss >= best_loss);
        if keep_best {
            println!(
                "  best checkpoint kept: {} (step {best_step}, loss {best_loss:.4})",
                super::SFT_CHECKPOINT_PATH
            );
        } else {
            let state = trainer.training_state(rng.state());
            if let Err(error) = persist(
                super::SFT_CHECKPOINT_PATH,
                trainer.model(),
                &tokenizer,
                &state,
                11,
                false,
            ) {
                fail(&error);
            }
            println!("  checkpoint saved to {}", super::SFT_CHECKPOINT_PATH);
        }
    } else {
        let state = trainer.training_state(rng.state());
        if let Err(error) = persist(
            super::SFT_CHECKPOINT_PATH,
            trainer.model(),
            &tokenizer,
            &state,
            11,
            false,
        ) {
            fail(&error);
        }
        println!("  checkpoint saved to {}", super::SFT_CHECKPOINT_PATH);
    }

    let prompt_text = &pairs[0].0;
    let prompt = match tokenizer.encode(prompt_text) {
        Ok(prompt) => prompt,
        Err(error) => fail(&error.to_string()),
    };
    let generated = match trainer.model().generate(&prompt, 8, 0.0, &mut Rng::new(3)) {
        Ok(generated) => generated,
        Err(error) => fail(&error.to_string()),
    };
    println!();
    println!("  prompt:   {prompt_text:?}");
    println!(
        "  response: {:?}",
        tokenizer.decode(&generated).unwrap_or_default()
    );
}

fn evaluate_sft(
    model: &CandleGpt,
    dataset: &mini_llm_data::SftDataset,
    batches: usize,
) -> Result<f32, String> {
    let mut rng = Rng::new(7);
    let mut total = 0.0f64;
    let mut counted = 0.0f64;
    for _ in 0..batches {
        let batch = dataset
            .sample_batch(2, &mut rng)
            .map_err(|error| error.to_string())?;
        let loss = model
            .loss_weighted(&batch.inputs, &batch.targets, &batch.weights, 2)
            .map_err(|error| error.to_string())?;
        let value = loss.to_scalar::<f32>().map_err(|error| error.to_string())?;
        let weight: f32 = batch.weights.iter().sum();
        total += value as f64 * weight as f64;
        counted += weight as f64;
    }
    if counted == 0.0 {
        return Err("no supervised validation positions".to_string());
    }
    Ok((total / counted) as f32)
}

pub fn lora_train(arguments: &[String], device_name: &str) {
    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(200);
    let checkpoint = checkpoint_path(arguments);
    let rank = parse_usize(arguments, "--lora-rank").unwrap_or(8).max(1);
    let alpha = parse_f32(arguments, "--lora-alpha").unwrap_or(rank as f32);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(0.01);
    let block = parse_usize(arguments, "--block").unwrap_or(32).max(2);
    let batch = parse_usize(arguments, "--batch").unwrap_or(4).max(1);
    let seed = parse_usize(arguments, "--seed").unwrap_or(7) as u64;
    let output =
        value(arguments, "--output").unwrap_or_else(|| "checkpoints/tiny-gpt.lora.bin".to_string());

    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let (model, tokenizer) = match load_native(&checkpoint, &device) {
        Ok(loaded) => loaded,
        Err(error) => fail(&error.to_string()),
    };
    if model.config().vocab_size != tokenizer.vocab_size() {
        fail("checkpoint vocabulary mismatch");
    }
    let model = match model.with_lora(rank, alpha, &mut Rng::new(seed)) {
        Ok(model) => model,
        Err(error) => fail(&error.to_string()),
    };
    let trainable = model.parameters().len();

    let (text, label) = corpus_text(arguments);
    let text: String = match tokenizer.as_char() {
        Some(char_tokenizer) => text
            .chars()
            .filter(|character| char_tokenizer.characters().contains(character))
            .collect(),
        None => text,
    };
    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(error) => fail(&format!("cannot encode {label}: {error}")),
    };
    if tokens.len() <= block {
        fail(&format!(
            "{label} is too short: need at least {} tokens",
            block + 1
        ));
    }
    let dataset = match TextDataset::new(tokens, block) {
        Ok(dataset) => dataset,
        Err(error) => fail(&error.to_string()),
    };

    let mut trainer = match CandleTrainer::new(model, learning_rate as f64) {
        Ok(trainer) => trainer,
        Err(error) => fail(&error.to_string()),
    };
    trainer.set_weight_decay(0.0);
    let mut rng = Rng::new(seed);
    println!(
        "LoRA rank {rank}, alpha {alpha} on {:?}: {trainable} adapter tensors over {label}",
        trainer.model().device()
    );
    let mut last = f32::NAN;
    for step in 1..=steps {
        let batch_data = match dataset.sample_batch(batch, &mut rng) {
            Ok(batch) => batch,
            Err(error) => fail(&error.to_string()),
        };
        last = match trainer.train_step(&batch_data.inputs, &batch_data.targets, batch) {
            Ok(loss) => loss,
            Err(error) => fail(&error.to_string()),
        };
        if step == 1 || step % 25 == 0 {
            println!("  step {step:>4}  loss {last:.4}");
        }
    }

    if let Err(error) = trainer.model_mut().merge_lora() {
        fail(&error.to_string());
    }
    let template = match mini_llm_candle::cpu_template(trainer.model(), seed) {
        Ok(template) => template,
        Err(error) => fail(&error.to_string()),
    };
    if let Err(error) = save_native(&output, trainer.model(), template, &tokenizer) {
        fail(&error.to_string());
    }
    println!("merged LoRA weights -> {output} (final loss {last:.4})");
}

pub fn dpo(arguments: &[String], device_name: &str) {
    use mini_llm_train::load_checkpoint;

    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(100);
    let checkpoint = checkpoint_path(arguments);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(1e-3);
    let beta = parse_f32(arguments, "--beta").unwrap_or(0.5);
    let output =
        value(arguments, "--output").unwrap_or_else(|| "checkpoints/dpo-candle.bin".to_string());

    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let (template, tokenizer) = match load_checkpoint(&checkpoint) {
        Ok(loaded) => loaded,
        Err(error) => fail(&format!("cannot load {checkpoint}: {error}")),
    };
    let policy = match CandleGpt::from_tinygpt(&template, &device) {
        Ok(model) => model,
        Err(error) => fail(&error.to_string()),
    };
    let reference = match CandleGpt::from_tinygpt(&template, &device) {
        Ok(model) => model,
        Err(error) => fail(&error.to_string()),
    };

    let (pairs, source) = super::sft::load_pairs(arguments);
    if pairs.len() < 2 {
        fail("DPO needs at least two instruction pairs");
    }
    let max_seq = template.config().max_seq_len;
    let mut examples = Vec::new();
    for (index, (prompt, response)) in pairs.iter().enumerate() {
        let (_, rejected) = &pairs[(index + 1) % pairs.len()];
        if response == rejected {
            continue;
        }
        let (mut chosen_tokens, mut chosen_weights) =
            match tokenizer.encode_supervised(prompt, response) {
                Ok(values) => values,
                Err(error) => fail(&error.to_string()),
            };
        let (mut rejected_tokens, mut rejected_weights) =
            match tokenizer.encode_supervised(prompt, rejected) {
                Ok(values) => values,
                Err(error) => fail(&error.to_string()),
            };
        chosen_tokens.truncate(max_seq);
        chosen_weights.truncate(max_seq);
        rejected_tokens.truncate(max_seq);
        rejected_weights.truncate(max_seq);
        if chosen_tokens.len() < 2 || rejected_tokens.len() < 2 {
            continue;
        }
        examples.push((
            chosen_tokens,
            chosen_weights,
            rejected_tokens,
            rejected_weights,
        ));
    }
    if examples.is_empty() {
        fail("no usable preference pairs");
    }

    println!(
        "DPO on {:?} ({source}): {} preference pairs, beta {beta}, steps {steps}",
        policy.device(),
        examples.len()
    );
    let mut trainer = match CandleTrainer::new(policy, learning_rate as f64) {
        Ok(trainer) => trainer,
        Err(error) => fail(&error.to_string()),
    };
    trainer.set_weight_decay(0.0);

    let mut last_margin = 0.0f32;
    for step in 1..=steps {
        let (chosen, chosen_weights, rejected, rejected_weights) =
            &examples[(step - 1) % examples.len()];
        let policy_chosen = match trainer.model().sequence_log_prob(chosen, 1, chosen_weights) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let policy_rejected = match trainer
            .model()
            .sequence_log_prob(rejected, 1, rejected_weights)
        {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let reference_chosen = match reference.sequence_log_prob(chosen, 1, chosen_weights) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let reference_rejected = match reference.sequence_log_prob(rejected, 1, rejected_weights) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };

        let policy_delta = match policy_chosen.sub(&policy_rejected) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let reference_delta = match reference_chosen.sub(&reference_rejected) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let delta = match policy_delta.sub(&reference_delta) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let scaled = match delta.affine(-(beta as f64), 0.0) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let loss = match scaled.exp().and_then(|value| value.affine(1.0, 1.0)) {
            Ok(value) => match value.log() {
                Ok(loss) => loss,
                Err(error) => fail(&error.to_string()),
            },
            Err(error) => fail(&error.to_string()),
        };

        if let Ok(value) = policy_delta.to_scalar::<f32>() {
            last_margin = value;
        }
        if step == 1 || step % 20 == 0 {
            let loss_value = loss.to_scalar::<f32>().unwrap_or(f32::NAN);
            println!("  step {step:>4}  loss {loss_value:>7.4}  policy margin {last_margin:>7.3}");
        }
        if let Err(error) = trainer.optimizer_step(&loss) {
            fail(&error.to_string());
        }
    }

    let template = match mini_llm_candle::cpu_template(trainer.model(), 13) {
        Ok(template) => template,
        Err(error) => fail(&error.to_string()),
    };
    if let Err(error) = save_native(&output, trainer.model(), template, &tokenizer) {
        fail(&error.to_string());
    }
    println!("DPO checkpoint saved to {output} (final margin {last_margin:.3})");
}

pub fn grpo(arguments: &[String], device_name: &str) {
    use mini_llm_model::Sampling;
    use mini_llm_train::load_checkpoint;

    let steps = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(40);
    let checkpoint = checkpoint_path(arguments);
    let learning_rate = parse_f32(arguments, "--lr").unwrap_or(1e-3);
    let group = parse_usize(arguments, "--group").unwrap_or(4).max(2);
    let max_new = parse_usize(arguments, "--tokens").unwrap_or(6).max(1);
    let output =
        value(arguments, "--output").unwrap_or_else(|| "checkpoints/grpo-candle.bin".to_string());

    let device = match device_from_name(device_name) {
        Ok(device) => device,
        Err(error) => fail(&error.to_string()),
    };
    let (template, tokenizer) = match load_checkpoint(&checkpoint) {
        Ok(loaded) => loaded,
        Err(error) => fail(&format!("cannot load {checkpoint}: {error}")),
    };
    let model = match CandleGpt::from_tinygpt(&template, &device) {
        Ok(model) => model,
        Err(error) => fail(&error.to_string()),
    };
    let prompt = match tokenizer.encode("User: hello\nBot:") {
        Ok(tokens) if !tokens.is_empty() => tokens,
        _ => fail("cannot encode the GRPO prompt with this checkpoint"),
    };
    let target = tokenizer
        .encode("y")
        .ok()
        .and_then(|tokens| tokens.first().copied())
        .unwrap_or(0);

    println!(
        "GRPO on {:?}: group {group}, reward = completion contains token {target}, steps {steps}",
        model.device()
    );
    let mut trainer = match CandleTrainer::new(model, learning_rate as f64) {
        Ok(trainer) => trainer,
        Err(error) => fail(&error.to_string()),
    };
    trainer.set_weight_decay(0.0);
    let mut rng = Rng::new(31);

    for step in 1..=steps {
        let prompts = vec![prompt.clone(); group];
        let generated = match trainer.model().generate_batch_cached(
            &prompts,
            max_new,
            Sampling::with_temperature(1.0),
            &mut rng,
            &[],
        ) {
            Ok(generated) => generated,
            Err(error) => fail(&error.to_string()),
        };

        let mut rewards = Vec::with_capacity(group);
        let mut log_probs = Vec::with_capacity(group);
        let mut weights = vec![0.0f32; prompt.len()];
        weights.resize(generated[0].len(), 1.0);
        for sequence in &generated {
            let tail = &sequence[prompt.len()..];
            rewards.push(if tail.contains(&target) { 1.0f32 } else { 0.0 });
            let log_prob = match trainer.model().sequence_log_prob(sequence, 1, &weights) {
                Ok(value) => value,
                Err(error) => fail(&error.to_string()),
            };
            log_probs.push(log_prob);
        }

        let mean = rewards.iter().sum::<f32>() / group as f32;
        let variance = rewards
            .iter()
            .map(|reward| (reward - mean).powi(2))
            .sum::<f32>()
            / group as f32;
        let std = variance.sqrt().max(1e-6);
        let advantages: Vec<f64> = rewards
            .iter()
            .map(|reward| ((reward - mean) / std) as f64)
            .collect();

        let first = match log_probs[0].affine(-advantages[0], 0.0) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };
        let mut total = first;
        for index in 1..log_probs.len() {
            let term = match log_probs[index].affine(-advantages[index], 0.0) {
                Ok(value) => value,
                Err(error) => fail(&error.to_string()),
            };
            total = match total.add(&term) {
                Ok(value) => value,
                Err(error) => fail(&error.to_string()),
            };
        }
        let loss = match total.affine(1.0 / group as f64, 0.0) {
            Ok(value) => value,
            Err(error) => fail(&error.to_string()),
        };

        if step == 1 || step % 5 == 0 {
            let loss_value = loss.to_scalar::<f32>().unwrap_or(f32::NAN);
            println!("  step {step:>3}  loss {loss_value:>7.4}  mean reward {mean:>5.2}");
        }
        if let Err(error) = trainer.optimizer_step(&loss) {
            fail(&error.to_string());
        }
    }

    let template = match mini_llm_candle::cpu_template(trainer.model(), 31) {
        Ok(template) => template,
        Err(error) => fail(&error.to_string()),
    };
    if let Err(error) = save_native(&output, trainer.model(), template, &tokenizer) {
        fail(&error.to_string());
    }
    println!("GRPO checkpoint saved to {output}");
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
