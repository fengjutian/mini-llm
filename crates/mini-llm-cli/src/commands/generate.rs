//! Samples text from the saved checkpoint with the KV-cached generator.

use mini_llm_model::Sampling;
use mini_llm_nn::Rng;
use mini_llm_train::load_checkpoint;

use super::checkpoint_path;

const DEFAULT_PROMPT: &str = "The little language model learns ";
const DEFAULT_TOKENS: usize = 14;
const DEFAULT_TEMPERATURE: f32 = 0.3;

pub fn run(arguments: &[String]) {
    if let Some(device) = super::device_arg(arguments) {
        super::candle_generate(arguments, &device);
        return;
    }
    let mut positional = Vec::new();
    let mut top_k = None;
    let mut top_p = None;
    let mut repetition_penalty = 1.0f32;
    let mut batch = 1usize;
    let mut seed = 2024u64;
    let mut index = 0;
    while index < arguments.len() {
        let argument = &arguments[index];
        if argument == "--top-k" {
            top_k = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok());
            index += 2;
        } else if let Some(value) = argument.strip_prefix("--top-k=") {
            top_k = value.parse().ok();
            index += 1;
        } else if argument == "--seed" {
            seed = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(seed);
            index += 2;
        } else if let Some(value) = argument.strip_prefix("--seed=") {
            seed = value.parse().unwrap_or(seed);
            index += 1;
        } else if argument == "--batch" {
            batch = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(1);
            index += 2;
        } else if let Some(value) = argument.strip_prefix("--batch=") {
            batch = value.parse().unwrap_or(1);
            index += 1;
        } else if argument == "--top-p" {
            top_p = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok());
            index += 2;
        } else if let Some(value) = argument.strip_prefix("--top-p=") {
            top_p = value.parse().ok();
            index += 1;
        } else if argument == "--repetition-penalty" {
            repetition_penalty = arguments
                .get(index + 1)
                .and_then(|value| value.parse().ok())
                .unwrap_or(repetition_penalty);
            index += 2;
        } else if let Some(value) = argument.strip_prefix("--repetition-penalty=") {
            repetition_penalty = value.parse().unwrap_or(repetition_penalty);
            index += 1;
        } else if argument == "--checkpoint" {
            index += 2;
        } else if argument.starts_with("--checkpoint=") {
            index += 1;
        } else {
            positional.push(argument.clone());
            index += 1;
        }
    }

    let prompt = positional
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
    let sampling = Sampling {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
    };

    let stream = arguments.iter().any(|argument| argument == "--stream");
    let int8 = arguments.iter().any(|argument| argument == "--int8");
    let chat = arguments.iter().any(|argument| argument == "--chat");
    let uncached = arguments.iter().any(|argument| argument == "--uncached");
    let prompt = if chat {
        format!("### User:\n{prompt}\n### Assistant:\n")
    } else {
        prompt.to_string()
    };
    let mut stops: Vec<String> = Vec::new();
    let mut argument_index = 0;
    while argument_index < arguments.len() {
        if arguments[argument_index] == "--stop" {
            if let Some(value) = arguments.get(argument_index + 1) {
                stops.push(value.clone());
            }
            argument_index += 2;
        } else if let Some(rest) = arguments[argument_index].strip_prefix("--stop=") {
            stops.push(rest.to_string());
            argument_index += 1;
        } else {
            argument_index += 1;
        }
    }

    let checkpoint = checkpoint_path(arguments);
    let (mut model, tokenizer) = match load_checkpoint(&checkpoint) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("cannot load {checkpoint}: {err}");
            eprintln!("run `cargo run -p mini-llm-cli -- train` first, or pass --checkpoint PATH");
            std::process::exit(1);
        }
    };
    if let Some(path) = super::value(arguments, "--lora") {
        let metadata = mini_llm_train::read_lora_metadata(&path).ok();
        let rank = super::value(arguments, "--lora-rank")
            .and_then(|value| value.parse().ok())
            .or_else(|| metadata.map(|(rank, _)| rank))
            .unwrap_or(8usize)
            .max(1);
        let alpha = super::value(arguments, "--lora-alpha")
            .and_then(|value| value.parse().ok())
            .or_else(|| metadata.map(|(_, scale)| scale * rank as f32))
            .unwrap_or(rank as f32);
        let mut lora_rng = Rng::new(seed);
        model = match model.with_lora(rank, alpha, &mut lora_rng) {
            Ok(model) => model,
            Err(error) => {
                eprintln!("cannot add LoRA adapters: {error}");
                std::process::exit(1);
            }
        };
        if let Err(error) = mini_llm_train::load_lora_adapters(&path, &model) {
            eprintln!("cannot load LoRA adapters {path}: {error}");
            std::process::exit(1);
        }
    }
    if int8 {
        if let Err(error) = model.quantize_int8() {
            eprintln!("cannot quantize to int8: {error}");
            std::process::exit(1);
        }
    }

    // Drop characters the checkpoint never saw instead of failing outright.
    // BPE covers every byte, so it needs no filtering.
    let filtered: String = match tokenizer.as_char() {
        Some(char_tokenizer) => prompt
            .chars()
            .filter(|character| char_tokenizer.characters().contains(character))
            .collect(),
        None => prompt.to_string(),
    };
    let encoded = if filtered.is_empty() {
        vec![0]
    } else {
        tokenizer
            .encode(&filtered)
            .expect("filtered prompt encodes")
    };

    let mut rng = Rng::new(seed);
    let stop_sequences: Vec<Vec<usize>> = stops
        .iter()
        .filter_map(|stop| tokenizer.encode(stop).ok())
        .filter(|tokens| !tokens.is_empty())
        .collect();
    if batch > 1 {
        let prompts = vec![encoded.clone(); batch];
        let generated = if stop_sequences.is_empty() {
            model
                .generate_batch_cached(&prompts, count, sampling, &mut rng)
                .expect("generate")
        } else {
            model
                .generate_batch_cached_with_stops(
                    &prompts,
                    count,
                    sampling,
                    &mut rng,
                    &stop_sequences,
                )
                .expect("generate")
        };
        for (index, tokens) in generated.iter().enumerate() {
            let text = tokenizer.decode(tokens).expect("decode");
            let text = match stops.iter().filter_map(|stop| text.find(stop)).min() {
                Some(position) => &text[..position],
                None => &text,
            };
            println!("  [{index}] {text}");
        }
    } else if stream && stop_sequences.is_empty() {
        use std::io::Write;

        model
            .generate_streaming(&encoded, count, sampling, &mut rng, &[], |token| {
                print!("{}", tokenizer.decode(&[token]).unwrap_or_default());
                let _ = std::io::stdout().flush();
                true
            })
            .expect("generate");
        println!();
    } else {
        let generated = if uncached {
            model
                .generate_uncached(&encoded, count, temperature, &mut rng)
                .expect("generate")
        } else if stop_sequences.is_empty() {
            model
                .generate_with(&encoded, count, sampling, &mut rng)
                .expect("generate")
        } else {
            model
                .generate_with_stops(&encoded, count, sampling, &mut rng, &stop_sequences)
                .expect("generate")
        };
        let text = tokenizer.decode(&generated).expect("decode");
        let text = match stops.iter().filter_map(|stop| text.find(stop)).min() {
            Some(index) => &text[..index],
            None => &text,
        };
        println!("{text}");
    }
}
