//! Evaluates a saved checkpoint on the held-out validation split.
//!
//! The context length comes from the checkpoint's own `max_seq_len`, so a
//! checkpoint trained with `--block 128` is scored on 128-character windows
//! instead of a hard-coded default. `--block N` overrides it for experiments
//! (for example, asking what the same weights score at a shorter context).

use mini_llm_data::TextDataset;
use mini_llm_train::{load_checkpoint, load_training_checkpoint, TrainConfig, Trainer};

use super::{checkpoint_path, corpus_text};

const VALIDATION_FRACTION: f32 = 0.1;
const EVAL_BATCHES: usize = 20;

pub fn run(arguments: &[String]) {
    if let Some(device) = super::device_arg(arguments) {
        super::candle_eval(arguments, &device);
        return;
    }
    let batches = arguments
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(EVAL_BATCHES);

    let (text, corpus_label) = corpus_text(arguments);
    let checkpoint = checkpoint_path(arguments);

    let (model, tokenizer) = match load_training_checkpoint(&checkpoint) {
        Ok((model, tokenizer, state)) => {
            println!("  checkpoint step: {}", state.step);
            (model, tokenizer)
        }
        Err(_) => match load_checkpoint(&checkpoint) {
            Ok((model, tokenizer)) => (model, tokenizer),
            Err(error) => {
                eprintln!("cannot load {checkpoint}: {error}");
                eprintln!("run `train` first to produce a checkpoint");
                return;
            }
        },
    };

    // Training derives the block from the model config, so evaluation uses the
    // same source unless the caller asks for a different window length.
    let trained_block = model.config().max_seq_len;
    let block = parse_block(arguments).unwrap_or(trained_block).max(2);
    if block > trained_block {
        eprintln!(
            "cannot evaluate with --block {block}: `{checkpoint}` was trained with block {trained_block}"
        );
        eprintln!(
            "the positional table is sized by max_seq_len, so a longer window is not supported"
        );
        eprintln!("pass --block {trained_block} (or less), or train a model with a larger --block");
        return;
    }
    if block != trained_block {
        println!(
            "  note: evaluating with --block {block} (the checkpoint was trained with {trained_block})"
        );
    }

    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(error) => {
            eprintln!("checkpoint vocabulary cannot encode `{corpus_label}`: {error}");
            eprintln!("pass the same `--corpus` used for training");
            return;
        }
    };
    let minimum = 2 * (block + 1);
    if tokens.len() < minimum {
        eprintln!("corpus is too short: need at least {minimum} tokens for block {block}");
        return;
    }
    let (_, validation_tokens) = split_tokens(&tokens, VALIDATION_FRACTION, block);
    let dataset = match TextDataset::new(validation_tokens, block) {
        Ok(dataset) => dataset,
        Err(error) => {
            eprintln!("cannot build the validation dataset: {error}");
            return;
        }
    };

    let config = TrainConfig {
        steps: 0,
        batch_size: 2,
        learning_rate: 3e-3,
        weight_decay: 0.01,
        seed: 7,
    };
    let mut trainer = Trainer::new(model, dataset, config);
    match trainer.evaluate(batches) {
        Ok(loss) => println!(
            "validation loss on `{corpus_label}` (block {block}, {batches} batches of 2 windows): {loss:.4}"
        ),
        Err(error) => eprintln!("evaluation failed: {error}"),
    }
}

/// Reads `--block N` / `--block=N`.
fn parse_block(arguments: &[String]) -> Option<usize> {
    for (index, argument) in arguments.iter().enumerate() {
        if argument == "--block" {
            return arguments.get(index + 1).and_then(|next| next.parse().ok());
        }
        if let Some(rest) = argument.strip_prefix("--block=") {
            return rest.parse().ok();
        }
    }
    None
}

fn split_tokens(tokens: &[usize], fraction: f32, block: usize) -> (Vec<usize>, Vec<usize>) {
    let split = ((tokens.len() as f32) * (1.0 - fraction)) as usize;
    let split = split.clamp(block + 1, tokens.len().saturating_sub(block + 1));
    (tokens[..split].to_vec(), tokens[split..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn reads_block_in_both_spellings() {
        assert_eq!(parse_block(&args(&["--block", "32"])), Some(32));
        assert_eq!(parse_block(&args(&["--block=128"])), Some(128));
        assert_eq!(parse_block(&args(&["--corpus", "text.txt"])), None);
        assert_eq!(parse_block(&args(&["--block", "not-a-number"])), None);
    }

    #[test]
    fn split_keeps_a_full_window_on_both_sides() {
        let tokens: Vec<usize> = (0..1000).collect();
        for block in [8usize, 32, 64] {
            let (train, validation) = split_tokens(&tokens, VALIDATION_FRACTION, block);
            assert_eq!(train.len() + validation.len(), tokens.len());
            assert!(
                validation.len() > block,
                "block {block} leaves no full validation window"
            );
            assert!(
                train.len() > block,
                "block {block} leaves no full training window"
            );
        }
    }

    #[test]
    fn smallest_usable_corpus_still_splits() {
        // A corpus of exactly 2 * (block + 1) tokens is the minimum the loader
        // accepts, so the split must not collapse to one side.
        let block = 8usize;
        let tokens: Vec<usize> = (0..2 * (block + 1)).collect();
        let (train, validation) = split_tokens(&tokens, VALIDATION_FRACTION, block);
        assert_eq!(train.len(), block + 1);
        assert_eq!(validation.len(), block + 1);
    }
}
