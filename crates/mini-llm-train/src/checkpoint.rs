//! Binary checkpoint serialization: config + vocabulary + parameters, plus an
//! optional training state (step, RNG and Adam moments) for exact resumption.

use std::fs;
use std::path::Path;

use mini_llm_data::{BpeTokenizer, CharTokenizer, Tokenizer};
use mini_llm_model::{FeedForwardKind, ModelConfig, NormKind, PositionKind, TinyGpt};
use mini_llm_nn::Rng;
use mini_llm_tensor::Tensor;

use crate::{TrainError, TrainingState};

const MAGIC: &[u8; 8] = b"MINILLM1";
/// Version 1 stored only the five base dimensions. Version 2 adds the modern
/// architecture switches, version 3 the training state, and version 4 tags the
/// tokenizer (character-level or BPE). Older checkpoints still load.
const VERSION: u32 = 5;

const DTYPE_F32: u32 = 0;
const DTYPE_F16: u32 = 1;

const TOKENIZER_CHAR: u32 = 0;
const TOKENIZER_BPE: u32 = 1;

const MAX_CHECKPOINT_BYTES: u64 = 1 << 30;
const MAX_VOCAB_SIZE: usize = 1_000_000;
const MAX_HIDDEN_SIZE: usize = 16_384;
const MAX_LAYERS: usize = 256;
const MAX_SEQUENCE_LENGTH: usize = 1_000_000;
const MAX_PARAMETER_RANK: usize = 8;
const MAX_PARAMETER_VALUES: usize = 1 << 30;

/// Writes `model` and its vocabulary to `path` (no training state).
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
) -> Result<(), TrainError> {
    write_checkpoint(path, model, tokenizer, None, false)
}

/// Writes `model`, its vocabulary and the run state needed to resume exactly.
pub fn save_training_checkpoint(
    path: impl AsRef<Path>,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    state: &TrainingState,
) -> Result<(), TrainError> {
    write_checkpoint(path, model, tokenizer, Some(state), false)
}

/// Writes `model` and its vocabulary with f16 parameter storage (no state).
pub fn save_checkpoint_f16(
    path: impl AsRef<Path>,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
) -> Result<(), TrainError> {
    write_checkpoint(path, model, tokenizer, None, true)
}

/// Writes `model`, its vocabulary and the run state with f16 parameters.
pub fn save_training_checkpoint_f16(
    path: impl AsRef<Path>,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    state: &TrainingState,
) -> Result<(), TrainError> {
    write_checkpoint(path, model, tokenizer, Some(state), true)
}

fn write_checkpoint(
    path: impl AsRef<Path>,
    model: &TinyGpt,
    tokenizer: &Tokenizer,
    state: Option<&TrainingState>,
    f16: bool,
) -> Result<(), TrainError> {
    if model.all_parameters().len() != model.parameters().len() {
        return Err(TrainError::LoraCheckpoint);
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainError::InvalidVocabulary);
    }

    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    push_u32(&mut bytes, VERSION);
    push_u32(&mut bytes, if f16 { DTYPE_F16 } else { DTYPE_F32 });

    let config = model.config();
    for value in [
        config.vocab_size,
        config.hidden_size,
        config.num_layers,
        config.num_heads,
        config.max_seq_len,
        config.num_kv_heads,
        config.norm.code() as usize,
        config.position.code() as usize,
        config.feed_forward.code() as usize,
        config.num_experts,
    ] {
        push_u32(&mut bytes, value as u32);
    }

    match tokenizer {
        Tokenizer::Char(tokenizer) => {
            push_u32(&mut bytes, TOKENIZER_CHAR);
            push_u32(&mut bytes, tokenizer.vocab_size() as u32);
            for &character in tokenizer.characters() {
                push_u32(&mut bytes, character as u32);
            }
        }
        Tokenizer::Bpe(tokenizer) => {
            push_u32(&mut bytes, TOKENIZER_BPE);
            let merges = tokenizer.merges();
            push_u32(&mut bytes, merges.len() as u32);
            for &(left, right) in merges {
                push_u32(&mut bytes, left);
                push_u32(&mut bytes, right);
            }
        }
    }

    let parameters = model.parameters();
    push_u32(&mut bytes, parameters.len() as u32);
    for parameter in &parameters {
        let value = parameter.value();
        push_u32(&mut bytes, value.rank() as u32);
        for &dimension in value.shape() {
            push_u32(&mut bytes, dimension as u32);
        }
        if f16 {
            for entry in value.data() {
                bytes.extend_from_slice(&mini_llm_tensor::f32_to_f16(*entry).to_le_bytes());
            }
        } else {
            for entry in value.data() {
                bytes.extend_from_slice(&entry.to_le_bytes());
            }
        }
    }

    // Version 4 marks whether a training state follows, so a model-only save
    // and a resumable save share one format.
    push_u32(&mut bytes, u32::from(state.is_some()));
    if let Some(state) = state {
        push_u32(&mut bytes, state.step as u32);
        push_u64(&mut bytes, state.rng_state);
        push_u32(&mut bytes, state.optimizer_step);
        for moments in [&state.first_moments, &state.second_moments] {
            push_u32(&mut bytes, moments.len() as u32);
            for values in moments {
                push_u32(&mut bytes, values.len() as u32);
                for entry in values {
                    bytes.extend_from_slice(&entry.to_le_bytes());
                }
            }
        }
    }

    fs::write(path, bytes)?;
    Ok(())
}

/// Reads a checkpoint written by [`save_checkpoint`] or
/// [`save_training_checkpoint`].
pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<(TinyGpt, Tokenizer), TrainError> {
    let (model, tokenizer, _) = load_components(path)?;
    Ok((model, tokenizer))
}

/// Reads a checkpoint and the training state saved alongside it.
pub fn load_training_checkpoint(
    path: impl AsRef<Path>,
) -> Result<(TinyGpt, Tokenizer, TrainingState), TrainError> {
    let (model, tokenizer, state) = load_components(path)?;
    match state {
        Some(state) => Ok((model, tokenizer, state)),
        None => Err(TrainError::MissingTrainingState),
    }
}

fn load_components(
    path: impl AsRef<Path>,
) -> Result<(TinyGpt, Tokenizer, Option<TrainingState>), TrainError> {
    let file_size = fs::metadata(path.as_ref())?.len();
    ensure_limit("file bytes", file_size, MAX_CHECKPOINT_BYTES)?;
    let bytes = fs::read(path)?;
    let mut reader = Reader::new(&bytes);

    if reader.take(MAGIC.len())? != MAGIC {
        return Err(TrainError::BadMagic);
    }
    let version = reader.u32()?;
    if version == 0 || version > VERSION {
        return Err(TrainError::UnsupportedVersion(version));
    }
    let dtype = if version >= 5 {
        reader.u32()?
    } else {
        DTYPE_F32
    };
    if dtype != DTYPE_F32 && dtype != DTYPE_F16 {
        return Err(TrainError::InvalidArchitecture {
            field: "dtype",
            value: dtype,
        });
    }

    let vocab_size = reader.u32()? as usize;
    let hidden_size = reader.u32()? as usize;
    let num_layers = reader.u32()? as usize;
    let num_heads = reader.u32()? as usize;
    let max_seq_len = reader.u32()? as usize;
    ensure_limit("vocabulary size", vocab_size as u64, MAX_VOCAB_SIZE as u64)?;
    ensure_limit("hidden size", hidden_size as u64, MAX_HIDDEN_SIZE as u64)?;
    ensure_limit("layer count", num_layers as u64, MAX_LAYERS as u64)?;
    ensure_limit(
        "sequence length",
        max_seq_len as u64,
        MAX_SEQUENCE_LENGTH as u64,
    )?;

    let config = if version == 1 {
        ModelConfig {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            max_seq_len,
            num_kv_heads: num_heads,
            norm: NormKind::LayerNorm,
            position: PositionKind::Learned,
            feed_forward: FeedForwardKind::Relu,
            num_experts: 1,
            dropout: 0.0,
        }
    } else {
        let num_kv_heads = reader.u32()? as usize;
        let norm = decode_architecture("norm", NormKind::from_code, reader.u32()?)?;
        let position = decode_architecture("position", PositionKind::from_code, reader.u32()?)?;
        let feed_forward =
            decode_architecture("feed_forward", FeedForwardKind::from_code, reader.u32()?)?;
        let num_experts = reader.u32()? as usize;
        ModelConfig {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            max_seq_len,
            num_kv_heads,
            norm,
            position,
            feed_forward,
            num_experts,
            dropout: 0.0,
        }
    };

    let kind = if version >= 4 {
        reader.u32()?
    } else {
        TOKENIZER_CHAR
    };
    let tokenizer = match kind {
        TOKENIZER_CHAR => {
            let character_count = reader.u32()? as usize;
            if character_count != vocab_size {
                return Err(TrainError::InvalidVocabulary);
            }
            let mut characters = Vec::with_capacity(character_count);
            for _ in 0..character_count {
                let raw = reader.u32()?;
                characters.push(char::from_u32(raw).ok_or(TrainError::InvalidVocabulary)?);
            }
            Tokenizer::from(CharTokenizer::from_characters(characters)?)
        }
        TOKENIZER_BPE => {
            let merge_count = reader.u32()? as usize;
            ensure_limit("BPE merge count", merge_count as u64, MAX_VOCAB_SIZE as u64)?;
            let mut merges = Vec::with_capacity(merge_count);
            for _ in 0..merge_count {
                let left = reader.u32()?;
                let right = reader.u32()?;
                merges.push((left, right));
            }
            let tokenizer = BpeTokenizer::from_merges(merges)?;
            if tokenizer.vocab_size() != vocab_size {
                return Err(TrainError::InvalidVocabulary);
            }
            Tokenizer::from(tokenizer)
        }
        other => {
            return Err(TrainError::InvalidArchitecture {
                field: "tokenizer",
                value: other,
            });
        }
    };

    let model = TinyGpt::new(config, &mut Rng::new(0))?;

    let parameter_count = reader.u32()? as usize;
    let parameters = model.parameters();
    if parameter_count != parameters.len() {
        return Err(TrainError::ShapeMismatch {
            expected: vec![parameters.len()],
            actual: vec![parameter_count],
        });
    }

    for parameter in &parameters {
        let rank = reader.u32()? as usize;
        ensure_limit("parameter rank", rank as u64, MAX_PARAMETER_RANK as u64)?;
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(reader.u32()? as usize);
        }
        let expected = parameter.value().shape().to_vec();
        if shape != expected {
            return Err(TrainError::ShapeMismatch {
                expected,
                actual: shape,
            });
        }
        let length = checked_product(&shape)?;
        let mut data = Vec::with_capacity(length);
        if dtype == DTYPE_F16 {
            for _ in 0..length {
                data.push(mini_llm_tensor::f16_to_f32(reader.u16()?));
            }
        } else {
            for _ in 0..length {
                data.push(reader.f32()?);
            }
        }
        parameter.set_value(Tensor::new(data, shape)?)?;
    }

    let has_state = if version >= 4 {
        reader.u32()? != 0
    } else {
        // Version 3 always wrote the training state.
        version >= 3
    };

    let state = if has_state {
        let step = reader.u32()? as usize;
        let rng_state = reader.u64()?;
        let optimizer_step = reader.u32()?;
        let mut moments = Vec::with_capacity(2);
        for _ in 0..2 {
            let count = reader.u32()? as usize;
            if count != parameters.len() {
                return Err(TrainError::ShapeMismatch {
                    expected: vec![parameters.len()],
                    actual: vec![count],
                });
            }
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                let length = reader.u32()? as usize;
                ensure_limit(
                    "optimizer moment length",
                    length as u64,
                    MAX_PARAMETER_VALUES as u64,
                )?;
                let mut data = Vec::with_capacity(length);
                for _ in 0..length {
                    data.push(reader.f32()?);
                }
                values.push(data);
            }
            moments.push(values);
        }
        let second_moments = moments.pop().expect("two moment vectors");
        let first_moments = moments.pop().expect("two moment vectors");
        Some(TrainingState {
            step,
            rng_state,
            optimizer_step,
            first_moments,
            second_moments,
        })
    } else {
        None
    };

    Ok((model, tokenizer, state))
}

fn ensure_limit(field: &'static str, value: u64, limit: u64) -> Result<(), TrainError> {
    if value > limit {
        return Err(TrainError::CheckpointLimit {
            field,
            value,
            limit,
        });
    }
    Ok(())
}

fn checked_product(shape: &[usize]) -> Result<usize, TrainError> {
    let length = shape
        .iter()
        .try_fold(1usize, |product, &dimension| product.checked_mul(dimension));
    let length = length.ok_or(TrainError::CheckpointLimit {
        field: "parameter values",
        value: u64::MAX,
        limit: MAX_PARAMETER_VALUES as u64,
    })?;
    ensure_limit(
        "parameter values",
        length as u64,
        MAX_PARAMETER_VALUES as u64,
    )?;
    Ok(length)
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Decodes an architecture flag, reporting which field was invalid.
fn decode_architecture<T>(
    field: &'static str,
    decode: fn(u32) -> Option<T>,
    code: u32,
) -> Result<T, TrainError> {
    decode(code).ok_or(TrainError::InvalidArchitecture { field, value: code })
}

struct Reader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], TrainError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or(TrainError::Truncated)?;
        if end > self.data.len() {
            return Err(TrainError::Truncated);
        }
        let slice = &self.data[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, TrainError> {
        let bytes = self.take(4)?;
        let mut buffer = [0u8; 4];
        buffer.copy_from_slice(bytes);
        Ok(u32::from_le_bytes(buffer))
    }

    fn u64(&mut self) -> Result<u64, TrainError> {
        let bytes = self.take(8)?;
        let mut buffer = [0u8; 8];
        buffer.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(buffer))
    }

    fn u16(&mut self) -> Result<u16, TrainError> {
        let bytes = self.take(2)?;
        let mut buffer = [0u8; 2];
        buffer.copy_from_slice(bytes);
        Ok(u16::from_le_bytes(buffer))
    }

    fn f32(&mut self) -> Result<f32, TrainError> {
        let bytes = self.take(4)?;
        let mut buffer = [0u8; 4];
        buffer.copy_from_slice(bytes);
        Ok(f32::from_le_bytes(buffer))
    }
}
