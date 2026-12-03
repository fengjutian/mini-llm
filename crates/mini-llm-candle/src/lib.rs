//! Candle-backed TinyGpt training path.
//!
//! This crate is the accelerated sibling of the educational CPU stack: the
//! model is re-expressed with candle tensors so the same weights can be trained
//! on a GPU. The CPU implementation stays the reference; parity tests compare
//! both.
//!
//! The crate builds without any CUDA dependency on the CPU device. Enable the
//! `cuda` feature (and install the CUDA toolkit) to run on `Device::Cuda(0)`.

pub mod model;

use std::path::Path;

use candle_core::Device;
use mini_llm_data::Tokenizer;
use mini_llm_model::TinyGpt;
use mini_llm_nn::Rng;
use mini_llm_train::{load_checkpoint, save_checkpoint, save_training_checkpoint, TrainingState};

pub use model::{CandleError, CandleGpt, CandleTrainer, Result};

/// Resolves a user-facing device name.
///
/// `candle` is the CPU device used for parity/smoke runs; `cuda` requires the
/// `cuda` feature and a working NVIDIA driver.
pub fn device_from_name(name: &str) -> Result<Device> {
    match name {
        "cpu" | "candle" => Ok(Device::Cpu),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                // `cuda_if_available` silently falls back to the CPU device;
                // `new_cuda` makes `--device cuda` fail loudly instead.
                Ok(Device::new_cuda(0).map_err(|error| {
                    CandleError::new(format!("cannot open CUDA device 0: {error}"))
                })?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(CandleError::new(
                    "this build has no CUDA support; rebuild with `--features cuda`",
                ))
            }
        }
        other => Err(CandleError::new(format!(
            "unknown device `{other}`; expected cpu, candle or cuda"
        ))),
    }
}

/// Loads a native `.bin` checkpoint and copies its weights onto `device`.
pub fn load_native(path: impl AsRef<Path>, device: &Device) -> Result<(CandleGpt, Tokenizer)> {
    let (model, tokenizer) = load_checkpoint(path)
        .map_err(|error| CandleError::new(format!("cannot load checkpoint: {error}")))?;
    let candle = CandleGpt::from_tinygpt(&model, device)?;
    Ok((candle, tokenizer))
}

/// Writes a candle model back into the native checkpoint format.
///
/// The template supplies the config and the original CPU tensors; only their
/// values are replaced, so CLI flags and the file format stay shared with the
/// CPU path.
pub fn save_native(
    path: impl AsRef<Path>,
    candle: &CandleGpt,
    template: TinyGpt,
    tokenizer: &Tokenizer,
) -> Result<()> {
    let model = candle.to_tinygpt(template)?;
    save_checkpoint(path, &model, tokenizer)
        .map_err(|error| CandleError::new(format!("cannot save checkpoint: {error}")))
}

/// Like [`save_native`], but also writes the optimizer step/moments so the
/// CPU `train --resume` command can continue the run.
pub fn save_native_with_state(
    path: impl AsRef<Path>,
    candle: &CandleGpt,
    template: TinyGpt,
    tokenizer: &Tokenizer,
    state: &TrainingState,
) -> Result<()> {
    let model = candle.to_tinygpt(template)?;
    save_training_checkpoint(path, &model, tokenizer, state)
        .map_err(|error| CandleError::new(format!("cannot save checkpoint: {error}")))
}

/// Like [`save_native_with_state`], with f16 parameter storage.
pub fn save_native_with_state_f16(
    path: impl AsRef<Path>,
    candle: &CandleGpt,
    template: TinyGpt,
    tokenizer: &Tokenizer,
    state: &TrainingState,
) -> Result<()> {
    let model = candle.to_tinygpt(template)?;
    mini_llm_train::save_training_checkpoint_f16(path, &model, tokenizer, state)
        .map_err(|error| CandleError::new(format!("cannot save checkpoint: {error}")))
}

/// Builds the CPU template that matches `candle`'s config.
pub fn cpu_template(candle: &CandleGpt, seed: u64) -> Result<TinyGpt> {
    let mut rng = Rng::new(seed);
    Ok(TinyGpt::new(candle.config().clone(), &mut rng)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_and_candle_names_select_the_cpu_device() {
        for name in ["cpu", "candle"] {
            let device = device_from_name(name).unwrap();
            assert!(device.is_cpu(), "{name} should map to the CPU device");
        }
    }

    #[test]
    fn unknown_device_is_rejected() {
        let error = device_from_name("tpu").unwrap_err();
        assert!(error.to_string().contains("unknown device"));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_the_feature_explains_the_build_flag() {
        let error = device_from_name("cuda").unwrap_err();
        assert!(error.to_string().contains("--features cuda"));
    }
}
