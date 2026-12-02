//! A projection that is either plain or frozen with a trainable LoRA adapter.

use mini_llm_autograd::TensorValue;

use crate::{Linear, LoraLinear, Module, NnError, Rng};

/// Wraps a [`Linear`] layer, optionally with a low-rank adapter.
pub enum Projection {
    /// Plain dense layer; every weight is trainable.
    Dense(Linear),
    /// Frozen dense layer plus trainable `A`/`B` adapters.
    Lora(LoraLinear),
}

impl Projection {
    /// Wraps a dense layer.
    pub fn dense(layer: Linear) -> Self {
        Self::Dense(layer)
    }

    /// Runs the projection (base plus adapter, if any).
    pub fn forward(&self, input: &TensorValue) -> Result<TensorValue, NnError> {
        match self {
            Self::Dense(layer) => layer.forward(input),
            Self::Lora(layer) => layer.forward(input),
        }
    }

    /// Trainable tensors: the adapters for LoRA, the full layer otherwise.
    pub fn trainable(&self) -> Vec<TensorValue> {
        match self {
            Self::Dense(layer) => layer.parameters(),
            Self::Lora(layer) => layer.parameters(),
        }
    }

    /// Every tensor, base weights and adapters included.
    pub fn all(&self) -> Vec<TensorValue> {
        match self {
            Self::Dense(layer) => layer.parameters(),
            Self::Lora(layer) => layer.all_parameters(),
        }
    }

    /// Freezes this projection and adds an adapter with scale `alpha / rank`.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, NnError> {
        match self {
            Self::Dense(layer) => Ok(Self::Lora(LoraLinear::new(layer, rank, alpha, rng)?)),
            Self::Lora(layer) => Ok(Self::Lora(layer)),
        }
    }

    /// Folds the adapter into the base weight and becomes dense again.
    pub fn merged(self) -> Result<Self, NnError> {
        match self {
            Self::Dense(layer) => Ok(Self::Dense(layer)),
            Self::Lora(layer) => Ok(Self::Dense(layer.into_merged_base()?)),
        }
    }

    /// `(rank, scale)` when this projection carries an adapter.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        match self {
            Self::Dense(_) => None,
            Self::Lora(layer) => Some((layer.rank(), layer.scale())),
        }
    }

    /// Named adapters for `prefix`; empty for a dense projection.
    pub fn adapters(&self, prefix: &str) -> Vec<(String, TensorValue)> {
        match self {
            Self::Dense(_) => Vec::new(),
            Self::Lora(layer) => {
                let (down, up) = layer.adapter_tensors();
                vec![
                    (format!("{prefix}.lora_A"), down),
                    (format!("{prefix}.lora_B"), up),
                ]
            }
        }
    }
}

impl Projection {
    /// Quantizes the dense base weights for inference; LoRA adapters stay f32.
    pub fn quantize_int8(&mut self) -> Result<(), NnError> {
        match self {
            Self::Dense(layer) => layer.quantize_int8(),
            Self::Lora(_) => Ok(()),
        }
    }
}
