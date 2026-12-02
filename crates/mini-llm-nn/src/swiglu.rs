//! SwiGLU feed-forward layer: `W2 (SiLU(W1 x) ⊙ W3 x)`.

use mini_llm_autograd::TensorValue;
use mini_llm_random::Rng;

use crate::{Linear, Module, NnError, Projection};

/// The gated variant of the Transformer MLP.
///
/// Three projections instead of two, but the element-wise product with the
/// SiLU gate replaces the activation function and usually trains better.
pub struct SwiGlu {
    gate: Projection,
    up: Projection,
    down: Projection,
    hidden: usize,
    inner: usize,
}

impl SwiGlu {
    pub fn new(hidden: usize, inner: usize, rng: &mut Rng) -> Result<Self, NnError> {
        if hidden == 0 || inner == 0 {
            return Err(NnError::InvalidDimension {
                name: if hidden == 0 { "hidden" } else { "inner" },
                value: 0,
            });
        }
        Ok(Self {
            gate: Projection::dense(Linear::new(hidden, inner, rng)?),
            up: Projection::dense(Linear::new(hidden, inner, rng)?),
            down: Projection::dense(Linear::new(inner, hidden, rng)?),
            hidden,
            inner,
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn inner(&self) -> usize {
        self.inner
    }
}

impl SwiGlu {
    /// Freezes the projections and adds LoRA adapters to gate/up/down.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, NnError> {
        let Self {
            gate,
            up,
            down,
            hidden,
            inner,
        } = self;
        Ok(Self {
            gate: gate.with_lora(rank, alpha, rng)?,
            up: up.with_lora(rank, alpha, rng)?,
            down: down.with_lora(rank, alpha, rng)?,
            hidden,
            inner,
        })
    }

    /// Every tensor, base weights included.
    pub fn all_parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.gate.all();
        parameters.extend(self.up.all());
        parameters.extend(self.down.all());
        parameters
    }

    /// Folds LoRA adapters into the base weights.
    pub fn merged(self) -> Result<Self, NnError> {
        let Self {
            gate,
            up,
            down,
            hidden,
            inner,
        } = self;
        Ok(Self {
            gate: gate.merged()?,
            up: up.merged()?,
            down: down.merged()?,
            hidden,
            inner,
        })
    }

    /// `(rank, scale)` when the projections carry adapters.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        self.gate.lora_config()
    }

    /// Named LoRA adapters for `prefix`.
    pub fn lora_adapters(&self, prefix: &str) -> Vec<(String, TensorValue)> {
        let mut adapters = self.gate.adapters(&format!("{prefix}.gate_proj"));
        adapters.extend(self.up.adapters(&format!("{prefix}.up_proj")));
        adapters.extend(self.down.adapters(&format!("{prefix}.down_proj")));
        adapters
    }
}

impl Module for SwiGlu {
    fn forward(&self, input: &TensorValue) -> Result<TensorValue, NnError> {
        let gate = self.gate.forward(input)?;
        let activated = gate.mul(&gate.sigmoid()?)?;
        let up = self.up.forward(input)?;
        self.down.forward(&activated.mul(&up)?)
    }

    fn parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.gate.trainable();
        parameters.extend(self.up.trainable());
        parameters.extend(self.down.trainable());
        parameters
    }

    fn name(&self) -> &'static str {
        "swiglu"
    }

    fn summary(&self) -> String {
        format!(
            "swiglu({} -> {} -> {}) ({} params)",
            self.hidden,
            self.inner,
            self.hidden,
            self.num_parameters()
        )
    }
}

impl SwiGlu {
    /// Quantizes the three projections for inference.
    pub fn quantize_int8(&mut self) -> Result<(), NnError> {
        self.gate.quantize_int8()?;
        self.up.quantize_int8()?;
        self.down.quantize_int8()?;
        Ok(())
    }
}
