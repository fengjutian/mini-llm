//! A pre-norm Transformer decoder block with a selectable feed-forward network.

use mini_llm_autograd::TensorValue;
use mini_llm_nn::{Dropout, Linear, Module, Moe, Projection, Relu, Rng, SwiGlu};
use mini_llm_tensor::Tensor;

use crate::attention::{AttentionCache, CausalSelfAttention};
use crate::norm::NormLayer;
use crate::{FeedForwardKind, ModelConfig, ModelError};

/// `Linear(hidden, 4*hidden) -> ReLU -> Linear(4*hidden, hidden)`.
pub struct Mlp {
    expand: Projection,
    contract: Projection,
}

impl Mlp {
    pub fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self, ModelError> {
        let hidden = config.hidden_size;
        let inner = hidden * 4;
        Ok(Self {
            expand: Projection::dense(Linear::new(hidden, inner, rng)?),
            contract: Projection::dense(Linear::new(inner, hidden, rng)?),
        })
    }

    pub fn forward(&self, input: &TensorValue) -> Result<TensorValue, ModelError> {
        let hidden = Relu.forward(&self.expand.forward(input)?)?;
        Ok(self.contract.forward(&hidden)?)
    }

    pub fn parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.expand.trainable();
        parameters.extend(self.contract.trainable());
        parameters
    }
}

impl Mlp {
    /// (rank, scale) when the MLP carries adapters.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        self.expand.lora_config()
    }

    /// Freezes both projections and adds LoRA adapters.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, ModelError> {
        Ok(Self {
            expand: self.expand.with_lora(rank, alpha, rng)?,
            contract: self.contract.with_lora(rank, alpha, rng)?,
        })
    }

    /// Every tensor, base weights included.
    pub fn all_parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.expand.all();
        parameters.extend(self.contract.all());
        parameters
    }

    /// Folds LoRA adapters into the base weights.
    pub fn merged(self) -> Result<Self, ModelError> {
        Ok(Self {
            expand: self.expand.merged()?,
            contract: self.contract.merged()?,
        })
    }

    /// Named LoRA adapters for `prefix`.
    pub fn lora_adapters(&self, prefix: &str) -> Vec<(String, TensorValue)> {
        let mut adapters = self.expand.adapters(&format!("{prefix}.up_proj"));
        adapters.extend(self.contract.adapters(&format!("{prefix}.down_proj")));
        adapters
    }
}

impl FeedForward {
    /// (rank, scale) when the FFN carries adapters.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        match self {
            Self::Dense(layer) => layer.lora_config(),
            Self::Gated(layer) => layer.lora_config(),
            Self::Mixture(layer) => layer.lora_config(),
        }
    }

    /// Adds LoRA adapters to dense, gated and MoE expert FFNs.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, ModelError> {
        Ok(match self {
            Self::Dense(layer) => Self::Dense(layer.with_lora(rank, alpha, rng)?),
            Self::Gated(layer) => Self::Gated(layer.with_lora(rank, alpha, rng)?),
            Self::Mixture(layer) => Self::Mixture(layer.with_lora(rank, alpha, rng)?),
        })
    }

    /// Every tensor, base weights included.
    pub fn all_parameters(&self) -> Vec<TensorValue> {
        match self {
            Self::Dense(layer) => layer.all_parameters(),
            Self::Gated(layer) => layer.all_parameters(),
            Self::Mixture(layer) => layer.all_parameters(),
        }
    }

    /// Folds LoRA adapters into the base weights.
    pub fn merged(self) -> Result<Self, ModelError> {
        Ok(match self {
            Self::Dense(layer) => Self::Dense(layer.merged()?),
            Self::Gated(layer) => Self::Gated(layer.merged()?),
            Self::Mixture(layer) => Self::Mixture(layer.merged()?),
        })
    }

    /// Named LoRA adapters for `prefix`.
    pub fn lora_adapters(&self, prefix: &str) -> Vec<(String, TensorValue)> {
        match self {
            Self::Dense(layer) => layer.lora_adapters(prefix),
            Self::Gated(layer) => layer.lora_adapters(prefix),
            Self::Mixture(layer) => layer.lora_adapters(prefix),
        }
    }
}
enum FeedForward {
    Dense(Mlp),
    Gated(SwiGlu),
    Mixture(Moe),
}

impl FeedForward {
    fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self, ModelError> {
        let hidden = config.hidden_size;
        let inner = hidden * 4;
        if config.num_experts > 1 {
            let top_k = if config.num_experts >= 4 { 2 } else { 1 };
            return Ok(Self::Mixture(Moe::new(
                hidden,
                inner,
                config.num_experts,
                top_k,
                rng,
            )?));
        }
        Ok(match config.feed_forward {
            FeedForwardKind::Relu => Self::Dense(Mlp::new(config, rng)?),
            FeedForwardKind::SwiGlu => Self::Gated(SwiGlu::new(hidden, inner, rng)?),
        })
    }

    fn forward(&self, input: &TensorValue) -> Result<TensorValue, ModelError> {
        Ok(match self {
            Self::Dense(layer) => layer.forward(input)?,
            Self::Gated(layer) => layer.forward(input)?,
            Self::Mixture(layer) => layer.forward(input)?,
        })
    }

    fn parameters(&self) -> Vec<TensorValue> {
        match self {
            Self::Dense(layer) => layer.parameters(),
            Self::Gated(layer) => layer.parameters(),
            Self::Mixture(layer) => layer.all_parameters(),
        }
    }
}

/// Inference state for one block.
pub struct BlockCache {
    pub attention: AttentionCache,
}

impl BlockCache {
    pub fn new(config: &ModelConfig, batch: usize) -> Self {
        Self {
            attention: AttentionCache::new(
                batch,
                config.num_kv_heads,
                config.hidden_size / config.num_heads,
            ),
        }
    }
}

/// Pre-norm block: `x = x + attn(norm(x)); x = x + ffn(norm(x))`.
pub struct TransformerBlock {
    norm1: NormLayer,
    attention: CausalSelfAttention,
    norm2: NormLayer,
    feed_forward: FeedForward,
    dropout: Dropout,
    hidden_size: usize,
    num_heads: usize,
}

impl TransformerBlock {
    pub fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self, ModelError> {
        Ok(Self {
            norm1: NormLayer::new(config.norm, config.hidden_size)?,
            attention: CausalSelfAttention::new(config, rng)?,
            norm2: NormLayer::new(config.norm, config.hidden_size)?,
            feed_forward: FeedForward::new(config, rng)?,
            dropout: Dropout::new(config.dropout, rng.next_u64()),
            hidden_size: config.hidden_size,
            num_heads: config.num_heads,
        })
    }

    pub fn forward(
        &self,
        input: &TensorValue,
        batch: usize,
        seq: usize,
        mask: &TensorValue,
        positions: &[usize],
    ) -> Result<TensorValue, ModelError> {
        let normalized = self.norm1.forward(input)?;
        let attended = self
            .attention
            .forward(&normalized, batch, seq, mask, positions)?;
        let residual = input.add(&self.dropout.forward(&attended)?)?;

        let normalized = self.norm2.forward(&residual)?;
        let transformed = self.feed_forward.forward(&normalized)?;
        Ok(residual.add(&self.dropout.forward(&transformed)?)?)
    }

    /// Like [`TransformerBlock::forward`], also recording each attention matrix.
    pub fn forward_traced(
        &self,
        input: &TensorValue,
        batch: usize,
        seq: usize,
        mask: &TensorValue,
        positions: &[usize],
        capture: &mut Vec<Tensor>,
    ) -> Result<TensorValue, ModelError> {
        let normalized = self.norm1.forward(input)?;
        let attended =
            self.attention
                .forward_traced(&normalized, batch, seq, mask, positions, capture)?;
        let residual = input.add(&self.dropout.forward(&attended)?)?;

        let normalized = self.norm2.forward(&residual)?;
        let transformed = self.feed_forward.forward(&normalized)?;
        Ok(residual.add(&self.dropout.forward(&transformed)?)?)
    }

    /// Single-token forward pass that appends to the KV cache.
    pub fn forward_step(
        &self,
        input: &TensorValue,
        positions: &[usize],
        cache: &mut BlockCache,
    ) -> Result<TensorValue, ModelError> {
        let normalized = self.norm1.forward(input)?;
        let attended = self
            .attention
            .forward_step(&normalized, positions, &mut cache.attention)?;
        let residual = input.add(&self.dropout.forward(&attended)?)?;

        let normalized = self.norm2.forward(&residual)?;
        let transformed = self.feed_forward.forward(&normalized)?;
        Ok(residual.add(&self.dropout.forward(&transformed)?)?)
    }

    pub fn parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.norm1.parameters();
        parameters.extend(self.attention.parameters());
        parameters.extend(self.norm2.parameters());
        parameters.extend(self.feed_forward.parameters());
        parameters
    }

    /// Every tensor, base weights included (differs after [`Self::with_lora`]).
    pub fn all_parameters(&self) -> Vec<TensorValue> {
        let mut parameters = self.norm1.parameters();
        parameters.extend(self.attention.all_parameters());
        parameters.extend(self.norm2.parameters());
        parameters.extend(self.feed_forward.all_parameters());
        parameters
    }

    /// Freezes the attention projections and adds LoRA adapters to Q and V.
    /// Also adapts the dense/gated FFN; MoE experts stay dense.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, ModelError> {
        let Self {
            norm1,
            attention,
            norm2,
            feed_forward,
            dropout,
            hidden_size,
            num_heads,
        } = self;
        Ok(Self {
            norm1,
            attention: attention.with_lora(rank, alpha, rng)?,
            norm2,
            feed_forward: feed_forward.with_lora(rank, alpha, rng)?,
            dropout,
            hidden_size,
            num_heads,
        })
    }

    /// (rank, scale) when the attention or FFN carries adapters.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        self.attention
            .lora_config()
            .or_else(|| self.feed_forward.lora_config())
    }

    /// Folds LoRA adapters into the base attention weights.
    pub fn merged(self) -> Result<Self, ModelError> {
        let Self {
            norm1,
            attention,
            norm2,
            feed_forward,
            dropout,
            hidden_size,
            num_heads,
        } = self;
        Ok(Self {
            norm1,
            attention: attention.merged()?,
            norm2,
            feed_forward: feed_forward.merged()?,
            dropout,
            hidden_size,
            num_heads,
        })
    }

    /// Named LoRA adapters for layer `index`.
    pub fn lora_adapters(&self, index: usize) -> Vec<(String, TensorValue)> {
        let mut adapters = self
            .attention
            .lora_adapters(&format!("model.layers.{index}"));
        adapters.extend(
            self.feed_forward
                .lora_adapters(&format!("model.layers.{index}.mlp")),
        );
        adapters
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }
}

impl Mlp {
    /// Quantizes both projections for inference.
    pub fn quantize_int8(&mut self) -> Result<(), ModelError> {
        self.expand.quantize_int8()?;
        self.contract.quantize_int8()?;
        Ok(())
    }
}

impl FeedForward {
    /// Quantizes dense/gated projections; MoE experts stay f32.
    pub fn quantize_int8(&mut self) -> Result<(), ModelError> {
        match self {
            Self::Dense(layer) => layer.quantize_int8(),
            Self::Gated(layer) => Ok(layer.quantize_int8()?),
            Self::Mixture(_) => Ok(()),
        }
    }
}

impl TransformerBlock {
    /// Quantizes the attention projections and the FFN.
    pub fn quantize_int8(&mut self) -> Result<(), ModelError> {
        self.attention.quantize_int8()?;
        self.feed_forward.quantize_int8()?;
        Ok(())
    }
}
