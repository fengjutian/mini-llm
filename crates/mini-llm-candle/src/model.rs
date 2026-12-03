//! Candle re-implementation of [`mini_llm_model::TinyGpt`].
//!
//! The CPU stack stays the reference implementation. This module expresses the
//! same architecture with candle tensors so the weights of a native checkpoint
//! can be trained on a GPU and written back unchanged.
//!
//! Supported today: dense feed-forward (ReLU or SwiGLU), LayerNorm or RMSNorm,
//! learned positions or RoPE, multi-head or grouped-query attention, and
//! `dropout == 0`. MoE, LoRA and dropout are rejected with a clear error instead
//! of silently diverging from the CPU path.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::{Display, Formatter};

use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::ops::{log_softmax, sigmoid, softmax};
use mini_llm_model::{
    sample_from_logits, FeedForwardKind, ModelConfig, NormKind, PositionKind, Sampling, TinyGpt,
};
use mini_llm_tensor::Tensor as CpuTensor;
use mini_llm_train::TrainingState;

const NORM_EPS: f64 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;
/// Additive mask value. Matches the CPU reference (`-1e9`, not `-inf`).
const MASK_VALUE: f64 = -1e9;

/// Errors raised by the candle path.
#[derive(Debug)]
pub struct CandleError(String);

impl CandleError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for CandleError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CandleError {}

impl From<candle_core::Error> for CandleError {
    fn from(error: candle_core::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<mini_llm_model::ModelError> for CandleError {
    fn from(error: mini_llm_model::ModelError) -> Self {
        Self(error.to_string())
    }
}

impl From<mini_llm_model::ConfigError> for CandleError {
    fn from(error: mini_llm_model::ConfigError) -> Self {
        Self(error.to_string())
    }
}

impl From<mini_llm_tensor::TensorError> for CandleError {
    fn from(error: mini_llm_tensor::TensorError) -> Self {
        Self(error.to_string())
    }
}

impl From<mini_llm_autograd::AutogradError> for CandleError {
    fn from(error: mini_llm_autograd::AutogradError) -> Self {
        Self(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, CandleError>;

/// Per-layer key/value state for cached decode.
///
/// Keys are stored after RoPE and before grouped-query expansion, matching what
/// the full forward pass would recompute.
pub struct CandleCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl CandleCache {
    pub fn new(config: &ModelConfig) -> Self {
        Self {
            layers: vec![None; config.num_layers],
        }
    }

    pub fn len(&self) -> usize {
        self.layers
            .first()
            .and_then(|layer| layer.as_ref().map(|(keys, _)| keys.dim(2).unwrap_or(0)))
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A TinyGpt whose parameters and activations live on one candle device.
pub struct CandleGpt {
    config: ModelConfig,
    device: Device,
    weights: BTreeMap<String, Var>,
    /// Parameters in [`TinyGpt::parameters`] order, which is also the order used
    /// by [`mini_llm_train::TrainingState`] moments.
    order: Vec<String>,
    cos: Tensor,
    sin: Tensor,
    masks: RefCell<HashMap<usize, Tensor>>,
    training: std::cell::Cell<bool>,
    /// Frozen base plus trainable low-rank adapters, keyed by linear prefix.
    lora: BTreeMap<String, LoraPair>,
}

struct LoraPair {
    a: Var,
    b: Var,
    scale: f64,
}

impl CandleGpt {
    /// Copies every CPU parameter into a candle variable on `device`.
    pub fn from_tinygpt(model: &TinyGpt, device: &Device) -> Result<Self> {
        let config = model.config().clone();
        validate_config(&config)?;

        let names = model.parameter_names();
        let parameters = model.parameters();
        if names.len() != parameters.len() {
            return Err(CandleError::new(
                "LoRA-adapted models cannot be converted to the candle path",
            ));
        }

        let order = names.clone();
        let mut weights = BTreeMap::new();
        for (name, parameter) in names.into_iter().zip(parameters) {
            let value = parameter.value();
            let var = Var::from_slice(value.data(), value.shape().to_vec(), device)?;
            weights.insert(name, var);
        }

        let head_dim = config.hidden_size / config.num_heads;
        let (cos, sin) = rope_tables(head_dim, config.max_seq_len, device)?;

        Ok(Self {
            config,
            device: device.clone(),
            weights,
            order,
            cos,
            sin,
            masks: RefCell::new(HashMap::new()),
            training: std::cell::Cell::new(false),
            lora: BTreeMap::new(),
        })
    }

    /// Writes the candle weights back into a CPU model (used before saving a
    /// native checkpoint, so both paths share one on-disk format).
    pub fn to_tinygpt(&self, template: TinyGpt) -> Result<TinyGpt> {
        if !self.lora.is_empty() {
            return Err(CandleError::new(
                "merge LoRA adapters before exporting a native checkpoint",
            ));
        }
        let names = template.parameter_names();
        let parameters = template.parameters();
        if names.len() != parameters.len() {
            return Err(CandleError::new(
                "LoRA-adapted templates cannot receive candle weights",
            ));
        }
        for (name, parameter) in names.into_iter().zip(parameters) {
            let var = self.weights.get(&name).ok_or_else(|| {
                CandleError::new(format!("candle model is missing parameter {name}"))
            })?;
            let shape = var.shape().dims().to_vec();
            let data = var.flatten_all()?.to_vec1::<f32>()?;
            parameter.set_value(CpuTensor::new(data, shape)?)?;
        }
        Ok(template)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Enables residual dropout for the next forward passes.
    pub fn set_training(&self, training: bool) {
        self.training.set(training);
    }

    fn maybe_dropout(&self, input: &Tensor) -> Result<Tensor> {
        let probability = self.config.dropout;
        if probability <= 0.0 || !self.training.get() {
            return Ok(input.clone());
        }
        let keep = 1.0 - probability as f64;
        let mask = input
            .rand_like(0.0, 1.0)?
            .ge(keep)?
            .to_dtype(DType::F32)?
            .affine(1.0 / keep, 0.0)?;
        Ok(input.mul(&mask)?)
    }

    pub fn parameters(&self) -> Vec<Var> {
        if !self.lora.is_empty() {
            let mut adapters = Vec::with_capacity(self.lora.len() * 2);
            for pair in self.lora.values() {
                adapters.push(pair.a.clone());
                adapters.push(pair.b.clone());
            }
            return adapters;
        }
        self.order
            .iter()
            .filter_map(|name| self.weights.get(name).cloned())
            .collect()
    }

    pub fn parameter_names(&self) -> Vec<String> {
        if !self.lora.is_empty() {
            return self
                .lora
                .keys()
                .flat_map(|prefix| [format!("{prefix}.lora_a"), format!("{prefix}.lora_b")])
                .collect();
        }
        self.order.clone()
    }

    /// Adds zero-initialized LoRA adapters to Q/V and the FFN projections.
    ///
    /// The base weights stay frozen; [`Self::parameters`] switches to the
    /// adapters, matching the CPU `TinyGpt::with_lora` contract.
    pub fn with_lora(
        mut self,
        rank: usize,
        alpha: f32,
        rng: &mut mini_llm_nn::Rng,
    ) -> Result<Self> {
        if rank == 0 {
            return Err(CandleError::new("LoRA rank must be greater than zero"));
        }
        if !self.lora.is_empty() {
            return Ok(self);
        }
        let mut prefixes = Vec::new();
        for layer in 0..self.config.num_layers {
            let root = format!("model.layers.{layer}");
            prefixes.push(format!("{root}.self_attn.q_proj"));
            prefixes.push(format!("{root}.self_attn.v_proj"));
            if self.config.num_experts > 1 {
                for expert in 0..self.config.num_experts {
                    for projection in ["w1", "w3", "w2"] {
                        prefixes.push(format!(
                            "{root}.block_sparse_moe.experts.{expert}.{projection}"
                        ));
                    }
                }
            } else if self.config.feed_forward == FeedForwardKind::SwiGlu {
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    prefixes.push(format!("{root}.mlp.{projection}"));
                }
            } else {
                for projection in ["up_proj", "down_proj"] {
                    prefixes.push(format!("{root}.mlp.{projection}"));
                }
            }
        }

        let scale = alpha as f64 / rank as f64;
        for prefix in prefixes {
            let weight = self
                .weights
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| CandleError::new(format!("missing base weight for {prefix}")))?;
            let (input, output) = weight.as_tensor().dims2()?;
            let a: Vec<f32> = (0..input * rank).map(|_| rng.normal() * 0.02).collect();
            let a = Var::from_slice(&a, (input, rank), &self.device)?;
            let b = Var::zeros((rank, output), DType::F32, &self.device)?;
            self.lora.insert(prefix, LoraPair { a, b, scale });
        }
        Ok(self)
    }

    /// Folds every adapter into its base weight and drops the adapters.
    pub fn merge_lora(&mut self) -> Result<()> {
        let prefixes: Vec<String> = self.lora.keys().cloned().collect();
        for prefix in prefixes {
            let pair = self
                .lora
                .remove(&prefix)
                .ok_or_else(|| CandleError::new("missing adapter"))?;
            let update = pair
                .a
                .as_tensor()
                .matmul(pair.b.as_tensor())?
                .affine(pair.scale, 0.0)?;
            let weight = self
                .weights
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| CandleError::new(format!("missing base weight for {prefix}")))?;
            weight.set(&weight.as_tensor().add(&update)?)?;
        }
        Ok(())
    }

    fn adapter_output(&self, flat: &Tensor, prefix: &str) -> Result<Option<Tensor>> {
        let Some(pair) = self.lora.get(prefix) else {
            return Ok(None);
        };
        let update = flat
            .matmul(pair.a.as_tensor())?
            .matmul(pair.b.as_tensor())?
            .affine(pair.scale, 0.0)?;
        Ok(Some(update))
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.weights
            .get(name)
            .map(Var::as_tensor)
            .ok_or_else(|| CandleError::new(format!("missing parameter {name}")))
    }

    fn optional(&self, name: &str) -> Option<&Tensor> {
        self.weights.get(name).map(Var::as_tensor)
    }

    fn linear(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let weight = self.tensor(&format!("{prefix}.weight"))?;
        let (batch, seq, width) = input.dims3()?;
        let flat = input.reshape((batch * seq, width))?;
        let mut output = flat.matmul(weight)?;
        if let Some(bias) = self.optional(&format!("{prefix}.bias")) {
            output = output.broadcast_add(bias)?;
        }
        if let Some(update) = self.adapter_output(&flat, prefix)? {
            output = output.add(&update)?;
        }
        let out_width = output.dim(1)?;
        Ok(output.reshape((batch, seq, out_width))?)
    }

    fn linear_flat(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        let weight = self.tensor(&format!("{prefix}.weight"))?;
        let mut output = input.matmul(weight)?;
        if let Some(bias) = self.optional(&format!("{prefix}.bias")) {
            output = output.broadcast_add(bias)?;
        }
        if let Some(update) = self.adapter_output(input, prefix)? {
            output = output.add(&update)?;
        }
        Ok(output)
    }

    /// Feed-forward for both dense/gated and mixture-of-experts blocks.
    fn feed_forward(&self, input: &Tensor, root: &str) -> Result<Tensor> {
        if self.config.num_experts > 1 {
            return self.moe_forward(input, root);
        }
        match self.config.feed_forward {
            FeedForwardKind::SwiGlu => {
                let gate = self.linear(input, &format!("{root}.mlp.gate_proj"))?;
                let up = self.linear(input, &format!("{root}.mlp.up_proj"))?;
                let activated = gate.mul(&sigmoid(&gate)?)?;
                self.linear(&activated.mul(&up)?, &format!("{root}.mlp.down_proj"))
            }
            FeedForwardKind::Relu => {
                let up = self.linear(input, &format!("{root}.mlp.up_proj"))?;
                self.linear(&up.relu()?, &format!("{root}.mlp.down_proj"))
            }
        }
    }

    /// Dense-equivalent MoE: every expert runs, but the top-k mask zeroes the
    /// contributions the sparse CPU path would not compute. Mathematically the
    /// same as `Moe::forward_dense`.
    fn moe_forward(&self, input: &Tensor, root: &str) -> Result<Tensor> {
        let hidden = self.config.hidden_size;
        let experts = self.config.num_experts;
        let top_k = if experts >= 4 { 2 } else { 1 };
        let (batch, seq, _) = input.dims3()?;
        let rows = batch * seq;
        let flat = input.reshape((rows, hidden))?;

        let router = self.linear_flat(&flat, &format!("{root}.block_sparse_moe.gate"))?;
        let probabilities = softmax(&router, D::Minus1)?;
        let values = probabilities.to_vec2::<f32>()?;
        let mut mask = vec![0.0f32; rows * experts];
        for (row, row_values) in values.iter().enumerate() {
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&left, &right| row_values[right].total_cmp(&row_values[left]));
            for &expert in order.iter().take(top_k) {
                mask[row * experts + expert] = 1.0;
            }
        }
        let mask = Tensor::from_vec(mask, (rows, experts), &self.device)?;
        let gate = probabilities.mul(&mask)?;

        let mut output: Option<Tensor> = None;
        for expert in 0..experts {
            let prefix = format!("{root}.block_sparse_moe.experts.{expert}");
            let gate_proj = self.linear_flat(&flat, &format!("{prefix}.w1"))?;
            let up = self.linear_flat(&flat, &format!("{prefix}.w3"))?;
            let activated = gate_proj.mul(&sigmoid(&gate_proj)?)?;
            let down = self.linear_flat(&activated.mul(&up)?, &format!("{prefix}.w2"))?;
            let weight = gate.narrow(1, expert, 1)?;
            let contribution = down.broadcast_mul(&weight)?;
            output = Some(match output {
                Some(accumulated) => accumulated.add(&contribution)?,
                None => contribution,
            });
        }
        let output = output.ok_or_else(|| CandleError::new("MoE needs at least one expert"))?;
        Ok(output.reshape((batch, seq, hidden))?)
    }

    fn norm(&self, input: &Tensor, prefix: &str) -> Result<Tensor> {
        match self.config.norm {
            NormKind::RmsNorm => {
                let weight = self.tensor(&format!("{prefix}.weight"))?;
                let mean_square = input.sqr()?.mean_keepdim(D::Minus1)?;
                let denominator = mean_square.affine(1.0, NORM_EPS)?.sqrt()?;
                let normalized = input.broadcast_div(&denominator)?;
                Ok(normalized.broadcast_mul(weight)?)
            }
            NormKind::LayerNorm => {
                let weight = self.tensor(&format!("{prefix}.weight"))?;
                let bias = self.tensor(&format!("{prefix}.bias"))?;
                let mean = input.mean_keepdim(D::Minus1)?;
                let centered = input.broadcast_sub(&mean)?;
                let variance = centered.sqr()?.mean_keepdim(D::Minus1)?;
                let denominator = variance.affine(1.0, NORM_EPS)?.sqrt()?;
                let normalized = centered.broadcast_div(&denominator)?;
                Ok(normalized.broadcast_mul(weight)?.broadcast_add(bias)?)
            }
        }
    }

    fn mask(&self, seq: usize) -> Result<Tensor> {
        if let Some(mask) = self.masks.borrow().get(&seq) {
            return Ok(mask.clone());
        }
        let mut data = vec![0.0f32; seq * seq];
        for row in 0..seq {
            for column in (row + 1)..seq {
                data[row * seq + column] = MASK_VALUE as f32;
            }
        }
        let mask = Tensor::from_vec(data, (1, 1, seq, seq), &self.device)?;
        self.masks.borrow_mut().insert(seq, mask.clone());
        Ok(mask)
    }

    fn rope(&self, input: &Tensor, seq: usize) -> Result<Tensor> {
        // `input` is `[batch, heads, seq, head_dim]`.
        let (batch, heads, _, head_dim) = input.dims4()?;
        if head_dim % 2 != 0 {
            return Err(CandleError::new("RoPE needs an even head dimension"));
        }
        let cos = self
            .cos
            .narrow(0, 0, seq)?
            .reshape((1, 1, seq, head_dim / 2))?;
        let sin = self
            .sin
            .narrow(0, 0, seq)?
            .reshape((1, 1, seq, head_dim / 2))?;
        let paired = input.reshape((batch, heads, seq, head_dim / 2, 2))?;
        let even = paired.narrow(4, 0, 1)?.squeeze(4)?;
        let odd = paired.narrow(4, 1, 1)?.squeeze(4)?;
        let rotated_even = even
            .broadcast_mul(&cos)?
            .broadcast_sub(&odd.broadcast_mul(&sin)?)?;
        let rotated_odd = even
            .broadcast_mul(&sin)?
            .broadcast_add(&odd.broadcast_mul(&cos)?)?;
        let joined = Tensor::cat(&[rotated_even.unsqueeze(4)?, rotated_odd.unsqueeze(4)?], 4)?;
        Ok(joined.flatten_from(3)?)
    }

    fn expand_kv(&self, input: &Tensor, group: usize) -> Result<Tensor> {
        if group == 1 {
            return Ok(input.clone());
        }
        let (batch, kv_heads, seq, head_dim) = input.dims4()?;
        Ok(input
            .unsqueeze(2)?
            .broadcast_as((batch, kv_heads, group, seq, head_dim))?
            .contiguous()?
            .reshape((batch, kv_heads * group, seq, head_dim))?)
    }

    fn forward_layer(
        &self,
        input: &Tensor,
        batch: usize,
        seq: usize,
        layer: usize,
    ) -> Result<Tensor> {
        let hidden = self.config.hidden_size;
        let heads = self.config.num_heads;
        let kv_heads = self.config.num_kv_heads;
        let head_dim = hidden / heads;
        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();

        let root = format!("model.layers.{layer}");

        let normalized = self.norm(input, &format!("{root}.input_layernorm"))?;
        let q = self.linear(&normalized, &format!("{root}.self_attn.q_proj"))?;
        let k = self.linear(&normalized, &format!("{root}.self_attn.k_proj"))?;
        let v = self.linear(&normalized, &format!("{root}.self_attn.v_proj"))?;

        let mut q = q
            .reshape((batch, seq, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k
            .reshape((batch, seq, kv_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((batch, seq, kv_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        if self.config.position == PositionKind::Rope {
            q = self.rope(&q, seq)?;
            k = self.rope(&k, seq)?;
        }

        let k = self.expand_kv(&k, group)?;
        let v = self.expand_kv(&v, group)?;
        let scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        let scores = scores.broadcast_add(&self.mask(seq)?)?;
        let probabilities = softmax(&scores, D::Minus1)?;
        let attended = probabilities.matmul(&v)?;
        let merged = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, hidden))?;
        let attended = self.linear(&merged, &format!("{root}.self_attn.o_proj"))?;
        let residual = input.add(&self.maybe_dropout(&attended)?)?;

        let normalized = self.norm(&residual, &format!("{root}.post_attention_layernorm"))?;
        let transformed = self.feed_forward(&normalized, &root)?;
        Ok(residual.add(&self.maybe_dropout(&transformed)?)?)
    }

    /// Runs the model on `tokens` shaped `[batch, seq]` (flattened row-major).
    ///
    /// Returns logits of shape `[batch * seq, vocab_size]`, like the CPU path.
    pub fn forward(&self, tokens: &[usize], batch: usize) -> Result<Tensor> {
        if batch == 0 || tokens.is_empty() || tokens.len() % batch != 0 {
            return Err(CandleError::new("tokens must divide evenly into batches"));
        }
        let seq = tokens.len() / batch;
        if seq > self.config.max_seq_len {
            return Err(CandleError::new("sequence is longer than max_seq_len"));
        }
        if let Some(index) = tokens
            .iter()
            .find(|&&index| index >= self.config.vocab_size)
        {
            return Err(CandleError::new(format!("token {index} is out of range")));
        }

        let hidden = self.config.hidden_size;
        let device = &self.device;
        let ids: Vec<u32> = tokens.iter().map(|&token| token as u32).collect();
        let ids = Tensor::from_vec(ids, (batch, seq), device)?;

        let token_embedding = self.tensor("model.embed_tokens.weight")?;
        let flat = ids.flatten_all()?;
        let mut x = token_embedding
            .index_select(&flat, 0)?
            .reshape((batch, seq, hidden))?;

        if self.config.position == PositionKind::Learned {
            let position_embedding = self.tensor("model.embed_positions.weight")?;
            let positions: Vec<u32> = (0..batch)
                .flat_map(|_| (0..seq).map(|position| position as u32))
                .collect();
            let positions = Tensor::from_vec(positions, (batch * seq,), device)?;
            let embedded = position_embedding
                .index_select(&positions, 0)?
                .reshape((batch, seq, hidden))?;
            x = x.add(&embedded)?;
        }

        for layer in 0..self.config.num_layers {
            x = self.forward_layer(&x, batch, seq, layer)?;
        }

        x = self.norm(&x, "model.norm")?;
        let logits = x
            .reshape((batch * seq, hidden))?
            .matmul(self.tensor("lm_head.weight")?)?;
        Ok(logits)
    }

    /// Mean cross-entropy over every target position.
    pub fn loss(&self, tokens: &[usize], targets: &[usize], batch: usize) -> Result<Tensor> {
        if targets.len() != tokens.len() {
            return Err(CandleError::new(
                "tokens and targets must have equal length",
            ));
        }
        let logits = self.forward(tokens, batch)?;
        let log_probs = log_softmax(&logits, 1)?;
        let targets: Vec<u32> = targets.iter().map(|&target| target as u32).collect();
        let target_count = targets.len();
        let targets = Tensor::from_vec(targets, (target_count, 1), &self.device)?;
        let picked = log_probs.gather(&targets, 1)?.squeeze(1)?.neg()?;
        Ok(picked.mean_all()?)
    }

    /// Weighted cross-entropy for SFT: positions with weight 0 are masked out
    /// and the loss is divided by the total weight.
    pub fn loss_weighted(
        &self,
        tokens: &[usize],
        targets: &[usize],
        weights: &[f32],
        batch: usize,
    ) -> Result<Tensor> {
        if targets.len() != tokens.len() || weights.len() != tokens.len() {
            return Err(CandleError::new(
                "tokens, targets and weights must have equal length",
            ));
        }
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err(CandleError::new(
                "loss weights must be finite and non-negative",
            ));
        }
        let total: f32 = weights.iter().sum();
        if total <= 0.0 {
            return Err(CandleError::new("loss weights sum to zero"));
        }

        let logits = self.forward(tokens, batch)?;
        let log_probs = log_softmax(&logits, 1)?;
        let targets: Vec<u32> = targets.iter().map(|&target| target as u32).collect();
        let count = targets.len();
        let targets = Tensor::from_vec(targets, (count, 1), &self.device)?;
        let picked = log_probs.gather(&targets, 1)?.squeeze(1)?.neg()?;
        let weights = Tensor::from_vec(weights.to_vec(), (count,), &self.device)?;
        let denominator = weights.sum_all()?;
        Ok(picked.mul(&weights)?.sum_all()?.div(&denominator)?)
    }

    /// Sum of next-token log-probabilities over a full sequence.
    ///
    /// `weights[t]` weights the prediction of `tokens[t + 1]` (so prompt
    /// positions use 0 and response positions use 1). Used by DPO.
    pub fn sequence_log_prob(
        &self,
        tokens: &[usize],
        batch: usize,
        weights: &[f32],
    ) -> Result<Tensor> {
        if tokens.len() < 2 {
            return Err(CandleError::new("sequence needs at least two tokens"));
        }
        if weights.len() != tokens.len() {
            return Err(CandleError::new("sequence and weight lengths must match"));
        }
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            return Err(CandleError::new(
                "sequence weights must be finite and non-negative",
            ));
        }

        let logits = self.forward(tokens, batch)?;
        let log_probs = log_softmax(&logits, 1)?;
        let rows = tokens.len() - 1;
        let log_probs = log_probs.narrow(0, 0, rows)?;
        let targets: Vec<u32> = tokens[1..].iter().map(|&token| token as u32).collect();
        let targets = Tensor::from_vec(targets, (rows, 1), &self.device)?;
        let picked = log_probs.gather(&targets, 1)?.squeeze(1)?;
        let weights = Tensor::from_vec(weights[1..].to_vec(), (rows,), &self.device)?;
        Ok(picked.mul(&weights)?.sum_all()?)
    }

    fn rope_at(&self, input: &Tensor, position: usize) -> Result<Tensor> {
        let (batch, heads, seq, head_dim) = input.dims4()?;
        if head_dim % 2 != 0 {
            return Err(CandleError::new("RoPE needs an even head dimension"));
        }
        let cos = self
            .cos
            .narrow(0, position, 1)?
            .reshape((1, 1, 1, head_dim / 2))?;
        let sin = self
            .sin
            .narrow(0, position, 1)?
            .reshape((1, 1, 1, head_dim / 2))?;
        let paired = input.reshape((batch, heads, seq, head_dim / 2, 2))?;
        let even = paired.narrow(4, 0, 1)?.squeeze(4)?;
        let odd = paired.narrow(4, 1, 1)?.squeeze(4)?;
        let rotated_even = even
            .broadcast_mul(&cos)?
            .broadcast_sub(&odd.broadcast_mul(&sin)?)?;
        let rotated_odd = even
            .broadcast_mul(&sin)?
            .broadcast_add(&odd.broadcast_mul(&cos)?)?;
        let joined = Tensor::cat(&[rotated_even.unsqueeze(4)?, rotated_odd.unsqueeze(4)?], 4)?;
        Ok(joined.flatten_from(3)?)
    }

    fn forward_layer_step(
        &self,
        input: &Tensor,
        position: usize,
        cache: &mut CandleCache,
        layer: usize,
    ) -> Result<Tensor> {
        let hidden = self.config.hidden_size;
        let heads = self.config.num_heads;
        let kv_heads = self.config.num_kv_heads;
        let head_dim = hidden / heads;
        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();

        let root = format!("model.layers.{layer}");
        let normalized = self.norm(input, &format!("{root}.input_layernorm"))?;
        let q = self.linear(&normalized, &format!("{root}.self_attn.q_proj"))?;
        let k = self.linear(&normalized, &format!("{root}.self_attn.k_proj"))?;
        let v = self.linear(&normalized, &format!("{root}.self_attn.v_proj"))?;

        let batch = q.dim(0)?;
        let mut q = q
            .reshape((batch, 1, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k
            .reshape((batch, 1, kv_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((batch, 1, kv_heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        if self.config.position == PositionKind::Rope {
            q = self.rope_at(&q, position)?;
            k = self.rope_at(&k, position)?;
        }

        let (keys, values) = match &cache.layers[layer] {
            Some((cached_keys, cached_values)) => (
                Tensor::cat(&[cached_keys, &k], 2)?,
                Tensor::cat(&[cached_values, &v], 2)?,
            ),
            None => (k.clone(), v.clone()),
        };
        cache.layers[layer] = Some((keys.clone(), values.clone()));

        let keys = self.expand_kv(&keys, group)?;
        let values = self.expand_kv(&values, group)?;
        let scores = q
            .matmul(&keys.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        let probabilities = softmax(&scores, D::Minus1)?;
        let attended = probabilities.matmul(&values)?;
        let merged = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, 1, hidden))?;
        let attended = self.linear(&merged, &format!("{root}.self_attn.o_proj"))?;
        let residual = input.add(&self.maybe_dropout(&attended)?)?;

        let normalized = self.norm(&residual, &format!("{root}.post_attention_layernorm"))?;
        let transformed = self.feed_forward(&normalized, &root)?;
        Ok(residual.add(&self.maybe_dropout(&transformed)?)?)
    }

    /// One token per batch row, all at the same absolute `position`.
    ///
    /// Appends the new keys/values to `cache` and returns logits
    /// `[batch, vocab_size]`.
    pub fn forward_step(
        &self,
        tokens: &[usize],
        position: usize,
        cache: &mut CandleCache,
    ) -> Result<Tensor> {
        if tokens.is_empty() {
            return Err(CandleError::new("forward_step needs at least one token"));
        }
        if position >= self.config.max_seq_len {
            return Err(CandleError::new("position exceeds max_seq_len"));
        }
        if cache.layers.len() != self.config.num_layers {
            return Err(CandleError::new("cache does not match the model"));
        }
        if let Some(index) = tokens
            .iter()
            .find(|&&index| index >= self.config.vocab_size)
        {
            return Err(CandleError::new(format!("token {index} is out of range")));
        }

        let batch = tokens.len();
        let hidden = self.config.hidden_size;
        let ids: Vec<u32> = tokens.iter().map(|&token| token as u32).collect();
        let ids = Tensor::from_vec(ids, (batch, 1), &self.device)?;
        let token_embedding = self.tensor("model.embed_tokens.weight")?;
        let mut x = token_embedding
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((batch, 1, hidden))?;

        if self.config.position == PositionKind::Learned {
            let position_embedding = self.tensor("model.embed_positions.weight")?;
            let positions = Tensor::from_vec(vec![position as u32; batch], (batch,), &self.device)?;
            let embedded = position_embedding
                .index_select(&positions, 0)?
                .reshape((batch, 1, hidden))?;
            x = x.add(&embedded)?;
        }

        for layer in 0..self.config.num_layers {
            x = self.forward_layer_step(&x, position, cache, layer)?;
        }
        x = self.norm(&x, "model.norm")?;
        Ok(x.reshape((batch, hidden))?
            .matmul(self.tensor("lm_head.weight")?)?)
    }

    /// Batched cached generation.
    ///
    /// Prompts must share a length (the CLI duplicates one prompt for
    /// `--batch`). Stops are token sequences and are kept in the result, like
    /// the CPU generator.
    pub fn generate_batch_cached(
        &self,
        prompts: &[Vec<usize>],
        max_new: usize,
        sampling: Sampling,
        rng: &mut mini_llm_nn::Rng,
        stops: &[Vec<usize>],
    ) -> Result<Vec<Vec<usize>>> {
        if prompts.is_empty() {
            return Err(CandleError::new("at least one prompt is required"));
        }
        if prompts.iter().any(|prompt| prompt.is_empty()) {
            return Err(CandleError::new("prompt must not be empty"));
        }
        let mut window: Vec<Vec<usize>> = prompts
            .iter()
            .map(|prompt| {
                let start = prompt.len().saturating_sub(self.config.max_seq_len);
                prompt[start..].to_vec()
            })
            .collect();
        let seq = window[0].len();
        if window.iter().any(|prompt| prompt.len() != seq) {
            return Err(CandleError::new(
                "batched prompts must all have the same length",
            ));
        }

        let budget = max_new.min(self.config.max_seq_len.saturating_sub(seq));
        let mut cache = CandleCache::new(&self.config);
        let mut logits = None;
        for position in 0..seq {
            let tokens: Vec<usize> = window.iter().map(|prompt| prompt[position]).collect();
            logits = Some(self.forward_step(&tokens, position, &mut cache)?);
        }
        let mut logits =
            logits.ok_or_else(|| CandleError::new("prompt must contain at least one token"))?;

        let mut finished = vec![false; window.len()];
        for offset in 0..budget {
            let rows = logits.to_vec2::<f32>()?;
            for (index, prompt) in window.iter_mut().enumerate() {
                if finished[index] {
                    continue;
                }
                let mut values = rows[index].clone();
                if sampling.repetition_penalty != 1.0 {
                    penalize_repeats(
                        &mut values,
                        prompt,
                        self.config.vocab_size,
                        sampling.repetition_penalty,
                    );
                }
                let next = sample_from_logits(&values, sampling, rng)?;
                prompt.push(next);
                if stops
                    .iter()
                    .any(|stop| !stop.is_empty() && prompt.ends_with(stop))
                {
                    finished[index] = true;
                }
            }
            if finished.iter().all(|done| *done) {
                break;
            }

            let position = seq + offset;
            let current: Vec<usize> = window
                .iter()
                .map(|prompt| *prompt.last().expect("non-empty prompt"))
                .collect();
            logits = self.forward_step(&current, position, &mut cache)?;
        }
        Ok(window)
    }

    /// Single-prompt cached generation.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        temperature: f32,
        rng: &mut mini_llm_nn::Rng,
    ) -> Result<Vec<usize>> {
        let generated = self.generate_batch_cached(
            std::slice::from_ref(&prompt.to_vec()),
            max_new,
            Sampling::with_temperature(temperature),
            rng,
            &[],
        )?;
        Ok(generated.into_iter().next().expect("one prompt"))
    }
}

/// A stateful AdamW loop around [`CandleGpt`].
///
/// The optimizer is implemented here (rather than with `candle_nn::AdamW`) so
/// the first/second moments can be exported in `TrainingState` order. That is
/// what makes a candle checkpoint resumable by the CPU trainer.
pub struct CandleTrainer {
    model: CandleGpt,
    moments: Vec<Option<(Tensor, Tensor)>>,
    step: usize,
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    /// Global gradient-norm clip, matching the CPU trainer's default.
    grad_clip: Option<f64>,
    /// Micro-batches summed before one optimizer update.
    accumulation: usize,
    pending: Vec<Option<Tensor>>,
    pending_count: usize,
    pending_loss: f32,
}

impl CandleTrainer {
    pub fn new(model: CandleGpt, learning_rate: f64) -> Result<Self> {
        let count = model.parameters().len();
        Ok(Self {
            model,
            moments: vec![None; count],
            step: 0,
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_clip: Some(1.0),
            accumulation: 1,
            pending: vec![None; count],
            pending_count: 0,
            pending_loss: 0.0,
        })
    }

    /// Sets how many micro-batches are averaged into one optimizer update.
    pub fn set_accumulation(&mut self, steps: usize) {
        self.accumulation = steps.max(1);
    }

    pub fn accumulation_steps(&self) -> usize {
        self.accumulation
    }

    /// Sets the global gradient-norm clip (`None` disables it).
    pub fn set_grad_clip(&mut self, clip: Option<f64>) {
        self.grad_clip = clip;
    }

    pub fn model(&self) -> &CandleGpt {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut CandleGpt {
        &mut self.model
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }

    pub fn set_weight_decay(&mut self, weight_decay: f64) {
        self.weight_decay = weight_decay;
    }

    /// Computes one micro-batch's gradients and adds them to the pending set.
    pub fn accumulate_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
    ) -> Result<f32> {
        self.model.set_training(true);
        let loss = self.model.loss(tokens, targets, batch);
        self.model.set_training(false);
        self.accumulate_loss(loss?)
    }

    /// Masked micro-batch for SFT; weights come from `Batch::weights`.
    pub fn accumulate_step_weighted(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        weights: &[f32],
        batch: usize,
    ) -> Result<f32> {
        self.model.set_training(true);
        let loss = self.model.loss_weighted(tokens, targets, weights, batch);
        self.model.set_training(false);
        self.accumulate_loss(loss?)
    }

    fn accumulate_loss(&mut self, loss: Tensor) -> Result<f32> {
        let value = loss.to_scalar::<f32>()?;
        let grads = loss.backward()?;

        let parameters = self.model.parameters();
        for (index, parameter) in parameters.iter().enumerate() {
            let Some(grad) = grads.get(parameter) else {
                continue;
            };
            let grad = grad.detach();
            self.pending[index] = Some(match self.pending[index].take() {
                Some(accumulated) => accumulated.add(&grad)?,
                None => grad,
            });
        }
        self.pending_count += 1;
        self.pending_loss += value;
        Ok(value)
    }

    /// Averages pending gradients and applies one optimizer update.
    ///
    /// Returns the mean loss of the micro-batches in this update.
    pub fn commit_step(&mut self) -> Result<f32> {
        if self.pending_count == 0 {
            return Err(CandleError::new("no accumulated gradients to apply"));
        }
        let count = self.pending_count as f64;
        let grads = self.pending.clone();
        let scale = self.clip_scale(&grads)? / count;
        let loss = self.pending_loss / count as f32;
        self.step += 1;
        self.apply(&grads, scale)?;
        self.pending = vec![None; grads.len()];
        self.pending_count = 0;
        self.pending_loss = 0.0;
        Ok(loss)
    }

    /// One micro-batch and one optimizer update.
    pub fn train_step(&mut self, tokens: &[usize], targets: &[usize], batch: usize) -> Result<f32> {
        self.accumulate_step(tokens, targets, batch)?;
        self.commit_step()
    }

    /// Backpropagates an arbitrary scalar loss and applies one optimizer update.
    ///
    /// Used by preference objectives (DPO/GRPO) that build their own loss.
    pub fn optimizer_step(&mut self, loss: &Tensor) -> Result<f32> {
        let value = loss.to_scalar::<f32>()?;
        let grads = loss.backward()?;
        let parameters = self.model.parameters();
        let mut collected: Vec<Option<Tensor>> = Vec::with_capacity(parameters.len());
        for parameter in parameters.iter() {
            collected.push(grads.get(parameter).map(Tensor::detach));
        }
        self.step += 1;
        let scale = self.clip_scale(&collected)?;
        self.apply(&collected, scale)?;
        Ok(value)
    }

    /// Factor that keeps the global gradient norm at or below the clip value.
    fn clip_scale(&self, grads: &[Option<Tensor>]) -> Result<f64> {
        let Some(clip) = self.grad_clip else {
            return Ok(1.0);
        };
        let mut total: Option<Tensor> = None;
        for grad in grads.iter().flatten() {
            let squared = grad.sqr()?.sum_all()?;
            total = Some(match total {
                Some(accumulated) => accumulated.add(&squared)?,
                None => squared,
            });
        }
        let Some(total) = total else {
            return Ok(1.0);
        };
        let norm = total.sqrt()?.to_scalar::<f32>()? as f64;
        Ok(if norm > clip { clip / norm } else { 1.0 })
    }

    fn apply(&mut self, grads: &[Option<Tensor>], scale: f64) -> Result<()> {
        let parameters = self.model.parameters();
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let step = self.step as i32;
        let correction1 = 1.0 - beta1.powi(step);
        let correction2 = 1.0 - beta2.powi(step);
        let learning_rate = self.learning_rate;
        let decay = 1.0 - learning_rate * self.weight_decay;

        for (index, parameter) in parameters.iter().enumerate() {
            let Some(grad) = grads.get(index).and_then(|grad| grad.as_ref()) else {
                continue;
            };
            let grad = if scale == 1.0 {
                grad.clone()
            } else {
                grad.affine(scale, 0.0)?
            };
            let (first, second) = match &self.moments[index] {
                Some((first, second)) => (
                    first
                        .affine(beta1, 0.0)?
                        .add(&grad.affine(1.0 - beta1, 0.0)?)?,
                    second
                        .affine(beta2, 0.0)?
                        .add(&grad.sqr()?.affine(1.0 - beta2, 0.0)?)?,
                ),
                None => (
                    grad.affine(1.0 - beta1, 0.0)?,
                    grad.sqr()?.affine(1.0 - beta2, 0.0)?,
                ),
            };
            let first_hat = first.affine(1.0 / correction1, 0.0)?;
            let second_hat = second.affine(1.0 / correction2, 0.0)?;
            let denominator = second_hat.sqrt()?.affine(1.0, self.eps)?;
            let update = first_hat.div(&denominator)?.affine(learning_rate, 0.0)?;
            let decayed = parameter.as_tensor().affine(decay, 0.0)?;
            parameter.set(&decayed.sub(&update)?)?;
            self.moments[index] = Some((first, second));
        }
        Ok(())
    }

    /// Moments in `TinyGpt::parameters` order; unused slots are zeros.
    pub fn export_moments(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let parameters = self.model.parameters();
        let mut first_moments = Vec::with_capacity(parameters.len());
        let mut second_moments = Vec::with_capacity(parameters.len());
        for (index, parameter) in parameters.iter().enumerate() {
            match &self.moments[index] {
                Some((first, second)) => {
                    first_moments.push(
                        first
                            .flatten_all()
                            .and_then(|value| value.to_vec1::<f32>())
                            .unwrap_or_else(|_| vec![0.0; parameter.elem_count()]),
                    );
                    second_moments.push(
                        second
                            .flatten_all()
                            .and_then(|value| value.to_vec1::<f32>())
                            .unwrap_or_else(|_| vec![0.0; parameter.elem_count()]),
                    );
                }
                None => {
                    first_moments.push(vec![0.0; parameter.elem_count()]);
                    second_moments.push(vec![0.0; parameter.elem_count()]);
                }
            }
        }
        (first_moments, second_moments)
    }

    pub fn import_moments(&mut self, first: &[Vec<f32>], second: &[Vec<f32>]) -> Result<()> {
        let parameters = self.model.parameters();
        if first.len() != parameters.len() || second.len() != parameters.len() {
            return Err(CandleError::new("optimizer state has the wrong length"));
        }
        for (index, parameter) in parameters.iter().enumerate() {
            let shape = parameter.shape().dims().to_vec();
            if first[index].len() != parameter.elem_count()
                || second[index].len() != parameter.elem_count()
            {
                return Err(CandleError::new("optimizer state has the wrong shape"));
            }
            let device = parameter.device();
            let first = Tensor::from_vec(first[index].clone(), shape.clone(), device)?;
            let second = Tensor::from_vec(second[index].clone(), shape, device)?;
            self.moments[index] = Some((first, second));
        }
        Ok(())
    }

    /// Snapshot compatible with `mini_llm_train::TrainingState`.
    pub fn training_state(&self, rng_state: u64) -> TrainingState {
        let (first_moments, second_moments) = self.export_moments();
        TrainingState {
            step: self.step,
            rng_state,
            optimizer_step: self.step as u32,
            first_moments,
            second_moments,
        }
    }

    /// Restores step and Adam moments; weights are restored by the caller
    /// through the checkpoint's CPU model.
    pub fn restore_state(&mut self, state: &TrainingState) -> Result<()> {
        self.import_moments(&state.first_moments, &state.second_moments)?;
        self.step = state.optimizer_step as usize;
        Ok(())
    }
}

fn penalize_repeats(values: &mut [f32], history: &[usize], vocab: usize, penalty: f32) {
    let mut seen = std::collections::HashSet::new();
    for &token in history {
        if token >= vocab || token >= values.len() || !seen.insert(token) {
            continue;
        }
        if values[token] >= 0.0 {
            values[token] /= penalty;
        } else {
            values[token] *= penalty;
        }
    }
}

fn validate_config(config: &ModelConfig) -> Result<()> {
    config.validate()?;
    if config.num_experts > 1 {
        let top_k = if config.num_experts >= 4 { 2 } else { 1 };
        if top_k > config.num_experts {
            return Err(CandleError::new("MoE top-k exceeds the expert count"));
        }
    }
    if config.position == PositionKind::Rope {
        let head_dim = config.hidden_size / config.num_heads;
        if head_dim % 2 != 0 {
            return Err(CandleError::new("RoPE needs an even head dimension"));
        }
    }
    Ok(())
}

fn rope_tables(head_dim: usize, max_seq: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; max_seq * half];
    let mut sin = vec![0.0f32; max_seq * half];
    for position in 0..max_seq {
        for index in 0..half {
            let frequency = 1.0 / ROPE_BASE.powf(2.0 * index as f32 / head_dim as f32);
            let angle = position as f32 * frequency;
            cos[position * half + index] = angle.cos();
            sin[position * half + index] = angle.sin();
        }
    }
    Ok((
        Tensor::from_vec(cos, (max_seq, half), device)?,
        Tensor::from_vec(sin, (max_seq, half), device)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mini_llm_model::TinyGpt;
    use mini_llm_nn::Rng;

    fn modern_config(vocab: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: vocab,
            hidden_size: 16,
            num_layers: 1,
            num_heads: 4,
            max_seq_len: 8,
            num_kv_heads: 2,
            norm: NormKind::RmsNorm,
            position: PositionKind::Rope,
            feed_forward: FeedForwardKind::SwiGlu,
            num_experts: 1,
            dropout: 0.0,
        }
    }

    fn classic_config(vocab: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: vocab,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            max_seq_len: 8,
            num_kv_heads: 4,
            norm: NormKind::LayerNorm,
            position: PositionKind::Learned,
            feed_forward: FeedForwardKind::Relu,
            num_experts: 1,
            dropout: 0.0,
        }
    }

    fn moe_config(vocab: usize) -> ModelConfig {
        ModelConfig {
            vocab_size: vocab,
            hidden_size: 16,
            num_layers: 1,
            num_heads: 4,
            max_seq_len: 8,
            num_kv_heads: 2,
            norm: NormKind::RmsNorm,
            position: PositionKind::Rope,
            feed_forward: FeedForwardKind::SwiGlu,
            num_experts: 4,
            dropout: 0.0,
        }
    }

    fn compare_logits(config: ModelConfig) {
        let vocab = config.vocab_size;
        let mut rng = Rng::new(11);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..2 * 5).map(|index| (index * 7) % vocab).collect();
        let expected = cpu.forward(&tokens, 2).unwrap().value();
        let actual = gpu.forward(&tokens, 2).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(actual.len(), expected.shape()[0]);
        for (row, expected_row) in actual.iter().zip(expected.data().chunks(vocab)) {
            for (a, b) in row.iter().zip(expected_row) {
                assert!((a - b).abs() < 1e-4, "{a} != {b}");
            }
        }
    }

    #[test]
    fn modern_forward_matches_the_cpu_reference() {
        compare_logits(modern_config(32));
    }

    #[test]
    fn moe_forward_and_generation_match_the_cpu_reference() {
        compare_logits(moe_config(32));

        let config = moe_config(32);
        let mut rng = Rng::new(41);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let prompt = [1usize, 4, 7, 2];
        let expected = cpu.generate(&prompt, 3, 0.0, &mut Rng::new(5)).unwrap();
        let actual = gpu.generate(&prompt, 3, 0.0, &mut Rng::new(5)).unwrap();
        assert_eq!(expected, actual);
    }

    #[test]
    fn classic_forward_matches_the_cpu_reference() {
        compare_logits(classic_config(32));
    }

    #[test]
    fn sequence_log_prob_matches_the_cpu_reference() {
        let vocab = 32;
        let config = modern_config(vocab);
        let mut rng = Rng::new(53);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..6).map(|index| (index * 5 + 1) % vocab).collect();
        let weights = [0.0f32, 0.0, 1.0, 1.0, 1.0, 1.0];

        let logits = cpu.forward(&tokens[..tokens.len() - 1], 1).unwrap();
        let expected = mini_llm_train::sequence_log_prob(&logits, &tokens[1..], &weights[1..])
            .unwrap()
            .value()
            .data()[0];
        let actual = gpu
            .sequence_log_prob(&tokens, 1, &weights)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((expected - actual).abs() < 1e-4, "{expected} != {actual}");
    }

    #[test]
    fn weighted_loss_matches_the_cpu_reference() {
        let vocab = 32;
        let config = modern_config(vocab);
        let mut rng = Rng::new(37);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..6).map(|index| (index * 5 + 1) % vocab).collect();
        let targets: Vec<usize> = (0..6).map(|index| (index * 3 + 2) % vocab).collect();
        let weights = [1.0f32, 1.0, 0.0, 0.0, 1.0, 0.5];

        let expected = cpu
            .forward(&tokens, 1)
            .unwrap()
            .cross_entropy_weighted(&targets, &weights)
            .unwrap()
            .value()
            .data()[0];
        let actual = gpu
            .loss_weighted(&tokens, &targets, &weights, 1)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((expected - actual).abs() < 1e-4, "{expected} != {actual}");
    }

    #[test]
    fn gradients_match_the_cpu_reference() {
        let vocab = 32;
        let config = modern_config(vocab);
        let mut rng = Rng::new(3);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..6).map(|index| (index * 5 + 1) % vocab).collect();
        let targets: Vec<usize> = (0..6).map(|index| (index * 3 + 2) % vocab).collect();

        let logits = cpu.forward(&tokens, 1).unwrap();
        let cpu_loss = logits.cross_entropy(&targets).unwrap();
        cpu_loss.backward().unwrap();

        let candle_loss = gpu.loss(&tokens, &targets, 1).unwrap();
        let grads = candle_loss.backward().unwrap();

        let names = cpu.parameter_names();
        let parameters = cpu.parameters();
        for (name, parameter) in names.iter().zip(parameters.iter()) {
            let expected = parameter.grad().expect("cpu gradient").data().to_vec();
            let var = gpu.weights.get(name).expect("candle parameter");
            let actual = grads
                .get(var)
                .unwrap_or_else(|| panic!("candle gradient missing for {name}"))
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(expected.len(), actual.len(), "{name}");
            for (index, (a, b)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!((a - b).abs() < 2e-4, "{name}[{index}]: {a} != {b}");
            }
        }
    }

    #[test]
    fn checkpoint_round_trip_preserves_every_parameter() {
        let config = modern_config(24);
        let mut rng = Rng::new(5);
        let cpu = TinyGpt::new(config.clone(), &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let mut template = TinyGpt::new(config, &mut Rng::new(5)).unwrap();
        template = gpu.to_tinygpt(template).unwrap();

        let original = cpu.parameters();
        let restored = template.parameters();
        assert_eq!(original.len(), restored.len());
        for (left, right) in original.iter().zip(restored.iter()) {
            assert_eq!(left.value().data(), right.value().data());
        }
    }

    #[test]
    fn optimizer_state_restores_into_a_new_trainer() {
        let config = modern_config(24);
        let mut rng = Rng::new(17);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let mut first = CandleTrainer::new(model, 0.02).unwrap();

        let tokens: Vec<usize> = (0..16).map(|index| index % 24).collect();
        let targets: Vec<usize> = (0..16).map(|index| (index + 1) % 24).collect();
        for _ in 0..3 {
            first.train_step(&tokens, &targets, 2).unwrap();
        }

        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let mut second = CandleTrainer::new(model, 0.02).unwrap();
        second.restore_state(&first.training_state(7)).unwrap();

        assert_eq!(second.step_count(), 3);
        let (first_m, first_v) = first.export_moments();
        let (second_m, second_v) = second.export_moments();
        assert_eq!(first_m, second_m);
        assert_eq!(first_v, second_v);
    }

    #[test]
    fn checkpoint_state_round_trips_for_cpu_resume() {
        use mini_llm_train::load_training_checkpoint;

        let config = modern_config(24);
        let mut rng = Rng::new(5);
        let cpu = TinyGpt::new(config.clone(), &mut rng).unwrap();
        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let mut trainer = CandleTrainer::new(model, 0.02).unwrap();

        let tokens: Vec<usize> = (0..16).map(|index| index % 24).collect();
        let targets: Vec<usize> = (0..16).map(|index| (index + 1) % 24).collect();
        for _ in 0..3 {
            trainer.train_step(&tokens, &targets, 2).unwrap();
        }
        let state = trainer.training_state(0x1234_5678);

        let path =
            std::env::temp_dir().join(format!("mini-llm-candle-state-{}.bin", std::process::id()));
        let template = crate::cpu_template(trainer.model(), 5).unwrap();
        crate::save_native_with_state(
            &path,
            trainer.model(),
            template,
            &{
                mini_llm_data::Tokenizer::from(mini_llm_data::CharTokenizer::from_text(
                    "abcdefghijklmnopqrstuvwx",
                ))
            },
            &state,
        )
        .unwrap();

        let (restored, _tokenizer, restored_state) = load_training_checkpoint(&path).unwrap();
        assert_eq!(restored_state.step, 3);
        assert_eq!(restored_state.optimizer_step, 3);
        assert_eq!(
            restored_state.first_moments.len(),
            restored.parameters().len()
        );
        for (moment, parameter) in restored_state
            .first_moments
            .iter()
            .zip(restored.parameters().iter())
        {
            assert_eq!(moment.len(), parameter.value().len());
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn cached_prefill_matches_the_full_forward() {
        let config = modern_config(32);
        let mut rng = Rng::new(31);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let prompt = [3usize, 9, 1, 17, 5];
        let expected = gpu.forward(&prompt, 1).unwrap();
        let expected = expected.narrow(0, prompt.len() - 1, 1).unwrap();

        let mut cache = CandleCache::new(gpu.config());
        let mut actual = None;
        for (position, token) in prompt.iter().enumerate() {
            actual = Some(gpu.forward_step(&[*token], position, &mut cache).unwrap());
        }
        let actual = actual.unwrap();
        let expected = expected.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        let actual = actual.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        for (left, right) in expected.iter().zip(actual.iter()) {
            assert!((left - right).abs() < 1e-4, "{left} != {right}");
        }
    }

    #[test]
    fn greedy_generation_matches_the_cpu_reference() {
        for config in [modern_config(32), classic_config(32)] {
            let mut rng = Rng::new(13);
            let cpu = TinyGpt::new(config, &mut rng).unwrap();
            let gpu = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

            let prompt = [1usize, 4, 7, 2];
            let expected = cpu.generate(&prompt, 3, 0.0, &mut Rng::new(21)).unwrap();
            let actual = gpu.generate(&prompt, 3, 0.0, &mut Rng::new(21)).unwrap();
            assert_eq!(expected, actual);
        }
    }

    #[test]
    fn accumulation_defers_the_optimizer_update() {
        let config = modern_config(24);
        let mut rng = Rng::new(29);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let mut trainer = CandleTrainer::new(model, 0.02).unwrap();
        trainer.set_accumulation(2);

        let tokens: Vec<usize> = (0..8).map(|index| index % 24).collect();
        let targets: Vec<usize> = (0..8).map(|index| (index + 1) % 24).collect();
        trainer.accumulate_step(&tokens, &targets, 1).unwrap();
        trainer.accumulate_step(&tokens, &targets, 1).unwrap();
        assert_eq!(trainer.step_count(), 0);

        let loss = trainer.commit_step().unwrap();
        assert_eq!(trainer.step_count(), 1);
        assert!(loss.is_finite());
    }

    #[test]
    fn dropout_is_deterministic_outside_training() {
        let mut config = modern_config(24);
        config.dropout = 0.5;
        let mut rng = Rng::new(23);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..8).map(|index| index % 24).collect();
        let targets: Vec<usize> = (0..8).map(|index| (index + 1) % 24).collect();
        let first = model
            .loss(&tokens, &targets, 1)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let second = model
            .loss(&tokens, &targets, 1)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(first, second, "inference must not apply dropout");
    }

    #[test]
    fn lora_starts_at_the_base_model_and_merges_back() {
        let config = modern_config(24);
        let mut rng = Rng::new(47);
        let cpu = TinyGpt::new(config, &mut rng).unwrap();
        let base = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();

        let tokens: Vec<usize> = (0..6).map(|index| (index * 3 + 1) % 24).collect();
        let before = base.forward(&tokens, 1).unwrap().to_vec2::<f32>().unwrap();

        let base_count = base.parameters().len();
        let model = base
            .with_lora(4, 4.0, &mut Rng::new(3))
            .expect("add adapters");
        assert!(model.parameters().len() < base_count);
        assert!(model
            .parameter_names()
            .iter()
            .any(|name| name.ends_with(".lora_a")));

        let adapted = model.forward(&tokens, 1).unwrap().to_vec2::<f32>().unwrap();
        for (left, right) in before.iter().flatten().zip(adapted.iter().flatten()) {
            assert!((left - right).abs() < 1e-6, "{left} != {right}");
        }

        let mut trainer = CandleTrainer::new(model, 0.02).unwrap();
        let targets: Vec<usize> = (0..6).map(|index| (index + 1) % 24).collect();
        for _ in 0..5 {
            trainer.train_step(&tokens, &targets, 1).unwrap();
        }
        let trained = trainer
            .model()
            .forward(&tokens, 1)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        trainer.model_mut().merge_lora().unwrap();
        assert_eq!(trainer.model().parameters().len(), base_count);
        let merged = trainer
            .model()
            .forward(&tokens, 1)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for (left, right) in trained.iter().flatten().zip(merged.iter().flatten()) {
            assert!((left - right).abs() < 1e-4, "{left} != {right}");
        }
    }

    #[test]
    fn training_step_reduces_the_loss() {
        let vocab = 24;
        let mut rng = Rng::new(9);
        let cpu = TinyGpt::new(modern_config(vocab), &mut rng).unwrap();
        let model = CandleGpt::from_tinygpt(&cpu, &Device::Cpu).unwrap();
        let mut trainer = CandleTrainer::new(model, 0.05).unwrap();

        let tokens: Vec<usize> = (0..16).map(|index| index % vocab).collect();
        let targets: Vec<usize> = (0..16).map(|index| (index + 1) % vocab).collect();

        let first = trainer.train_step(&tokens, &targets, 2).unwrap();
        for _ in 0..30 {
            let _ = trainer.train_step(&tokens, &targets, 2).unwrap();
        }
        let last = trainer.train_step(&tokens, &targets, 2).unwrap();
        assert!(last < first * 0.8, "loss did not fall: {first} -> {last}");
    }
}
