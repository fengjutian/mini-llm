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

use candle_core::{Device, Tensor, Var, D};
use candle_nn::ops::{log_softmax, sigmoid, softmax};
use mini_llm_model::{FeedForwardKind, ModelConfig, NormKind, PositionKind, TinyGpt};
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
        })
    }

    /// Writes the candle weights back into a CPU model (used before saving a
    /// native checkpoint, so both paths share one on-disk format).
    pub fn to_tinygpt(&self, template: TinyGpt) -> Result<TinyGpt> {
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

    pub fn parameters(&self) -> Vec<Var> {
        self.order
            .iter()
            .filter_map(|name| self.weights.get(name).cloned())
            .collect()
    }

    pub fn parameter_names(&self) -> Vec<String> {
        self.order.clone()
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
        let out_width = output.dim(1)?;
        Ok(output.reshape((batch, seq, out_width))?)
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
        let residual = input.add(&attended)?;

        let normalized = self.norm(&residual, &format!("{root}.post_attention_layernorm"))?;
        let transformed = match self.config.feed_forward {
            FeedForwardKind::SwiGlu => {
                let gate = self.linear(&normalized, &format!("{root}.mlp.gate_proj"))?;
                let up = self.linear(&normalized, &format!("{root}.mlp.up_proj"))?;
                let activated = gate.mul(&sigmoid(&gate)?)?;
                self.linear(&activated.mul(&up)?, &format!("{root}.mlp.down_proj"))?
            }
            FeedForwardKind::Relu => {
                let up = self.linear(&normalized, &format!("{root}.mlp.up_proj"))?;
                self.linear(&up.relu()?, &format!("{root}.mlp.down_proj"))?
            }
        };
        Ok(residual.add(&transformed)?)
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

    /// Reads the last row of logits and samples one token.
    ///
    /// `temperature <= 0` selects the argmax. Top-k/top-p are intentionally not
    /// part of this first cut.
    pub fn sample_last(
        &self,
        logits: &Tensor,
        temperature: f32,
        rng: &mut mini_llm_nn::Rng,
    ) -> Result<usize> {
        let vocab = self.config.vocab_size;
        let rows = logits.dim(0)?;
        let data = logits
            .narrow(0, rows - 1, 1)?
            .reshape((vocab,))?
            .to_vec1::<f32>()?;
        if temperature <= 0.0 {
            let mut best = 0usize;
            for (index, value) in data.iter().enumerate() {
                if *value > data[best] {
                    best = index;
                }
            }
            return Ok(best);
        }
        let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = data
            .iter()
            .map(|value| ((value - max) / temperature).exp())
            .collect();
        let total: f32 = exp.iter().sum();
        let mut draw = rng.next_f32() * total;
        for (index, value) in exp.iter().enumerate() {
            draw -= value;
            if draw <= 0.0 {
                return Ok(index);
            }
        }
        Ok(exp.len() - 1)
    }

    /// Greedy/temperature generation over the full window (no KV cache yet).
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        temperature: f32,
        rng: &mut mini_llm_nn::Rng,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return Err(CandleError::new("prompt must not be empty"));
        }
        if prompt.len() + max_new > self.config.max_seq_len {
            return Err(CandleError::new(
                "prompt plus completion exceeds max_seq_len",
            ));
        }
        let mut tokens = prompt.to_vec();
        for _ in 0..max_new {
            let logits = self.forward(&tokens, 1)?;
            let next = self.sample_last(&logits, temperature, rng)?;
            tokens.push(next);
        }
        Ok(tokens)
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
        })
    }

    /// Sets the global gradient-norm clip (`None` disables it).
    pub fn set_grad_clip(&mut self, clip: Option<f64>) {
        self.grad_clip = clip;
    }

    pub fn model(&self) -> &CandleGpt {
        &self.model
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    pub fn set_learning_rate(&mut self, learning_rate: f64) {
        self.learning_rate = learning_rate;
    }

    /// One optimizer step; returns the loss value observed before the update.
    pub fn train_step(&mut self, tokens: &[usize], targets: &[usize], batch: usize) -> Result<f32> {
        let loss = self.model.loss(tokens, targets, batch)?;
        let value = loss.to_scalar::<f32>()?;
        let grads = loss.backward()?;
        self.step += 1;
        let scale = self.clip_scale(&grads)?;
        self.apply(&grads, scale)?;
        Ok(value)
    }

    /// Factor that keeps the global gradient norm at or below the clip value.
    fn clip_scale(&self, grads: &candle_core::backprop::GradStore) -> Result<f64> {
        let Some(clip) = self.grad_clip else {
            return Ok(1.0);
        };
        let mut total: Option<Tensor> = None;
        for parameter in self.model.parameters() {
            let Some(grad) = grads.get(&parameter) else {
                continue;
            };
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

    fn apply(&mut self, grads: &candle_core::backprop::GradStore, scale: f64) -> Result<()> {
        let parameters = self.model.parameters();
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let step = self.step as i32;
        let correction1 = 1.0 - beta1.powi(step);
        let correction2 = 1.0 - beta2.powi(step);
        let learning_rate = self.learning_rate;
        let decay = 1.0 - learning_rate * self.weight_decay;

        for (index, parameter) in parameters.iter().enumerate() {
            let Some(grad) = grads.get(parameter) else {
                continue;
            };
            let grad = grad.detach();
            let grad = if scale == 1.0 {
                grad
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

fn validate_config(config: &ModelConfig) -> Result<()> {
    config.validate()?;
    if config.num_experts != 1 {
        return Err(CandleError::new(
            "the candle path does not implement MoE yet",
        ));
    }
    if config.dropout > 0.0 {
        return Err(CandleError::new(
            "the candle path does not implement dropout yet; pass --dropout 0",
        ));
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
    fn classic_forward_matches_the_cpu_reference() {
        compare_logits(classic_config(32));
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
