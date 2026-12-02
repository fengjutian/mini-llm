//! Attention: causal grouped-query attention, KV cache and the original
//! single-head educational primitive.

use std::error::Error;
use std::fmt::{Display, Formatter};

use mini_llm_autograd::TensorValue;
use mini_llm_nn::{Linear, Module, Projection, Rng};
use mini_llm_tensor::{Tensor, TensorError};

use crate::{ModelConfig, ModelError, PositionKind};

/// Rotary base from the RoPE paper.
const ROPE_BASE: f32 = 10_000.0;

/// Key/value cache for one attention layer: one `[len, head_dim]` tensor per
/// batch row and key/value head. Only used for inference.
pub struct AttentionCache {
    keys: Vec<Vec<Tensor>>,
    values: Vec<Vec<Tensor>>,
    batch: usize,
    /// Per row and cached position: whether the token is real or padding.
    real: Vec<Vec<bool>>,
    /// Flags for the token about to be appended by the next step.
    pending: Vec<bool>,
}

impl AttentionCache {
    pub fn new(batch: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let batch = batch.max(1);
        let empty = Tensor::zeros(vec![0, head_dim]).expect("valid empty cache");
        Self {
            keys: vec![vec![empty.clone(); num_kv_heads]; batch],
            values: vec![vec![empty; num_kv_heads]; batch],
            batch,
            real: vec![Vec::new(); batch],
            pending: vec![true; batch],
        }
    }

    /// Number of sequences held by this cache.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Marks whether the token appended by the next step is real per row.
    ///
    /// Padding tokens are masked out of the attention scores.
    pub fn set_pending_real(&mut self, real: &[bool]) {
        for (slot, &flag) in self.pending.iter_mut().zip(real) {
            *slot = flag;
        }
    }

    /// Per-position real flags for `row` (true = attendable).
    pub fn real_flags(&self, row: usize) -> &[bool] {
        &self.real[row]
    }

    pub fn len(&self) -> usize {
        self.keys
            .first()
            .and_then(|heads| heads.first())
            .map(|key| key.shape()[0])
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Multi-head self-attention with a causal, per-sample mask.
///
/// Queries always use `num_heads` heads; keys and values use `num_kv_heads`,
/// so several query heads share one key/value head (grouped-query attention).
/// The attention matrix is built over the flattened batch: rows are
/// `[batch * seq]`, and a block-diagonal causal mask prevents a token from
/// attending to other samples or to future positions.
pub struct CausalSelfAttention {
    query: Projection,
    key: Linear,
    value: Projection,
    output: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    use_rope: bool,
}

impl CausalSelfAttention {
    pub fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self, ModelError> {
        let hidden = config.hidden_size;
        let head_dim = hidden / config.num_heads;
        let kv_dim = config.num_kv_heads * head_dim;
        Ok(Self {
            query: Projection::dense(Linear::new(hidden, hidden, rng)?),
            key: Linear::new(hidden, kv_dim, rng)?,
            value: Projection::dense(Linear::new(hidden, kv_dim, rng)?),
            output: Linear::new(hidden, hidden, rng)?,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim,
            use_rope: config.position == PositionKind::Rope,
        })
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// `input` is `[batch * seq, hidden]`; `mask` is `[batch * seq, batch * seq]`.
    pub fn forward(
        &self,
        input: &TensorValue,
        batch: usize,
        seq: usize,
        mask: &TensorValue,
        positions: &[usize],
    ) -> Result<TensorValue, ModelError> {
        self.forward_impl(input, batch, seq, mask, positions, None)
    }

    /// Like [`CausalSelfAttention::forward`], also recording one attention
    /// matrix per head (shape `[batch * seq, batch * seq]`).
    pub fn forward_traced(
        &self,
        input: &TensorValue,
        batch: usize,
        seq: usize,
        mask: &TensorValue,
        positions: &[usize],
        capture: &mut Vec<Tensor>,
    ) -> Result<TensorValue, ModelError> {
        self.forward_impl(input, batch, seq, mask, positions, Some(capture))
    }

    fn forward_impl(
        &self,
        input: &TensorValue,
        batch: usize,
        seq: usize,
        mask: &TensorValue,
        positions: &[usize],
        mut capture: Option<&mut Vec<Tensor>>,
    ) -> Result<TensorValue, ModelError> {
        let rows = batch * seq;
        if input.shape() != [rows, self.num_heads * self.head_dim] {
            return Err(ModelError::AttentionInputShape {
                expected: vec![rows, self.num_heads * self.head_dim],
                actual: input.shape(),
            });
        }
        if self.head_dim == 0 {
            return Err(ModelError::EmptyHeadDimension);
        }

        let query = self.query.forward(input)?;
        let key = self.key.forward(input)?;
        let value = self.value.forward(input)?;

        let (query, key) = if self.use_rope {
            (
                query.rope(self.head_dim, positions, ROPE_BASE)?,
                key.rope(self.head_dim, positions, ROPE_BASE)?,
            )
        } else {
            (query, key)
        };

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let group = self.num_heads / self.num_kv_heads;
        let mut merged: Option<TensorValue> = None;

        for head in 0..self.num_heads {
            let kv_head = head / group;
            let q = query.slice_cols(head * self.head_dim, self.head_dim)?;
            let k = key.slice_cols(kv_head * self.head_dim, self.head_dim)?;
            let v = value.slice_cols(kv_head * self.head_dim, self.head_dim)?;

            let attended = q.fused_attention(&k, &v, mask, scale)?;
            if let Some(capture) = capture.as_deref_mut() {
                let weights = q
                    .matmul(&k.transpose()?)?
                    .scale(scale)?
                    .masked_softmax_rows(mask)?;
                capture.push(weights.value());
            }

            let out_weight = self
                .output
                .weight()
                .slice_rows(head * self.head_dim, self.head_dim)?;
            let projected = attended.matmul(&out_weight)?;
            merged = Some(match merged {
                Some(accumulated) => accumulated.add(&projected)?,
                None => projected,
            });
        }

        let merged = merged.ok_or(ModelError::EmptyHeadDimension)?;
        match self.output.bias() {
            Some(bias) => Ok(merged.add(bias)?),
            None => Ok(merged),
        }
    }

    /// Batched attention over all heads at once: `[H, rows, hd]` Q/K/V, one
    /// batched matmul + softmax + matmul, then back to `[rows, hidden]`.
    ///
    /// Numerically equivalent to the per-head loop (same weights, same mask),
    /// but with fewer per-head buffer allocations.
    ///
    /// Experimental: measured slower than the per-head loop at the sizes this
    /// project trains on, so the default path keeps the loop.
    pub fn forward_batched(
        &self,
        query: &TensorValue,
        key: &TensorValue,
        value: &TensorValue,
        mask: &TensorValue,
        scale: f32,
    ) -> Result<TensorValue, ModelError> {
        let q = query.head_major(self.num_heads, self.head_dim)?;
        let k = key.head_major(self.num_kv_heads, self.head_dim)?;
        let v = value.head_major(self.num_kv_heads, self.head_dim)?;
        let (k, v) = if self.num_heads == self.num_kv_heads {
            (k, v)
        } else {
            (k.expand_kv(self.num_heads)?, v.expand_kv(self.num_heads)?)
        };
        let scores = q.matmul_batched(&k.transpose_batched()?)?.scale(scale)?;
        let scores = scores.add(mask)?;
        let weights = scores.softmax_rows_batched()?;
        let attended = weights.matmul_batched(&v)?;
        let merged = attended.row_major(self.num_heads, self.head_dim)?;
        Ok(self.output.forward(&merged)?)
    }

    /// One-token step used by cached generation.
    ///
    /// `input` is `[batch, hidden]`; `positions[row]` is the absolute position of
    /// that row (rows may be at different positions). Padding tokens beyond each
    /// row's valid length are masked out of the attention scores.
    pub fn forward_step(
        &self,
        input: &TensorValue,
        positions: &[usize],
        cache: &mut AttentionCache,
    ) -> Result<TensorValue, ModelError> {
        let batch = cache.batch();
        if input.shape() != [batch, self.num_heads * self.head_dim] {
            return Err(ModelError::AttentionInputShape {
                expected: vec![batch, self.num_heads * self.head_dim],
                actual: input.shape(),
            });
        }
        if positions.len() != batch {
            return Err(ModelError::AttentionInputShape {
                expected: vec![batch],
                actual: vec![positions.len()],
            });
        }
        if cache.keys.len() != batch || cache.keys[0].len() != self.num_kv_heads {
            return Err(ModelError::CacheHeadMismatch {
                expected: self.num_kv_heads,
                actual: cache.keys[0].len(),
            });
        }

        let query = self.query.forward(input)?;
        let key = self.key.forward(input)?;
        let value = self.value.forward(input)?;

        let (query, key) = if self.use_rope {
            (
                query.rope(self.head_dim, positions, ROPE_BASE)?,
                key.rope(self.head_dim, positions, ROPE_BASE)?,
            )
        } else {
            (query, key)
        };

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let group = self.num_heads / self.num_kv_heads;

        // Append one row per batch row and key/value head, then reuse it for
        // every query head in the group. The per-position flag records whether
        // the appended token is real or padding.
        for row in 0..batch {
            let key_row = key.slice_rows(row, 1)?;
            let value_row = value.slice_rows(row, 1)?;
            for kv_head in 0..self.num_kv_heads {
                let k = key_row.slice_cols(kv_head * self.head_dim, self.head_dim)?;
                let v = value_row.slice_cols(kv_head * self.head_dim, self.head_dim)?;
                let k_value = k.value();
                cache.keys[row][kv_head].append_row(k_value.data())?;
                let v_value = v.value();
                cache.values[row][kv_head].append_row(v_value.data())?;
            }
            let flag = cache.pending[row];
            cache.real[row].push(flag);
        }

        if mini_llm_autograd::no_grad::is_enabled() {
            return self.forward_step_fast(&query, batch, cache);
        }

        let mut output: Option<TensorValue> = None;
        let total = cache.len();
        for row in 0..batch {
            let mut merged: Option<TensorValue> = None;
            for head in 0..self.num_heads {
                let kv_head = head / group;
                let q = query
                    .slice_rows(row, 1)?
                    .slice_cols(head * self.head_dim, self.head_dim)?;
                let keys = TensorValue::new(cache.keys[row][kv_head].clone());
                let values = TensorValue::new(cache.values[row][kv_head].clone());

                // Cached positions are in the past; padding positions are
                // masked out using the per-position real flags.
                let mut scores = q.matmul(&keys.transpose()?)?.scale(scale)?;
                let flags = cache.real_flags(row);
                if flags.iter().any(|flag| !flag) {
                    let mask: Vec<f32> = flags
                        .iter()
                        .map(|flag| if *flag { 0.0 } else { -1e9 })
                        .collect();
                    let mask = TensorValue::new(Tensor::from_2d(1, total, mask)?);
                    scores = scores.add(&mask)?;
                }
                let weights = scores.softmax_rows()?;
                let attended = weights.matmul(&values)?;

                let out_weight = self
                    .output
                    .weight()
                    .slice_rows(head * self.head_dim, self.head_dim)?;
                let projected = attended.matmul(&out_weight)?;
                merged = Some(match merged {
                    Some(accumulated) => accumulated.add(&projected)?,
                    None => projected,
                });
            }

            let row_output = merged.ok_or(ModelError::EmptyHeadDimension)?;
            let scattered = row_output.scatter_add_rows(&[row], batch)?;
            output = Some(match output {
                Some(accumulated) => accumulated.add(&scattered)?,
                None => scattered,
            });
        }

        let merged = output.ok_or(ModelError::EmptyHeadDimension)?;
        match self.output.bias() {
            Some(bias) => Ok(merged.add(bias)?),
            None => Ok(merged),
        }
    }

    /// Decode fast path used when gradients are disabled (generation).
    ///
    /// The autograd path builds several nodes per head per token; here the
    /// single-query-row attention is evaluated directly, with the output
    /// projection folded into one loop. Results are numerically identical to
    /// [`Self::forward_step`] (same dot products, stable softmax, same weights).
    fn forward_step_fast(
        &self,
        query: &TensorValue,
        batch: usize,
        cache: &AttentionCache,
    ) -> Result<TensorValue, ModelError> {
        let hidden = self.num_heads * self.head_dim;
        let group = self.num_heads / self.num_kv_heads;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let weight = self.output.weight().value();
        let bias = self.output.bias().map(|bias| bias.value());
        let mut rows = vec![0.0f32; batch * hidden];

        for row in 0..batch {
            let query_row = query.slice_rows(row, 1)?.value();
            let q = query_row.data();
            let flags = cache.real_flags(row);
            for head in 0..self.num_heads {
                let kv_head = head / group;
                let keys = &cache.keys[row][kv_head];
                let values = &cache.values[row][kv_head];
                let total = keys.shape()[0];
                let key_data = keys.data();
                let value_data = values.data();

                let mut scores = vec![0.0f32; total];
                for position in 0..total {
                    let key_row =
                        &key_data[position * self.head_dim..(position + 1) * self.head_dim];
                    let mut dot = 0.0f32;
                    for (q, k) in q[head * self.head_dim..(head + 1) * self.head_dim]
                        .iter()
                        .zip(key_row)
                    {
                        dot += q * k;
                    }
                    scores[position] = if flags[position] {
                        dot * scale
                    } else {
                        f32::NEG_INFINITY
                    };
                }

                // Numerically stable softmax over the cached positions.
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                let inverse = 1.0 / sum;
                for score in &mut scores {
                    *score *= inverse;
                }

                let mut attended = vec![0.0f32; self.head_dim];
                for (position, probability) in scores.iter().enumerate() {
                    let value_row =
                        &value_data[position * self.head_dim..(position + 1) * self.head_dim];
                    for (attended, value) in attended.iter_mut().zip(value_row) {
                        *attended += probability * value;
                    }
                }

                // `attended [1, head_dim] @ out_weight_slice [head_dim, hidden]`.
                for output_index in 0..hidden {
                    let mut projected = 0.0f32;
                    for (offset, value) in attended.iter().enumerate() {
                        let weight_index = (head * self.head_dim + offset) * hidden + output_index;
                        projected += value * weight.data()[weight_index];
                    }
                    rows[row * hidden + output_index] += projected;
                }
            }
            if let Some(bias) = &bias {
                let bias = bias.data();
                for output_index in 0..hidden {
                    rows[row * hidden + output_index] += bias[output_index];
                }
            }
        }

        Ok(TensorValue::new(Tensor::from_2d(batch, hidden, rows)?))
    }

    /// Trainable tensors: full weights, or only adapters after [`Self::with_lora`].
    pub fn parameters(&self) -> Vec<TensorValue> {
        let mut parameters = Vec::new();
        parameters.extend(self.query.trainable());
        parameters.extend(self.key.parameters());
        parameters.extend(self.value.trainable());
        parameters.extend(self.output.parameters());
        parameters
    }

    /// Every tensor, base weights included.
    pub fn all_parameters(&self) -> Vec<TensorValue> {
        let mut parameters = Vec::new();
        parameters.extend(self.query.all());
        parameters.extend(self.key.parameters());
        parameters.extend(self.value.all());
        parameters.extend(self.output.parameters());
        parameters
    }

    /// Freezes this attention layer and adds LoRA adapters to Q and V.
    pub fn with_lora(self, rank: usize, alpha: f32, rng: &mut Rng) -> Result<Self, ModelError> {
        let Self {
            query,
            key,
            value,
            output,
            num_heads,
            num_kv_heads,
            head_dim,
            use_rope,
        } = self;
        Ok(Self {
            query: query.with_lora(rank, alpha, rng)?,
            key,
            value: value.with_lora(rank, alpha, rng)?,
            output,
            num_heads,
            num_kv_heads,
            head_dim,
            use_rope,
        })
    }

    /// (rank, scale) when Q/V carry adapters.
    pub fn lora_config(&self) -> Option<(usize, f32)> {
        self.query.lora_config()
    }

    /// Folds LoRA adapters into the base weights, returning a plain layer.
    pub fn merged(self) -> Result<Self, ModelError> {
        let Self {
            query,
            key,
            value,
            output,
            num_heads,
            num_kv_heads,
            head_dim,
            use_rope,
        } = self;
        Ok(Self {
            query: query.merged()?,
            key,
            value: value.merged()?,
            output,
            num_heads,
            num_kv_heads,
            head_dim,
            use_rope,
        })
    }

    /// Named LoRA adapter tensors for `prefix` (for example `model.layers.0`).
    pub fn lora_adapters(&self, prefix: &str) -> Vec<(String, TensorValue)> {
        let mut adapters = self.query.adapters(&format!("{prefix}.q_proj"));
        adapters.extend(self.value.adapters(&format!("{prefix}.v_proj")));
        adapters
    }
}

/// Builds the `[batch * seq, batch * seq]` mask: `0` for allowed positions and
/// a large negative value for other samples or future tokens.
pub fn causal_batch_mask(batch: usize, seq: usize) -> Vec<f32> {
    let rows = batch * seq;
    let mut data = vec![-1e9f32; rows * rows];
    for sample in 0..batch {
        for row in 0..seq {
            for column in 0..=row {
                data[(sample * seq + row) * rows + sample * seq + column] = 0.0;
            }
        }
    }
    data
}

#[derive(Debug)]
pub enum AttentionError {
    Tensor(TensorError),
    InvalidHeadDimension,
}

impl Display for AttentionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tensor(err) => Display::fmt(err, f),
            Self::InvalidHeadDimension => write!(f, "head dimension must be greater than zero"),
        }
    }
}

impl Error for AttentionError {}

impl From<TensorError> for AttentionError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

/// Computes single-head scaled dot-product attention.
///
/// Shapes:
/// Q = [query_len, head_dim]
/// K = [key_len, head_dim]
/// V = [key_len, value_dim]
///
/// This educational primitive does not apply a causal mask. It predates the
/// autograd engine and is kept for the CLI demo and the concept lessons.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<(Tensor, Tensor), AttentionError> {
    if q.rank() != 2 || k.rank() != 2 || v.rank() != 2 {
        return Err(AttentionError::Tensor(TensorError::ExpectedRank {
            expected: 2,
            actual: q.rank().max(k.rank()).max(v.rank()),
        }));
    }
    let head_dim = q.shape()[1];
    if head_dim == 0 {
        return Err(AttentionError::InvalidHeadDimension);
    }

    let k_t = k.transpose_2d()?;
    let scores = q.matmul(&k_t)?;
    let scale = (head_dim as f32).sqrt();
    let scaled = Tensor::new(
        scores.data().iter().map(|x| x / scale).collect(),
        scores.shape().to_vec(),
    )?;
    let weights = scaled.softmax_rows()?;
    let output = weights.matmul(v)?;
    Ok((output, weights))
}

impl CausalSelfAttention {
    /// Quantizes Q/K/V/O for inference; LoRA adapters stay f32.
    pub fn quantize_int8(&mut self) -> Result<(), ModelError> {
        self.query.quantize_int8()?;
        self.key.quantize_int8()?;
        self.value.quantize_int8()?;
        self.output.quantize_int8()?;
        Ok(())
    }
}

impl AttentionCache {
    /// Drops the oldest `count` cached positions from every row and head.
    ///
    /// RoPE stores absolute rotations, so the remaining keys stay valid: only the
    /// relative offsets matter during attention.
    pub fn evict_front(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        for row in 0..self.batch {
            for head in 0..self.keys[row].len() {
                evict_tensor_front(&mut self.keys[row][head], count);
                evict_tensor_front(&mut self.values[row][head], count);
            }
            let drop = count.min(self.real[row].len());
            self.real[row].drain(0..drop);
        }
    }
}

fn evict_tensor_front(tensor: &mut Tensor, count: usize) {
    let rows = tensor.shape()[0];
    let cols = tensor.shape()[1];
    let drop = count.min(rows);
    if drop == 0 {
        return;
    }
    let data = tensor.data()[drop * cols..].to_vec();
    if let Ok(trimmed) = Tensor::new(data, vec![rows - drop, cols]) {
        *tensor = trimmed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_shapes_are_correct() {
        let q = Tensor::from_2d(2, 2, vec![1., 0., 0., 1.]).unwrap();
        let k = Tensor::from_2d(2, 2, vec![1., 0., 0., 1.]).unwrap();
        let v = Tensor::from_2d(2, 2, vec![10., 0., 0., 10.]).unwrap();

        let (out, weights) = scaled_dot_product_attention(&q, &k, &v).unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(weights.shape(), &[2, 2]);
        assert!((weights.data()[0] + weights.data()[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn mask_blocks_other_samples_and_future_tokens() {
        let mask = causal_batch_mask(2, 2);
        // row 0 (sample 0, position 0) may only see column 0
        assert_eq!(mask[0], 0.0);
        assert!(mask[1] < -1e8);
        assert!(mask[2] < -1e8);
        // row 3 (sample 1, position 1) may see columns 2 and 3
        assert_eq!(mask[3 * 4 + 2], 0.0);
        assert_eq!(mask[3 * 4 + 3], 0.0);
        assert!(mask[3 * 4] < -1e8);
    }
}
