//! Fused single-head attention: `softmax(Q Kᵀ * scale + mask) V`.

use mini_llm_tensor::Tensor;

use crate::error::AutogradError;
use crate::value::TensorValue;

impl TensorValue {
    /// Fused single-head attention.
    ///
    /// `self` is `Q` `[rows, head_dim]`, `key`/`value` are `[rows, head_dim]`
    /// and `mask` is the additive `[rows, rows]` causal mask. A single graph
    /// node covers `Q Kᵀ * scale + mask`, the row softmax and `P V`, so the
    /// scores and probabilities never become separate nodes.
    pub fn fused_attention(
        &self,
        key: &TensorValue,
        value: &TensorValue,
        mask: &TensorValue,
        scale: f32,
    ) -> Result<TensorValue, AutogradError> {
        let (q, k, v, m) = (self.value(), key.value(), value.value(), mask.value());
        let scores = crate::backend::matmul(&q, &k.transpose_2d()?)?
            .scale(scale)?
            .add(&m)?;
        let probabilities = crate::backend::current()
            .softmax_rows(&scores)
            .map_err(|error| AutogradError::Backend(error.to_string()))?;
        let attended = crate::backend::matmul(&probabilities, &v)?;
        let (q_shape, k_shape, v_shape, mask_shape) =
            (self.shape(), key.shape(), value.shape(), mask.shape());
        self.quaternary(key, value, mask, "fused_attention", attended, move |grad| {
            // dV = Pᵀ G
            let dv = crate::backend::matmul(&probabilities.transpose_2d()?, grad)?;
            // dP = G Vᵀ; dS = P ⊙ (dP − Σ(dP ⊙ P))
            let dp = crate::backend::matmul(grad, &v.transpose_2d()?)?;
            let (rows, cols) = (q_shape[0], k_shape[0]);
            let (soft, upstream) = (probabilities.data(), dp.data());
            let mut ds = vec![0.0f32; soft.len()];
            for row in 0..rows {
                let start = row * cols;
                let dot: f32 = (0..cols)
                    .map(|col| upstream[start + col] * soft[start + col])
                    .sum();
                for col in 0..cols {
                    ds[start + col] = soft[start + col] * (upstream[start + col] - dot);
                }
            }
            let ds = Tensor::new(ds, vec![rows, cols])?;
            // dQ = dS K · scale; dK = dSᵀ Q · scale
            let dq = crate::backend::matmul(&ds, &k)?.scale(scale)?;
            let dk = crate::backend::matmul(&ds.transpose_2d()?, &q)?.scale(scale)?;
            Ok((
                dq.sum_to(&q_shape)?,
                dk.sum_to(&k_shape)?,
                dv.sum_to(&v_shape)?,
                ds.sum_to(&mask_shape)?,
            ))
        })
    }
}
