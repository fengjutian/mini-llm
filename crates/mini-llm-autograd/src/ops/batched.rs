//! 3-D batched kernels with analytic gradients.

use std::rc::Rc;

use mini_llm_tensor::Tensor;

use crate::error::AutogradError;
use crate::graph::BackwardFn;
use crate::value::TensorValue;

impl TensorValue {
    /// Batched matmul `[B, M, K] x [B, K, N] -> [B, M, N]`.
    pub fn matmul_batched(&self, other: &TensorValue) -> Result<TensorValue, AutogradError> {
        let (a, b) = (self.value(), other.value());
        let value = a.matmul_batched(&b)?;
        let requires_grad =
            (self.requires_grad() || other.requires_grad()) && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                // dA = G @ B^T, dB = A^T @ G, both batched.
                let grad_a = grad.matmul_batched(&b.transpose_batched()?)?;
                let grad_b = a.transpose_batched()?.matmul_batched(grad)?;
                Ok(vec![grad_a, grad_b])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "matmul_batched",
            vec![self.clone(), other.clone()],
            backward,
        ))
    }

    /// Swaps the last two axes of a `[B, M, N]` value.
    pub fn transpose_batched(&self) -> Result<TensorValue, AutogradError> {
        let value = self.value().transpose_batched()?;
        let requires_grad = self.requires_grad() && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                Ok(vec![grad.transpose_batched()?])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "transpose_batched",
            vec![self.clone()],
            backward,
        ))
    }

    /// Row-wise softmax over the last axis of a `[B, M, N]` value.
    pub fn softmax_rows_batched(&self) -> Result<TensorValue, AutogradError> {
        let value = self.value().softmax_rows_batched()?;
        let saved = value.clone();
        let requires_grad = self.requires_grad() && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                let shape = saved.shape().to_vec();
                let (batch, rows, cols) = (shape[0], shape[1], shape[2]);
                let (soft, upstream) = (saved.data(), grad.data());
                let mut out = vec![0.0f32; soft.len()];
                for item in 0..batch {
                    for row in 0..rows {
                        let start = (item * rows + row) * cols;
                        let dot: f32 = (0..cols)
                            .map(|col| upstream[start + col] * soft[start + col])
                            .sum();
                        for col in 0..cols {
                            out[start + col] = soft[start + col] * (upstream[start + col] - dot);
                        }
                    }
                }
                Ok(vec![Tensor::new(out, shape)?])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "softmax_rows_batched",
            vec![self.clone()],
            backward,
        ))
    }
}
