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

    /// Rearranges `[rows, heads * head_dim]` into `[heads, rows, head_dim]`.
    pub fn head_major(&self, heads: usize, head_dim: usize) -> Result<TensorValue, AutogradError> {
        let source = self.value();
        if source.rank() != 2 {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ExpectedRank {
                    expected: 2,
                    actual: source.rank(),
                },
            ));
        }
        let rows = source.shape()[0];
        let width = source.shape()[1];
        if width != heads * head_dim {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ShapeMismatch {
                    left: vec![rows, heads * head_dim],
                    right: vec![rows, width],
                },
            ));
        }
        let mut data = vec![0.0f32; rows * width];
        for row in 0..rows {
            for head in 0..heads {
                for dim in 0..head_dim {
                    data[(head * rows + row) * head_dim + dim] =
                        source.data()[row * width + head * head_dim + dim];
                }
            }
        }
        let value = Tensor::new(data, vec![heads, rows, head_dim])?;
        let requires_grad = self.requires_grad() && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                let mut data = vec![0.0f32; rows * width];
                for row in 0..rows {
                    for head in 0..heads {
                        for dim in 0..head_dim {
                            data[row * width + head * head_dim + dim] =
                                grad.data()[(head * rows + row) * head_dim + dim];
                        }
                    }
                }
                Ok(vec![Tensor::new(data, vec![rows, width])?])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "head_major",
            vec![self.clone()],
            backward,
        ))
    }

    /// Rearranges `[heads, rows, head_dim]` back into `[rows, heads * head_dim]`.
    pub fn row_major(&self, heads: usize, head_dim: usize) -> Result<TensorValue, AutogradError> {
        let source = self.value();
        if source.rank() != 3 {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ExpectedRank {
                    expected: 3,
                    actual: source.rank(),
                },
            ));
        }
        let (batch, rows, width) = (source.shape()[0], source.shape()[1], source.shape()[2]);
        if batch != heads || width != head_dim {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ShapeMismatch {
                    left: vec![heads, rows, head_dim],
                    right: source.shape().to_vec(),
                },
            ));
        }
        let mut data = vec![0.0f32; rows * heads * head_dim];
        for row in 0..rows {
            for head in 0..heads {
                for dim in 0..head_dim {
                    data[row * heads * head_dim + head * head_dim + dim] =
                        source.data()[(head * rows + row) * head_dim + dim];
                }
            }
        }
        let value = Tensor::new(data, vec![rows, heads * head_dim])?;
        let requires_grad = self.requires_grad() && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                let mut data = vec![0.0f32; rows * heads * head_dim];
                for row in 0..rows {
                    for head in 0..heads {
                        for dim in 0..head_dim {
                            data[(head * rows + row) * head_dim + dim] =
                                grad.data()[row * heads * head_dim + head * head_dim + dim];
                        }
                    }
                }
                Ok(vec![Tensor::new(data, vec![heads, rows, head_dim])?])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "row_major",
            vec![self.clone()],
            backward,
        ))
    }

    /// Repeats key/value heads to query heads: `[kv, rows, hd] -> [heads, rows, hd]`.
    pub fn expand_kv(&self, heads: usize) -> Result<TensorValue, AutogradError> {
        let source = self.value();
        if source.rank() != 3 {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ExpectedRank {
                    expected: 3,
                    actual: source.rank(),
                },
            ));
        }
        let (kv_heads, rows, head_dim) = (source.shape()[0], source.shape()[1], source.shape()[2]);
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(AutogradError::Tensor(
                mini_llm_tensor::TensorError::ShapeMismatch {
                    left: vec![heads],
                    right: vec![kv_heads],
                },
            ));
        }
        let group = heads / kv_heads;
        let mut data = vec![0.0f32; heads * rows * head_dim];
        for head in 0..heads {
            let from = (head / group) * rows * head_dim;
            let to = head * rows * head_dim;
            data[to..to + rows * head_dim]
                .copy_from_slice(&source.data()[from..from + rows * head_dim]);
        }
        let value = Tensor::new(data, vec![heads, rows, head_dim])?;
        let requires_grad = self.requires_grad() && !crate::no_grad::is_enabled();
        let backward = requires_grad.then(|| {
            Rc::new(move |grad: &Tensor| -> Result<Vec<Tensor>, AutogradError> {
                let mut data = vec![0.0f32; kv_heads * rows * head_dim];
                for head in 0..heads {
                    let from = head * rows * head_dim;
                    let to = (head / group) * rows * head_dim;
                    for offset in 0..rows * head_dim {
                        data[to + offset] += grad.data()[from + offset];
                    }
                }
                Ok(vec![Tensor::new(data, vec![kv_heads, rows, head_dim])?])
            }) as Rc<BackwardFn>
        });
        Ok(TensorValue::from_parts(
            value,
            requires_grad,
            "expand_kv",
            vec![self.clone()],
            backward,
        ))
    }
}
