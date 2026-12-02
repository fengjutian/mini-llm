//! Weight-only int8 quantization: one scale per row.
//!
//! Each row of a 2-D tensor is scaled by `max(|row|) / 127` and rounded to `i8`.
//! Dequantization multiplies the stored values back by that scale; the worst-case
//! per-element error is half a step, i.e. `scale / 2`.

use crate::error::TensorError;
use crate::tensor::Tensor;

/// A row-wise int8 view of a 2-D tensor.
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl Q8Matrix {
    /// Quantizes a rank-2 tensor, one scale per row.
    pub fn quantize(tensor: &Tensor) -> Result<Self, TensorError> {
        if tensor.rank() != 2 {
            return Err(TensorError::ExpectedRank {
                expected: 2,
                actual: tensor.rank(),
            });
        }
        let rows = tensor.shape()[0];
        let cols = tensor.shape()[1];
        let mut scales = Vec::with_capacity(rows);
        let mut data = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            let values = &tensor.data()[row * cols..(row + 1) * cols];
            let max = values
                .iter()
                .fold(0.0f32, |max, value| max.max(value.abs()));
            let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
            scales.push(scale);
            for value in values {
                let quantized = (value / scale).round().clamp(-127.0, 127.0);
                data.push(quantized as i8);
            }
        }
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    /// Back to f32; each element is within `scale / 2` of the original.
    pub fn dequantize(&self) -> Tensor {
        let mut values = Vec::with_capacity(self.data.len());
        for row in 0..self.rows {
            let scale = self.scales[row];
            for column in 0..self.cols {
                values.push(self.data[row * self.cols + column] as f32 * scale);
            }
        }
        Tensor::new(values, vec![self.rows, self.cols]).expect("shape is preserved")
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// Bytes used by the quantized payload (excluding per-row scales).
    pub fn payload_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn scale(&self, row: usize) -> f32 {
        self.scales[row]
    }
}

impl Q8Matrix {
    /// `y = x · Wᵀ` with both sides int8: the input row is quantized with its own
    /// scale, products accumulate in `i32`, and each output is scaled back by
    /// `scale_x * scale_w[row]`.
    pub fn matvec(&self, input: &[f32]) -> Result<Vec<f32>, TensorError> {
        if input.len() != self.cols {
            return Err(TensorError::MatMulShapeMismatch {
                left: vec![1, input.len()],
                right: vec![self.cols, self.cols],
            });
        }
        let max = input.iter().fold(0.0f32, |max, value| max.max(value.abs()));
        let input_scale = if max == 0.0 { 1.0 } else { max / 127.0 };
        let quantized: Vec<i8> = input
            .iter()
            .map(|value| (value / input_scale).round().clamp(-127.0, 127.0) as i8)
            .collect();

        let mut output = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let start = row * self.cols;
            let accumulator = crate::simd::dot_i8(&quantized, &self.data[start..start + self.cols]);
            output.push(accumulator as f32 * input_scale * self.scales[row]);
        }
        Ok(output)
    }
}
