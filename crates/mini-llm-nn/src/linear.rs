//! A dense affine layer: `y = x W + b`.

use mini_llm_autograd::TensorValue;
use mini_llm_tensor::{Q8Matrix, Tensor};

use crate::{expect_matrix, Module, NnError};
use mini_llm_random::{xavier_uniform, Rng};

/// `y = x W + b` with `W` of shape `[in_features, out_features]`.
pub struct Linear {
    weight: TensorValue,
    bias: Option<TensorValue>,
    in_features: usize,
    out_features: usize,
    /// Optional int8 copy of the (transposed) weights for inference.
    quantized: Option<Q8Matrix>,
}

impl Linear {
    /// Creates a layer with Xavier-uniform weights and a zero bias.
    pub fn new(in_features: usize, out_features: usize, rng: &mut Rng) -> Result<Self, NnError> {
        Self::build(in_features, out_features, true, rng)
    }

    /// Creates a layer without a bias term.
    pub fn without_bias(
        in_features: usize,
        out_features: usize,
        rng: &mut Rng,
    ) -> Result<Self, NnError> {
        Self::build(in_features, out_features, false, rng)
    }

    fn build(
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        rng: &mut Rng,
    ) -> Result<Self, NnError> {
        if in_features == 0 {
            return Err(NnError::InvalidDimension {
                name: "in_features",
                value: in_features,
            });
        }
        if out_features == 0 {
            return Err(NnError::InvalidDimension {
                name: "out_features",
                value: out_features,
            });
        }
        let weight = TensorValue::param(xavier_uniform(in_features, out_features, rng)?);
        let bias = if with_bias {
            Some(TensorValue::param(Tensor::zeros(vec![out_features])?))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            quantized: None,
        })
    }

    pub fn weight(&self) -> &TensorValue {
        &self.weight
    }

    pub fn bias(&self) -> Option<&TensorValue> {
        self.bias.as_ref()
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Builds an int8 copy of the weights (transposed for x · W) used by the
    /// read-only forward path; the f32 weights remain for training and saving.
    pub fn quantize_int8(&mut self) -> Result<(), NnError> {
        let weight = self.weight.value();
        let mut transposed = vec![0.0f32; self.in_features * self.out_features];
        for input in 0..self.in_features {
            for output in 0..self.out_features {
                transposed[output * self.in_features + input] =
                    weight.data()[input * self.out_features + output];
            }
        }
        let tensor = Tensor::from_2d(self.out_features, self.in_features, transposed)?;
        self.quantized = Some(Q8Matrix::quantize(&tensor)?);
        Ok(())
    }

    /// Drops the int8 copy; forward falls back to the f32 weights.
    pub fn dequantize_int8(&mut self) {
        self.quantized = None;
    }

    pub fn is_quantized_int8(&self) -> bool {
        self.quantized.is_some()
    }
}

impl Module for Linear {
    fn forward(&self, input: &TensorValue) -> Result<TensorValue, NnError> {
        expect_matrix(input, self.in_features)?;
        if let Some(quantized) = &self.quantized {
            if mini_llm_autograd::no_grad::is_enabled() && input.shape() == [1, self.in_features] {
                let values = input.value();
                let mut output = quantized.matvec(values.data())?;
                if let Some(bias) = &self.bias {
                    for (value, bias) in output.iter_mut().zip(bias.value().data()) {
                        *value += bias;
                    }
                }
                return Ok(TensorValue::new(Tensor::from_2d(
                    1,
                    self.out_features,
                    output,
                )?));
            }
        }
        match &self.bias {
            Some(bias) => Ok(input.linear(&self.weight, bias)?),
            None => Ok(input.matmul(&self.weight)?),
        }
    }

    fn parameters(&self) -> Vec<TensorValue> {
        match &self.bias {
            Some(bias) => vec![self.weight.clone(), bias.clone()],
            None => vec![self.weight.clone()],
        }
    }

    fn name(&self) -> &'static str {
        "linear"
    }

    fn summary(&self) -> String {
        format!(
            "linear({} -> {}{}) ({} params)",
            self.in_features,
            self.out_features,
            if self.bias.is_some() { ", bias" } else { "" },
            self.num_parameters()
        )
    }
}
