//! A deliberately small, transparent CPU tensor implementation.
//! This is the educational reference backend, not a high-performance library.

mod broadcast;
mod error;
mod f16_matrix;
mod half;
mod int8;
mod matrix;
mod simd;
mod tensor;

pub use error::TensorError;
pub use f16_matrix::F16Matrix;
pub use half::{f16_to_f32, f32_to_f16};
pub use int8::Q8Matrix;
pub use simd::{axpy, dot_f32, dot_f32_scalar, dot_i8};
pub use tensor::Tensor;
