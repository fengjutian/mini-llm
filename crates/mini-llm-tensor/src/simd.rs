//! Small SIMD kernels with portable fallbacks.
//!
//! Only the dot product used by decode attention is vectorized so far. The
//! scalar path is always available; AVX2 + FMA is used when the CPU reports it.

/// Dot product of two equal-length slices.
///
/// # Panics
///
/// Panics if the slices have different lengths.
pub fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "dot_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma_available() {
            // SAFETY: the intrinsic path only reads `left`/`right` up to their
            // length and the CPU feature check above guarantees AVX2 + FMA.
            return unsafe { dot_avx2(left, right) };
        }
    }
    dot_scalar(left, right)
}

fn dot_scalar(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

#[cfg(target_arch = "x86_64")]
fn avx2_fma_available() -> bool {
    use std::sync::OnceLock;

    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let mut accumulator = _mm256_setzero_ps();
    let mut index = 0;
    while index + 8 <= left.len() {
        let a = _mm256_loadu_ps(left.as_ptr().add(index));
        let b = _mm256_loadu_ps(right.as_ptr().add(index));
        accumulator = _mm256_fmadd_ps(a, b, accumulator);
        index += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), accumulator);
    let mut sum: f32 = lanes.iter().sum();
    while index < left.len() {
        sum += left[index] * right[index];
        index += 1;
    }
    sum
}

/// Exposed for tests and benchmarks.
pub fn dot_f32_scalar(left: &[f32], right: &[f32]) -> f32 {
    dot_scalar(left, right)
}

/// `destination += scale * source`, element-wise (axpy).
pub fn axpy(destination: &mut [f32], scale: f32, source: &[f32]) {
    assert_eq!(destination.len(), source.len(), "axpy length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma_available() {
            // SAFETY: indices stay in bounds and the feature check guarantees AVX2 + FMA.
            unsafe { axpy_avx2(destination, scale, source) };
            return;
        }
    }
    for (destination, source) in destination.iter_mut().zip(source) {
        *destination += scale * source;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_avx2(destination: &mut [f32], scale: f32, source: &[f32]) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let scalar = scale;
    let vector = _mm256_set1_ps(scale);
    let mut index = 0;
    while index + 8 <= destination.len() {
        let current = _mm256_loadu_ps(destination.as_ptr().add(index));
        let source_values = _mm256_loadu_ps(source.as_ptr().add(index));
        let updated = _mm256_fmadd_ps(vector, source_values, current);
        _mm256_storeu_ps(destination.as_mut_ptr().add(index), updated);
        index += 8;
    }
    while index < destination.len() {
        destination[index] += scalar * source[index];
        index += 1;
    }
}

/// Integer dot product of two i8 slices, accumulated in i32.
pub fn dot_i8(left: &[i8], right: &[i8]) -> i32 {
    assert_eq!(left.len(), right.len(), "dot_i8 length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma_available() {
            // SAFETY: bounds are checked by the loop and AVX2 is available.
            return unsafe { dot_i8_avx2(left, right) };
        }
    }
    left.iter()
        .zip(right)
        .map(|(a, b)| *a as i32 * *b as i32)
        .sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(left: &[i8], right: &[i8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm_loadu_si128,
    };

    let mut accumulator = _mm256_setzero_si256();
    let mut index = 0;
    while index + 16 <= left.len() {
        let a = _mm_loadu_si128(left.as_ptr().add(index) as *const __m128i);
        let b = _mm_loadu_si128(right.as_ptr().add(index) as *const __m128i);
        let widened_a = _mm256_cvtepi8_epi16(a);
        let widened_b = _mm256_cvtepi8_epi16(b);
        accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(widened_a, widened_b));
        index += 16;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, accumulator);
    let mut sum: i32 = lanes.iter().sum();
    while index < left.len() {
        sum += left[index] as i32 * right[index] as i32;
        index += 1;
    }
    sum
}
