//! 3-D batched kernel parity with the per-slice 2-D kernels.

use mini_llm_tensor::Tensor;

fn values(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index + offset) as f32 * 0.017).sin() * 0.5)
        .collect()
}

#[test]
fn batched_matmul_matches_per_slice_matmul() {
    let (batch, m, k, n) = (3usize, 4usize, 5usize, 6usize);
    let left = Tensor::new(values(batch * m * k, 0), vec![batch, m, k]).unwrap();
    let right = Tensor::new(values(batch * k * n, 7), vec![batch, k, n]).unwrap();

    let batched = left.matmul_batched(&right).unwrap();
    assert_eq!(batched.shape(), [batch, m, n]);

    for item in 0..batch {
        let left_slice =
            Tensor::from_2d(m, k, left.data()[item * m * k..(item + 1) * m * k].to_vec()).unwrap();
        let right_slice = Tensor::from_2d(
            k,
            n,
            right.data()[item * k * n..(item + 1) * k * n].to_vec(),
        )
        .unwrap();
        let expected = left_slice.matmul(&right_slice).unwrap();
        assert_eq!(
            &batched.data()[item * m * n..(item + 1) * m * n],
            expected.data()
        );
    }
}

#[test]
fn batched_transpose_round_trips() {
    let (batch, m, n) = (2usize, 3usize, 4usize);
    let tensor = Tensor::new(values(batch * m * n, 3), vec![batch, m, n]).unwrap();
    let transposed = tensor.transpose_batched().unwrap();
    assert_eq!(transposed.shape(), [batch, n, m]);
    assert_eq!(
        transposed.transpose_batched().unwrap().data(),
        tensor.data()
    );
}

#[test]
fn batched_softmax_matches_per_slice_softmax() {
    let (batch, rows, cols) = (2usize, 3usize, 5usize);
    let tensor = Tensor::new(values(batch * rows * cols, 11), vec![batch, rows, cols]).unwrap();
    let batched = tensor.softmax_rows_batched().unwrap();
    for item in 0..batch {
        let start = item * rows * cols;
        let slice = Tensor::from_2d(
            rows,
            cols,
            tensor.data()[start..start + rows * cols].to_vec(),
        )
        .unwrap();
        let expected = slice.softmax_rows().unwrap();
        assert_eq!(&batched.data()[start..start + rows * cols], expected.data());
    }
}

#[test]
fn head_major_projection_matches_projection_then_permute() {
    let (rows, k, hidden, heads) = (3usize, 4usize, 6usize, 3usize);
    let input = Tensor::from_2d(rows, k, values(rows * k, 0)).unwrap();
    let weight = Tensor::from_2d(k, hidden, values(k * hidden, 5)).unwrap();
    let bias = Tensor::new(values(hidden, 9), vec![hidden]).unwrap();

    let fused = input
        .matmul_add_bias_head_major(&weight, &bias, heads)
        .unwrap();
    assert_eq!(fused.shape(), [heads, rows, hidden / heads]);

    let row_major = input.matmul_add_bias(&weight, &bias).unwrap();
    let head_dim = hidden / heads;
    for head in 0..heads {
        for row in 0..rows {
            for dim in 0..head_dim {
                assert_eq!(
                    fused.data()[(head * rows + row) * head_dim + dim],
                    row_major.data()[row * hidden + head * head_dim + dim]
                );
            }
        }
    }
}

#[test]
fn simd_dot_matches_scalar() {
    for len in 1..=65usize {
        let left: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
        let right: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
        let fast = mini_llm_tensor::dot_f32(&left, &right);
        let scalar = mini_llm_tensor::dot_f32_scalar(&left, &right);
        assert!(
            (fast - scalar).abs() <= 1e-4 * (1.0 + scalar.abs()),
            "len {len}: simd {fast} scalar {scalar}"
        );
    }
}

#[test]
fn simd_axpy_matches_manual() {
    for len in 1..=33usize {
        let source: Vec<f32> = (0..len).map(|i| (i as f32 * 0.21).sin()).collect();
        let mut dst: Vec<f32> = (0..len).map(|i| (i as f32 * 0.13).cos()).collect();
        let mut expected = dst.clone();
        for (dst, src) in expected.iter_mut().zip(&source) {
            *dst += 0.75 * src;
        }
        mini_llm_tensor::axpy(&mut dst, 0.75, &source);
        for (actual, expected) in dst.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "len {len}"
            );
        }
    }
}

#[test]
fn q8_roundtrip_is_within_half_a_step() {
    let (rows, cols) = (4usize, 7usize);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.37).sin() * 3.0) + 0.25)
        .collect();
    let tensor = Tensor::from_2d(rows, cols, data.clone()).unwrap();
    let quantized = mini_llm_tensor::Q8Matrix::quantize(&tensor).unwrap();
    assert_eq!(quantized.shape(), [rows, cols]);
    assert_eq!(quantized.payload_bytes(), rows * cols);

    let restored = quantized.dequantize();
    for row in 0..rows {
        let tolerance = quantized.scale(row) * 0.5 + 1e-5;
        for column in 0..cols {
            let original = data[row * cols + column];
            let value = restored.data()[row * cols + column];
            assert!(
                (original - value).abs() <= tolerance,
                "{original} vs {value}"
            );
        }
    }
}

#[test]
fn q8_zero_rows_do_not_divide_by_zero() {
    let tensor = Tensor::from_2d(2, 2, vec![0.0, 0.0, 1.0, -1.0]).unwrap();
    let quantized = mini_llm_tensor::Q8Matrix::quantize(&tensor).unwrap();
    assert_eq!(quantized.dequantize().data(), &[0.0, 0.0, 1.0, -1.0]);
}

#[test]
fn q8_matvec_tracks_the_f32_product() {
    let (rows, cols) = (16usize, 32usize);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.017).sin()) * 0.8)
        .collect();
    let input: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
    let tensor = Tensor::from_2d(rows, cols, weights.clone()).unwrap();
    let quantized = mini_llm_tensor::Q8Matrix::quantize(&tensor).unwrap();
    let q8 = quantized.matvec(&input).unwrap();

    // Reference: x [1, cols] @ Wᵀ [cols, rows].
    let mut transposed = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            transposed[col * rows + row] = weights[row * cols + col];
        }
    }
    let weight_t = Tensor::from_2d(cols, rows, transposed).unwrap();
    let reference = Tensor::from_2d(1, cols, input.clone())
        .unwrap()
        .matmul(&weight_t)
        .unwrap();

    for (index, (actual, expected)) in q8.iter().zip(reference.data()).enumerate() {
        let tolerance = 5e-2 * (1.0 + expected.abs());
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn simd_i8_dot_matches_scalar() {
    for len in 1..=65usize {
        let left: Vec<i8> = (0..len).map(|i| ((i as i32 * 7) % 31 - 15) as i8).collect();
        let right: Vec<i8> = (0..len).map(|i| ((i as i32 * 5) % 29 - 14) as i8).collect();
        let expected: i32 = left
            .iter()
            .zip(&right)
            .map(|(a, b)| *a as i32 * *b as i32)
            .sum();
        assert_eq!(
            mini_llm_tensor::dot_i8(&left, &right),
            expected,
            "len {len}"
        );
    }
}
