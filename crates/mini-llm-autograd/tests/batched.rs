//! Batched 3-D ops must match the per-slice 2-D graphs, forward and backward.

use mini_llm_autograd::TensorValue;
use mini_llm_tensor::Tensor;

fn values(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index + offset) as f32 * 0.021).sin() * 0.5)
        .collect()
}

fn param(data: Vec<f32>, shape: Vec<usize>) -> TensorValue {
    TensorValue::param(Tensor::new(data, shape).unwrap())
}

#[test]
fn batched_matmul_gradients_match_per_slice() {
    let (batch, m, k, n) = (2usize, 2usize, 3usize, 2usize);
    let a_data = values(batch * m * k, 1);
    let b_data = values(batch * k * n, 5);

    let a = param(a_data.clone(), vec![batch, m, k]);
    let b = param(b_data.clone(), vec![batch, k, n]);
    let product = a.matmul_batched(&b).unwrap();
    product.sum().unwrap().backward().unwrap();
    let batched_a = a.grad().unwrap().data().to_vec();
    let batched_b = b.grad().unwrap().data().to_vec();

    let mut expected_a = Vec::new();
    let mut expected_b = Vec::new();
    for item in 0..batch {
        let slice_a = param(
            a_data[item * m * k..(item + 1) * m * k].to_vec(),
            vec![m, k],
        );
        let slice_b = param(
            b_data[item * k * n..(item + 1) * k * n].to_vec(),
            vec![k, n],
        );
        slice_a
            .matmul(&slice_b)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        expected_a.extend_from_slice(slice_a.grad().unwrap().data());
        expected_b.extend_from_slice(slice_b.grad().unwrap().data());
    }

    assert_eq!(batched_a, expected_a);
    assert_eq!(batched_b, expected_b);
}

#[test]
fn batched_softmax_gradients_match_per_slice() {
    let (batch, rows, cols) = (2usize, 2usize, 3usize);
    let data = values(batch * rows * cols, 7);
    let coefficients = values(batch * rows * cols, 13);

    let scores = param(data.clone(), vec![batch, rows, cols]);
    let weights = TensorValue::constant(coefficients.clone(), vec![batch, rows, cols]).unwrap();
    scores
        .softmax_rows_batched()
        .unwrap()
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let batched = scores.grad().unwrap().data().to_vec();

    let mut expected = Vec::new();
    for item in 0..batch {
        let start = item * rows * cols;
        let slice = param(data[start..start + rows * cols].to_vec(), vec![rows, cols]);
        let slice_weights = TensorValue::constant(
            coefficients[start..start + rows * cols].to_vec(),
            vec![rows, cols],
        )
        .unwrap();
        slice
            .softmax_rows()
            .unwrap()
            .mul(&slice_weights)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        expected.extend_from_slice(slice.grad().unwrap().data());
    }

    assert_eq!(batched, expected);
}

#[test]
fn batched_transpose_is_its_own_inverse() {
    let tensor = param(values(2 * 3 * 4, 9), vec![2, 3, 4]);
    let round_trip = tensor
        .transpose_batched()
        .unwrap()
        .transpose_batched()
        .unwrap();
    assert_eq!(round_trip.value().data(), tensor.value().data());
    assert_eq!(round_trip.requires_grad(), tensor.requires_grad());
}

#[test]
fn head_major_round_trips_and_backprops() {
    let (rows, heads, head_dim) = (2usize, 3usize, 2usize);
    let data = values(rows * heads * head_dim, 3);
    let tensor = param(data.clone(), vec![rows, heads * head_dim]);

    let rebuilt = tensor
        .head_major(heads, head_dim)
        .unwrap()
        .row_major(heads, head_dim)
        .unwrap();
    assert_eq!(rebuilt.value().data(), tensor.value().data());

    let coefficients = values(rows * heads * head_dim, 11);
    let weights = TensorValue::constant(coefficients.clone(), vec![heads, rows, head_dim]).unwrap();
    tensor
        .head_major(heads, head_dim)
        .unwrap()
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let grad = tensor.grad().unwrap();
    for row in 0..rows {
        for head in 0..heads {
            for dim in 0..head_dim {
                assert_eq!(
                    grad.data()[row * heads * head_dim + head * head_dim + dim],
                    coefficients[(head * rows + row) * head_dim + dim]
                );
            }
        }
    }
}
