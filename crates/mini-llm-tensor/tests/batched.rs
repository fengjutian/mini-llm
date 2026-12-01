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
