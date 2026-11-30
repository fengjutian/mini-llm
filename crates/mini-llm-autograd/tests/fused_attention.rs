//! Fused attention must match the unfused composition, forward and backward.

use mini_llm_autograd::TensorValue;
use mini_llm_tensor::Tensor;

fn tensor(data: &[f32], shape: [usize; 2]) -> TensorValue {
    TensorValue::param(Tensor::from_2d(shape[0], shape[1], data.to_vec()).unwrap())
}

#[derive(Debug, PartialEq)]
struct Run {
    loss: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
}

fn run(fused: bool) -> Run {
    let q = tensor(&[0.4, -0.2, 0.1, 0.9, -0.7, 0.3, 0.2, 0.5], [2, 4]);
    let k = tensor(&[0.1, 0.3, -0.5, 0.2, 0.7, -0.4, 0.0, 0.6], [2, 4]);
    let v = tensor(&[0.3, -0.6, 0.8, 0.1, -0.2, 0.4, 0.5, -0.9], [2, 4]);
    let mask = TensorValue::constant(vec![0.0, -1e9, 0.0, 0.0], vec![2, 2]).unwrap();
    let coefficients =
        TensorValue::constant(vec![0.5, -0.3, 0.7, 0.2, -0.6, 0.4, 0.9, -0.1], vec![2, 4]).unwrap();
    let scale = 0.5;

    let attended = if fused {
        q.fused_attention(&k, &v, &mask, scale).unwrap()
    } else {
        let scores = q
            .matmul(&k.transpose().unwrap())
            .unwrap()
            .scale(scale)
            .unwrap()
            .add(&mask)
            .unwrap();
        scores.softmax_rows().unwrap().matmul(&v).unwrap()
    };
    let loss = attended.mul(&coefficients).unwrap().sum().unwrap();
    loss.backward().unwrap();
    Run {
        loss: loss.value().data().to_vec(),
        dq: q.grad().unwrap().data().to_vec(),
        dk: k.grad().unwrap().data().to_vec(),
        dv: v.grad().unwrap().data().to_vec(),
    }
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-4,
            "{label}[{index}]: fused={actual} unfused={expected}"
        );
    }
}

#[test]
fn fused_attention_matches_unfused_composition() {
    let fused = run(true);
    let unfused = run(false);
    assert_close(&fused.loss, &unfused.loss, "loss");
    assert_close(&fused.dq, &unfused.dq, "dq");
    assert_close(&fused.dk, &unfused.dk, "dk");
    assert_close(&fused.dv, &unfused.dv, "dv");
}

#[test]
fn fused_attention_has_fewer_graph_nodes() {
    let q = TensorValue::param(
        Tensor::from_2d(
            4,
            4,
            vec![
                0.1, -0.2, 0.3, 0.4, 0.2, 0.5, -0.1, 0.6, 0.3, 0.1, 0.7, -0.4, 0.2, 0.3, 0.4, 0.5,
            ],
        )
        .unwrap(),
    );
    let k = TensorValue::param(
        Tensor::from_2d(
            4,
            4,
            vec![
                0.2, 0.1, -0.3, 0.4, 0.5, -0.2, 0.1, 0.3, 0.6, 0.2, -0.4, 0.1, 0.3, 0.5, 0.2, -0.1,
            ],
        )
        .unwrap(),
    );
    let v = TensorValue::param(
        Tensor::from_2d(
            4,
            4,
            vec![
                0.3, -0.1, 0.2, 0.4, 0.1, 0.6, -0.2, 0.3, 0.5, 0.1, 0.4, -0.3, 0.2, 0.4, 0.1, 0.5,
            ],
        )
        .unwrap(),
    );
    let mask = TensorValue::constant(
        vec![
            0.0, -1e9, -1e9, -1e9, 0.0, 0.0, -1e9, -1e9, 0.0, 0.0, 0.0, -1e9, 0.0, 0.0, 0.0, 0.0,
        ],
        vec![4, 4],
    )
    .unwrap();

    let fused_nodes = q
        .fused_attention(&k, &v, &mask, 0.5)
        .unwrap()
        .sum()
        .unwrap()
        .graph_summary()
        .len();
    let unfused_nodes = q
        .matmul(&k.transpose().unwrap())
        .unwrap()
        .scale(0.5)
        .unwrap()
        .add(&mask)
        .unwrap()
        .softmax_rows()
        .unwrap()
        .matmul(&v)
        .unwrap()
        .sum()
        .unwrap()
        .graph_summary()
        .len();
    assert!(
        fused_nodes < unfused_nodes,
        "fused graph has {fused_nodes} nodes, unfused has {unfused_nodes}"
    );
}
