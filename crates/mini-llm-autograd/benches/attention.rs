//! Fused vs unfused single-head attention: forward, backward and graph cost.

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use mini_llm_autograd::TensorValue;
use mini_llm_tensor::Tensor;

const SEQ: usize = 64;
const HEAD_DIM: usize = 64;
const SCALE: f32 = 0.125;

fn values(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index + offset) as f32 * 0.001).sin() * 0.5)
        .collect()
}

fn mask() -> TensorValue {
    let mut data = vec![-1e9f32; SEQ * SEQ];
    for row in 0..SEQ {
        for column in 0..=row {
            data[row * SEQ + column] = 0.0;
        }
    }
    TensorValue::constant(data, vec![SEQ, SEQ]).unwrap()
}

fn inputs() -> (TensorValue, TensorValue, TensorValue) {
    let size = SEQ * HEAD_DIM;
    (
        TensorValue::param(Tensor::from_2d(SEQ, HEAD_DIM, values(size, 0)).unwrap()),
        TensorValue::param(Tensor::from_2d(SEQ, HEAD_DIM, values(size, 7)).unwrap()),
        TensorValue::param(Tensor::from_2d(SEQ, HEAD_DIM, values(size, 13)).unwrap()),
    )
}

fn attention_benchmarks(criterion: &mut Criterion) {
    let mask = mask();

    criterion.bench_function("attention/fused/seq64_dim64", |bencher| {
        bencher.iter_batched(
            inputs,
            |(query, key, value)| {
                let attended = query.fused_attention(&key, &value, &mask, SCALE).unwrap();
                let loss = attended.sum().unwrap();
                loss.backward().unwrap();
                black_box(loss.value());
            },
            BatchSize::SmallInput,
        )
    });

    criterion.bench_function("attention/unfused/seq64_dim64", |bencher| {
        bencher.iter_batched(
            inputs,
            |(query, key, value)| {
                let scores = query
                    .matmul(&key.transpose().unwrap())
                    .unwrap()
                    .scale(SCALE)
                    .unwrap()
                    .add(&mask)
                    .unwrap();
                let attended = scores
                    .softmax_rows()
                    .unwrap()
                    .matmul(&value)
                    .unwrap();
                let loss = attended.sum().unwrap();
                loss.backward().unwrap();
                black_box(loss.value());
            },
            BatchSize::SmallInput,
        )
    });
}

criterion_group!(benches, attention_benchmarks);
criterion_main!(benches);
