//! Fused vs unfused single-head attention: forward, backward and graph cost.

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use mini_llm_autograd::TensorValue;
use mini_llm_tensor::Tensor;

const HEAD_DIM: usize = 64;
const SCALE: f32 = 0.125;
const HEADS: usize = 8;

fn values(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index + offset) as f32 * 0.001).sin() * 0.5)
        .collect()
}

fn mask(seq: usize) -> TensorValue {
    let mut data = vec![-1e9f32; seq * seq];
    for row in 0..seq {
        for column in 0..=row {
            data[row * seq + column] = 0.0;
        }
    }
    TensorValue::constant(data, vec![seq, seq]).unwrap()
}

fn inputs(seq: usize) -> (TensorValue, TensorValue, TensorValue) {
    let size = seq * HEAD_DIM;
    (
        TensorValue::param(Tensor::from_2d(seq, HEAD_DIM, values(size, 0)).unwrap()),
        TensorValue::param(Tensor::from_2d(seq, HEAD_DIM, values(size, 7)).unwrap()),
        TensorValue::param(Tensor::from_2d(seq, HEAD_DIM, values(size, 13)).unwrap()),
    )
}

fn run_fused(query: &TensorValue, key: &TensorValue, value: &TensorValue, mask: &TensorValue) {
    let attended = query.fused_attention(key, value, mask, SCALE).unwrap();
    let loss = attended.sum().unwrap();
    loss.backward().unwrap();
    black_box(loss.value());
}

fn run_unfused(query: &TensorValue, key: &TensorValue, value: &TensorValue, mask: &TensorValue) {
    let scores = query
        .matmul(&key.transpose().unwrap())
        .unwrap()
        .scale(SCALE)
        .unwrap()
        .add(mask)
        .unwrap();
    let attended = scores.softmax_rows().unwrap().matmul(value).unwrap();
    let loss = attended.sum().unwrap();
    loss.backward().unwrap();
    black_box(loss.value());
}

fn pair(criterion: &mut Criterion, seq: usize) {
    let mask = mask(seq);
    for (label, fused) in [("fused", true), ("unfused", false)] {
        criterion.bench_function(
            &format!("attention/{label}/seq{seq}_dim{HEAD_DIM}"),
            |bencher| {
                bencher.iter_batched(
                    || inputs(seq),
                    |(query, key, value)| {
                        if fused {
                            run_fused(&query, &key, &value, &mask);
                        } else {
                            run_unfused(&query, &key, &value, &mask);
                        }
                    },
                    BatchSize::SmallInput,
                )
            },
        );
    }
}

/// Eight independent heads, the shape the model actually loops over.
fn multi_head(criterion: &mut Criterion) {
    let seq = 64;
    let mask = mask(seq);
    for (label, fused) in [("fused", true), ("unfused", false)] {
        criterion.bench_function(
            &format!("attention/{label}/heads{HEADS}_seq{seq}"),
            |bencher| {
                bencher.iter_batched(
                    || inputs(seq),
                    |(query, key, value)| {
                        for _ in 0..HEADS {
                            if fused {
                                run_fused(&query, &key, &value, &mask);
                            } else {
                                run_unfused(&query, &key, &value, &mask);
                            }
                        }
                    },
                    BatchSize::SmallInput,
                )
            },
        );
    }
}

fn attention_benchmarks(criterion: &mut Criterion) {
    pair(criterion, 64);
    pair(criterion, 256);
    multi_head(criterion);
}

criterion_group!(benches, attention_benchmarks);
criterion_main!(benches);
