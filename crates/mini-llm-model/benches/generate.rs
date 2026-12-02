//! End-to-end generation throughput: KV cache versus full recomputation.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mini_llm_model::{ModelConfig, TinyGpt};
use mini_llm_nn::Rng;

const PROMPT: [usize; 4] = [1, 2, 3, 4];
const NEW_TOKENS: usize = 32;

fn build() -> TinyGpt {
    TinyGpt::new(ModelConfig::modern(64), &mut Rng::new(7)).unwrap()
}

fn generation_benchmarks(criterion: &mut Criterion) {
    let model = build();

    criterion.bench_function("generate/cached/32_tokens", |bencher| {
        bencher.iter(|| {
            black_box(
                model
                    .generate(&PROMPT, NEW_TOKENS, 0.0, &mut Rng::new(11))
                    .unwrap(),
            )
        })
    });

    let mut int8_model = build();
    int8_model.quantize_int8().unwrap();
    criterion.bench_function("generate/cached_int8/32_tokens", |bencher| {
        bencher.iter(|| {
            black_box(
                int8_model
                    .generate(&PROMPT, NEW_TOKENS, 0.0, &mut Rng::new(11))
                    .unwrap(),
            )
        })
    });

    criterion.bench_function("generate/uncached/32_tokens", |bencher| {
        bencher.iter(|| {
            black_box(
                model
                    .generate_uncached(&PROMPT, NEW_TOKENS, 0.0, &mut Rng::new(11))
                    .unwrap(),
            )
        })
    });
}

criterion_group!(benches, generation_benchmarks);
criterion_main!(benches);
