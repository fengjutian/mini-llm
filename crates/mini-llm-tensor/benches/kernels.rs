use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use mini_llm_tensor::Tensor;

fn matrix(size: usize, phase: f32) -> Tensor {
    let values = (0..size * size)
        .map(|index| ((index as f32 + phase) * 0.013).sin())
        .collect();
    Tensor::from_2d(size, size, values).expect("square benchmark tensor")
}

fn matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_f32");
    for size in [32usize, 64, 128, 256] {
        let left = matrix(size, 0.0);
        let right = matrix(size, 1.0);
        group.throughput(Throughput::Elements((size * size * size) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, _| {
            b.iter(|| black_box(&left).matmul(black_box(&right)).unwrap())
        });
    }
    group.finish();
}

fn softmax(c: &mut Criterion) {
    let input = Tensor::new(
        (0..128 * 512)
            .map(|index| (index as f32 * 0.01).sin())
            .collect(),
        vec![128, 512],
    )
    .unwrap();
    c.bench_function("softmax_rows/128x512", |b| {
        b.iter(|| black_box(&input).softmax_rows().unwrap())
    });
}

fn affine(c: &mut Criterion) {
    let input = Tensor::new(vec![0.25; 128 * 256], vec![128, 256]).unwrap();
    let weight = Tensor::new(vec![0.01; 256 * 256], vec![256, 256]).unwrap();
    let bias = Tensor::new(vec![0.1; 256], vec![256]).unwrap();
    let mut group = c.benchmark_group("affine_f32/128x256");
    group.bench_function("separate", |b| {
        b.iter(|| {
            black_box(&input)
                .matmul(black_box(&weight))
                .unwrap()
                .add(black_box(&bias))
                .unwrap()
        })
    });
    group.bench_function("fused", |b| {
        b.iter(|| {
            black_box(&input)
                .matmul_add_bias(black_box(&weight), black_box(&bias))
                .unwrap()
        })
    });
    group.finish();
}

fn elementwise(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise_add");
    for elements in [4096usize, 1 << 20] {
        let side = (elements as f64).sqrt() as usize;
        let left = Tensor::new(vec![0.5; side * side], vec![side, side]).unwrap();
        let right = Tensor::new(vec![0.25; side * side], vec![side, side]).unwrap();
        group.throughput(Throughput::Elements((side * side) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(side * side), &side, |b, _| {
            b.iter(|| black_box(&left).add(black_box(&right)).unwrap())
        });
    }
    group.finish();
}

fn softmax_large(c: &mut Criterion) {
    let input = Tensor::new(
        (0..512 * 512)
            .map(|index| (index as f32 * 0.01).sin())
            .collect(),
        vec![512, 512],
    )
    .unwrap();
    c.bench_function("softmax_rows/512x512", |b| {
        b.iter(|| black_box(&input).softmax_rows().unwrap())
    });
}

fn batched_matmul(c: &mut Criterion) {
    for (batch, m, k, n) in [(8usize, 1usize, 64usize, 64usize), (8, 32, 64, 64)] {
        let left = Tensor::new(
            (0..batch * m * k)
                .map(|i| (i as f32 * 0.01).sin())
                .collect(),
            vec![batch, m, k],
        )
        .unwrap();
        let right = Tensor::new(
            (0..batch * k * n)
                .map(|i| (i as f32 * 0.013).cos())
                .collect(),
            vec![batch, k, n],
        )
        .unwrap();
        let label = format!("matmul_batched/{batch}x{m}x{k}x{n}");
        c.bench_function(&label, |b| {
            b.iter(|| black_box(&left).matmul_batched(black_box(&right)).unwrap())
        });

        let loop_label = format!("matmul_loop/{batch}x{m}x{k}x{n}");
        c.bench_function(&loop_label, |b| {
            b.iter(|| {
                let mut data = Vec::with_capacity(batch * m * n);
                for item in 0..batch {
                    let left_slice = Tensor::from_2d(
                        m,
                        k,
                        left.data()[item * m * k..(item + 1) * m * k].to_vec(),
                    )
                    .unwrap();
                    let right_slice = Tensor::from_2d(
                        k,
                        n,
                        right.data()[item * k * n..(item + 1) * k * n].to_vec(),
                    )
                    .unwrap();
                    data.extend_from_slice(left_slice.matmul(&right_slice).unwrap().data());
                }
                black_box(data)
            })
        });
    }
}
fn affine_head_major(c: &mut Criterion) {
    let (rows, k, hidden, heads) = (96usize, 64usize, 64usize, 4usize);
    let input = Tensor::from_2d(
        rows,
        k,
        (0..rows * k).map(|i| (i as f32 * 0.01).sin()).collect(),
    )
    .unwrap();
    let weight = Tensor::from_2d(
        k,
        hidden,
        (0..k * hidden).map(|i| (i as f32 * 0.013).cos()).collect(),
    )
    .unwrap();
    let bias = Tensor::new(vec![0.01; hidden], vec![hidden]).unwrap();

    c.bench_function("affine_head_major/fused", |b| {
        b.iter(|| {
            black_box(&input)
                .matmul_add_bias_head_major(black_box(&weight), black_box(&bias), heads)
                .unwrap()
        })
    });

    let head_dim = hidden / heads;
    c.bench_function("affine_head_major/project_then_permute", |b| {
        b.iter(|| {
            let row_major = black_box(&input)
                .matmul_add_bias(black_box(&weight), black_box(&bias))
                .unwrap();
            let mut data = vec![0.0f32; rows * hidden];
            for row in 0..rows {
                for head in 0..heads {
                    for dim in 0..head_dim {
                        data[(head * rows + row) * head_dim + dim] =
                            row_major.data()[row * hidden + head * head_dim + dim];
                    }
                }
            }
            Tensor::new(data, vec![heads, rows, head_dim]).unwrap()
        })
    });
}

fn simd_dot(c: &mut Criterion) {
    for len in [16usize, 256usize] {
        let left: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
        let right: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
        c.bench_function(&format!("simd_dot/{len}"), |b| {
            b.iter(|| mini_llm_tensor::dot_f32(black_box(&left), black_box(&right)))
        });
        c.bench_function(&format!("simd_dot_scalar/{len}"), |b| {
            b.iter(|| mini_llm_tensor::dot_f32_scalar(black_box(&left), black_box(&right)))
        });
    }
}

fn q8_matvec(c: &mut Criterion) {
    let (rows, cols) = (64usize, 64usize);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.017).sin()) * 0.8)
        .collect();
    let input: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
    let tensor = Tensor::from_2d(rows, cols, weights.clone()).unwrap();
    let quantized = mini_llm_tensor::Q8Matrix::quantize(&tensor).unwrap();
    c.bench_function("q8_matvec/64x64", |b| {
        b.iter(|| quantized.matvec(black_box(&input)).unwrap())
    });

    let mut transposed = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            transposed[col * rows + row] = weights[row * cols + col];
        }
    }
    let weight_t = Tensor::from_2d(cols, rows, transposed).unwrap();
    let input_tensor = Tensor::from_2d(1, cols, input.clone()).unwrap();
    c.bench_function("f32_matvec/64x64", |b| {
        b.iter(|| {
            black_box(&input_tensor)
                .matmul(black_box(&weight_t))
                .unwrap()
        })
    });
}

criterion_group!(
    kernels,
    matmul,
    batched_matmul,
    affine_head_major,
    simd_dot,
    q8_matvec,
    softmax,
    softmax_large,
    elementwise,
    affine
);
criterion_main!(kernels);
