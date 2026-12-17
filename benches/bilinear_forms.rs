//! Compare scalar reductions with reusable vector products on the same design.

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use approx::assert_relative_eq;
use lazymatrix::{Execution, LazyMatrix, MatTransposeVecInto, MatVecInto, MatrixShape};
use ndarray::{Array1, Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

const METHODS: [&str; 4] = ["forward", "transpose", "buffered_lanes", "fused_lanes"];

fn time(mut run: impl FnMut() -> f64) -> f64 {
    let start = Instant::now();
    for iterations in 1.. {
        black_box(run());
        let elapsed = start.elapsed();
        if elapsed >= Duration::from_millis(12) {
            return elapsed.as_secs_f64() * 1e6 / f64::from(iterations);
        }
    }
    unreachable!()
}

struct Fixture<'a> {
    name: &'a str,
    left: &'a Array1<f64>,
    right: &'a Array1<f64>,
    centers: &'a [f64],
    stored: usize,
}

impl Fixture<'_> {
    fn measure<M>(
        &self,
        matrix: &M,
        transpose_lanes: bool,
        prepare: impl Fn(&[f64]) -> f64 + Sync,
        product: impl Fn(usize, &[f64], f64) -> f64 + Sync,
        pools: &[ThreadPool],
    ) where
        M: MatVecInto<Array1<f64>> + MatTransposeVecInto<Array1<f64>> + Sync,
    {
        let design = LazyMatrix::from_column_parts(matrix, Some(self.centers.to_vec()), None);
        let mut rows = Array1::zeros(matrix.nrows());
        let mut columns = Array1::zeros(matrix.ncols());
        (&design)
            .with_execution(Execution::serial())
            .matvec_into(self.right, &mut rows)
            .unwrap();
        let expected = self.left.dot(&rows);
        let (weights, input) = if transpose_lanes {
            (self.right, self.left)
        } else {
            (self.left, self.right)
        };
        let weights = weights.as_slice().unwrap();
        let input = input.as_slice().unwrap();
        let mut scratch = vec![0.0; weights.len()];

        for pool in pools {
            let workers = pool.current_num_threads();
            let chunk = weights.len().div_ceil(workers);
            let fill = |offset, work: &mut [f64], shift| {
                let input = black_box(input);
                for (i, slot) in work.iter_mut().enumerate() {
                    *slot = product(offset + i, input, shift);
                }
            };
            let dot = |work: &[f64], weights: &[f64]| {
                work.iter().zip(weights).map(|(&a, &b)| a * b).sum::<f64>()
            };
            let fused = |offset, weights: &[f64], shift| {
                let input = black_box(input);
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| product(offset + i, input, shift) * weight)
                    .sum::<f64>()
            };

            pool.install(|| {
                let mut run = |method| {
                    let shift = if method >= 2 {
                        prepare(black_box(input))
                    } else {
                        0.0
                    };
                    match method {
                        0 => {
                            design
                                .matvec_into(black_box(self.right), &mut rows)
                                .unwrap();
                            self.left.dot(&rows)
                        }
                        1 => {
                            design
                                .mat_transpose_vec_into(black_box(self.left), &mut columns)
                                .unwrap();
                            columns.dot(self.right)
                        }
                        2 if workers == 1 => {
                            fill(0, &mut scratch, shift);
                            dot(&scratch, weights)
                        }
                        2 => scratch
                            .par_chunks_mut(chunk)
                            .zip(weights.par_chunks(chunk))
                            .enumerate()
                            .map(|(idx, (work, weights))| {
                                fill(idx * chunk, work, shift);
                                dot(work, weights)
                            })
                            .sum(),
                        3 if workers == 1 => fused(0, weights, shift),
                        3 => weights
                            .par_chunks(chunk)
                            .enumerate()
                            .map(|(idx, weights)| fused(idx * chunk, weights, shift))
                            .sum(),
                        _ => unreachable!(),
                    }
                };
                for method in 0..METHODS.len() {
                    assert_relative_eq!(
                        run(method),
                        expected,
                        epsilon = 1e-10,
                        max_relative = 1e-10
                    );
                    for _ in 0..3 {
                        black_box(run(method));
                    }
                }
                for sample in 0..9 {
                    for index in 0..METHODS.len() {
                        let method = (sample + index) % METHODS.len();
                        let us = time(|| run(method));
                        println!(
                            "{},{},{},{},{workers},{},{sample},{us:.6},{expected:.12e}",
                            self.name,
                            matrix.nrows(),
                            matrix.ncols(),
                            self.stored,
                            METHODS[method],
                        );
                    }
                }
            });
        }
    }
}

fn dense(rows: usize, columns: usize, rng: &mut ChaCha8Rng, pools: &[ThreadPool]) {
    let data = Array2::from_shape_simple_fn((rows, columns), || rng.random_range(-1.0..1.0));
    let left = Array1::from_shape_simple_fn(rows, || rng.random_range(0.25..1.0));
    let right = Array1::from_shape_simple_fn(columns, || rng.random_range(0.25..1.0));
    let centers: Vec<f64> = (0..columns).map(|_| rng.random_range(0.05..0.25)).collect();
    let mut fixture = Fixture {
        name: "dense_row_major",
        left: &left,
        right: &right,
        centers: &centers,
        stored: data.len(),
    };
    let values = data.as_slice().unwrap();
    fixture.measure(
        &data,
        false,
        |_| 0.0,
        |i, input, _| {
            values[i * columns..(i + 1) * columns]
                .iter()
                .zip(&centers)
                .zip(input)
                .map(|((&a, &c), &v)| (a - c) * v)
                .sum()
        },
        pools,
    );

    let data = Array2::from_shape_fn((rows, columns).f(), |index| data[index]);
    let values = data.as_slice_memory_order().unwrap();
    fixture.name = "dense_column_major";
    fixture.measure(
        &data,
        true,
        |_| 0.0,
        |j, input, _| {
            values[j * rows..(j + 1) * rows]
                .iter()
                .zip(input)
                .map(|(&a, &u)| (a - centers[j]) * u)
                .sum()
        },
        pools,
    );
}

fn sparse(
    rows: usize,
    columns: usize,
    average: usize,
    skew: bool,
    rng: &mut ChaCha8Rng,
    pools: &[ThreadPool],
) {
    let mut triplets = sprs::TriMat::with_capacity((rows, columns), rows * average);
    for row in 0..rows {
        // Put about 75% of entries in the first row quarter in the skewed cases.
        let count = if !skew {
            average
        } else if row < rows / 4 {
            3 * average
        } else {
            average / 3
        };
        let spacing = columns / count;
        for j in 0..count {
            let col = j * spacing + rng.random_range(0..spacing);
            triplets.add_triplet(row, col, rng.random_range(-1.0..1.0));
        }
    }
    let csr = triplets.to_csr::<usize>();
    let csc = csr.to_csc();
    let left = Array1::from_shape_simple_fn(rows, || rng.random_range(0.25..1.0));
    let right = Array1::from_shape_simple_fn(columns, || rng.random_range(0.25..1.0));
    let centers: Vec<f64> = (0..columns).map(|_| rng.random_range(0.05..0.25)).collect();
    let mut fixture = Fixture {
        name: if skew { "csr_skewed" } else { "csr_uniform" },
        left: &left,
        right: &right,
        centers: &centers,
        stored: csr.nnz(),
    };

    for (matrix, transpose) in [(&csr, false), (&csc, true)] {
        if transpose {
            fixture.name = if skew {
                "csc_row_skewed"
            } else {
                "csc_uniform"
            };
        }
        let ptr = matrix.indptr();
        fixture.measure(
            matrix,
            transpose,
            |input| {
                if transpose {
                    input.iter().sum()
                } else {
                    centers.iter().zip(input).map(|(&c, &v)| c * v).sum()
                }
            },
            |lane, input, shift| {
                let range = ptr.outer_inds_sz(lane);
                let raw: f64 = matrix.indices()[range.clone()]
                    .iter()
                    .zip(&matrix.data()[range])
                    .map(|(&i, &value)| value * input[i])
                    .sum();
                let shift = if transpose {
                    centers[lane] * shift
                } else {
                    shift
                };
                raw - shift
            },
            pools,
        );
    }
}

fn main() {
    let pools: Vec<_> = [1, 2, 4, 8]
        .into_iter()
        .map(|workers| {
            ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
        })
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    println!("fixture,rows,columns,stored,workers,method,sample,microseconds,value");
    for (rows, columns) in [
        (512, 16),
        (4_096, 32),
        (32_768, 32),
        (32_768, 512),
        (128, 8_192),
    ] {
        dense(rows, columns, &mut rng, &pools);
    }
    for (rows, columns, average) in [
        (512, 128, 6),
        (32_768, 512, 6),
        (262_144, 512, 9),
        (512, 8_192, 48),
    ] {
        for skew in [false, true] {
            sparse(rows, columns, average, skew, &mut rng, &pools);
        }
    }
}
