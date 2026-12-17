//! Measure fitted conversion separately from fitting and allocation.

use std::{hint::black_box, ops::Range, time::Duration};

use criterion::{Criterion, Throughput, criterion_group, criterion_main, measurement::WallTime};
use lazymatrix::{
    ColumnNormalizationParams, Execution, LazyMatrix, MaterializeDense, MatrixShape,
    MatrixTraversal, MatrixWrite,
};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};
use ndarray::{Array2, ShapeBuilder};

// Model an output that exposes only indexed writes.
struct IndexedOutput(Array2<f64>);
impl MatrixShape for IndexedOutput {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
}
impl MatrixWrite<f64> for IndexedOutput {
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.0[(i, j)] = value;
    }
}

fn benchmark(c: &mut Criterion) {
    for (n, p) in [(256, 127), (2048, 513), (8192, 1025)] {
        let values = |(i, j): (usize, usize)| ((i * 13 + j * 7) % 31) as f64 / 8.;
        let row_major = Array2::from_shape_fn((n, p), values);
        let column_major = Array2::from_shape_fn((n, p).f(), values);
        let params = ColumnNormalizationParams::from_parts(
            p,
            Some((0..p).map(|j| (j % 7) as f64 / 8.).collect()),
            Some(vec![-1.; p]),
        );
        let mut triplets = sprs::TriMat::new((n, p));
        for ((i, j), &value) in row_major.indexed_iter() {
            if ((i * 47) ^ (j * 37)) % 43 < 3 {
                triplets.add_triplet(i, j, value);
            }
        }
        let csr = triplets.to_csr::<usize>();
        let csc = triplets.to_csc::<usize>();
        let mut row_out = Array2::zeros((n, p));
        let mut col_out = Array2::zeros((n, p).f());
        let mut generic = IndexedOutput(Array2::zeros((n, p)));
        for (policy, execution) in [
            ("serial", Execution::serial()),
            ("auto", Execution::default()),
        ] {
            let mut group = c.benchmark_group(format!("eager/{n}x{p}/{policy}"));
            // Count the normalized result once, independent of temporary traffic.
            group.throughput(Throughput::Bytes(
                (n * p * std::mem::size_of::<f64>()) as u64,
            ));
            for (name, mut data) in [
                ("in_place_rows", row_major.clone()),
                ("in_place_cols", column_major.clone()),
            ] {
                group.bench_function(name, |b| {
                    b.iter(|| {
                        let input = data.view_mut().with_execution(execution.clone());
                        black_box(
                            LazyMatrix::from_parts(input, black_box(params.view())).into_eager(),
                        );
                    })
                });
            }
            copy(
                &mut group,
                "dense_to_rows",
                &row_major,
                &mut row_out,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "dense_to_cols",
                &column_major,
                &mut col_out,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "dense_to_indexed",
                &row_major,
                &mut generic,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "csr_to_rows",
                &csr,
                &mut row_out,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "csc_to_rows",
                &csc,
                &mut row_out,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "csc_to_cols",
                &csc,
                &mut col_out,
                &params,
                &execution,
            );
            copy(
                &mut group,
                "csc_to_indexed",
                &csc,
                &mut generic,
                &params,
                &execution,
            );
            let normalized =
                |v, j: usize| (v - params.centers().unwrap()[j]) / params.scales().unwrap()[j];
            group.bench_function("panel_dense_to_indexed", |b| {
                b.iter(|| {
                    panel_copy(
                        &mut generic,
                        true,
                        execution.is_serial(),
                        |rows, cols, buffer| {
                            for (r, i) in rows.enumerate() {
                                for (c, j) in cols.clone().enumerate() {
                                    buffer[r * cols.len() + c] = normalized(row_major[(i, j)], j);
                                }
                            }
                        },
                    );
                    black_box(&generic);
                })
            });
            group.bench_function("panel_csc_to_indexed", |b| {
                b.iter(|| {
                    panel_copy(
                        &mut generic,
                        false,
                        execution.is_serial(),
                        |rows, cols, buffer| {
                            let (r, c, nc) = (rows.start, cols.start, cols.len());
                            for i in 0..rows.len() {
                                for (k, j) in cols.clone().enumerate() {
                                    buffer[i * nc + k] = normalized(0., j);
                                }
                            }
                            csc.for_each_entry(rows, cols, |i, j, v| {
                                buffer[(i - r) * nc + j - c] = normalized(v, j);
                            })
                            .unwrap();
                        },
                    );
                    black_box(&generic);
                })
            });
            if execution.is_serial() {
                group.bench_function("copy_only", |b| {
                    b.iter(|| {
                        row_out
                            .as_slice_mut()
                            .unwrap()
                            .copy_from_slice(black_box(row_major.as_slice().unwrap()));
                        black_box(&row_out);
                    })
                });
            }
            group.finish();
        }
    }
}

fn copy<M: MaterializeDense<f64>, O: MatrixWrite<f64>>(
    group: &mut criterion::BenchmarkGroup<'_, WallTime>,
    name: &str,
    source: &M,
    out: &mut O,
    params: &ColumnNormalizationParams<f64>,
    execution: &Execution,
) where
    M::Error: std::fmt::Debug,
{
    let op = LazyMatrix::from_parts(source.with_execution(execution.clone()), params.view());
    group.bench_function(name, |b| {
        b.iter(|| {
            black_box(op.to_eager_into(black_box(out)).unwrap());
        })
    });
}

// Compare allocation and commit bandwidth for a prototype over generic output.
fn panel_copy(
    out: &mut IndexedOutput,
    rows_first: bool,
    serial: bool,
    gather: impl Fn(Range<usize>, Range<usize>, &mut [f64]) + Sync,
) {
    use rayon::prelude::*;

    let (n, p) = (out.nrows(), out.ncols());
    let (outer, inner) = if rows_first { (n, p) } else { (p, n) };
    let width = ((512 * 1024) / std::mem::size_of::<f64>() / inner)
        .max(1)
        .min(outer);
    let count = outer.div_ceil(width);
    let workers = if serial {
        1
    } else {
        rayon::current_num_threads().min(8).min(count)
    };
    let mut buffers = vec![vec![0.0; width * inner]; workers];
    let rectangle = |k: usize| {
        let origin = k * width;
        let range = origin..(origin + width).min(outer);
        if rows_first {
            (range, 0..p)
        } else {
            (0..n, range)
        }
    };
    for first in (0..count).step_by(workers) {
        let current = &mut buffers[..(count - first).min(workers)];
        let fill = |(offset, buffer): (usize, &mut Vec<f64>)| {
            let (rows, cols) = rectangle(first + offset);
            gather(rows, cols, buffer);
        };
        if serial {
            current.iter_mut().enumerate().for_each(fill);
        } else {
            current.par_iter_mut().enumerate().for_each(fill);
        }
        for (i, buffer) in current.iter().enumerate() {
            let (rows, cols) = rectangle(first + i);
            for (r, row) in rows.enumerate() {
                for (j, col) in cols.clone().enumerate() {
                    out.set(row, col, buffer[r * cols.len() + j]);
                }
            }
        }
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(70))
        .measurement_time(Duration::from_millis(240)).sample_size(12);
    targets = benchmark
}
criterion_main!(benches);
