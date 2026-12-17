//! Measure stage fitting and products on fitted row normalizations and chains.

use std::{hint::black_box, time::Duration};

use criterion::{Criterion, criterion_group, criterion_main};
use lazymatrix::{
    ColumnNormalization, Execution, LazyMatrix, MatMatInto, MatTransposeMatInto,
    MatTransposeVecInto, MatVecInto, MatrixShape, NormalizationParams, RectangularProducts,
    RowNormalization, WeightedColumnSumsInto, WeightedGramInto,
};

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{ndarray, sprs};

fn benchmark(c: &mut Criterion) {
    for (n, p) in [(512usize, 65), (4096, 129), (8192, 257)] {
        let dense = ndarray::Array2::from_shape_fn((n, p), |(i, j)| {
            16. + ((i.wrapping_mul(173) ^ (j * 337)) % 127) as f64 / 32.
        });
        let mut coo = sprs::TriMat::new((n, p));
        for ((i, j), &value) in dense.indexed_iter() {
            if (i * 13 + j * 23) % 29 < 5 {
                coo.add_triplet(i, j, value);
            }
        }
        let csr = coo.to_csr::<usize>();
        let csc = coo.to_csc::<usize>();
        let rows = RowNormalization::standardize();
        let columns = ColumnNormalization::standardize();
        let mixed = rows.then(columns).then(rows);
        let column_chain = columns.then(ColumnNormalization::new(
            lazymatrix::Centering::None,
            lazymatrix::Scaling::L2,
        ));
        for (policy, execution) in [
            ("serial", Execution::serial()),
            ("auto", Execution::default()),
        ] {
            let d = (&dense).with_execution(execution.clone());
            let r = (&csr).with_execution(execution.clone());
            let s = (&csc).with_execution(execution);
            let mut group = c.benchmark_group(format!("pipeline/{n}x{p}/{policy}"));
            group.bench_function("fit_rows_dense", |b| {
                b.iter(|| black_box(rows.fit(&d).unwrap()))
            });
            group.bench_function("fit_rows_csr", |b| {
                b.iter(|| black_box(rows.fit(&r).unwrap()))
            });
            group.bench_function("fit_mixed", |b| {
                b.iter(|| black_box(mixed.fit(&d).unwrap()))
            });
            group.bench_function("fit_columns_csc", |b| {
                b.iter(|| black_box(column_chain.fit(&s).unwrap()))
            });
            measure(&mut group, "dense_rows", &rows.fit_apply(&d).unwrap());
            measure(&mut group, "csr_rows", &rows.fit_apply(r).unwrap());
            measure(&mut group, "dense_mixed", &mixed.fit_apply(d).unwrap());
            measure(
                &mut group,
                "csc_columns",
                &column_chain.fit_apply(s).unwrap(),
            );
            group.finish();
        }
    }
}

fn measure<M, P>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    label: &str,
    op: &LazyMatrix<M, P>,
) where
    M: MatrixShape,
    P: NormalizationParams<Scalar = f64>,
    LazyMatrix<M, P>: MatVecInto<Vec<f64>, Vec<f64>>
        + MatTransposeVecInto<Vec<f64>, Vec<f64>>
        + MatMatInto<f64>
        + MatTransposeMatInto<f64>
        + WeightedColumnSumsInto<f64>
        + WeightedGramInto<f64>
        + RectangularProducts<Scalar = f64>,
    <LazyMatrix<M, P> as lazymatrix::MatrixErrorType>::Error: std::fmt::Debug,
{
    let (n, p) = (op.nrows(), op.ncols());
    let x = vec![0.125; p];
    let w: Vec<_> = (0..n).map(|i| (i % 7) as f64 / 4. - 0.25).collect();
    let (mut y, mut t) = (vec![0.0; n], vec![0.0; p]);
    let batch = ndarray::Array2::from_shape_fn((p, 16), |(i, j)| (i + j) as f64 / 8.);
    let mut batch_out = ndarray::Array2::zeros((n, 16));
    let mut gram = ndarray::Array2::zeros((p, p));
    macro_rules! time {
        ($name:literal, $call:expr, $out:expr) => {
            group.bench_function(format!("{label}/{}", $name), |b| {
                b.iter(|| {
                    $call.unwrap();
                    black_box(&$out);
                });
            });
        };
    }
    time!("forward", op.matvec_into(black_box(&x), &mut y), y);
    time!(
        "transpose",
        op.mat_transpose_vec_into(black_box(&w), &mut t),
        t
    );
    time!(
        "batch",
        op.matmat_into(black_box(&batch), &mut batch_out),
        batch_out
    );
    time!(
        "sums",
        op.weighted_column_sums_into(black_box(&w), &mut t),
        t
    );
    time!(
        "gram",
        op.weighted_gram_into(black_box(&w), &mut gram),
        gram
    );
    let view = op.submatrix(n / 4..n, p / 4..p);
    let mut vy = vec![0.0; view.nrows()];
    let vx = x[..view.ncols()].to_vec();
    time!("view", view.matvec_into(black_box(&vx), &mut vy), vy);
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(70))
        .measurement_time(Duration::from_millis(220)).sample_size(12);
    targets = benchmark
}
criterion_main!(benches);
