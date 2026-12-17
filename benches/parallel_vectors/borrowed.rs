use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
use lazymatrix::{
    Execution, IndexedRows, LazyMatrix, MatTransposeVecInto, MatVecInto, MatrixShape, SprsCsc,
};
use rayon::ThreadPool;

use super::{ndarray, sprs};

pub(super) fn bench(c: &mut Criterion, pools: &[ThreadPool]) {
    let (n, p) = (8192, 384);
    let dense = ndarray::Array2::from_shape_fn((n, p), |(i, j)| {
        if (i * 13 + j * 7) % 11 == 0 {
            ((i + j) % 17) as f64 / 8.0
        } else {
            0.0
        }
    });
    let mut triplets = sprs::TriMat::new((n, p));
    for (index, &value) in dense.indexed_iter() {
        if value != 0.0 {
            triplets.add_triplet(index.0, index.1, value);
        }
    }
    let csc = triplets.to_csc::<usize>();
    let csr = csc.to_csr();
    let centers = vec![0.25; p];
    let scales = vec![1.5; p];
    let fitted =
        |matrix| LazyMatrix::from_column_parts(matrix, Some(centers.clone()), Some(scales.clone()));
    let dense_design = fitted(&dense);
    let csc_design = LazyMatrix::from_column_parts(
        SprsCsc::try_new(csc.view()).unwrap(),
        Some(centers.clone()),
        Some(scales.clone()),
    );
    let csr_design =
        LazyMatrix::from_column_parts(csr.view(), Some(centers.clone()), Some(scales.clone()));

    for (size, k, nr, nc) in [("small", 4, 64, 32), ("large", 192, 4096, 256)] {
        let columns: Vec<_> = (0..k).map(|j| p - 1 - (j * 7) % (p / 2)).collect();
        let rows: Vec<_> = (1..n).step_by(2).take(nr).collect();
        let mut group = c.benchmark_group(format!("borrowed_products/{size}"));
        macro_rules! measure {
            ($name:literal, $view:expr, $method:ident, $rows:ident, $cols:ident) => {{
                let view = $view;
                let input: Vec<f64> = (0..view.$cols())
                    .map(|i| (i % 7) as f64 / 4.0 - 0.5)
                    .collect();
                let mut expected = vec![0.0; view.$rows()];
                (&view)
                    .with_execution(Execution::serial())
                    .$method(&input, &mut expected)
                    .unwrap();
                for pool in pools {
                    let mut out = expected.clone();
                    let execution = if pool.current_num_threads() == 1 {
                        Execution::serial()
                    } else {
                        Execution::default()
                    };
                    let matrix = (&view).with_execution(execution);
                    pool.install(|| matrix.$method(&input, &mut out).unwrap());
                    assert_eq!(out, expected);
                    group.bench_function(
                        BenchmarkId::new($name, pool.current_num_threads()),
                        |b| {
                            pool.install(|| {
                                b.iter(|| {
                                    matrix
                                        .$method(black_box(&input), black_box(&mut out))
                                        .unwrap()
                                })
                            });
                        },
                    );
                }
            }};
        }
        measure!(
            "column_dense_transpose",
            dense_design.select_columns(&columns),
            mat_transpose_vec_into,
            ncols,
            nrows
        );
        measure!(
            "column_csc_transpose",
            csc_design.select_columns(&columns),
            mat_transpose_vec_into,
            ncols,
            nrows
        );

        let dense_rows = LazyMatrix::from_column_parts(
            IndexedRows::new(&dense, &rows),
            Some(centers.clone()),
            Some(scales.clone()),
        );
        let sparse_columns = IndexedRows::new(csc.view(), &rows);
        let sparse_rows = IndexedRows::new(csr.view(), &rows);
        measure!(
            "indexed_dense_forward",
            dense_rows,
            matvec_into,
            nrows,
            ncols
        );
        measure!(
            "indexed_csc_transpose",
            sparse_columns,
            mat_transpose_vec_into,
            ncols,
            nrows
        );
        measure!(
            "indexed_csr_forward",
            sparse_rows,
            matvec_into,
            nrows,
            ncols
        );

        let dense_rect = dense_design.submatrix(3..3 + nr, 5..5 + nc);
        measure!(
            "submatrix_dense_forward",
            dense_rect.clone(),
            matvec_into,
            nrows,
            ncols
        );
        measure!(
            "submatrix_dense_transpose",
            dense_rect,
            mat_transpose_vec_into,
            ncols,
            nrows
        );
        measure!(
            "submatrix_csc_transpose",
            csc_design.submatrix(3..3 + nr, 5..5 + nc),
            mat_transpose_vec_into,
            ncols,
            nrows
        );
        measure!(
            "submatrix_csr_forward",
            csr_design.submatrix(3..3 + nr, 5..5 + nc),
            matvec_into,
            nrows,
            ncols
        );
        group.finish();
    }
}
