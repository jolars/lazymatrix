//! Bounded normalized panels for rectangular weighted operations.
#![allow(clippy::too_many_arguments)]

use std::ops::Range;

use crate::{MatrixWrite, Scalar, SubmatrixKernel, VectorView, VectorViewMut};

pub(crate) fn sums<F, M, W, O>(
    matrix: &M,
    rows: Range<usize>,
    columns: Range<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    weights: &W,
    out: &mut O,
) -> Result<(), M::Error>
where
    F: Scalar,
    M: SubmatrixKernel<F> + ?Sized,
    W: VectorView<F> + ?Sized,
    O: VectorViewMut<F> + ?Sized,
{
    crate::submatrix::validate_ranges(matrix, &rows, &columns);
    crate::weighted_sums::validate(rows.len(), columns.len(), weights, centers, scales, out);
    crate::weighted_panels::sums((rows.len(), columns.len()), weights, out, |r, c, panel| {
        matrix.materialize_submatrix_into(
            rows.start + r.start..rows.start + r.end,
            columns.start + c.start..columns.start + c.end,
            centers.map(|v| &v[c.clone()]),
            scales.map(|v| &v[c]),
            panel,
        )
    })
}

pub(crate) fn gram<F, M, W, O>(
    matrix: &M,
    rows: Range<usize>,
    columns: Range<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    weights: &W,
    out: &mut O,
) -> Result<(), M::Error>
where
    F: Scalar,
    M: SubmatrixKernel<F> + ?Sized,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    crate::submatrix::validate_ranges(matrix, &rows, &columns);
    crate::gram::validate(rows.len(), columns.len(), weights, centers, scales, out);
    crate::weighted_panels::gram((rows.len(), columns.len()), weights, out, |r, c, panel| {
        matrix.materialize_submatrix_into(
            rows.start + r.start..rows.start + r.end,
            columns.start + c.start..columns.start + c.end,
            centers.map(|v| &v[c.clone()]),
            scales.map(|v| &v[c]),
            panel,
        )
    })
}

#[cfg(all(
    feature = "parallel",
    any(
        feature = "ndarray_all",
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "sprs_all"
    )
))]
pub(crate) fn gram_in_memory<F, M, W, O>(
    matrix: &M,
    rows: Range<usize>,
    columns: Range<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    weights: &W,
    out: &mut O,
) -> Result<(), std::convert::Infallible>
where
    F: Scalar + Send + Sync,
    M: SubmatrixKernel<F, Error = std::convert::Infallible> + Sync,
    W: VectorView<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
{
    let shape = (rows.len(), columns.len());
    if crate::gram::should_parallelize_dense(shape.0, shape.1) {
        crate::submatrix::validate_ranges(matrix, &rows, &columns);
        crate::gram::validate(shape.0, shape.1, weights, centers, scales, out);
        if crate::weighted_panels::try_parallel_gram(
            shape,
            weights,
            out,
            &crate::Execution::default(),
            |r, c, panel| {
                matrix
                    .materialize_submatrix_into(
                        rows.start + r.start..rows.start + r.end,
                        columns.start + c.start..columns.start + c.end,
                        centers.map(|v| &v[c.clone()]),
                        scales.map(|v| &v[c]),
                        panel,
                    )
                    .unwrap();
            },
        ) {
            return Ok(());
        }
    }
    gram(matrix, rows, columns, centers, scales, weights, out)
}

// Only in-memory backends opt into reading panels from worker threads.
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
macro_rules! in_memory_gram {
    ($this:ident, $view:expr) => {
        #[cfg(feature = "parallel")]
        fn submatrix_weighted_gram_into<W, O>(
            &$this,
            rows: std::ops::Range<usize>,
            columns: std::ops::Range<usize>,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            weights: &W,
            out: &mut O,
        ) -> Result<(), Self::Error>
        where
            W: crate::VectorView<F> + ?Sized,
            O: crate::MatrixWrite<F> + ?Sized,
        {
            crate::submatrix_weighted::gram_in_memory(
                &$view, rows, columns, centers, scales, weights, out,
            )
        }
    };
}

#[cfg(feature = "sprs_all")]
macro_rules! forward_gram {
    ($this:ident, $inner:expr) => {
        #[cfg(feature = "parallel")]
        fn submatrix_weighted_gram_into<W, O>(
            &$this,
            rows: std::ops::Range<usize>,
            columns: std::ops::Range<usize>,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            weights: &W,
            out: &mut O,
        ) -> Result<(), Self::Error>
        where
            W: crate::VectorView<F> + ?Sized,
            O: crate::MatrixWrite<F> + ?Sized,
        {
            $inner.submatrix_weighted_gram_into(rows, columns, centers, scales, weights, out)
        }
    };
}
#[cfg(feature = "sprs_all")]
pub(crate) use forward_gram;
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all"
))]
pub(crate) use in_memory_gram;
