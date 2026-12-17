//! Reuse column kernels through transposed sparse or chunked traversal.

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
use crate::normalization::pipeline::{self, Columns, Execute};
use crate::normalization::pipeline::{Source, source::Layout};
use crate::{MatrixErrorType, MatrixShape, Scalar, VectorView, VectorViewMut};

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
use crate::{ColumnNormalization, RowNormalization, RowNormalizationStats};

pub(crate) struct Transposed<'a, M>(pub(crate) &'a M);

impl<M: MatrixShape> MatrixShape for Transposed<'_, M> {
    fn nrows(&self) -> usize {
        self.0.ncols()
    }
    fn ncols(&self) -> usize {
        self.0.nrows()
    }
}
impl<M: MatrixErrorType> MatrixErrorType for Transposed<'_, M> {
    type Error = M::Error;
}
impl<M: Source<F>, F: Scalar> Source<F> for Transposed<'_, M> {
    fn traversal_layout(&self) -> Layout {
        match self.0.traversal_layout() {
            Layout::SparseColumns => Layout::SparseRows,
            Layout::SparseRows => Layout::SparseColumns,
            Layout::Full => Layout::Full,
        }
    }
    fn for_each_entry(
        &self,
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        mut visit: impl FnMut(usize, usize, F),
    ) -> Result<(), Self::Error> {
        self.0
            .for_each_entry(columns, rows, |i, j, value| visit(j, i, value))
    }
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
pub(crate) fn stats<M: Source<F>, F: Scalar>(
    matrix: &M,
    spec: RowNormalization,
) -> Result<RowNormalizationStats<F>, M::Error> {
    spec.scale.validate_quantile_range();
    pipeline::raw_stats(
        &Transposed(matrix),
        ColumnNormalization::new(spec.center, spec.scale),
    )
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
pub(crate) fn product<M, F, X, Y>(
    matrix: &M,
    transpose: bool,
    x: &X,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut Y,
) -> Result<(), M::Error>
where
    M: Source<F>,
    F: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    crate::row_normalization::validate(matrix, transpose, x, centers, scales, out);
    let params = super::super::ColumnNormalizationParams {
        ncols: matrix.nrows(),
        centers,
        scales,
        scalar: std::marker::PhantomData,
    };
    Columns::product(&Transposed(matrix), &params, !transpose, x, out)
}

/// Restrict row-normalized sparse traversal without changing fitted row indices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rectangle_product<M, F, X, Y>(
    matrix: &M,
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
    transpose: bool,
    alpha: F,
    x: &X,
    beta: F,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut Y,
) -> Result<(), M::Error>
where
    M: Source<F>,
    F: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    let params = super::super::ColumnNormalizationParams {
        ncols: matrix.nrows(),
        centers,
        scales,
        scalar: std::marker::PhantomData,
    };
    crate::normalization::pipeline::product_rectangle(
        &Transposed(matrix),
        &params,
        columns,
        rows,
        !transpose,
        alpha,
        x,
        beta,
        out,
    )
}
