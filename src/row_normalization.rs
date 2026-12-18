//! Shared row-normalization kernels and backend adapters.

use crate::{MatrixRead, MatrixShape, Scalar, VectorView, VectorViewMut};

pub(crate) fn validate<F: Scalar, X: VectorView<F> + ?Sized, Y: VectorView<F> + ?Sized>(
    matrix: &(impl MatrixShape + ?Sized),
    transpose: bool,
    x: &X,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &Y,
) {
    let (input, output) = if transpose {
        (matrix.nrows(), matrix.ncols())
    } else {
        (matrix.ncols(), matrix.nrows())
    };
    assert_eq!(x.len(), input, "row-normalized input dimension mismatch");
    assert_eq!(
        out.len(),
        output,
        "row-normalized output dimension mismatch"
    );
    validate_parameters(matrix.nrows(), centers, scales);
}

pub(crate) fn validate_parameters<F: Scalar>(
    nrows: usize,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    if let Some(centers) = centers {
        assert_eq!(centers.len(), nrows, "centers length must equal nrows");
    }
    if let Some(scales) = scales {
        assert_eq!(scales.len(), nrows, "scales length must equal nrows");
        for (row, &scale) in scales.iter().enumerate() {
            assert!(scale != F::zero(), "scale at row {row} must be nonzero");
        }
    }
}

pub(crate) fn dense_product<M, F, X, Y>(
    matrix: &M,
    transpose: bool,
    x: &X,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut Y,
) where
    M: MatrixRead<F> + ?Sized,
    F: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    validate(matrix, transpose, x, centers, scales, out);
    for o in 0..out.len() {
        let value = (0..x.len())
            .map(|k| {
                let (i, j) = if transpose { (k, o) } else { (o, k) };
                crate::materialize::normalized(matrix.get(i, j), i, centers, scales) * x.get(k)
            })
            .sum();
        out.set(o, value);
    }
}

#[cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all"
    )
))]
pub(crate) fn try_dense_product<F: Scalar + Send + Sync>(
    matrix: &impl MatrixRead<F>,
    transpose: bool,
    x: &(impl VectorView<F> + ?Sized),
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut (impl VectorViewMut<F> + ?Sized),
) -> bool {
    validate(matrix, transpose, x, centers, scales, out);
    crate::normalization::pipeline::parallel::dense_vector(
        matrix,
        0..matrix.nrows(),
        0..matrix.ncols(),
        transpose,
        F::one(),
        x,
        F::zero(),
        out,
        |v, row, _| crate::materialize::normalized(v, row, centers, scales),
    )
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
macro_rules! dense_stats {
    ($this:ident, $view:expr, $contiguous:expr, $column:ident) => {
        fn row_normalization_stats(
            &$this,
            spec: crate::RowNormalization,
        ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
            let view = $view;
            if $contiguous {
                if let Some(stats) = crate::normalization::row::try_fit_contiguous_rows(
                    (view.nrows(), view.ncols()), spec, |j| view.$column(j),
                ) {
                    return Ok(stats);
                }
            }
            #[cfg(feature = "parallel")]
            return Ok(crate::normalization::row::fit_dense_ranges(&view, spec));
            #[cfg(not(feature = "parallel"))]
            Ok($this.dense_row_normalization_stats(spec))
        }
    };
}
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) use dense_stats;

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
macro_rules! dense_products {
    () => {
        fn row_normalized_matvec_into<
            X: crate::VectorView<F> + ?Sized,
            Y: crate::VectorViewMut<F> + ?Sized,
        >(
            &self,
            x: &X,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut Y,
        ) -> Result<(), Self::Error> {
            #[cfg(feature = "parallel")]
            if crate::normalization::pipeline::parallel::ready(
                crate::MatrixShape::nrows(self).saturating_mul(crate::MatrixShape::ncols(self)),
                crate::normalization::parallel::MIN_ENTRIES,
            ) && crate::row_normalization::try_dense_product(
                self, false, x, centers, scales, out,
            ) {
                return Ok(());
            }
            self.dense_row_normalized_product_into(false, x, centers, scales, out)
        }

        fn row_normalized_transpose_into<
            X: crate::VectorView<F> + ?Sized,
            Y: crate::VectorViewMut<F> + ?Sized,
        >(
            &self,
            x: &X,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut Y,
        ) -> Result<(), Self::Error> {
            #[cfg(feature = "parallel")]
            if crate::normalization::pipeline::parallel::ready(
                crate::MatrixShape::nrows(self).saturating_mul(crate::MatrixShape::ncols(self)),
                crate::normalization::parallel::MIN_ENTRIES,
            ) && crate::row_normalization::try_dense_product(self, true, x, centers, scales, out)
            {
                return Ok(());
            }
            self.dense_row_normalized_product_into(true, x, centers, scales, out)
        }
    };
}
#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) use dense_products;

#[cfg(feature = "faer_all")]
macro_rules! dense {
    ($matrix:ty) => {
        impl<F: crate::Scalar + crate::execution::ParallelData> crate::RowStats<F> for $matrix {
            crate::row_normalization::dense_stats!(
                self,
                self.as_ref(),
                self.as_ref().row_stride() == 1,
                col
            );
        }
        impl<F: crate::Scalar + crate::execution::ParallelData> crate::RowNormalizationKernel<F>
            for $matrix
        {
            crate::row_normalization::dense_products!();
        }
    };
}
#[cfg(feature = "faer_all")]
pub(crate) use dense;

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
macro_rules! sparse_products {
    () => {
        fn row_normalized_matvec_into<
            X: crate::VectorView<F> + ?Sized,
            Y: crate::VectorViewMut<F> + ?Sized,
        >(
            &self,
            x: &X,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut Y,
        ) -> Result<(), Self::Error> {
            #[cfg(feature = "parallel")]
            if crate::normalization::row::try_vector(self, false, x, centers, scales, out) {
                return Ok(());
            }
            crate::normalization::row::traversal_product(self, false, x, centers, scales, out)
        }

        fn row_normalized_transpose_into<
            X: crate::VectorView<F> + ?Sized,
            Y: crate::VectorViewMut<F> + ?Sized,
        >(
            &self,
            x: &X,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut Y,
        ) -> Result<(), Self::Error> {
            #[cfg(feature = "parallel")]
            if crate::normalization::row::try_vector(self, true, x, centers, scales, out) {
                return Ok(());
            }
            crate::normalization::row::traversal_product(self, true, x, centers, scales, out)
        }
    };
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) use sparse_products;

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
macro_rules! sparse {
    ($matrix:ty, $this:ident, $view:expr, $data:ident, $entries:expr, $stored:expr) => {
        impl<F: crate::Scalar + crate::execution::ParallelData> crate::RowStats<F> for $matrix {
            fn row_normalization_stats(
                &$this,
                spec: crate::RowNormalization,
            ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
                let $data = $view;
                Ok(crate::normalization::row::csr::fit(
                    (crate::MatrixShape::nrows($this), crate::MatrixShape::ncols($this)),
                    spec,
                    $entries,
                    $stored,
                ))
            }
        }
        impl<F: crate::Scalar + crate::execution::ParallelData> crate::RowNormalizationKernel<F> for $matrix {
            crate::row_normalization::sparse_products!();
        }
    };
    ($matrix:ty) => {
        impl<F: crate::Scalar> crate::RowStats<F> for $matrix {
            fn row_normalization_stats(
                &self,
                spec: crate::RowNormalization,
            ) -> Result<crate::RowNormalizationStats<F>, Self::Error> {
                crate::normalization::row::traversal_stats(self, spec)
            }
        }
        impl<F: crate::Scalar + crate::execution::ParallelData> crate::RowNormalizationKernel<F> for $matrix {
            crate::row_normalization::sparse_products!();
        }
    };
}
#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) use sparse;
