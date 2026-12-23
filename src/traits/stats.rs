use super::{MatrixErrorType, MatrixShape, Scalar};
use crate::streaming_stats::StreamingStats;
use crate::{Centering, ColumnNormalization, ColumnNormalizationStats, QuantileRange, Scaling};

/// Column-wise statistics of a design matrix, returned as plain `Vec<F>` of
/// length `ncols`.
///
/// Implemented per backend so that sparse matrices compute these by walking
/// stored entries — structurally absent entries are treated as zero — without
/// ever densifying a column.
///
/// Means divide by `n`, the number of rows. Standard deviations divide the sum
/// of squared deviations by `n - df`: use `df = 0` for population standard
/// deviations or `df = 1` for sample standard deviations.
///
/// Statistics follow IEEE floating-point behavior. In particular, means,
/// standard deviations, minima, and ranges of a zero-row column are `NaN`;
/// un-centered norms of a zero-row column are zero; and a stored `NaN`
/// propagates through every statistic. Each method returns the backend error if
/// reading or decoding the data fails.
///
/// With `parallel`, the in-memory adapters and [`crate::IndexedRows`] require
/// `Send + Sync` scalars. Large reductions can split dense and CSC matrices by
/// column or CSR matrices by row. CSR workers merge per-column summaries before
/// accounting for implicit zeros. Floating-point sums can round differently
/// when workers group the summands differently.
/// Custom backends can override [`Self::normalization_stats_with_execution`]
/// to schedule work while respecting the caller's execution policy.
pub trait ColumnStats<F: Scalar>: MatrixErrorType {
    /// Compute the centers and raw scales requested by `spec`.
    ///
    /// Backends may override this hook to share scans between statistics. Exact
    /// zero scales are returned unchanged; [`ColumnNormalization::fit`] replaces
    /// them with one. Each present vector must have length `ncols`.
    /// Quantile-range scales include the requested standard-normal calibration;
    /// [`Self::col_quantile_ranges`] always returns uncalibrated ranges.
    ///
    /// # Panics
    /// Panics if calibrated quantile bounds contain an endpoint (`0` or `1`).
    ///
    /// # Errors
    /// Returns the first error encountered while computing the statistics.
    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        normalization_stats_with_quantiles(self, spec, None)
    }

    /// Compute statistics for [`ColumnNormalization::fit`] and related recipes.
    /// Unwrapped matrices receive the default execution policy. The default
    /// implementation delegates to [`Self::normalization_stats`] so backends
    /// can share scans without implementing execution control.
    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        _execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        crate::execution::with_serial_scope(_execution, || self.normalization_stats(spec))
    }

    /// Column medians, using linear interpolation for an even number of rows.
    ///
    /// Empty columns and columns containing `NaN` produce `NaN`. Infinities
    /// retain their order; equal infinite endpoints retain that infinity, and
    /// interpolation between opposite infinities produces `NaN`.
    ///
    /// Dense and CSC backends sort one working column per worker. CSR, Zarr, and buffered
    /// backends use exact, serial repeated scans with O(ncols) state. Their scan
    /// counts depend on the values. [`crate::IndexedRows`] uses serial repeated
    /// scans for all storage orientations. Sparse duplicates are summed before selection, and
    /// implicit zeros contribute to the ranks without being materialized.
    fn col_medians(&self) -> Result<Vec<F>, Self::Error>;

    /// Column quantile ranges, using linear interpolation at `(n - 1) * q`.
    ///
    /// This statistic is translation-invariant. Finite ranges are accumulated
    /// from weighted gaps between order statistics to retain small variation
    /// around large offsets. Empty columns and stored `NaN` values produce
    /// `NaN`; nonfinite range subtraction follows IEEE arithmetic. Exact zero
    /// ranges remain zero here. Complexity and workspace match [`Self::col_medians`].
    fn col_quantile_ranges(&self, range: QuantileRange) -> Result<Vec<F>, Self::Error>;

    /// Column means `c_j = (Σ_i x_ij) / n`.
    ///
    /// A finite constant column returns its exact value, including when the raw
    /// sum would round or overflow.
    fn col_means(&self) -> Result<Vec<F>, Self::Error>;

    /// Column standard deviations `√(Σ_i (x_ij − c_j)²/(n − df))`.
    ///
    /// Centering-invariant, so this is also the standard deviation of the
    /// centered column. Implementations use a stable two-pass calculation.
    /// Use `df = 0` for population standard deviations or `df = 1` for sample
    /// standard deviations. Columns with `n <= df` produce `NaN`. Finite
    /// constant columns with `n > df` have a standard deviation of zero.
    fn col_sds(&self, df: usize) -> Result<Vec<F>, Self::Error>;

    /// Column minima `min_i x_ij` of the un-centered column.
    fn col_mins(&self) -> Result<Vec<F>, Self::Error>;

    /// Column ranges `max_i x_ij - min_i x_ij` of the un-centered column.
    fn col_ranges(&self) -> Result<Vec<F>, Self::Error>;

    /// Column max-absolute values `max_i |x_ij|` of the un-centered column.
    fn col_maxabs(&self) -> Result<Vec<F>, Self::Error>;

    /// Column 1-norms `‖x_j‖₁` of the un-centered column.
    fn col_l1(&self) -> Result<Vec<F>, Self::Error>;

    /// Column 2-norms `‖x_j‖₂` of the un-centered column.
    fn col_l2(&self) -> Result<Vec<F>, Self::Error>;

    /// Column 2-norms of the **centered** columns, `‖x_j − c_j·1‖₂`.
    ///
    /// Computed sparsely via the closed form
    /// `‖x_j − c_j‖₂² = Σ_stored (v − c_j)² + (n − nnz_j)·c_j²`,
    /// so it never densifies. `centers` must have length `ncols`.
    fn col_l2_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error>;

    /// Column 1-norms of the **centered** columns, `‖x_j − c_j·1‖₁`.
    ///
    /// Computed sparsely via the closed form
    /// `Σ_stored |v − c_j| + (n − nnz_j)·|c_j|`, so it never densifies.
    /// `centers` must have length `ncols`.
    fn col_l1_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error>;

    /// Column max-absolute values of the **centered** columns,
    /// `max_i |x_ij − c_j|`.
    ///
    /// The implicit zero entries contribute `|c_j|`, folded in alongside the
    /// stored-entry maxima. `centers` must have length `ncols`.
    fn col_maxabs_centered(&self, centers: &[F]) -> Result<Vec<F>, Self::Error>;
}

pub(crate) fn normalization_stats_with_quantiles<M, F>(
    matrix: &M,
    spec: ColumnNormalization,
    quantiles: Option<ColumnNormalizationStats<F>>,
) -> Result<ColumnNormalizationStats<F>, M::Error>
where
    M: ColumnStats<F> + ?Sized,
    F: Scalar,
{
    spec.scale.validate_quantile_range();
    let (medians, ranges) = quantiles.unwrap_or_default();
    let centers = match spec.center {
        Centering::None => None,
        Centering::Mean => Some(matrix.col_means()?),
        Centering::Min => Some(matrix.col_mins()?),
        Centering::Median => Some(match medians {
            Some(values) => values,
            None => matrix.col_medians()?,
        }),
    };
    let scales = match spec.scale {
        Scaling::None => None,
        Scaling::Sd { df } => Some(matrix.col_sds(df)?),
        Scaling::Range => Some(matrix.col_ranges()?),
        Scaling::QuantileRange { range, .. } => {
            Some(spec.scale.calibrate_quantile_scales(match ranges {
                Some(values) => values,
                None => matrix.col_quantile_ranges(range)?,
            }))
        }
        Scaling::L1 => Some(match &centers {
            Some(c) => matrix.col_l1_centered(c)?,
            None => matrix.col_l1()?,
        }),
        Scaling::L2 => Some(match &centers {
            Some(c) => matrix.col_l2_centered(c)?,
            None => matrix.col_l2()?,
        }),
        Scaling::MaxAbs => Some(match &centers {
            Some(c) => matrix.col_maxabs_centered(c)?,
            None => matrix.col_maxabs()?,
        }),
    };
    Ok((centers, scales))
}

macro_rules! forward_reductions {
    ($this:ident, $inner:expr, $execution:expr) => {
        forward_reductions!(@methods $this, $inner, $execution;
            col_medians(), col_quantile_ranges(range: QuantileRange),
            col_means(), col_sds(df: usize), col_mins(), col_ranges(),
            col_maxabs(), col_l1(), col_l2(), col_l2_centered(centers: &[F]),
            col_l1_centered(centers: &[F]), col_maxabs_centered(centers: &[F])
        );
    };
    (@methods $this:ident, $inner:expr, $execution:expr; $($method:ident($($arg:ident: $ty:ty),*)),*) => {
        $(fn $method(&$this, $($arg: $ty),*) -> Result<Vec<F>, Self::Error> {
            crate::execution::with_serial_scope($execution, || $inner.$method($($arg),*))
        })*
    };
}

macro_rules! forward_stats {
    ($reference:ty) => {
        impl<M: ColumnStats<F> + ?Sized, F: Scalar> ColumnStats<F> for $reference {
            forward_reductions!(self, **self, &crate::Execution::default());

            fn normalization_stats(
                &self,
                spec: ColumnNormalization,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                (**self).normalization_stats(spec)
            }

            fn normalization_stats_with_execution(
                &self,
                spec: crate::ColumnNormalization,
                execution: &crate::Execution,
            ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
                (**self).normalization_stats_with_execution(spec, execution)
            }
        }
    };
}
forward_stats!(&M);
forward_stats!(&mut M);

impl<M: ColumnStats<F> + ?Sized, F: Scalar> ColumnStats<F> for crate::WithExecution<M> {
    forward_reductions!(self, self.inner, self.execution());

    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        let _simd = self.execution().simd().enter();
        self.inner
            .normalization_stats_with_execution(spec, self.execution())
    }

    fn normalization_stats_with_execution(
        &self,
        spec: crate::ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<crate::ColumnNormalizationStats<F>, Self::Error> {
        let policy = self.execution().restrict(execution);
        let _simd = policy.simd().enter();
        self.inner.normalization_stats_with_execution(spec, &policy)
    }
}

#[cfg(feature = "zarrs_all")]
impl<A: crate::ZarrArray<F>, F: Scalar> ColumnStats<F> for crate::ZarrMatrix<A, F> {
    forward_reductions!(self, StreamingStats(self), &crate::Execution::default());

    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        StreamingStats(self).normalization_stats(spec)
    }
}

impl<M: crate::ReadBlock<F>, F: Scalar, B: AsMut<[F]>> ColumnStats<F>
    for crate::BufferedMatrix<M, F, B>
{
    forward_reductions!(
        self,
        self.reader()
            .native_column_stats()
            .unwrap_or(&StreamingStats(self)),
        &self.execution_policy()
    );

    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        self.normalization_stats_with_execution(spec, &self.execution_policy())
    }

    fn normalization_stats_with_execution(
        &self,
        spec: ColumnNormalization,
        execution: &crate::Execution,
    ) -> Result<ColumnNormalizationStats<F>, Self::Error> {
        let policy = self.execution_policy().restrict(execution);
        self.reader()
            .native_column_stats()
            .unwrap_or(&StreamingStats(self))
            .normalization_stats_with_execution(spec, &policy)
    }
}
