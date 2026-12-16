use std::fmt;

use super::{
    Centering, ColumnNormalization, ColumnNormalizationParams, Scaling, replace_zero_scales,
};
use crate::{ColumnStats, MatrixShape, Scalar};

/// Supplied column values that replace components of a fitting recipe.
///
/// Each supplied slice has one entry per column. A missing slice uses the
/// corresponding rule in the recipe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnNormalizationOverrides<'a, F = f64> {
    /// Centers in training-column order.
    pub centers: Option<&'a [F]>,
    /// Scales in training-column order.
    pub scales: Option<&'a [F]>,
}

impl<F> Default for ColumnNormalizationOverrides<'_, F> {
    fn default() -> Self {
        Self {
            centers: None,
            scales: None,
        }
    }
}

/// Structurally invalid explicit column normalization parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnNormalizationParamsError {
    /// The center vector has the wrong length.
    CenterLength {
        /// Number of columns.
        expected: usize,
        /// Number of supplied centers.
        actual: usize,
    },
    /// The scale vector has the wrong length.
    ScaleLength {
        /// Number of columns.
        expected: usize,
        /// Number of supplied scales.
        actual: usize,
    },
    /// A supplied scale is positive or negative zero.
    ZeroScale {
        /// Zero-based column index.
        column: usize,
    },
}

impl fmt::Display for ColumnNormalizationParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CenterLength { expected, actual } => write!(
                f,
                "centers length must equal ncols (expected {expected}, got {actual})"
            ),
            Self::ScaleLength { expected, actual } => write!(
                f,
                "scales length must equal ncols (expected {expected}, got {actual})"
            ),
            Self::ZeroScale { column } => write!(f, "scale at column {column} must be nonzero"),
        }
    }
}

impl std::error::Error for ColumnNormalizationParamsError {}

/// Failure while fitting column normalization with overrides.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnNormalizationFitError<E> {
    /// Supplied values failed structural validation before reading the matrix.
    InvalidOverrides(ColumnNormalizationParamsError),
    /// The backend returned statistics with unexpected presence or lengths.
    InvalidStatistics {
        /// Requested center vector length, or `None` if no centers were requested.
        expected_centers: Option<usize>,
        /// Returned center vector length, or `None` if absent.
        actual_centers: Option<usize>,
        /// Requested scale vector length, or `None` if no scales were requested.
        expected_scales: Option<usize>,
        /// Returned scale vector length, or `None` if absent.
        actual_scales: Option<usize>,
    },
    /// The backend could not read or compute the requested statistics.
    Backend(E),
}

impl<E: fmt::Display> fmt::Display for ColumnNormalizationFitError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOverrides(error) => write!(f, "invalid column overrides: {error}"),
            Self::InvalidStatistics {
                expected_centers,
                actual_centers,
                expected_scales,
                actual_scales,
            } => write!(
                f,
                "backend returned invalid column statistics (centers {actual_centers:?}, \
                 expected {expected_centers:?}, scales {actual_scales:?}, \
                 expected {expected_scales:?})"
            ),
            Self::Backend(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ColumnNormalizationFitError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidOverrides(error) => Some(error),
            Self::InvalidStatistics { .. } => None,
            Self::Backend(error) => Some(error),
        }
    }
}

#[inline]
pub(crate) fn validate_column_parts<F: Scalar>(
    ncols: usize,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) -> Result<(), ColumnNormalizationParamsError> {
    if let Some(centers) = centers {
        if centers.len() != ncols {
            return Err(ColumnNormalizationParamsError::CenterLength {
                expected: ncols,
                actual: centers.len(),
            });
        }
    }
    if let Some(scales) = scales {
        if scales.len() != ncols {
            return Err(ColumnNormalizationParamsError::ScaleLength {
                expected: ncols,
                actual: scales.len(),
            });
        }
        if let Some(column) = scales.iter().position(|&scale| scale == F::zero()) {
            return Err(ColumnNormalizationParamsError::ZeroScale { column });
        }
    }
    Ok(())
}

impl ColumnNormalization {
    /// Fit owned column parameters, using supplied values for selected components.
    ///
    /// Each supplied slice replaces the corresponding rule, even if that rule
    /// disables centering or scaling. L1, L2, and maximum-absolute scales use
    /// supplied centers when fitting. Standard deviations still use the column
    /// means. Ranges and quantile ranges retain their usual definitions.
    ///
    /// Supplying both slices performs no statistics reads. The result owns a
    /// copy of each supplied slice. Use
    /// [`ColumnNormalizationParams::try_from_parts`] to move fully explicit
    /// vectors into parameters without copying or requiring [`ColumnStats`].
    ///
    /// Exact computed zero scales become one. Supplied zero scales are errors.
    /// Negative scales and nonfinite values are preserved.
    ///
    /// # Errors
    ///
    /// Returns an error if supplied slices have invalid lengths or contain a
    /// zero scale, if the backend returns malformed statistics, or if computing
    /// the requested statistics fails. Supplied values are checked before any
    /// statistics reads.
    ///
    /// # Panics
    ///
    /// Panics if fitting a calibrated quantile range whose bounds include
    /// an endpoint (`0` or `1`).
    ///
    /// ```
    /// # #[cfg(feature = "ndarray_v0_17")]
    /// # {
    /// use lazymatrix::{Centering, ColumnNormalization, ColumnNormalizationOverrides, Scaling};
    /// use ndarray::array;
    ///
    /// let training = array![[1.0, 2.0], [3.0, 6.0]];
    /// let params = ColumnNormalization::new(Centering::Mean, Scaling::L2)
    ///     .fit_with_overrides(
    ///         &training,
    ///         ColumnNormalizationOverrides {
    ///             centers: Some(&[1.0, 2.0]),
    ///             scales: None,
    ///         },
    ///     )
    ///     .unwrap();
    /// assert_eq!(params.scales(), Some([2.0, 4.0].as_slice()));
    /// let design = params.apply(&training);
    /// # }
    /// ```
    pub fn fit_with_overrides<M, F>(
        self,
        data: &M,
        overrides: ColumnNormalizationOverrides<'_, F>,
    ) -> Result<ColumnNormalizationParams<F>, ColumnNormalizationFitError<M::Error>>
    where
        M: ColumnStats<F> + MatrixShape + ?Sized,
        F: Scalar,
    {
        let ncols = data.ncols();
        validate_column_parts(ncols, overrides.centers, overrides.scales)
            .map_err(ColumnNormalizationFitError::InvalidOverrides)?;

        let mut requested = self;
        if overrides.centers.is_some() {
            requested.center = Centering::None;
        }
        if overrides.scales.is_some() {
            requested.scale = Scaling::None;
        }
        requested.scale.validate_quantile_range();

        // A supplied center needs only the requested norm scan. The combined
        // hook can share scans when both statistics are still being fitted.
        let (centers, scales) = match (overrides.centers, requested.scale) {
            (Some(centers), Scaling::L1) => data
                .col_l1_centered(centers)
                .map(|scales| (None, Some(scales))),
            (Some(centers), Scaling::L2) => data
                .col_l2_centered(centers)
                .map(|scales| (None, Some(scales))),
            (Some(centers), Scaling::MaxAbs) => data
                .col_maxabs_centered(centers)
                .map(|scales| (None, Some(scales))),
            _ if requested == Self::default() => Ok((None, None)),
            _ => data.normalization_stats_with_execution(requested, &crate::Execution::default()),
        }
        .map_err(ColumnNormalizationFitError::Backend)?;

        let expected_centers = (requested.center != Centering::None).then_some(ncols);
        let expected_scales = (requested.scale != Scaling::None).then_some(ncols);
        let actual_centers = centers.as_ref().map(Vec::len);
        let actual_scales = scales.as_ref().map(Vec::len);
        if (actual_centers, actual_scales) != (expected_centers, expected_scales) {
            return Err(ColumnNormalizationFitError::InvalidStatistics {
                expected_centers,
                actual_centers,
                expected_scales,
                actual_scales,
            });
        }

        Ok(ColumnNormalizationParams::from_parts(
            ncols,
            overrides.centers.map(<[F]>::to_vec).or(centers),
            overrides
                .scales
                .map(<[F]>::to_vec)
                .or_else(|| scales.map(replace_zero_scales)),
        ))
    }
}
