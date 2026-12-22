use std::ops::Range;

use super::{FittedSelection, NormalizedColumn};
use crate::weighted_panels::{self, Panel, TILE};
use crate::{
    ColumnNormalizationParams, MatrixErrorType, MatrixShape, MatrixWrite, RawColumn, RawColumns,
    Scalar, VectorView, VectorViewMut, WeightedColumnSumsInto, WeightedColumnWorkspace,
    WeightedGramInto, WeightedGramWorkspace,
};

impl<M, F, S> FittedSelection<'_, M, F, S>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar,
    S: AsRef<[F]>,
{
    /// Write the weighted Gram matrix in selection order using reusable panels.
    ///
    /// Both triangles are overwritten. Each product uses the parent's fitted
    /// normalization, including at implicit zeros. This method uses the supplied
    /// workspace on the calling thread. Signed and nonfinite weights
    /// are supported. Each panel holds at most 32 rows and 32 columns.
    /// The arithmetic takes O(nrows * ncols²) work. Panel loads revisit the
    /// selected columns. Without contiguous dense slices, a load scans the
    /// stored entries of each column in the panel.
    ///
    /// # Panics
    ///
    /// Panics before writing if weights or output have incompatible dimensions.
    pub fn weighted_gram_with_workspace<W, O>(
        &self,
        weights: &W,
        out: &mut O,
        workspace: &mut WeightedGramWorkspace<F>,
    ) -> Result<(), M::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let _simd = self.execution_policy().simd().enter();
        weighted_panels::gram_with_workspace(
            (self.nrows(), self.ncols()),
            weights,
            out,
            workspace,
            |rows, columns, panel| {
                read_panel(
                    self.inner.data(),
                    self.inner.normalization(),
                    self.columns,
                    rows,
                    columns,
                    panel,
                );
                Ok(())
            },
        )
    }
}

fn read_panel<F: Scalar, S: AsRef<[F]>>(
    matrix: &impl RawColumns<F>,
    params: &ColumnNormalizationParams<F, S>,
    selected: &[usize],
    rows: Range<usize>,
    columns: Range<usize>,
    panel: &mut Panel<F>,
) {
    for (j, &source) in selected[columns].iter().enumerate() {
        let column = NormalizedColumn::new(matrix.raw_column(source), params, source);
        if let Some(values) = column.raw().dense_values() {
            for (offset, &value) in values[rows.clone()].iter().enumerate() {
                panel.set(
                    offset,
                    j,
                    column.normalize_value(rows.start + offset, value),
                );
            }
        } else {
            // Coalesce within the requested rows before normalization. Track
            // presence so a lone stored negative zero retains its sign.
            let mut raw = [None; TILE];
            column.raw().for_each_stored(|i, value| {
                if rows.contains(&i) {
                    let cell = &mut raw[i - rows.start];
                    *cell = Some(cell.map_or(value, |sum| sum + value));
                }
            });
            for (offset, value) in raw[..rows.len()].iter().enumerate() {
                panel.set(
                    offset,
                    j,
                    column.normalize_value(rows.start + offset, value.unwrap_or_else(F::zero)),
                );
            }
        }
    }
}

impl<M, F, S> FittedSelection<'_, M, F, S>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar + crate::execution::ParallelData,
    S: AsRef<[F]>,
{
    /// Write weighted sums in selection order using reusable column scratch.
    ///
    /// # Panics
    ///
    /// Panics before writing unless weights have length `nrows` and output has
    /// length `ncols`.
    pub fn weighted_column_sums_with_workspace<W, O>(
        &self,
        weights: &W,
        out: &mut O,
        workspace: &mut WeightedColumnWorkspace<F>,
    ) -> Result<(), M::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized,
    {
        crate::weighted_sums::validate(self.nrows(), self.ncols(), weights, None, None, out);
        crate::weighted_columns::summarize_columns(
            self.inner,
            Some(self.columns),
            weights,
            workspace,
            crate::dense_kernels::weighted_pair_generic,
            |j, sum, _| out.set(j, sum),
        );
        Ok(())
    }

    /// Write weighted sums and the weighted Gram diagonal in selection order.
    ///
    /// Computes both reductions in one pass over each selected column using
    /// the parent's fitted parameters and the same scratch as weighted sums.
    ///
    /// # Panics
    ///
    /// Panics before writing unless weights have length `nrows` and both
    /// outputs have length `ncols`.
    pub fn weighted_column_sums_and_squared_norms_with_workspace<W, U, V>(
        &self,
        weights: &W,
        sums: &mut U,
        squared_norms: &mut V,
        workspace: &mut WeightedColumnWorkspace<F>,
    ) -> Result<(), M::Error>
    where
        F: 'static,
        W: VectorView<F> + ?Sized,
        U: VectorViewMut<F> + ?Sized,
        V: VectorViewMut<F> + ?Sized,
    {
        crate::weighted_sums::validate(self.nrows(), self.ncols(), weights, None, None, sums);
        assert_eq!(
            squared_norms.len(),
            self.ncols(),
            "squared norms length must equal column count"
        );
        crate::weighted_columns::summarize_columns(
            self.inner,
            Some(self.columns),
            weights,
            workspace,
            crate::dense_kernels::weighted_sum_and_squared_norm,
            |j, sum, squares| {
                sums.set(j, sum);
                squared_norms.set(j, squares);
            },
        );
        Ok(())
    }
}

impl<M, F, S> WeightedGramInto<F> for FittedSelection<'_, M, F, S>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar + crate::execution::ParallelData,
    S: AsRef<[F]>,
{
    fn weighted_gram_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        self.weighted_gram_with_execution(weights, out, &crate::Execution::default())
    }

    fn weighted_gram_with_execution<W, O>(
        &self,
        weights: &W,
        out: &mut O,
        _execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let _simd = self.execution_policy().restrict(_execution).simd().enter();
        #[cfg(feature = "parallel")]
        {
            let shape = (self.nrows(), self.ncols());
            let can_parallelize =
                !_execution.is_serial() && crate::gram::should_parallelize_dense(shape.0, shape.1);
            if let Some(data) = can_parallelize
                .then(|| self.inner.data().shared_columns())
                .flatten()
            {
                crate::gram::validate(shape.0, shape.1, weights, None, None, out);
                let params = self.inner.normalization().view();
                let selected = self.columns;
                if weighted_panels::try_parallel_gram(
                    shape,
                    weights,
                    out,
                    _execution,
                    |rows, columns, panel| {
                        read_panel(&data, &params, selected, rows, columns, panel)
                    },
                ) {
                    return Ok(());
                }
            }
        }
        self.weighted_gram_with_workspace(weights, out, &mut WeightedGramWorkspace::new())
    }
}

impl<M, F, S> WeightedColumnSumsInto<F> for FittedSelection<'_, M, F, S>
where
    M: RawColumns<F> + MatrixErrorType,
    F: Scalar + crate::execution::ParallelData,
    S: AsRef<[F]>,
{
    fn weighted_column_sums_into<W, O>(&self, weights: &W, out: &mut O) -> Result<(), Self::Error>
    where
        W: VectorView<F> + ?Sized,
        O: VectorViewMut<F> + ?Sized,
    {
        self.weighted_column_sums_with_workspace(weights, out, &mut WeightedColumnWorkspace::new())
    }
}
