use crate::{
    MatTransposeVec, MatTransposeVecInto, MatTransposeVecScaledInto, MatVec, MatVecInto,
    MatVecScaledInto, MatrixErrorType, MatrixShape, Scalar, VectorOwned, VectorView, VectorViewMut,
    traits::scale_output,
};

/// A linear operator `B = diag(d) A` with fixed row multipliers `d`.
///
/// Use `RowScaled::new(&fitted, &multipliers)` to borrow a fitted operator and
/// preserve its normalization and storage. Multipliers use ordinary floating
/// point multiplication, including when a multiplier is zero.
///
/// Forward products multiply the result of `A x` in place. Transpose products
/// multiply the input by `d` before passing it to `Aᵀ`. Transpose and fused
/// products use `nrows` scratch entries, which callers can supply through the
/// workspace methods. The inner operator may use additional workspace.
#[derive(Clone, Copy, Debug)]
pub struct RowScaled<'a, M, F = f64> {
    inner: M,
    multipliers: &'a [F],
}

impl<'a, M: MatrixShape, F> RowScaled<'a, M, F> {
    /// Wrap an operator in O(1) time with no allocation.
    ///
    /// # Panics
    /// Panics unless `multipliers` has one entry per row of `inner`.
    pub fn new(inner: M, multipliers: &'a [F]) -> Self {
        assert_eq!(
            multipliers.len(),
            inner.nrows(),
            "expected one multiplier per row"
        );
        Self { inner, multipliers }
    }
}

impl<'a, M, F> RowScaled<'a, M, F> {
    /// Borrow the wrapped operator.
    pub fn as_inner(&self) -> &M {
        &self.inner
    }

    /// Recover the wrapped operator.
    pub fn into_inner(self) -> M {
        self.inner
    }

    /// Borrow the row multipliers.
    pub fn multipliers(&self) -> &'a [F] {
        self.multipliers
    }
}

impl<M: MatrixShape, F> MatrixShape for RowScaled<'_, M, F> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn ncols(&self) -> usize {
        self.inner.ncols()
    }
}

impl<M: MatrixErrorType, F> MatrixErrorType for RowScaled<'_, M, F> {
    type Error = M::Error;
}

impl<M: MatrixShape, F: Scalar> RowScaled<'_, M, F> {
    fn check_forward(&self, input_len: usize, output_len: usize) {
        assert_eq!(input_len, self.ncols(), "matvec: input dimension mismatch");
        assert_eq!(
            output_len,
            self.nrows(),
            "matvec: output dimension mismatch"
        );
    }

    fn check_transpose(&self, input_len: usize, output_len: usize) {
        assert_eq!(
            input_len,
            self.nrows(),
            "transpose matvec: input dimension mismatch"
        );
        assert_eq!(
            output_len,
            self.ncols(),
            "transpose matvec: output dimension mismatch"
        );
    }

    fn check_workspace(&self, len: usize) {
        assert_eq!(len, self.nrows(), "row scaling: scratch dimension mismatch");
    }

    fn write_scaled_input<X: VectorView<F> + ?Sized, W: VectorViewMut<F>>(
        &self,
        x: &X,
        scratch: &mut W,
    ) {
        for (i, &multiplier) in self.multipliers.iter().enumerate() {
            scratch.set(i, multiplier * x.get(i));
        }
    }

    fn scaled_input<X: VectorOwned<F>>(&self, x: &X) -> X::Owned {
        X::owned_from_fn(self.nrows(), |i| self.multipliers[i] * x.get(i))
    }

    /// Apply `out = Bᵀ * x` using `scratch` for the scaled input.
    ///
    /// # Errors
    /// Returns the inner operator's error. Output may be partial on error.
    ///
    /// # Panics
    /// Panics unless `x` and `scratch` have length `nrows` and `out` has length
    /// `ncols`.
    pub fn mat_transpose_vec_with_workspace<X, Y, W>(
        &self,
        x: &X,
        out: &mut Y,
        scratch: &mut W,
    ) -> Result<(), M::Error>
    where
        X: VectorView<F> + ?Sized,
        Y: VectorViewMut<F>,
        W: VectorViewMut<F>,
        M: MatTransposeVecInto<W, Y>,
    {
        self.check_transpose(x.len(), out.len());
        self.check_workspace(scratch.len());
        self.write_scaled_input(x, scratch);
        self.inner.mat_transpose_vec_into(scratch, out)
    }

    /// Apply `out = alpha * B * x + beta * out` using `scratch` for `A * x`.
    ///
    /// Exact zero `alpha` skips the product and leaves scratch untouched.
    /// Exact zero `beta` overwrites the output without reading its previous values.
    ///
    /// # Errors
    /// Returns the inner operator's error, leaving `out` unchanged. Scratch may
    /// contain a partial product on error.
    ///
    /// # Panics
    /// Panics unless `x` has length `ncols` and `out` and `scratch` have length
    /// `nrows`, even if `alpha` is zero.
    pub fn matvec_scaled_with_workspace<X, Y, W>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
        scratch: &mut W,
    ) -> Result<(), M::Error>
    where
        X: VectorView<F>,
        Y: VectorViewMut<F> + ?Sized,
        W: VectorViewMut<F>,
        M: MatVecInto<X, W>,
    {
        self.check_forward(x.len(), out.len());
        self.check_workspace(scratch.len());
        if alpha == F::zero() {
            scale_output(beta, out);
            return Ok(());
        }
        self.inner.matvec_into(x, scratch)?;
        for (i, &multiplier) in self.multipliers[..out.len()].iter().enumerate() {
            let value = alpha * (multiplier * scratch.get(i));
            out.set(
                i,
                if beta == F::zero() {
                    value
                } else {
                    value + beta * out.get(i)
                },
            );
        }
        Ok(())
    }

    /// Apply `out = alpha * Bᵀ * x + beta * out` using `scratch` for the scaled input.
    ///
    /// Exact zero `alpha` skips the product and leaves scratch untouched.
    /// Exact zero `beta` overwrites the output without reading its previous values.
    ///
    /// # Errors
    /// Returns the inner operator's error. Output may be partial on error.
    ///
    /// # Panics
    /// Panics unless `x` and `scratch` have length `nrows` and `out` has length
    /// `ncols`, even if `alpha` is zero.
    pub fn mat_transpose_vec_scaled_with_workspace<X, Y, W>(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
        scratch: &mut W,
    ) -> Result<(), M::Error>
    where
        X: VectorView<F> + ?Sized,
        Y: VectorViewMut<F>,
        W: VectorViewMut<F>,
        M: MatTransposeVecScaledInto<W, Y, F>,
    {
        self.check_transpose(x.len(), out.len());
        self.check_workspace(scratch.len());
        if alpha == F::zero() {
            scale_output(beta, out);
            return Ok(());
        }
        self.write_scaled_input(x, scratch);
        self.inner
            .mat_transpose_vec_scaled_into(alpha, scratch, beta, out)
    }
}

impl<M, F, V> MatVec<V> for RowScaled<'_, M, F>
where
    F: Scalar,
    V: VectorOwned<F, Owned = V> + VectorViewMut<F>,
    M: MatVecInto<V>,
{
    fn matvec(&self, x: &V) -> Result<V, Self::Error> {
        assert_eq!(x.len(), self.ncols(), "matvec: input dimension mismatch");
        let mut out = V::owned_from_fn(self.nrows(), |_| F::zero());
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<M, F, X, Y> MatVecInto<X, Y> for RowScaled<'_, M, F>
where
    F: Scalar,
    X: VectorView<F>,
    Y: VectorViewMut<F>,
    M: MatVecInto<X, Y>,
{
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.check_forward(x.len(), out.len());
        self.inner.matvec_into(x, out)?;
        for (i, &multiplier) in self.multipliers.iter().enumerate() {
            out.set(i, multiplier * out.get(i));
        }
        Ok(())
    }
}

impl<M, F, V> MatTransposeVec<V> for RowScaled<'_, M, F>
where
    F: Scalar,
    V: VectorOwned<F, Owned = V> + VectorViewMut<F>,
    M: MatTransposeVecInto<V>,
{
    fn mat_transpose_vec(&self, x: &V) -> Result<V, Self::Error> {
        assert_eq!(
            x.len(),
            self.nrows(),
            "transpose matvec: input dimension mismatch"
        );
        let mut out = V::owned_from_fn(self.ncols(), |_| F::zero());
        self.mat_transpose_vec_into(x, &mut out)?;
        Ok(out)
    }
}

impl<M, F, X, Y> MatTransposeVecInto<X, Y> for RowScaled<'_, M, F>
where
    F: Scalar,
    X: VectorOwned<F>,
    Y: VectorViewMut<F>,
    M: MatTransposeVecInto<X::Owned, Y>,
{
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.check_transpose(x.len(), out.len());
        let scratch = self.scaled_input(x);
        self.inner.mat_transpose_vec_into(&scratch, out)
    }
}

impl<M, F, X, Y> MatVecScaledInto<X, Y, F> for RowScaled<'_, M, F>
where
    F: Scalar,
    X: VectorView<F>,
    Y: VectorOwned<F> + VectorViewMut<F>,
    M: MatVecInto<X, Y::Owned>,
{
    fn matvec_scaled_into(&self, alpha: F, x: &X, beta: F, out: &mut Y) -> Result<(), Self::Error> {
        self.check_forward(x.len(), out.len());
        if alpha == F::zero() {
            scale_output(beta, out);
            return Ok(());
        }
        let mut scratch = Y::owned_from_fn(self.nrows(), |_| F::zero());
        self.matvec_scaled_with_workspace(alpha, x, beta, out, &mut scratch)
    }
}

impl<M, F, X, Y> MatTransposeVecScaledInto<X, Y, F> for RowScaled<'_, M, F>
where
    F: Scalar,
    X: VectorOwned<F>,
    Y: VectorViewMut<F>,
    M: MatTransposeVecScaledInto<X::Owned, Y, F>,
{
    fn mat_transpose_vec_scaled_into(
        &self,
        alpha: F,
        x: &X,
        beta: F,
        out: &mut Y,
    ) -> Result<(), Self::Error> {
        self.check_transpose(x.len(), out.len());
        if alpha == F::zero() {
            scale_output(beta, out);
            return Ok(());
        }
        let scratch = self.scaled_input(x);
        self.inner
            .mat_transpose_vec_scaled_into(alpha, &scratch, beta, out)
    }
}
