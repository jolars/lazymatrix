//! Split dense vector products by independent ranges of outputs.

use crate::{Scalar, VectorView, VectorViewMut, execution::vector_workers};

pub(crate) trait SplitOutput<F: Scalar>: Send + Sized {
    type View: VectorViewMut<F> + ?Sized;

    fn split(self, index: usize) -> (Self, Self);
    fn vector_mut(&mut self) -> &mut Self::View;
}

impl<F: Scalar + Send> SplitOutput<F> for &mut [F] {
    type View = [F];

    fn split(self, index: usize) -> (Self, Self) {
        self.split_at_mut(index)
    }

    fn vector_mut(&mut self) -> &mut Self::View {
        self
    }
}

pub(crate) fn for_each_output_range<F, Y>(
    mut output: Y,
    start: usize,
    workers: usize,
    compute: &(impl Fn(usize, &mut Y::View) + Sync),
) where
    F: Scalar,
    Y: SplitOutput<F>,
{
    if workers == 1 {
        compute(start, output.vector_mut());
        return;
    }
    let len = output.vector_mut().len();
    let left_workers = workers / 2;
    let mid = (len / workers) * left_workers + (len % workers).min(left_workers);
    let (left, right) = output.split(mid);
    rayon::join(
        || for_each_output_range(left, start, left_workers, compute),
        || for_each_output_range(right, start + mid, workers - left_workers, compute),
    );
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn try_raw<F, X, Y>(
    (rows, cols): (usize, usize),
    at: impl Fn(usize, usize) -> F + Sync,
    column_major: bool,
    alpha: F,
    x: &X,
    beta: F,
    mut out: Y,
) -> bool
where
    F: Scalar + Send + Sync,
    X: VectorView<F> + Sync + ?Sized,
    Y: SplitOutput<F>,
{
    if alpha == F::zero() || x.len() != cols || out.vector_mut().len() != rows {
        return false;
    }
    let Some(workers) = vector_workers(rows.saturating_mul(cols), rows) else {
        return false;
    };
    for_each_output_range(out, 0, workers, &|start, out| {
        super::raw_matvec(
            (out.len(), cols),
            |i, j| at(start + i, j),
            column_major,
            alpha,
            x,
            beta,
            out,
        );
    });
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_centered<F, N, X, Y>(
    (rows, cols): (usize, usize),
    at: impl Fn(usize, usize) -> F + Sync,
    column_major: bool,
    transpose: bool,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &X,
    beta: F,
    mut out: Y,
) -> bool
where
    F: Scalar + Send + Sync,
    N: Scalar,
    X: VectorView<F> + Sync + ?Sized,
    Y: SplitOutput<F>,
{
    let (input, output) = if transpose {
        (rows, cols)
    } else {
        (cols, rows)
    };
    if alpha == F::zero() || x.len() != input || out.vector_mut().len() != output {
        return false;
    }
    let Some(workers) = vector_workers(rows.saturating_mul(cols), output) else {
        return false;
    };
    crate::gram::validate_normalization(cols, Some(centers), scales);
    // The operator traits allow fitted parameters with a different scalar
    // type. Convert them once so Rayon only borrows the matrix scalar type.
    let centers: Vec<_> = centers
        .iter()
        .map(|&v| F::from(v).expect("center must convert to the matrix scalar"))
        .collect();
    let scales: Option<Vec<_>> = scales.map(|s| {
        s.iter()
            .map(|&v| F::from(v).expect("scale must convert to the matrix scalar"))
            .collect()
    });
    let scales = scales.as_deref();
    let simd = crate::Simd::current();
    for_each_output_range(out, 0, workers, &|start, out| {
        let _simd = simd.enter();
        let len = out.len();
        if transpose {
            let columns = start..start + len;
            super::transpose(
                (rows, len),
                |i, j| at(i, start + j),
                column_major,
                &centers[columns.clone()],
                scales.map(|s| &s[columns]),
                alpha,
                x,
                beta,
                out,
            );
        } else {
            super::matvec(
                (len, cols),
                |i, j| at(start + i, j),
                column_major,
                &centers,
                scales,
                alpha,
                x,
                beta,
                out,
            );
        }
    });
    true
}
