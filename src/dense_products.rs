//! Layout-aware dense vector products with bounded workspace.

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use crate::dense_kernels::dispatch::{Dispatch, InstructionSet, meets_minimum};
use crate::{Scalar, VectorView, VectorViewMut};

#[cfg(feature = "parallel")]
pub(crate) mod parallel;

const PANEL: usize = 128;

fn parameters<F: Scalar, N: Scalar>(
    j: usize,
    centers: &[N],
    scales: Option<&[N]>,
) -> (F, Option<F>) {
    (
        F::from(centers[j]).expect("center must convert to the matrix scalar"),
        scales.map(|scales| F::from(scales[j]).expect("scale must convert to the matrix scalar")),
    )
}

fn normalized<F: Scalar>(value: F, (center, scale): (F, Option<F>)) -> F {
    let centered = value - center;
    // Dividing entries first preserves overflow and nonfinite arithmetic even
    // when a coefficient is zero or its prescaled value would underflow.
    scale.map_or(centered, |scale| centered / scale)
}

fn write<F: Scalar, Y: VectorViewMut<F> + ?Sized>(
    out: &mut Y,
    i: usize,
    value: F,
    alpha: F,
    beta: F,
) {
    let product = alpha * value;
    out.set(
        i,
        if beta == F::zero() {
            product
        } else {
            product + beta * out.get(i)
        },
    );
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn raw_matvec<F: Scalar>(
    (rows, columns): (usize, usize),
    at: impl Fn(usize, usize) -> F,
    column_major: bool,
    alpha: F,
    x: &(impl VectorView<F> + ?Sized),
    beta: F,
    out: &mut (impl VectorViewMut<F> + ?Sized),
) {
    assert_eq!(x.len(), columns, "matvec_scaled_into: dimension mismatch");
    assert_eq!(
        out.len(),
        rows,
        "matvec_scaled_into: output dimension mismatch"
    );
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
    } else if column_major && rows > 1 && columns > 1 {
        raw_panels(
            (rows, columns),
            at,
            std::iter::empty::<F>().sum(),
            alpha,
            x,
            beta,
            out,
        );
    } else {
        for i in 0..rows {
            let sum = (0..columns).map(|j| at(i, j) * x.get(j)).sum();
            write(out, i, sum, alpha, beta);
        }
    }
}

// Use the original reduction's initial value so an all-zero sum keeps its
// sign. ndarray's strided dot starts at zero, while the other adapters use Sum.
pub(crate) fn raw_panels<F: Scalar>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    initial: F,
    alpha: F,
    x: &(impl VectorView<F> + ?Sized),
    beta: F,
    out: &mut (impl VectorViewMut<F> + ?Sized),
) {
    forward_panels(
        shape,
        initial,
        |j| {
            let coefficient = x.get(j);
            let at = &at;
            move |i| at(i, j) * coefficient
        },
        alpha,
        beta,
        out,
    );
}

#[inline(always)]
fn forward_panels<F, Y, Terms>(
    (rows, columns): (usize, usize),
    initial: F,
    column_terms: impl Fn(usize) -> Terms,
    alpha: F,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    Y: VectorViewMut<F> + ?Sized,
    Terms: Fn(usize) -> F,
{
    for start in (0..rows).step_by(PANEL) {
        let height = PANEL.min(rows - start);
        let mut sums = [initial; PANEL];
        for j in 0..columns {
            let term = column_terms(j);
            for (offset, sum) in sums[..height].iter_mut().enumerate() {
                *sum = *sum + term(start + offset);
            }
        }
        for (offset, sum) in sums[..height].iter().enumerate() {
            write(out, start + offset, *sum, alpha, beta);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec<F, N, X, Y>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    column_major: bool,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    let (rows, columns) = shape;
    assert_eq!(x.len(), columns, "matvec: dimension mismatch");
    assert_eq!(out.len(), rows, "matvec: output dimension mismatch");
    crate::gram::validate_normalization(columns, Some(centers), scales);
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
        return;
    }
    if column_major {
        match scales {
            Some(scales) => panel_product::<_, _, _, _, _, true, false>(
                shape, at, centers, scales, alpha, x, beta, out,
            ),
            None => panel_product::<_, _, _, _, _, false, false>(
                shape,
                at,
                centers,
                &[],
                alpha,
                x,
                beta,
                out,
            ),
        }
        return;
    }
    for i in 0..rows {
        let sum = (0..columns)
            .map(|j| normalized(at(i, j), parameters(j, centers, scales)) * x.get(j))
            .sum();
        write(out, i, sum, alpha, beta);
    }
}

#[cfg(all(feature = "parallel", feature = "ndarray_all"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn parallel_centered_rows<F: Scalar + Send + Sync, N: Scalar>(
    values: &[F],
    input: &[F],
    output: &mut [F],
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    beta: F,
    workers: usize,
) {
    use rayon::prelude::*;

    let columns = input.len();
    crate::gram::validate_normalization(columns, Some(centers), scales);
    let params: Vec<_> = (0..columns)
        .map(|j| parameters(j, centers, scales))
        .collect();
    let height = output.len().div_ceil(workers);
    values
        .par_chunks(height * columns)
        .zip(output.par_chunks_mut(height))
        .for_each(|(values, out)| {
            for (i, row) in values.chunks_exact(columns).enumerate() {
                let sum = row
                    .iter()
                    .zip(&params)
                    .zip(input)
                    .map(|((&value, &param), &x)| normalized(value, param) * x)
                    .sum();
                write(out, i, sum, alpha, beta);
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn transpose<F, N, X, Y>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    column_major: bool,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    let (rows, columns) = shape;
    assert_eq!(x.len(), rows, "transpose product: dimension mismatch");
    assert_eq!(
        out.len(),
        columns,
        "transpose product: output dimension mismatch"
    );
    crate::gram::validate_normalization(columns, Some(centers), scales);
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
        return;
    }
    if !column_major {
        match scales {
            Some(scales) => panel_product::<_, _, _, _, _, true, true>(
                shape, at, centers, scales, alpha, x, beta, out,
            ),
            None => panel_product::<_, _, _, _, _, false, true>(
                shape,
                at,
                centers,
                &[],
                alpha,
                x,
                beta,
                out,
            ),
        }
        return;
    }
    for j in 0..columns {
        let parameters = parameters(j, centers, scales);
        let sum = (0..rows)
            .map(|i| normalized(at(i, j), parameters) * x.get(i))
            .sum();
        write(out, j, sum, alpha, beta);
    }
}

fn panel_parameters<F: Scalar, N: Scalar, const SCALED: bool>(
    j: usize,
    centers: &[N],
    scales: &[N],
) -> (F, F) {
    (
        F::from(centers[j]).expect("center must convert to the matrix scalar"),
        if SCALED {
            F::from(scales[j]).expect("scale must convert to the matrix scalar")
        } else {
            F::one()
        },
    )
}

fn panel_normalized<F: Scalar, const SCALED: bool>(value: F, (center, scale): (F, F)) -> F {
    let centered = value - center;
    if SCALED { centered / scale } else { centered }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn scaled_slice_supported<F: Scalar>(len: usize) -> bool {
    let minimum = match std::mem::size_of::<F>() {
        4 => 32,
        8 => 16,
        _ => return false,
    };
    #[cfg(target_feature = "avx2")]
    if crate::Simd::current() == crate::Simd::Portable {
        return false;
    }
    if len < minimum {
        return false;
    }
    #[cfg(not(target_feature = "avx2"))]
    if !Dispatch::Auto.supports(InstructionSet::Avx2) {
        return false;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_contiguous_transpose<F, N, X, Y>(
    matrix: &impl crate::RawColumns<F>,
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) -> bool
where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    use crate::RawColumn;

    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    let (Some(scales), Some(input)) = (scales, x.contiguous_values()) else {
        return false;
    };
    if alpha == F::zero()
        || input.len() != rows
        || out.len() != cols
        || !scaled_slice_supported::<F>(rows)
    {
        return false;
    }
    crate::gram::validate_normalization(cols, Some(centers), Some(scales));
    for j in 0..cols {
        let column = matrix.raw_column(j);
        // The dense adapters select this path only for unit-stride columns.
        let values = column.dense_values().expect("contiguous column expected");
        let (center, scale) = panel_parameters::<F, N, true>(j, centers, scales);
        // SAFETY: The target features or runtime detection checked AVX2.
        let sum = unsafe { scaled_dot_avx2(values, input, center, scale) };
        write(out, j, sum, alpha, beta);
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scaled_dot_avx2<F: Scalar>(column: &[F], input: &[F], center: F, scale: F) -> F {
    ordered_slice_terms(column, input, |_| (center, scale))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ordered_slice_terms<F: Scalar>(
    values: &[F],
    input: &[F],
    parameters: impl Fn(usize) -> (F, F),
) -> F {
    // Compute independent terms together, then retain the ordered sum and
    // entry-wise division, including underflow and nonfinite arithmetic.
    let mut sum = std::iter::empty::<F>().sum();
    let mut values = values.chunks_exact(8);
    let mut input = input.chunks_exact(8);
    let end = values.len() * 8;
    for (block, (x, y)) in values.by_ref().zip(input.by_ref()).enumerate() {
        let terms: [F; 8] = std::array::from_fn(|i| {
            let (center, scale) = parameters(block * 8 + i);
            ((x[i] - center) / scale) * y[i]
        });
        for value in terms {
            sum = sum + value;
        }
    }
    for (i, (&x, &y)) in values.remainder().iter().zip(input.remainder()).enumerate() {
        let (center, scale) = parameters(end + i);
        sum = sum + ((x - center) / scale) * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_contiguous_rows<'a, F, N, X, Y>(
    (rows, cols): (usize, usize),
    row: impl Fn(usize) -> &'a [F],
    centers: &[N],
    scales: Option<&[N]>,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) -> bool
where
    F: Scalar + 'a,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
{
    let (Some(scales), Some(input)) = (scales, x.contiguous_values()) else {
        return false;
    };
    if alpha == F::zero()
        || input.len() != cols
        || out.len() != rows
        || std::mem::size_of::<F>() != 8
        || !scaled_slice_supported::<F>(cols)
    {
        return false;
    }
    crate::gram::validate_normalization(cols, Some(centers), Some(scales));
    for i in 0..rows {
        // SAFETY: The target features or runtime detection checked AVX2.
        let sum = unsafe { scaled_row_dot_avx2(row(i), input, centers, scales) };
        write(out, i, sum, alpha, beta);
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scaled_row_dot_avx2<F: Scalar, N: Scalar>(
    row: &[F],
    input: &[F],
    centers: &[N],
    scales: &[N],
) -> F {
    ordered_slice_terms(row, input, |j| {
        panel_parameters::<F, N, true>(j, centers, scales)
    })
}

#[allow(clippy::too_many_arguments)]
fn panel_product<F, N, X, Y, At, const SCALED: bool, const TRANSPOSE: bool>(
    shape: (usize, usize),
    at: At,
    centers: &[N],
    scales: &[N],
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
    At: Fn(usize, usize) -> F,
{
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if (SCALED || TRANSPOSE)
        && meets_minimum::<F>(out.len(), 32, 16)
        && Dispatch::Auto.supports(InstructionSet::Avx2)
    {
        // SAFETY: Runtime detection checked AVX2.
        return unsafe {
            panel_product_avx2::<_, _, _, _, _, SCALED, TRANSPOSE>(
                shape, at, centers, scales, alpha, x, beta, out,
            )
        };
    }
    panel_product_impl::<_, _, _, _, _, SCALED, TRANSPOSE>(
        shape, at, centers, scales, alpha, x, beta, out,
    );
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn panel_product_avx2<F, N, X, Y, At, const SCALED: bool, const TRANSPOSE: bool>(
    shape: (usize, usize),
    at: At,
    centers: &[N],
    scales: &[N],
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
    At: Fn(usize, usize) -> F,
{
    panel_product_impl::<_, _, _, _, _, SCALED, TRANSPOSE>(
        shape, at, centers, scales, alpha, x, beta, out,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn panel_product_impl<F, N, X, Y, At, const SCALED: bool, const TRANSPOSE: bool>(
    (rows, columns): (usize, usize),
    at: At,
    centers: &[N],
    scales: &[N],
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) where
    F: Scalar,
    N: Scalar,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
    At: Fn(usize, usize) -> F,
{
    // Independent outputs let panels follow storage without reassociating any
    // reduction. Scratch stays bounded, and alpha and beta are applied once.
    // Seed with Sum's identity to preserve the scalar path's signed zeros.
    if !TRANSPOSE {
        forward_panels(
            (rows, columns),
            std::iter::empty::<F>().sum(),
            |j| {
                let parameters = panel_parameters::<F, N, SCALED>(j, centers, scales);
                let coefficient = x.get(j);
                let at = &at;
                move |i| panel_normalized::<F, SCALED>(at(i, j), parameters) * coefficient
            },
            alpha,
            beta,
            out,
        );
    } else {
        for start in (0..columns).step_by(PANEL) {
            let width = PANEL.min(columns - start);
            let mut sums = [std::iter::empty::<F>().sum::<F>(); PANEL];
            let mut params = [(F::zero(), F::one()); PANEL];
            for (offset, param) in params[..width].iter_mut().enumerate() {
                *param = panel_parameters::<F, N, SCALED>(start + offset, centers, scales);
            }
            for i in 0..rows {
                let coefficient = x.get(i);
                for (offset, sum) in sums[..width].iter_mut().enumerate() {
                    *sum = *sum
                        + panel_normalized::<F, SCALED>(at(i, start + offset), params[offset])
                            * coefficient;
                }
            }
            for (offset, sum) in sums[..width].iter().enumerate() {
                write(out, start + offset, *sum, alpha, beta);
            }
        }
    }
}
/// Parallel dense transpose for a view with contiguous columns.
#[cfg(all(
    feature = "parallel",
    any(
        feature = "faer_all",
        feature = "nalgebra_all",
        feature = "ndarray_all"
    )
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_parallel_transpose<F, N, X, Y>(
    matrix: &(impl crate::RawColumns<F> + Sync),
    alpha: F,
    input: impl Fn() -> X + Sync,
    input_values: Option<&[F]>,
    beta: F,
    centers: Option<&[N]>,
    scales: Option<&[N]>,
    mut out: Y,
) -> bool
where
    F: Scalar + Send + Sync,
    N: Scalar,
    X: ExactSizeIterator<Item = F>,
    Y: parallel::SplitOutput<F>,
{
    use crate::RawColumn;

    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    if alpha == F::zero() || input().len() != rows || out.vector_mut().len() != cols {
        return false;
    }
    let Some(workers) = crate::execution::vector_workers(rows.saturating_mul(cols), cols) else {
        return false;
    };
    crate::gram::validate_normalization(cols, centers, scales);
    let params = centers.map(|centers| {
        (0..cols)
            .map(|j| parameters(j, centers, scales))
            .collect::<Vec<_>>()
    });
    #[cfg(target_arch = "x86_64")]
    let slice_input = input_values
        .filter(|_| centers.is_some() && scales.is_some() && scaled_slice_supported::<F>(rows));
    #[cfg(not(target_arch = "x86_64"))]
    let _ = input_values;
    parallel::for_each_output_range(out, 0, workers, &|start, out| {
        for i in 0..out.len() {
            let j = start + i;
            let column = matrix.raw_column(j);
            let values = column.dense_values().unwrap();
            #[cfg(target_arch = "x86_64")]
            if let (Some(input), Some(params)) = (slice_input, &params) {
                let (center, scale) = params[j];
                // SAFETY: The target features or runtime detection checked AVX2.
                let sum = unsafe { scaled_dot_avx2(values, input, center, scale.unwrap()) };
                write(out, i, sum, alpha, beta);
                continue;
            }
            let pairs = values.iter().zip(input());
            let sum = match &params {
                Some(params) => pairs
                    .map(|(&value, x)| normalized(value, params[j]) * x)
                    .sum(),
                None => pairs.map(|(&value, x)| value * x).sum(),
            };
            write(out, i, sum, alpha, beta);
        }
    });
    true
}
