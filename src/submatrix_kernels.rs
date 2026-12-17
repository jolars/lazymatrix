//! Shared rectangular traversal and arithmetic for in-memory backends.
#![allow(clippy::too_many_arguments)]

use crate::{MatrixShape, MatrixWrite, Scalar, VectorView, VectorViewMut, execution::ParallelData};
use std::ops::Range;

struct Shape(usize, usize);
impl MatrixShape for Shape {
    fn nrows(&self) -> usize {
        self.0
    }
    fn ncols(&self) -> usize {
        self.1
    }
}

fn validate<F: Scalar>(
    source: &(impl MatrixShape + ?Sized),
    rows: &Range<usize>,
    columns: &Range<usize>,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
) {
    crate::submatrix::validate_ranges(source, rows, columns);
    crate::gram::validate_normalization(columns.len(), centers, scales);
}

fn write<F: Scalar, Y: VectorViewMut<F> + ?Sized>(
    out: &mut Y,
    i: usize,
    product: F,
    alpha: F,
    beta: F,
) {
    let value = alpha * product;
    out.set(
        i,
        if beta == F::zero() {
            value
        } else {
            value + beta * out.get(i)
        },
    );
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) fn dense_product<
    F: Scalar + ParallelData,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
>(
    source: &(impl MatrixShape + ?Sized),
    rows: Range<usize>,
    columns: Range<usize>,
    at: impl Fn(usize, usize) -> F + ParallelData,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    transpose: bool,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) {
    validate(source, &rows, &columns, centers, scales);
    let (input, output) = if transpose {
        (rows.len(), columns.len())
    } else {
        (columns.len(), rows.len())
    };
    assert_eq!(x.len(), input, "submatrix input dimension mismatch");
    assert_eq!(out.len(), output, "submatrix output dimension mismatch");
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
        return;
    }
    let at = |i, j| at(rows.start + i, columns.start + j);
    #[cfg(feature = "parallel")]
    if let (Some(x), Some(out)) = (x.contiguous_values(), out.contiguous_values_mut()) {
        if let Some(workers) =
            crate::execution::vector_workers(input.saturating_mul(output), output)
        {
            crate::selected_products::output_ranges(out, workers, |start, out| {
                let output = out.len();
                let end = start + output;
                if transpose {
                    dense_product_range(
                        (input, output),
                        |i, j| at(i, start + j),
                        centers.map(|v| &v[start..end]),
                        scales.map(|v| &v[start..end]),
                        true,
                        alpha,
                        x,
                        beta,
                        out,
                    );
                } else {
                    dense_product_range(
                        (output, input),
                        |i, j| at(start + i, j),
                        centers,
                        scales,
                        false,
                        alpha,
                        x,
                        beta,
                        out,
                    );
                }
            });
            return;
        }
    }
    dense_product_range(
        (rows.len(), columns.len()),
        at,
        centers,
        scales,
        transpose,
        alpha,
        x,
        beta,
        out,
    );
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
fn dense_product_range<F: Scalar, X: VectorView<F> + ?Sized, Y: VectorViewMut<F> + ?Sized>(
    shape: (usize, usize),
    at: impl Fn(usize, usize) -> F,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    transpose: bool,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) {
    if let Some(centers) = centers {
        // Rectangular access does not expose strides.
        if transpose {
            crate::dense_products::transpose(shape, at, true, centers, scales, alpha, x, beta, out);
        } else {
            crate::dense_products::matvec(shape, at, false, centers, scales, alpha, x, beta, out);
        }
        return;
    }
    for outer in 0..out.len() {
        let product = (0..x.len())
            .map(|inner| {
                let (i, j) = if transpose {
                    (inner, outer)
                } else {
                    (outer, inner)
                };
                crate::materialize::normalized(at(i, j), j, None, scales) * x.get(inner)
            })
            .sum();
        write(out, outer, product, alpha, beta);
    }
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) fn dense_materialize<F: Scalar, O: MatrixWrite<F> + ?Sized>(
    source: &(impl MatrixShape + ?Sized),
    rows: Range<usize>,
    columns: Range<usize>,
    at: impl Fn(usize, usize) -> F,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) {
    validate(source, &rows, &columns, centers, scales);
    crate::materialize::validate_output(&Shape(rows.len(), columns.len()), out, centers, scales);
    for (i, row) in rows.enumerate() {
        for (j, col) in columns.clone().enumerate() {
            out.set(
                i,
                j,
                crate::materialize::normalized(at(row, col), j, centers, scales),
            );
        }
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_product<
    F: Scalar + ParallelData,
    X: VectorView<F> + ?Sized,
    Y: VectorViewMut<F> + ?Sized,
    E: ExactSizeIterator<Item = (usize, F)>,
>(
    source: &(impl MatrixShape + ?Sized),
    rows: Range<usize>,
    columns: Range<usize>,
    csc: bool,
    entries: impl Fn(usize) -> E + ParallelData,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    transpose: bool,
    alpha: F,
    x: &X,
    beta: F,
    out: &mut Y,
) {
    validate(source, &rows, &columns, centers, scales);
    let (input, output) = if transpose {
        (rows.len(), columns.len())
    } else {
        (columns.len(), rows.len())
    };
    assert_eq!(x.len(), input, "submatrix input dimension mismatch");
    assert_eq!(out.len(), output, "submatrix output dimension mismatch");
    if alpha == F::zero() {
        crate::traits::scale_output(beta, out);
        return;
    }
    if rows.is_empty() || columns.is_empty() {
        for i in 0..output {
            write(out, i, F::zero(), alpha, beta);
        }
        return;
    }
    let (outer_range, inner_range) = if csc {
        (&columns, &rows)
    } else {
        (&rows, &columns)
    };
    let transpose_correction = if transpose {
        centers.map(|c| (c, x.sum()))
    } else {
        None
    };
    let scaled_input = |j| scales.map_or_else(|| x.get(j), |s| x.get(j) / s[j]);
    let correction = if transpose {
        None
    } else {
        centers.map(|c| {
            (0..columns.len())
                .map(|j| c[j] * scaled_input(j))
                .sum::<F>()
        })
    };
    let normalize_product = |j, mut value| {
        if transpose {
            if let Some((centers, sum)) = transpose_correction {
                value = value - centers[j] * sum;
            }
            if let Some(scales) = scales {
                value = value / scales[j];
            }
        } else if let Some(correction) = correction {
            value = value - correction;
        }
        value
    };
    let local_index = |index: usize| {
        inner_range
            .contains(&index)
            .then(|| index - inner_range.start)
    };
    #[cfg(feature = "parallel")]
    if csc == transpose
        && crate::execution::vector_work_is_large(input.saturating_mul(output), output)
    {
        if let (Some(x), Some(out)) = (x.contiguous_values(), out.contiguous_values_mut()) {
            let selected_entries = |j| entries(outer_range.start + j);
            if let Some(workers) =
                crate::selected_products::sparse_workers(output, |j| selected_entries(j).len())
            {
                crate::selected_products::sparse_dots(
                    out,
                    input,
                    workers,
                    selected_entries,
                    local_index,
                    |j| {
                        if transpose {
                            x[j]
                        } else {
                            scales.map_or(x[j], |s| x[j] / s[j])
                        }
                    },
                    |j, value, out| {
                        write(
                            std::slice::from_mut(out),
                            0,
                            normalize_product(j, value),
                            alpha,
                            beta,
                        )
                    },
                );
                return;
            }
        }
    }
    let mut cell = crate::indexed_rows_kernels::Accumulator::new(inner_range.len());
    let mut products = vec![F::zero(); output];
    for (outer, global) in outer_range.clone().enumerate() {
        for (index, value) in entries(global) {
            if let Some(local) = local_index(index) {
                cell.add(local, value);
            }
        }
        cell.drain(|inner, value| {
            let (i, j) = if csc { (inner, outer) } else { (outer, inner) };
            if transpose {
                products[j] = products[j] + value * x.get(i);
            } else {
                products[i] = products[i] + value * scaled_input(j);
            }
        });
    }
    for (j, value) in products.into_iter().enumerate() {
        write(out, j, normalize_product(j, value), alpha, beta);
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
pub(crate) fn sparse_materialize<F: Scalar, O: MatrixWrite<F> + ?Sized>(
    source: &(impl MatrixShape + ?Sized),
    rows: Range<usize>,
    columns: Range<usize>,
    csc: bool,
    mut visit: impl FnMut(usize, &mut dyn FnMut(usize, F)),
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
) {
    validate(source, &rows, &columns, centers, scales);
    let shape = Shape(rows.len(), columns.len());
    let (outer_range, inner_range) = if csc {
        (&columns, &rows)
    } else {
        (&rows, &columns)
    };
    crate::materialize::sparse_outer(&shape, csc, centers, scales, out, |outer, f| {
        visit(outer + outer_range.start, &mut |inner, value| {
            if inner_range.contains(&inner) {
                f(inner - inner_range.start, value);
            }
        });
    });
}
