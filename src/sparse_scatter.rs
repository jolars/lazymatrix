//! Scatter native CSC columns or CSR rows into bounded private outputs.

use rayon::prelude::*;

use crate::{Scalar, execution::serial_requested};

const MAX_SCRATCH_BYTES: usize = 8 * 1024 * 1024;
const MIN_ENTRIES_PER_TASK: usize = 192 * 1024;

/// Try the scatter direction of a sparse vector product. Each backend supplies
/// its native entry ranges and constructs terms in its serial arithmetic order.
/// A false result leaves the output untouched for the serial fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_product<F, Entries, Term>(
    offsets: impl Fn(usize) -> usize + Sync,
    entries: impl Fn(usize) -> Entries + Sync,
    alpha: F,
    x: &[F],
    beta: F,
    out: &mut [F],
    terms: impl Fn(F) -> Term + Sync,
) -> bool
where
    F: Scalar + Send + Sync,
    Entries: Iterator<Item = (usize, F)>,
    Term: Fn(F) -> F,
{
    let rows = out.len();
    let cols = x.len();
    if serial_requested() || rows < 2 || cols < 2 || !alpha.is_finite() || !beta.is_finite() {
        return false;
    }
    let origin = offsets(0);
    let nnz = offsets(cols) - origin;
    // Leave enough arithmetic to amortize clearing and merging private buffers.
    let max_tasks = (nnz / MIN_ENTRIES_PER_TASK)
        .min(MAX_SCRATCH_BYTES / rows.saturating_mul(size_of::<F>().max(1)))
        .min(nnz / rows.saturating_mul(3))
        .min(cols);
    if max_tasks < 2 {
        return false;
    }
    let tasks = max_tasks.min(rayon::current_num_threads());
    if tasks < 2 {
        return false;
    }

    let limit = F::max_value() / F::from_u8(4).unwrap();
    if beta != F::zero()
        && !out.iter().all(|&value| {
            let scaled = beta * value;
            scaled.abs() <= limit && (scaled != F::zero() || !scaled.is_sign_negative())
        })
    {
        return false;
    }

    let cost = |j| (offsets(j) - origin).saturating_add(j);
    let boundary = |part| {
        if part == 0 {
            return 0;
        }
        if part == tasks {
            return cols;
        }
        let target = cost(cols) / tasks * part;
        let mut lo = 0;
        let mut hi = cols;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if cost(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    };

    // Bound every intermediate sum, including an addition order with all
    // same-sign terms first. This also keeps exceptional arithmetic on the
    // native path, where regrouping could change which infinities cancel.
    let term_limit = limit / F::from_usize(nnz).unwrap_or_else(F::infinity);
    let mut partials = vec![F::zero(); tasks * rows];
    let safe = partials
        .par_chunks_mut(rows)
        .enumerate()
        .all(|(part, out)| {
            let mut safe = true;
            let start = boundary(part);
            let end = boundary(part + 1);
            for (offset, &coefficient) in x[start..end].iter().enumerate() {
                let term = terms(coefficient);
                for (i, value) in entries(start + offset) {
                    let contribution = term(value);
                    safe &= contribution.abs() <= term_limit;
                    out[i] = out[i] + contribution;
                }
            }
            safe
        });
    if !safe {
        return false;
    }

    let partials = if beta == F::zero() {
        out.copy_from_slice(&partials[..rows]);
        &partials[rows..]
    } else {
        for value in out.iter_mut() {
            *value = beta * *value;
        }
        &partials[..]
    };
    for partial in partials.chunks_exact(rows) {
        for (out, &value) in out.iter_mut().zip(partial) {
            *out = *out + value;
        }
    }
    true
}
