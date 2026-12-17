//! Ordered chunk decoding and clipping to a logical matrix rectangle.

use std::ops::Range;

use super::{ZarrMatrixError, private::ArrayRead};

pub struct Selection {
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub chunks: [Range<u64>; 2],
}

impl Selection {
    fn indices(&self) -> impl Iterator<Item = [u64; 2]> + '_ {
        let [rows, columns] = &self.chunks;
        rows.clone()
            .flat_map(|i| columns.clone().map(move |j| [i, j]))
    }
}

pub struct Decoded<F> {
    origin: [usize; 2],
    shape: [usize; 2],
    values: Vec<F>,
}

impl<F> Decoded<F> {
    #[inline(always)]
    pub fn visit_rows(&self, selection: &Selection, visit: &mut impl FnMut(usize, usize, &[F])) {
        let [row_start, col_start] = self.origin;
        let [nrows, ncols] = self.shape;
        let row_end = row_start.saturating_add(nrows).min(selection.rows.end);
        let col_end = col_start.saturating_add(ncols).min(selection.columns.end);
        let first = col_start.max(selection.columns.start);
        if first >= col_end {
            return;
        }
        let offset = first - col_start;
        let width = col_end - first;
        for row in row_start.max(selection.rows.start)..row_end {
            let start = (row - row_start) * ncols + offset;
            visit(row, first, &self.values[start..start + width]);
        }
    }

    #[inline(always)]
    pub fn visit_values(&self, nrows: usize, ncols: usize, visit: &mut impl FnMut(usize, usize, F))
    where
        F: Copy,
    {
        let [row_start, col_start] = self.origin;
        let [rows, cols] = self.shape;
        let valid_rows = rows.min(nrows.saturating_sub(row_start));
        let valid_cols = cols.min(ncols.saturating_sub(col_start));
        for row in 0..valid_rows {
            for col in 0..valid_cols {
                visit(
                    row_start + row,
                    col_start + col,
                    self.values[row * cols + col],
                );
            }
        }
    }
}

fn pair_usize([a, b]: [u64; 2]) -> Result<[usize; 2], ZarrMatrixError> {
    let a = usize::try_from(a).map_err(|_| ZarrMatrixError::SizeOverflow)?;
    let b = usize::try_from(b).map_err(|_| ZarrMatrixError::SizeOverflow)?;
    Ok([a, b])
}

fn decoded_bytes<F>([rows, columns]: [usize; 2]) -> Result<usize, ZarrMatrixError> {
    rows.checked_mul(columns)
        .and_then(|n| n.checked_mul(std::mem::size_of::<F>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ZarrMatrixError::SizeOverflow)
}

#[inline]
pub(super) fn decode<F, A: ArrayRead<F> + ?Sized>(
    array: &A,
    indices: [u64; 2],
    options: &A::ReadOptions,
) -> Result<Decoded<F>, ZarrMatrixError> {
    let shape = pair_usize(array.chunk_shape(&indices)?)?;
    decoded_bytes::<F>(shape)?;
    let origin = pair_usize(array.chunk_origin(&indices)?)?;
    let values = array.read_chunk(&indices, options)?;
    Ok(Decoded {
        origin,
        shape,
        values,
    })
}

#[inline]
pub(super) fn read_chunks<F, A: ArrayRead<F> + ?Sized>(
    array: &A,
    selection: &Selection,
    mut accept: impl FnMut(Decoded<F>) -> bool,
) -> Result<(), ZarrMatrixError> {
    let options = A::serial_options();
    for indices in selection.indices() {
        if !accept(decode(array, indices, &options)?) {
            break;
        }
    }
    Ok(())
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
pub(super) fn overlap<F, A: ArrayRead<F>>(
    array: &A,
    selection: &Selection,
    mut consume: impl FnMut(Decoded<F>),
) -> Option<Result<(), ZarrMatrixError>> {
    const MIN_CHUNK_BYTES: usize = 256 << 10;
    const MAX_CHUNK_BYTES: usize = 8 << 20;
    const MIN_CHUNKS: u64 = 8;
    let [rows, columns] = &selection.chunks;
    if crate::execution::serial_requested()
        || rayon::current_thread_index().is_some()
        || (rows.end - rows.start).saturating_mul(columns.end - columns.start) < MIN_CHUNKS
        || selection.rows.len().saturating_mul(selection.columns.len()) < 256 * 1024
    {
        return None;
    }

    // Metadata alone determines the decoded footprint, including padding and
    // the whole outer shard. Irregular grids can vary across the selection.
    let bytes = |index: [u64; 2]| decoded_bytes::<F>(pair_usize(array.chunk_shape(&index)?)?);
    if selection
        .indices()
        .any(|i| !bytes(i).is_ok_and(|n| (MIN_CHUNK_BYTES..=MAX_CHUNK_BYTES).contains(&n)))
    {
        return None;
    }

    std::thread::scope(|scope| {
        let receive = array.start_reader(scope, selection)?;
        // Dropping the receiver on an error or panic releases a blocked reader
        // before the scope joins it.
        Some(receive.into_iter().try_for_each(|chunk| {
            consume(chunk?);
            Ok(())
        }))
    })
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
pub type ChunkReceiver<F> = std::sync::mpsc::Receiver<Result<Decoded<F>, ZarrMatrixError>>;

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
pub(super) fn start_reader<'scope, 'env, F: Send + 'env, A: ArrayRead<F> + Sync>(
    array: &'env A,
    scope: &'scope std::thread::Scope<'scope, 'env>,
    selection: &'env Selection,
) -> Option<ChunkReceiver<F>> {
    // A rendezvous holds no queued chunks. At any point the caller can own
    // one decoded chunk and the reader can decode or hand off one more.
    let (send, receive) = std::sync::mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name("lazymatrix-zarr".into())
        .spawn_scoped(scope, move || {
            crate::execution::with_serial_scope(&crate::Execution::serial(), || {
                if let Err(error) =
                    read_chunks(array, selection, |chunk| send.send(Ok(chunk)).is_ok())
                {
                    let _ = send.send(Err(error));
                }
            });
        })
        .ok()?;
    Some(receive)
}
