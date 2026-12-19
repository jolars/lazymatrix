//! Shared batched normalization and borrowed wrapper adapters.

use crate::{
    LazyMatrix, MatMatInto, MatTransposeMatInto, MatrixRead, MatrixShape, MatrixWrite, Scalar,
    WithIntercept,
};

pub(crate) fn validate_rhs<M: MatrixShape + ?Sized, R: MatrixShape + ?Sized>(
    matrix: &M,
    rhs: &R,
    transpose: bool,
) {
    assert_eq!(
        rhs.nrows(),
        if transpose {
            matrix.nrows()
        } else {
            matrix.ncols()
        },
        "batched product: input dimension mismatch"
    );
}

pub(crate) fn validate<M, R, O>(matrix: &M, rhs: &R, out: &O, transpose: bool)
where
    M: MatrixShape + ?Sized,
    R: MatrixShape + ?Sized,
    O: MatrixShape + ?Sized,
{
    validate_rhs(matrix, rhs, transpose);
    assert_eq!(
        (out.nrows(), out.ncols()),
        (
            if transpose {
                matrix.ncols()
            } else {
                matrix.nrows()
            },
            rhs.ncols()
        ),
        "batched product: output dimension mismatch"
    );
}

pub(crate) fn zero<F: Scalar, O: MatrixWrite<F> + ?Sized>(out: &mut O) {
    for i in 0..out.nrows() {
        for k in 0..out.ncols() {
            out.set(i, k, F::zero());
        }
    }
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all"
))]
pub(crate) mod dense {
    use super::*;
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    use crate::dense_kernels::dispatch::{Dispatch, InstructionSet, meets_minimum};

    const ROWS: usize = 16;
    const RESPONSES: usize = 16;
    type TileSums<F> = [F; ROWS * RESPONSES];

    struct Tile {
        rows: std::ops::Range<usize>,
        responses: std::ops::Range<usize>,
    }

    impl Tile {
        fn new(row: usize, response: usize, shape: (usize, usize)) -> Self {
            Self {
                rows: row..row + ROWS.min(shape.0 - row),
                responses: response..response + RESPONSES.min(shape.1 - response),
            }
        }

        fn write<F: Scalar>(&self, sums: &TileSums<F>, out: &mut (impl MatrixWrite<F> + ?Sized)) {
            for (i, row) in self.rows.clone().enumerate() {
                for (k, response) in self.responses.clone().enumerate() {
                    out.set(row, response, sums[i * RESPONSES + k]);
                }
            }
        }
    }

    struct Product<'a, M: ?Sized, F> {
        matrix: &'a M,
        centers: Option<&'a [F]>,
        scales: Option<&'a [F]>,
        transpose: bool,
    }

    impl<M: MatrixRead<F> + ?Sized, F: Scalar> Product<'_, M, F> {
        /// Independent accumulators retain the vector kernels' reduction order.
        fn accumulate(
            &self,
            tile: &Tile,
            depth: std::ops::Range<usize>,
            rhs: impl Fn(usize, usize) -> F,
            sums: &mut TileSums<F>,
        ) {
            if tile.responses.len() == 1 {
                for j in depth {
                    let coefficients = [rhs(j, tile.responses.start)];
                    self.accumulate_fixed_row(tile, j, &coefficients, sums);
                }
                return;
            }
            if tile.responses.len() >= 4 {
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                if meets_minimum::<F>(tile.responses.len(), 8, 4)
                    && Dispatch::Auto.supports(InstructionSet::Avx2)
                {
                    // SAFETY: Runtime detection checked AVX2.
                    return unsafe { self.accumulate_avx2(tile, depth, rhs, sums) };
                }
                self.accumulate_rows(tile, depth, rhs, sums);
                return;
            }
            for j in depth {
                for (i, index) in tile.rows.clone().enumerate() {
                    let value = self.entry(j, index);
                    for (k, response) in tile.responses.clone().enumerate() {
                        let sum = &mut sums[i * RESPONSES + k];
                        *sum = *sum + value * rhs(j, response);
                    }
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[target_feature(enable = "avx2")]
        unsafe fn accumulate_avx2(
            &self,
            tile: &Tile,
            depth: std::ops::Range<usize>,
            rhs: impl Fn(usize, usize) -> F,
            sums: &mut TileSums<F>,
        ) {
            self.accumulate_rows(tile, depth, rhs, sums);
        }

        #[inline(always)]
        fn accumulate_rows(
            &self,
            tile: &Tile,
            depth: std::ops::Range<usize>,
            rhs: impl Fn(usize, usize) -> F,
            sums: &mut TileSums<F>,
        ) {
            let mut coefficients = [F::zero(); RESPONSES];
            let coefficients = &mut coefficients[..tile.responses.len()];
            for j in depth {
                for (value, response) in coefficients.iter_mut().zip(tile.responses.clone()) {
                    *value = rhs(j, response);
                }
                self.accumulate_row(tile, j, coefficients, sums);
            }
        }

        #[inline(always)]
        fn accumulate_row(
            &self,
            tile: &Tile,
            depth: usize,
            coefficients: &[F],
            sums: &mut TileSums<F>,
        ) {
            if let Ok(coefficients) = <&[F; RESPONSES]>::try_from(coefficients) {
                return self.accumulate_fixed_row(tile, depth, coefficients, sums);
            }
            if let Ok(coefficients) = <&[F; 4]>::try_from(coefficients) {
                return self.accumulate_fixed_row(tile, depth, coefficients, sums);
            }
            for (index, sums) in tile.rows.clone().zip(sums.chunks_exact_mut(RESPONSES)) {
                let value = self.entry(depth, index);
                for (sum, &coefficient) in sums.iter_mut().zip(coefficients) {
                    *sum = *sum + value * coefficient;
                }
            }
        }

        #[inline(always)]
        fn accumulate_fixed_row<const WIDTH: usize>(
            &self,
            tile: &Tile,
            depth: usize,
            coefficients: &[F; WIDTH],
            sums: &mut TileSums<F>,
        ) {
            for (index, sums) in tile.rows.clone().zip(sums.chunks_exact_mut(RESPONSES)) {
                let value = self.entry(depth, index);
                for k in 0..WIDTH {
                    sums[k] = sums[k] + value * coefficients[k];
                }
            }
        }

        #[inline(always)]
        fn entry(&self, depth: usize, index: usize) -> F {
            let (row, column) = if self.transpose {
                (depth, index)
            } else {
                (index, depth)
            };
            crate::materialize::normalized(
                self.matrix.get(row, column),
                column,
                self.centers,
                self.scales,
            )
        }

        #[cfg(feature = "parallel")]
        fn accumulate_packed(&self, tile: &Tile, start: usize, rhs: &[F], sums: &mut TileSums<F>) {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if meets_minimum::<F>(tile.responses.len(), 8, 4)
                && Dispatch::Auto.supports(InstructionSet::Avx2)
            {
                // SAFETY: Runtime detection checked AVX2.
                return unsafe { self.accumulate_packed_avx2(tile, start, rhs, sums) };
            }
            self.accumulate_packed_impl(tile, start, rhs, sums);
        }

        #[cfg(all(
            feature = "parallel",
            target_arch = "x86_64",
            not(target_feature = "avx2")
        ))]
        #[target_feature(enable = "avx2")]
        unsafe fn accumulate_packed_avx2(
            &self,
            tile: &Tile,
            start: usize,
            rhs: &[F],
            sums: &mut TileSums<F>,
        ) {
            self.accumulate_packed_impl(tile, start, rhs, sums);
        }

        #[cfg(feature = "parallel")]
        #[inline(always)]
        fn accumulate_packed_impl(
            &self,
            tile: &Tile,
            start: usize,
            rhs: &[F],
            sums: &mut TileSums<F>,
        ) {
            for (offset, row) in rhs.chunks_exact(RESPONSES).enumerate() {
                self.accumulate_row(tile, start + offset, &row[..tile.responses.len()], sums);
            }
        }
    }

    fn product<F, M, R, O>(
        matrix: &M,
        rhs: &R,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut O,
        transpose: bool,
    ) where
        F: Scalar,
        M: MatrixRead<F> + ?Sized,
        R: MatrixRead<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        validate(matrix, rhs, out, transpose);
        crate::gram::validate_normalization(matrix.ncols(), centers, scales);
        serial(
            &Product {
                matrix,
                centers,
                scales,
                transpose,
            },
            rhs,
            out,
        );
    }

    fn serial<F: Scalar>(
        product: &Product<'_, impl MatrixRead<F> + ?Sized, F>,
        rhs: &(impl MatrixRead<F> + ?Sized),
        out: &mut (impl MatrixWrite<F> + ?Sized),
    ) {
        let shape = (out.nrows(), out.ncols());
        for start in (0..shape.0).step_by(ROWS) {
            for response in (0..shape.1).step_by(RESPONSES) {
                let tile = Tile::new(start, response, shape);
                let mut sums = [std::iter::empty::<F>().sum(); ROWS * RESPONSES];
                product.accumulate(&tile, 0..rhs.nrows(), |j, k| rhs.get(j, k), &mut sums);
                tile.write(&sums, out);
            }
        }
    }

    pub(crate) fn centered<F, M, R, O>(
        matrix: &M,
        rhs: &R,
        centers: &[F],
        scales: Option<&[F]>,
        out: &mut O,
        transpose: bool,
        execution: &crate::Execution,
    ) where
        F: Scalar + crate::execution::ParallelData,
        M: MatrixRead<F> + crate::execution::ParallelData + ?Sized,
        R: MatrixRead<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
    {
        let _simd = execution.simd().enter();
        validate(matrix, rhs, out, transpose);
        crate::gram::validate_normalization(matrix.ncols(), Some(centers), scales);
        let product = Product {
            matrix,
            centers: Some(centers),
            scales,
            transpose,
        };
        #[cfg(feature = "parallel")]
        if try_parallel(&product, rhs, out, execution) {
            return;
        }
        let _ = execution;
        serial(&product, rhs, out);
    }

    #[cfg(feature = "parallel")]
    fn try_parallel<F: Scalar + Send + Sync>(
        product: &Product<'_, impl MatrixRead<F> + Sync + ?Sized, F>,
        rhs: &(impl MatrixRead<F> + ?Sized),
        out: &mut (impl MatrixWrite<F> + ?Sized),
        execution: &crate::Execution,
    ) -> bool {
        use rayon::prelude::*;

        let shape = (out.nrows(), out.ncols());
        let depth = rhs.nrows();
        let work = shape.0.saturating_mul(shape.1).saturating_mul(depth);
        let row_tiles = shape.0.div_ceil(ROWS);
        let response_tiles = shape.1.div_ceil(RESPONSES);
        let Some(tile_count) = row_tiles.checked_mul(response_tiles) else {
            return false;
        };
        if execution.is_serial()
            || crate::execution::serial_requested()
            || work < 1_000_000
            || tile_count < 2
        {
            return false;
        }
        let workers = rayon::current_num_threads().min(8).min(tile_count);
        if workers < 2 {
            return false;
        }

        // Pack one bounded panel per distinct response range in a batch.
        // Only the borrowed design, packed inputs, and accumulators cross threads.
        const DEPTH: usize = 1024;
        let panel_depth = depth.min(DEPTH);
        let panel_size = panel_depth * RESPONSES;
        // Reuse each packed panel across several tiles per worker to reduce
        // both packing and the number of joins on long output axes.
        let wave = if row_tiles < 2 * workers {
            workers
        } else {
            tile_count.min(workers * 4)
        };
        let panels = response_tiles.min(1 + (wave - 1).div_ceil(row_tiles));
        let mut packed = vec![F::zero(); panels * panel_size];
        let initial = std::iter::empty::<F>().sum();
        let mut sums = vec![[initial; ROWS * RESPONSES]; wave];
        let tile = |index: usize| {
            Tile::new(
                (index % row_tiles) * ROWS,
                (index / row_tiles) * RESPONSES,
                shape,
            )
        };

        // A short final response panel has much less work per tile. Give
        // full panels their own batch when the row axis can occupy the pool.
        let full_end = if row_tiles >= workers && shape.1 % RESPONSES != 0 {
            tile_count - row_tiles
        } else {
            tile_count
        };
        let mut begin = 0;
        while begin < tile_count {
            let end = if begin < full_end {
                full_end
            } else {
                tile_count
            };
            let count = wave.min(end - begin);
            let first_panel = begin / row_tiles;
            let last_panel = (begin + count - 1) / row_tiles;
            sums[..count].fill([initial; ROWS * RESPONSES]);
            for start in (0..depth).step_by(panel_depth) {
                let rows = panel_depth.min(depth - start);
                for panel in first_panel..=last_panel {
                    let response = panel * RESPONSES;
                    let width = RESPONSES.min(shape.1 - response);
                    let base = (panel - first_panel) * panel_size;
                    for i in 0..rows {
                        for k in 0..width {
                            packed[base + i * RESPONSES + k] = rhs.get(start + i, response + k);
                        }
                    }
                }
                let tasks = workers.min(count);
                let size = count / tasks;
                let extra = count % tasks;
                let (long, short) = sums[..count].split_at_mut(extra * (size + 1));
                let simd = crate::Simd::current();
                long.par_chunks_mut(size + 1)
                    .chain(short.par_chunks_mut(size))
                    .enumerate()
                    .for_each(|(task, sums)| {
                        let _simd = simd.enter();
                        let first = begin + task * size + task.min(extra);
                        for (index, sums) in (first..).zip(sums) {
                            let tile = tile(index);
                            let base =
                                (tile.responses.start / RESPONSES - first_panel) * panel_size;
                            product.accumulate_packed(
                                &tile,
                                start,
                                &packed[base..base + rows * RESPONSES],
                                sums,
                            );
                        }
                    });
            }
            for (offset, sums) in sums[..count].iter().enumerate() {
                tile(begin + offset).write(sums, out);
            }
            begin += count;
        }
        true
    }

    #[cfg(feature = "parallel")]
    const NATIVE_TILE: usize = 128;
    #[cfg(feature = "parallel")]
    const NATIVE_RESPONSES: usize = 16;

    #[cfg(feature = "parallel")]
    struct NativeTile<B> {
        left: B,
        output: B,
    }

    #[cfg(feature = "parallel")]
    impl<B> NativeTile<B> {
        fn pack<F: Scalar>(
            &mut self,
            matrix: &(impl MatrixRead<F> + ?Sized),
            (start, inner): (usize, usize),
            (rows, depth): (usize, usize),
            transpose: bool,
        ) where
            B: MatrixWrite<F>,
        {
            for i in 0..rows {
                for j in 0..depth {
                    let value = if transpose {
                        matrix.get(inner + j, start + i)
                    } else {
                        matrix.get(start + i, inner + j)
                    };
                    self.left.set(i, j, value);
                }
            }
        }

        fn write<F: Scalar>(
            &self,
            out: &mut (impl MatrixWrite<F> + ?Sized),
            (start, response): (usize, usize),
            (rows, responses): (usize, usize),
        ) where
            B: MatrixRead<F>,
        {
            for i in 0..rows {
                for k in 0..responses {
                    out.set(start + i, response + k, self.output.get(i, k));
                }
            }
        }
    }

    /// Bound native scratch independently of the design and response counts.
    pub(crate) fn native<F, M, R, O, B, V>(
        matrix: &M,
        rhs: &R,
        out: &mut O,
        transpose: bool,
        execution: &crate::Execution,
        view: impl FnOnce() -> V,
        multiply: impl Fn(&B, &B, &mut B, (usize, usize, usize), bool) + crate::execution::ParallelData,
    ) where
        F: Scalar + crate::execution::ParallelData,
        M: MatrixRead<F> + ?Sized,
        R: MatrixRead<F> + ?Sized,
        O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
        B: crate::MatrixOwned<F> + MatrixRead<F> + crate::execution::ParallelData,
        V: MatrixRead<F> + crate::execution::ParallelData,
    {
        let _simd = execution.simd().enter();
        validate(matrix, rhs, out, transpose);
        if rhs.ncols() == 0 || out.nrows() == 0 {
            return;
        }
        if rhs.nrows() == 0 {
            zero(out);
            return;
        }
        #[cfg(feature = "parallel")]
        {
            let shape = (out.nrows(), rhs.nrows(), rhs.ncols());
            let work = shape.0.saturating_mul(shape.1).saturating_mul(shape.2);
            if work >= 12_000_000 && !execution.is_serial() && !crate::execution::serial_requested()
            {
                let workers = (work / 3_000_000)
                    .min(rayon::current_num_threads())
                    .min(8)
                    .min(shape.0.div_ceil(NATIVE_TILE));
                if workers > 1 {
                    native_parallel(&view(), rhs, out, transpose, workers, &multiply);
                    return;
                }
            }
        }
        #[cfg(not(feature = "parallel"))]
        let _ = (execution, view);

        let mut maximum = F::zero();
        let mut finite_matrix = true;
        for j in 0..matrix.ncols() {
            for i in 0..matrix.nrows() {
                let value = matrix.get(i, j);
                maximum = maximum.max(value.abs());
                finite_matrix &= value.is_finite();
            }
        }
        if !native_arithmetic_is_finite(maximum, finite_matrix, rhs) {
            product(matrix, rhs, None, None, out, transpose);
            return;
        }
        const TILE: usize = 128;
        const RESPONSES: usize = 16;
        let mut left = B::zeros(out.nrows().min(TILE), rhs.nrows().min(TILE));
        let mut right = B::zeros(rhs.nrows().min(TILE), rhs.ncols().min(RESPONSES));
        let mut block = B::zeros(out.nrows().min(TILE), rhs.ncols().min(RESPONSES));
        for start in (0..out.nrows()).step_by(TILE) {
            let rows = TILE.min(out.nrows() - start);
            for response in (0..rhs.ncols()).step_by(RESPONSES) {
                let responses = RESPONSES.min(rhs.ncols() - response);
                for inner in (0..rhs.nrows()).step_by(TILE) {
                    let depth = TILE.min(rhs.nrows() - inner);
                    for i in 0..rows {
                        for j in 0..depth {
                            left.set(
                                i,
                                j,
                                if transpose {
                                    matrix.get(inner + j, start + i)
                                } else {
                                    matrix.get(start + i, inner + j)
                                },
                            );
                        }
                    }
                    for j in 0..depth {
                        for k in 0..responses {
                            right.set(j, k, rhs.get(inner + j, response + k));
                        }
                    }
                    multiply(
                        &left,
                        &right,
                        &mut block,
                        (rows, depth, responses),
                        inner == 0,
                    );
                }
                for i in 0..rows {
                    for k in 0..responses {
                        out.set(start + i, response + k, block.get(i, k));
                    }
                }
            }
        }
    }
    fn native_arithmetic_is_finite<F: Scalar>(
        maximum: F,
        finite_matrix: bool,
        rhs: &(impl MatrixRead<F> + ?Sized),
    ) -> bool {
        let mut coefficient = F::zero();
        let finite_rhs = (0..rhs.nrows()).all(|i| {
            (0..rhs.ncols()).all(|k| {
                let value = rhs.get(i, k);
                coefficient = coefficient.max(value.abs());
                value.is_finite()
            })
        });
        finite_rhs
            && finite_matrix
            && (maximum * coefficient * F::from_usize(rhs.nrows()).unwrap()).is_finite()
    }

    #[cfg(feature = "parallel")]
    fn native_parallel<F, M, R, O, B>(
        matrix: &M,
        rhs: &R,
        out: &mut O,
        transpose: bool,
        workers: usize,
        multiply: &(impl Fn(&B, &B, &mut B, (usize, usize, usize), bool) + Sync),
    ) where
        F: Scalar + Send + Sync,
        M: MatrixRead<F> + Sync,
        R: MatrixRead<F> + ?Sized,
        O: MatrixWrite<F> + ?Sized,
        B: crate::MatrixOwned<F> + MatrixRead<F> + Send + Sync,
    {
        use rayon::prelude::*;

        let shape = (out.nrows(), rhs.nrows(), rhs.ncols());
        let column_maximum = |j| {
            let mut maximum = F::zero();
            let mut finite = true;
            for i in 0..matrix.nrows() {
                let value = matrix.get(i, j);
                maximum = maximum.max(value.abs());
                finite &= value.is_finite();
            }
            (maximum, finite)
        };
        let (maximum, finite_matrix) = (0..matrix.ncols())
            .into_par_iter()
            .with_min_len(matrix.ncols().div_ceil(workers))
            .map(column_maximum)
            .reduce(
                || (F::zero(), true),
                |(a, a_finite), (b, b_finite)| (a.max(b), a_finite && b_finite),
            );
        if !native_arithmetic_is_finite(maximum, finite_matrix, rhs) {
            product(matrix, rhs, None, None, out, transpose);
            return;
        }

        let (total_rows, total_depth, total_responses) = shape;
        let tile_rows = total_rows.min(NATIVE_TILE);
        let tile_depth = total_depth.min(NATIVE_TILE);
        let tile_responses = total_responses.min(NATIVE_RESPONSES);
        let mut right = B::zeros(tile_depth, tile_responses);
        let mut tiles: Vec<_> = (0..workers)
            .map(|_| NativeTile {
                left: B::zeros(tile_rows, tile_depth),
                output: B::zeros(tile_rows, tile_responses),
            })
            .collect();
        for begin in (0..total_rows).step_by(workers * NATIVE_TILE) {
            let count = workers.min((total_rows - begin).div_ceil(NATIVE_TILE));
            let tiles = &mut tiles[..count];
            for response in (0..total_responses).step_by(NATIVE_RESPONSES) {
                let responses = NATIVE_RESPONSES.min(total_responses - response);
                for inner in (0..total_depth).step_by(NATIVE_TILE) {
                    let depth = NATIVE_TILE.min(total_depth - inner);
                    for j in 0..depth {
                        for k in 0..responses {
                            right.set(j, k, rhs.get(inner + j, response + k));
                        }
                    }
                    let update = |(offset, tile): (usize, &mut NativeTile<B>)| {
                        let start = begin + offset * NATIVE_TILE;
                        let rows = NATIVE_TILE.min(total_rows - start);
                        tile.pack(matrix, (start, inner), (rows, depth), transpose);
                        multiply(
                            &tile.left,
                            &right,
                            &mut tile.output,
                            (rows, depth, responses),
                            inner == 0,
                        );
                    };
                    if count > 1 {
                        tiles.par_iter_mut().enumerate().for_each(update);
                    } else {
                        tiles.iter_mut().enumerate().for_each(update);
                    }
                }
                for (offset, tile) in tiles.iter().enumerate() {
                    let start = begin + offset * NATIVE_TILE;
                    let rows = NATIVE_TILE.min(total_rows - start);
                    tile.write(out, (start, response), (rows, responses));
                }
            }
        }
    }
}

#[cfg(any(feature = "faer_all", feature = "nalgebra_all"))]
pub(crate) fn sparse_panels<F, R, O, B>(
    rhs: &R,
    out: &mut O,
    mut multiply: impl FnMut(&B, &mut B, usize),
) where
    F: Scalar,
    R: MatrixRead<F> + ?Sized,
    O: MatrixWrite<F> + ?Sized,
    B: crate::MatrixOwned<F> + MatrixRead<F>,
{
    if rhs.ncols() == 0 || out.nrows() == 0 {
        return;
    }
    if rhs.nrows() == 0 {
        zero(out);
        return;
    }
    const RESPONSES: usize = 16;
    let mut input = B::zeros(rhs.nrows(), rhs.ncols().min(RESPONSES));
    let mut output = B::zeros(out.nrows(), rhs.ncols().min(RESPONSES));
    for start in (0..rhs.ncols()).step_by(RESPONSES) {
        let width = RESPONSES.min(rhs.ncols() - start);
        for i in 0..rhs.nrows() {
            for k in 0..width {
                input.set(i, k, rhs.get(i, start + k));
            }
        }
        // Some native kernels evaluate beta * old_output even when beta is zero.
        zero(&mut output);
        multiply(&input, &mut output, width);
        for i in 0..out.nrows() {
            for k in 0..width {
                out.set(i, start + k, output.get(i, k));
            }
        }
    }
}

struct ScaledRows<'a, R: ?Sized, F> {
    rhs: &'a R,
    scales: &'a [F],
}
impl<R: MatrixShape + ?Sized, F> MatrixShape for ScaledRows<'_, R, F> {
    fn nrows(&self) -> usize {
        self.rhs.nrows()
    }
    fn ncols(&self) -> usize {
        self.rhs.ncols()
    }
}
impl<R: MatrixRead<F> + ?Sized, F: Scalar> MatrixRead<F> for ScaledRows<'_, R, F> {
    fn get(&self, row: usize, column: usize) -> F {
        self.rhs.get(row, column) / self.scales[row]
    }
}

pub(crate) fn normalized<M, F, R, O>(
    matrix: &M,
    rhs: &R,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    execution: &crate::Execution,
) -> Result<(), M::Error>
where
    M: MatMatInto<F> + ?Sized,
    F: Scalar,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    validate(matrix, rhs, out, false);
    crate::gram::validate_normalization(matrix.ncols(), centers, scales);
    if rhs.ncols() == 0 || out.nrows() == 0 {
        return Ok(());
    }
    if matrix.ncols() == 0 {
        zero(out);
        return Ok(());
    }
    if let Some(scales) = scales {
        forward(matrix, &ScaledRows { rhs, scales }, centers, out, execution)
    } else {
        forward(matrix, rhs, centers, out, execution)
    }
}

fn forward<M, F, R, O>(
    matrix: &M,
    rhs: &R,
    centers: Option<&[F]>,
    out: &mut O,
    execution: &crate::Execution,
) -> Result<(), M::Error>
where
    M: MatMatInto<F> + ?Sized,
    F: Scalar,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    matrix.matmat_with_execution(rhs, out, execution)?;
    if let Some(centers) = centers {
        for k in 0..rhs.ncols() {
            let correction: F = centers
                .iter()
                .enumerate()
                .map(|(j, &c)| rhs.get(j, k) * c)
                .sum();
            for i in 0..out.nrows() {
                out.set(i, k, out.get(i, k) - correction);
            }
        }
    }
    Ok(())
}

pub(crate) fn transpose_normalized<M, F, R, O>(
    matrix: &M,
    rhs: &R,
    centers: Option<&[F]>,
    scales: Option<&[F]>,
    out: &mut O,
    execution: &crate::Execution,
) -> Result<(), M::Error>
where
    M: MatTransposeMatInto<F> + ?Sized,
    F: Scalar,
    R: MatrixRead<F> + ?Sized,
    O: MatrixRead<F> + MatrixWrite<F> + ?Sized,
{
    validate(matrix, rhs, out, true);
    crate::gram::validate_normalization(matrix.ncols(), centers, scales);
    if rhs.ncols() == 0 || out.nrows() == 0 {
        return Ok(());
    }
    matrix.mat_transpose_mat_with_execution(rhs, out, execution)?;
    if centers.is_none() && scales.is_none() {
        return Ok(());
    }
    for k in 0..rhs.ncols() {
        let sum = centers.map(|_| (0..rhs.nrows()).map(|i| rhs.get(i, k)).sum::<F>());
        for j in 0..out.nrows() {
            let mut value = out.get(j, k);
            if let Some(centers) = centers {
                value = value - centers[j] * sum.unwrap();
            }
            if let Some(scales) = scales {
                value = value / scales[j];
            }
            out.set(j, k, value);
        }
    }
    Ok(())
}

// A second normalization on a composed operator uses the regular correction
// algorithm, with the caller's policy passed down to the raw product.
macro_rules! configured_batched {
    ($product:ident, $configured:ident, $normalized:ident, $helper:ident) => {
        fn $product<R, O>(&self, rhs: &R, out: &mut O) -> Result<(), Self::Error>
        where
            R: crate::MatrixRead<F> + ?Sized,
            O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
        {
            self.$configured(rhs, out, &crate::Execution::default())
        }

        fn $normalized<R, O>(
            &self,
            rhs: &R,
            centers: Option<&[F]>,
            scales: Option<&[F]>,
            out: &mut O,
            execution: &crate::Execution,
        ) -> Result<(), Self::Error>
        where
            R: crate::MatrixRead<F> + ?Sized,
            O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
        {
            crate::matmat::$helper(self, rhs, centers, scales, out, execution)
        }
    };
}
pub(crate) use configured_batched;

impl<M: MatMatInto<F>, F: Scalar, S: AsRef<[F]>> MatMatInto<F>
    for LazyMatrix<M, crate::ColumnNormalizationParams<F, S>>
{
    crate::matmat::configured_batched!(
        matmat_into,
        matmat_with_execution,
        matmat_normalized_with_execution,
        normalized
    );
    fn matmat_with_execution<R, O>(
        &self,
        rhs: &R,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        R: crate::MatrixRead<F> + ?Sized,
        O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
    {
        self.data().matmat_normalized_with_execution(
            rhs,
            self.normalization().centers(),
            self.normalization().scales(),
            out,
            execution,
        )
    }
}
impl<M: MatTransposeMatInto<F>, F: Scalar, S: AsRef<[F]>> MatTransposeMatInto<F>
    for LazyMatrix<M, crate::ColumnNormalizationParams<F, S>>
{
    crate::matmat::configured_batched!(
        mat_transpose_mat_into,
        mat_transpose_mat_with_execution,
        mat_transpose_mat_normalized_with_execution,
        transpose_normalized
    );
    fn mat_transpose_mat_with_execution<R, O>(
        &self,
        rhs: &R,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        R: crate::MatrixRead<F> + ?Sized,
        O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
    {
        self.data().mat_transpose_mat_normalized_with_execution(
            rhs,
            self.normalization().centers(),
            self.normalization().scales(),
            out,
            execution,
        )
    }
}

struct RowOffset<M> {
    data: M,
    offset: usize,
    rows: usize,
}
impl<M: MatrixShape> MatrixShape for RowOffset<M> {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.data.ncols()
    }
}
impl<M: MatrixRead<F>, F: Scalar> MatrixRead<F> for RowOffset<M> {
    fn get(&self, row: usize, column: usize) -> F {
        self.data.get(row + self.offset, column)
    }
}
impl<M: MatrixWrite<F>, F: Scalar> MatrixWrite<F> for RowOffset<M> {
    fn set(&mut self, row: usize, column: usize, value: F) {
        self.data.set(row + self.offset, column, value);
    }
}

impl<M: MatMatInto<F>, F: Scalar> MatMatInto<F> for WithIntercept<M, F> {
    crate::matmat::configured_batched!(
        matmat_into,
        matmat_with_execution,
        matmat_normalized_with_execution,
        normalized
    );
    fn matmat_with_execution<R, O>(
        &self,
        rhs: &R,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        R: crate::MatrixRead<F> + ?Sized,
        O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
    {
        validate(self, rhs, out, false);
        if rhs.ncols() == 0 || out.nrows() == 0 {
            return Ok(());
        }
        let predictors = RowOffset {
            data: rhs,
            offset: 1,
            rows: self.as_inner().ncols(),
        };
        if predictors.rows == 0 {
            zero(out);
        } else {
            self.as_inner()
                .matmat_with_execution(&predictors, out, execution)?;
        }
        for k in 0..out.ncols() {
            let intercept = rhs.get(0, k);
            for i in 0..out.nrows() {
                out.set(i, k, out.get(i, k) + intercept);
            }
        }
        Ok(())
    }
}
impl<M: MatTransposeMatInto<F>, F: Scalar> MatTransposeMatInto<F> for WithIntercept<M, F> {
    crate::matmat::configured_batched!(
        mat_transpose_mat_into,
        mat_transpose_mat_with_execution,
        mat_transpose_mat_normalized_with_execution,
        transpose_normalized
    );
    fn mat_transpose_mat_with_execution<R, O>(
        &self,
        rhs: &R,
        out: &mut O,
        execution: &crate::Execution,
    ) -> Result<(), Self::Error>
    where
        R: crate::MatrixRead<F> + ?Sized,
        O: crate::MatrixRead<F> + crate::MatrixWrite<F> + ?Sized,
    {
        validate(self, rhs, out, true);
        if rhs.ncols() == 0 {
            return Ok(());
        }
        let mut predictors = RowOffset {
            data: &mut *out,
            offset: 1,
            rows: self.as_inner().ncols(),
        };
        if predictors.rows != 0 {
            self.as_inner()
                .mat_transpose_mat_with_execution(rhs, &mut predictors, execution)?;
        }
        for k in 0..out.ncols() {
            out.set(0, k, (0..rhs.nrows()).map(|i| rhs.get(i, k)).sum());
        }
        Ok(())
    }
}
