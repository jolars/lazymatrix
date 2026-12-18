# Weighted Gram benchmarks

Run the native ndarray and checked sprs CSC comparison with:

```sh
cargo bench --locked --bench weighted_gram --features ndarray,sprs
```

Include dense faer Gram, intercept, and weighted-column-sum cases with:

```sh
cargo bench --locked --bench weighted_gram --features ndarray,sprs,faer
```

Run the same cases with ndarray's BLAS kernels and one OpenBLAS thread with:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash scripts/bench-weighted-gram-blas.sh
```

The BLAS script uses `OPENBLAS_LP64_LIB`, supplied by the project's devenv,
and a separate target directory. It enables the public `ndarray-blas` feature.
Linked BLAS correctness checks run separately with `task test:blas`. The
benchmark commands accept Criterion filters and timing options after `--` for
Cargo or directly after the script name.

The fixtures contain 2,000 rows and 32 predictors or 10,000 rows and 128
predictors, with densities of 0.1%, 1%, 10%, and 100%. Values come from a seeded
`ChaCha8Rng`. Weights are positive and vary by row. Each case runs with and
without mean centering, without scaling. Matrix construction and center
computation take place outside the timed loops. Set both thread variables:
OpenBLAS builds that use OpenMP follow `OMP_NUM_THREADS`.

Each case measures ten operations:

- `dense`: the bounded-panel ndarray Gram kernel, including scratch allocation.
- `csc`: the sparse Gram kernel, including scratch allocation.
- `dense_column_sums`: directly centered ndarray column sums, with reusable output.
- `dense_operators` and `csc_operators`: assembly through repeated lazy forward
  and transpose products, with reusable vectors and output.
- `gemm_prepared`: dense matrix multiplication after materializing normalized
  and weighted matrices outside the timed loop.
- `gemm_with_preparation`: materialization, weighting, and dense multiplication
  inside the timed loop.
- `dense_intercept` and `csc_intercept`: the same predictors wrapped in
  `WithIntercept`, including stable weighted-column sums and coefficient scratch.
- `gemm_intercept`: a prepared dense `[1, X_tilde]` baseline, with preparation
  outside the timed loop.

Enabling a faer version adds `faer_dense`, `faer_dense_intercept`, and
`faer_column_sums`. These use the same values, weights, and centers in faer's
column-major storage, with reusable faer output. The Gram kernels call native
faer multiplication with `Par::Seq`, including when `parallel` is enabled.
Construction and conversion stay outside the timed loops. Version features
select the benchmark helper's newest enabled release.

All operations reuse their coefficient-space matrix or vector output. The
prepared GEMM baselines expose the multiplication cost separately from the cost
of storing and preparing two full design matrices. These matrices are benchmark
baselines, not workspace used by the Gram kernels.

For `f64`, each dense kernel's explicit panels and coefficient block occupy at
most 136 KiB, plus the multiplication library's workspace. Both use panels of
at most 256 rows and 32 columns. Nonfinite normalized or weighted entries use
direct accumulation to preserve IEEE arithmetic. Dense weighted-column sums
use constant scratch space and center each entry before weighting. Centered CSC
uses 24 KiB of panels for sufficiently populated, canonical inputs with at least
16 predictors. Below 2% density, centered canonical columns can use a
subtraction-free disjoint range-sum table. It answers implicit-zero weight
ranges in O(1) time after O(n log n) preparation, with table storage capped at
64 MiB. Larger inputs use the O(n) weight-sum tree. The sparse-pair path can
also cache normalized stored values, bounded to sparse input. Both paths need
O(p) column bookkeeping.
Uncentered CSC does not allocate the tree. Sparse fallback evaluation can
add two working columns for unsorted or duplicate indices and nonfinite
arithmetic. Every method needs the O(p²) output.

Intercept wrappers retain O(p) cross terms. Their CSC weighted-sum pass uses
a separate O(nrows) weight-sum tree when centered, or one working column for
noncanonical or nonfinite inputs. Predictor Gram and cross-term workspaces run
sequentially.

## Local measurements

Measured on September 23, 2026, with Rust 1.89.0 on an AMD Ryzen 9 7900.
The benchmark process was pinned to CPU 10. The BLAS build used OpenBLAS
0.3.33 with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and
`OMP_DYNAMIC=FALSE`. Criterion used 10 samples, a 0.2-second warmup, and a
requested 0.5-second measurement window per case.

These tables show point estimates in milliseconds for 10,000 rows, 128
predictors, and mean centering. Full-matrix materialization is included only in
the last column; Gram kernel timings always include their internal preparation.

ndarray's default multiplication kernels:

| Density | Dense Gram | Dense operators | CSC Gram | CSC operators | GEMM prepared | GEMM + preparation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 12.8 | 233 | 5.23 | 2.22 | 5.39 | 13.4 |
| 1% | 11.5 | 234 | 16.4 | 3.59 | 5.45 | 13.0 |
| 10% | 11.5 | 235 | 17.5 | 23.0 | 5.58 | 18.2 |
| 100% | 12.0 | 239 | 23.7 | 173 | 5.40 | 13.3 |

OpenBLAS:

| Density | Dense Gram | Dense operators | CSC Gram | CSC operators | GEMM prepared | GEMM + preparation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 11.4 | 31.4 | 5.39 | 1.74 | 5.08 | 12.9 |
| 1% | 11.6 | 29.1 | 17.2 | 3.10 | 5.28 | 13.3 |
| 10% | 11.7 | 30.1 | 18.7 | 20.0 | 5.09 | 13.3 |
| 100% | 11.5 | 29.6 | 22.0 | 167 | 5.01 | 12.7 |

The CSC Gram kernel does not call BLAS. Its advantage at higher densities comes
from accumulating coefficient blocks directly. The measurements above predate
the sparse-pair optimization below. Repeated operators apply centering through
raw-product corrections and can lose small variations around large offsets.

## Sparse-pair optimization

Measured on October 6, 2026, on the same Ryzen 9 7900, pinned to CPU 10,
with 10 Criterion samples per case. These are the centered 10,000 by 128 CSC
cases with ndarray's default multiplication kernels. The original code and the
range-sum implementation were built from the same worktree and measured with
the same benchmark command.

| Density | Original CSC Gram | Range-sum CSC Gram |
| --- | ---: | ---: |
| 0.1% | 10.37 ms | 2.08 ms |
| 1% | 31.84 ms | 19.28 ms |

The range-sum table adds weights without subtracting a large prefix. Stored
values are normalized before pair accumulation, and noncanonical columns or
unsafe arithmetic still use the two-column fallback. The 10% and 100% cases
continue to use bounded panels.

A final pinned run with the optimized code measured these cases, in
milliseconds:

| Shape | Density | CSC Gram | CSC operators |
| --- | ---: | ---: | ---: |
| 2,000 by 32 | 0.1% | 0.062 | 0.134 |
| 2,000 by 32 | 1% | 0.243 | 0.149 |
| 10,000 by 128 | 0.1% | 1.98 | 3.05 |
| 10,000 by 128 | 1% | 17.22 | 6.18 |

The Gram kernel now wins at 0.1% in both fixtures. At 1%, repeated operators
remain faster, although their centering correction has the numerical limitation
described above.

## Dense faer comparison

Measured on October 26, 2026, with Rust 1.98.1 on the same Ryzen 9 7900,
pinned to CPU 10. These cases use faer 0.24.4 and ndarray 0.17.2 without BLAS
or the `parallel` feature. Criterion used 10 samples, a 0.2-second warmup, and
a requested 0.5-second measurement window. The fixture has 10,000 rows, 128
predictors, 100% density, positive weights, and no scaling.

Times are Criterion point estimates in milliseconds. Gram timings include
scratch allocation and panel preparation. Column sums reuse their output
vectors. ndarray uses row-major input, and faer uses column-major input.

| Centering | ndarray Gram | faer Gram | ndarray intercept | faer intercept | ndarray column sums | faer column sums |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 10.01 | 5.45 | 13.24 | 7.13 | 2.30 | 1.63 |
| Mean | 10.69 | 7.10 | 13.52 | 9.14 | 2.57 | 2.02 |

Both dense kernels use directly centered panels with bounded workspace.
The intercept cases include the separate stable weighted-column-sum pass.

## Parallel indexed, rectangular, and native Gram products

Run the parallel cases on eight physical cores with:

```sh
taskset -c 4-11 cargo bench --locked --bench weighted_gram \
  --features parallel,ndarray,sprs,nalgebra,faer -- '^parallel_gram/' --noplot
```

These `f64` runs used Rust 1.98.1 and a Ryzen 9 7900 (CPUs 4–11), with
ndarray 0.17.2, sprs 0.11.6, nalgebra 0.35.0, nalgebra-sparse 0.12.0, and
faer 0.24.4. BLAS was disabled. The dense designs have an offset of
`1e12`. The sparse designs store about 2% of their cells. The operators use
signed row weights, fitted centers, and scales of 1.25. Cases reuse their
coefficient output, and timings include preparing the packed panels.

The table reports median milliseconds with 95% bootstrap confidence
intervals. Each estimate uses 12 Criterion samples after an 80 ms warmup,
with a target measurement time of 250 ms. The nominal shape is
4,096 × 160. Indexed cases select 160 columns from a parent with four extra
rows and columns. Rectangles use the nominal shape. Native cases and
their corresponding baselines use the full 4,100 × 164 parent.

| Operation | Baseline serial | New serial | 4 workers | 8 workers |
| --- | ---: | ---: | ---: | ---: |
| Indexed ndarray | 12.284 [12.133–12.432] | 11.000 [10.993–11.037] | 3.461 [3.434–3.534] | 2.369 [2.348–2.407] |
| Indexed CSC | 17.954 [17.927–18.037] | 17.544 [17.514–17.580] | 5.324 [5.214–5.402] | 3.565 [3.453–3.593] |
| Dense rectangle | 12.547 [12.452–12.772] | 12.019 [12.011–12.030] | 3.380 [3.366–3.449] | 2.084 [1.834–2.289] |
| CSC rectangle | 16.751 [16.533–16.891] | 16.168 [16.127–16.290] | 4.842 [4.806–4.895] | 3.340 [3.000–3.753] |
| CSR rectangle | 13.673 [13.596–13.798] | 13.284 [13.248–13.312] | 3.811 [3.768–4.102] | 3.193 [3.143–3.221] |
| Nalgebra dense | 13.098 [13.074–13.130] | 6.643 [6.621–6.716] | 2.602 [2.554–2.654] | 1.989 [1.868–2.282] |
| Nalgebra CSR | 15.247 [15.219–15.343] | 13.853 [13.843–13.858] | 6.088 [6.035–6.280] | 3.771 [3.719–3.832] |
| Faer CSR | 14.938 [14.907–14.965] | 13.458 [13.408–13.482] | 6.013 [6.003–6.030] | 3.745 [3.699–3.815] |

At 512 × 65, close to the work cutoff, four workers reduced median times
from 234–381 µs to 128–224 µs across these cases, with speedups ranging from
1.65× to 2.68×. The 384 × 31 indexed and rectangular cases stayed serial.

The baseline is `4c1d480`. The native cases use the previous whole-design
rectangular implementation as their baseline because it already computed
the same product. The nalgebra dense kernel packs directly centered
256-by-32 panels for GEMM. The faer and nalgebra CSR kernels share the
borrowed-row kernel used by sprs. They retain CSR storage and account for
implicit zeros.

The measurements used a cutoff of 2 million estimated terms, using
`nrows × ncols²`, more than one output tile, and at least two Rayon workers.
See the [dispatch audit](parallel_dispatch.md) for the current cutoff.
Indexed and rectangular paths use about 24 KiB of `f64` tile buffers
per worker. Native dense nalgebra uses up to 136 KiB of tile buffers per
worker, and the CSR kernel uses an 8 KiB tile accumulator plus two fixed-size
row buffers. The parallel scheduler shares one packed weight vector. It
keeps the original accumulation order within each output entry of the
indexed, rectangular, and CSR kernels.

`ColumnSelection::weighted_gram_with_workspace` uses its supplied workspace
on the calling thread. The usual `WeightedGramInto` entry points use automatic
execution. Rectangular kernels can read panels in parallel from in-memory
backends. The default rectangular kernel reads storage on the calling thread.

## Weighted Gram panel SIMD

The shared indexed and rectangular kernel updates each coefficient block four
input rows at a time. SIMD lanes span output columns, so each coefficient keeps
its input row order and evaluates `(left * weight) * right` with separate
multiplications and additions. The panels hold directly normalized entries,
including sparse background values. The kernel adds one 32-entry weight buffer
to the existing workspace, which remains bounded per worker.

Measurements used Rust 1.100.1 on an AMD Ryzen 7 8700G, pinned to CPU 10. The
baseline was `e77e324` with the same benchmark fixtures. Indexed cases use 4,096
rows, signed weights, and column-specific centers and scales. Criterion used 12
samples, a 100 ms warmup, and a requested 250 ms measurement window. The
rectangular and native nalgebra cases used an 80 ms warmup.

```sh
taskset -c 10 cargo bench --locked --bench weighted_gram \
  --features ndarray,sprs,parallel,nalgebra,faer -- \
  '^(indexed_weighted_gram|parallel_gram/(indexed_dense|rectangle_dense|nalgebra_dense)/.*/serial)' \
  --noplot --warm-up-time 0.1 --measurement-time 0.25 --sample-size 12
```

Times are Criterion point estimates in milliseconds for the generic compilation
target. The portable four-row build disables the AVX2 dispatch in the shared
kernel. The nalgebra comparison uses its native GEMM path on the full parent
matrix (4,100 × 164).

| Case | Original | Portable four-row | With AVX2 dispatch |
| ----------------------------------- | -------: | ----------------: | -----------------: |
| Indexed dense, 8 columns, `f64` | 0.081 | 0.066 | 0.068 |
| Indexed dense, 96 columns, `f64` | 3.73 | 3.14 | 2.45 |
| Indexed dense, 96 columns, `f32` | 2.90 | 2.54 | 2.31 |
| Indexed CSC, 96 columns, `f64` | 4.90 | 4.32 | 3.66 |
| Dense rectangle, 4,096 × 160, `f64` | 12.26 | 8.65 | 6.70 |

Native nalgebra took 6.94 ms. For the 96-column indexed fixture, packing the
entire selection and multiplying with ndarray took 1.89 ms for dense `f64` and
1.56 ms for dense `f32`. That comparison includes preparing the two full-size
buffers.

With `RUSTFLAGS="-C target-cpu=native"`, the 96-column dense `f64` case improved
from 3.10 to 2.65 ms. The same `f32` case took 2.37 ms originally and 2.80 ms
with four-row grouping. Compiling for AVX-512 selects the single-row loop for
`f32`, which took 2.36 ms.

## Complete Shrinkage fit

The [consumer fixture](weighted_gram/shrinkage.rs) fits a Gaussian clustered
lasso at Shrinkage `70cdd62`, using its native Gram opt-in, a 4,096 × 160
column-major design, and a stopping tolerance of `1e-8`. Build the fixture as
the main program in two isolated Cargo crates with dependencies on that
Shrinkage checkout (feature `ndarray_v0_17`), ndarray 0.17.2, rand 0.10.5, and
rand_chacha 0.10.0. Use a `[patch.crates-io]` entry for `lazymatrix` pointing
to snapshots of `e77e324` and `60bf2e6`, respectively.

Both release builds used Rust 1.100.1 and CPU 11 on the Ryzen 7 8700G. Four
processes per build ran one warmup and five timed fits each. The order alternated
between baseline first and candidate first. Baseline median time was 26.92 ms
(range 26.54–27.75 ms), and candidate median time was 26.83 ms (range
26.74–27.41 ms). Both builds produced the same coefficient fingerprint and
objective, converged in 10 iterations and eight coordinate sweeps, and reported
a stopping value of `3.55e-15`.

The timing difference is within run-to-run variation. Shrinkage's native
full-design path calls ndarray's weighted Gram kernel, which uses GEMM.
Its restricted Gram path uses its own column pair loop. The indexed and
rectangular panels measured above would require a change in the consumer's
Gram assembly to affect these fits.
