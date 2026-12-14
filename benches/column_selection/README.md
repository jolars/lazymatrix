# Borrowed CSC column selections

`LazyMatrix::select_columns` borrows the parent and the index slice. The
selection retains the parent's fitted parameters and maps each local column
to its supplied source index. Repeated indices occupy separate local
positions. The selected operator keeps every row.

## CSC kernels

The [kernel benchmark](../column_selection.rs) uses an 8,192 × 256 sprs CSC
design with 2.5% nominal density and SD scaling. The baseline uses one
`scaled_add_to` call per column for forward products and caches the input
sum for `dot_with_sum` in transpose products. The selection validates
the indices in each timed call. Both paths reuse their output buffers
and agree within `1e-10`. Constructing the selection and running both
products together adds zero peak live bytes on this fixture.

Times are medians in microseconds with interquartile ranges from 30 Criterion
samples. Rust 1.98.1 and sprs 0.11.6 ran on logical CPU 10 of an AMD Ryzen 7
8700G. [Raw samples](kernel_samples.csv)

| Selection | Product | Per-column calls (µs) | Borrowed selection (µs) |
| --- | --- | ---: | ---: |
| 4 centered | Forward | 4.044 [4.042, 4.045] | 2.750 [2.748, 2.751] |
| 4 centered | Transpose | 5.335 [5.334, 5.338] | 3.050 [3.048, 3.052] |
| 64 centered | Forward | 59.124 [59.096, 59.169] | 14.704 [14.699, 14.714] |
| 64 centered | Transpose | 13.671 [13.667, 13.675] | 15.210 [15.207, 15.219] |
| 64 with zero background | Forward | 7.289 [7.277, 7.302] | 13.125 [13.120, 13.128] |
| 64 with zero background | Transpose | 13.677 [13.670, 13.683] | 15.154 [15.146, 15.166] |

Combining the centering offset saves repeated passes over the forward output.
The zero-background baseline already visits only stored values. The selection
checks the sparse row order and evaluates scaling before multiplying, allowing
fallback for duplicates and exceptional arithmetic.

## Complete Shrinkage fits

The [benchmark patch](shrinkage-benchmark.patch) uses Shrinkage's sparse
screening fixture at 1,024 × 128 with mean centering. The
[consumer patch](shrinkage-selection.patch) connects the selection to
Shrinkage's existing full-size solver buffers through indexed vector views.
It gathers inputs and scatters outputs through indexed access without
allocating compact copies. Timings cover preprocessing, screening, all
iterations, and final diagnostics.

Both builds used Shrinkage `fc296d5e20534328f3c9d9d1a3da964fc8a0d9e4`,
Rust 1.100.1, and faer 0.24.4 on the same logical CPU. The baseline used
LazyMatrix `181ea70cff7e7673bd19ca704790cbeaebf7a453`. The two builds
ran in baseline, selection, selection, baseline order. Each table cell
reports two medians in milliseconds, each over five complete fits.

| Loss | Penalty | Solver | Baseline (ms) | Selection (ms) |
| --- | --- | --- | ---: | ---: |
| Gaussian | Clustered lasso | Proximal gradient | 2.456, 2.472 | 2.459, 2.442 |
| Gaussian | Clustered lasso | Hybrid | 1.215, 1.223 | 1.222, 1.220 |
| Gaussian | Chain fused lasso | Proximal gradient | 2.899, 2.908 | 2.896, 2.886 |
| Gaussian | Chain fused lasso | Hybrid | 1.433, 1.436 | 1.442, 1.442 |
| Gaussian | SLOPE | Proximal gradient | 2.309, 2.291 | 2.302, 2.277 |
| Gaussian | SLOPE | Hybrid | 1.138, 1.137 | 1.143, 1.156 |
| Binomial | Clustered lasso | Proximal gradient | 80.927, 80.716 | 81.441, 81.529 |
| Binomial | Clustered lasso | Hybrid | 3.645, 3.554 | 3.565, 3.560 |
| Binomial | Chain fused lasso | Proximal gradient | 30.731, 30.748 | 30.648, 30.593 |
| Binomial | Chain fused lasso | Hybrid | 3.808, 3.808 | 3.946, 3.854 |
| Binomial | SLOPE | Proximal gradient | 273.012, 273.192 | 273.003, 273.723 |
| Binomial | SLOPE | Hybrid | 2.834, 2.846 | 2.852, 2.858 |

Median complete-fit times changed by −1.0% to +2.4%. Both builds produced
the same reported objectives, iteration counts, final active dimensions of
three or four columns, and allocation counts. A dense reference recomputed
the objective and full proximal-gradient mapping for each benchmark case.
The mapping met the `1e-7` tolerance with the benchmark's rounding slack.
[Fit results and allocation measurements](screening.csv)

## Reproduce

Run the CSC kernel benchmark from LazyMatrix.

```sh
devenv shell -- taskset -c 10 cargo bench --locked --features sprs_v0_11 \
  --bench column_selection -- --warm-up-time 0.6 --measurement-time 1 \
  --sample-size 30 --noplot
```

Use Shrinkage's Rust 1.100.1 toolchain for the complete-fit comparison.

```sh
matrix=$PWD
scratch=$(mktemp -d)
mkdir "$scratch/lazymatrix-base" "$scratch/base" "$scratch/selected"
git archive 181ea70cff7e7673bd19ca704790cbeaebf7a453 \
  | tar -xf - -C "$scratch/lazymatrix-base"
for build in base selected; do
  git -C ../shrinkage archive fc296d5e20534328f3c9d9d1a3da964fc8a0d9e4 \
    | tar -xf - -C "$scratch/$build"
  git -C "$scratch/$build" apply "$matrix/benches/column_selection/shrinkage-benchmark.patch"
done
git -C "$scratch/selected" apply "$matrix/benches/column_selection/shrinkage-selection.patch"
for run in base1 selected1 selected2 base2; do
  build=${run%?}
  upstream=$matrix
  if [ "$build" = base ]; then upstream=$scratch/lazymatrix-base; fi
  (
    cd "$scratch/$build"
    CARGO_TARGET_DIR="$scratch/$build/target" taskset -c 10 cargo bench \
      --bench screening --features faer_v0_24 \
      --config "patch.crates-io.lazymatrix.path='$upstream'" > "$scratch/$run.csv"
  )
done
```

## Indexed weighted Gram

The assembly benchmark selects 8, 32, or 96 columns from a 4,096 × 128 design.
It uses column-major ndarray and canonical sprs CSC at 1% density, with signed
row weights and explicit centers and scales. The panel path reuses its
workspace. The packed path fills two reusable dense buffers with the normalized
columns and their weighted counterparts, then multiplies them with ndarray.
The benchmark includes packing and excludes factorization. Both paths are
checked against one another before timing.

These are Criterion point estimates in milliseconds per assembly, with 20
samples per case on one Ryzen 9 7900 hardware thread (CPU 10). The release
build uses Rust 1.98.1, ndarray 0.17.2, and sprs 0.11.4.

| Storage | Selected columns | Panels (ms) | Pack and multiply (ms) |
| ------- | ---------------: | ----------: | ---------------------: |
| Dense   |                8 |       0.119 |                  0.073 |
| Dense   |               32 |       0.636 |                  0.384 |
| Dense   |               96 |       4.253 |                  1.881 |
| CSC     |                8 |       0.138 |                  0.042 |
| CSC     |               32 |       0.749 |                  0.260 |
| CSC     |               96 |       5.336 |                  1.499 |

Packing is faster on these fixtures. At 96 columns, the two explicit buffers
use 6 MiB beyond the Gram output. The panel workspace holds 24 KiB for
`f64`, with a small additional buffer for coalescing stored entries within
the current row range. Panel loads can rescan strided or sparse columns.

The [SLOPE example](../../examples/slope_primitives.rs) forms a reduced dual
Newton system from the selected Gram and a fixed face of the sorted L1
proximal map. The two signed groups reduce the solve from three selected
coordinates to two group coordinates. The example uses forward and transpose
products to apply the groups and checks the resulting direction against the
original Newton equation for both dense and CSC inputs.

```sh
devenv shell -- taskset -c 10 cargo bench --locked --bench weighted_gram \
  --features ndarray,sprs -- indexed_weighted_gram \
  --sample-size 20 --warm-up-time 0.25 --measurement-time 0.7
```
