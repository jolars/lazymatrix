# SIMD in Shrinkage and clustlasso-cd

On the Ryzen 7 8700G, automatic SIMD improved Shrinkage's column-major
lasso paths and clustlasso-cd's dense squared norms. The largest change in
cross-validation came from the layout of the training folds.

## Automatic versus portable

Median paired speedups across three shapes are shown below. Values above
one favor `Simd::Auto`. Small differences around one varied between blocks.

| Consumer and workload | One worker | Four workers |
| --- | ---: | ---: |
| Shrinkage, column-major fit | 1.08× | 1.09× |
| Shrinkage, column-major path | 1.14× | 1.14× |
| Shrinkage, column-major CV | 1.00× | 1.01× |
| Shrinkage, row-major fit | 1.00× | 0.98× |
| Shrinkage, row-major path | 1.00× | 1.03× |
| Shrinkage, row-major CV | 1.00× | 1.00× |
| clustlasso-cd, dense squared norms | 1.43× | 1.30× |
| clustlasso-cd, dense normalization | 1.00× | 1.00× |
| clustlasso-cd, dense forward product | 1.00× | 1.00× |
| clustlasso-cd, dense transpose product | 1.00× | 0.99× |
| clustlasso-cd, CSC operations | 1.00× | 1.00× |

Each of the four CSC operations rounded to 1.00×. The serial column-major
path on the 536 × 1,024 design took 13.60 ms with automatic dispatch and
16.73 ms with portable dispatch. The median paired speedup was 1.23×
(interquartile range 1.228–1.233×). At 4,096 × 128 it was 1.05×.
The policy comparison includes solver scheduling variability. It does
not isolate individual reductions or updates.

One four-worker row-major fit at 536 × 1,024 measured 0.91× in the sweep.
A [40-pair repeat](recheck.csv) restricted to this case measured 0.998×
(interquartile range 0.988–1.017×). The slowdown did not reproduce.

All checked fits converged. The maximum reported KKT violation was
9.97 × 10⁻⁸ or less. The largest scaled difference against the portable
reference was 5.57 × 10⁻⁷ or less. The selected penalty index agreed in
every CV comparison. All checked clustlasso-cd outputs agreed exactly.

## Shrinkage fold layout

Shrinkage's ndarray row selection allocates each fold through
`MatrixOwned::zeros`, which defaults to row-major storage even for a
column-major source. Coordinate descent repeatedly scans columns. The
diagnostic changes that allocation in a disposable copy to compare row-major
and column-major folds with the same column-major input and automatic SIMD.
It leaves the row selection loop and the full-data refit unchanged.

| Shape | Workers | Row-major folds | Column-major folds | Paired speedup |
| --- | ---: | ---: | ---: | ---: |
| 512 × 128 | 1 | 50.48 ms | 11.35 ms | 4.46× |
| 536 × 1,024 | 1 | 1,832.39 ms | 74.15 ms | 24.73× |
| 4,096 × 128 | 1 | 287.69 ms | 63.06 ms | 4.56× |
| 512 × 128 | 4 | 16.66 ms | 5.40 ms | 3.10× |
| 536 × 1,024 | 4 | 501.98 ms | 29.01 ms | 17.28× |
| 4,096 × 128 | 4 | 115.04 ms | 26.70 ms | 4.30× |

The wide serial case had an interquartile range of 24.67–24.83×. Changing
layout preserved all selected indices and kept the maximum scaled difference
below 9 × 10⁻¹⁰. The layout can affect rounding and sweep counts. For example,
the wide serial CV run used 2,536 sweeps with column-major folds and 2,557
with row-major folds. The result supports testing column-major fold allocation
in Shrinkage's ndarray adapter. Other consumers may prefer other layouts.

## Workloads

The benchmark uses LazyMatrix `50bb966`, Shrinkage `e227fa3`, and
clustlasso-cd `eeae179`. It covers three f64 designs with 512 × 128,
536 × 1,024, and 4,096 × 128 entries. All cases use ChaCha8 with seed 824.

### Shrinkage

The [harness](probe.rs) generates correlated columns with nonzero means and a
response with 12 active features. Each row-major design contains the same
values as its column-major counterpart. Gaussian lasso coordinate descent
fits an intercept and standardizes the predictors with Gram precomputation
disabled. Each timed call fits its own preprocessing.

The 24 strengths run from the full-data maximum penalty to 0.003 times
that maximum on a logarithmic grid. The single fit uses the 13th strength.
The grid and the four-fold assignment (seed 17) are prepared outside the
timer. Cross-validation includes every training path, scoring, selection,
and a full-data refit path.

The one-worker run uses the serial APIs. With four workers, the path uses
Shrinkage's interval scheduler, and cross-validation runs folds in parallel.
The single-fit API is the same in both runs. A worker count sets the available
parallelism. It does not imply that every operation uses all workers.

Every checked fit must converge with reported KKT violation at most
1.01 × 10⁻⁷ for a requested tolerance of 10⁻⁷. The harness compares every
coefficient, intercept, and objective, including all training and refit paths.
It also compares individual and mean held-out losses and requires the same
selected index. Parallel path schedules can differ in their working sets and
sweep counts.

### clustlasso-cd

The [adapter benchmark](clust.rs) calls the consumer's Rust implementations
of `NormalizedDesign` through the end of its parameter-fitting helper.
It excludes the separate solver export. Dense input uses a column-major
ndarray converted eagerly. Sparse input uses canonical CSC with approximately
5% nonzeros and lazy centering and scaling.

Construction includes copying Python array buffers, validation, fitting,
and building the operator. Subsequent timings reuse a design built under
`Portable` and measure all column squared norms, forward products, or
transpose products. Products include cloning the input vector, attaching to
Python and the adapter's detached native work. They exclude Python call
dispatch and return conversion. The benchmark enables LazyMatrix's parallel
feature for both consumers. The clustlasso-cd manifest alone does not enable
it. These measurements cover the adapter, not complete clustered-lasso fits.

The harness compares centers, scales, norms and product outputs. It checks
the adjoint identity and verifies that all standardized columns have squared
norm equal to the row count within a relative tolerance of 10⁻⁸.

## Measurement

A Ryzen 7 8700G ran generic x86-64 release builds with Rust 1.100.1,
Python 3.14.10, ndarray 0.17.2, sprs 0.11.6, and Rayon 1.12.0. CPU affinity
was restricted to logical CPUs 8–11. The [setup script](prepare.sh) exposes
a benchmark-only setter for LazyMatrix's existing thread-local SIMD scope
in a disposable copy. The harness sets and checks the policy on every
worker of the same pool before timing. This covers matrices created inside
consumers, including fold copies. It leaves compiler vectorization and
other libraries' own SIMD choices unchanged.

Each case warms both variants, then doubles the repetition count on the
reference until the batch takes at least 4 ms or reaches 4,096 calls. Both
variants run the same number of calls. The timer starts inside the pool and
excludes policy setup and validation. The last result of each batch is
checked against the warm reference. The maximum scaled difference is
`abs(actual - reference) / (1 + abs(reference))`, limited to 10⁻⁶ for
Shrinkage and 10⁻¹⁰ for clustlasso-cd.

The [policy timings](policy.csv) contain eight paired blocks per case with
alternating order. Each case uses the median paired ratio of portable to
automatic nanoseconds per call. The [fold experiment](folds.csv) uses four
paired blocks with automatic dispatch throughout and reports row-major
time divided by column-major time. The [summary script](summarize.py)
reports median times, median paired ratios, and interquartile ranges of
those ratios. Results across shapes use the median of case medians.

## Reproduction

Use Linux with a Python development installation for PyO3. The script
expects sibling checkouts at `../shrinkage` and `~/research/clustlasso-cd`.
Set `SHRINKAGE` and `CLUSTLASSO` to override those paths. Run from the
LazyMatrix root and adjust CPU affinity for the host.

```sh
work=$(mktemp -d)
bash benches/consumer_simd/prepare.sh "$work/policy"
bash benches/consumer_simd/prepare.sh "$work/folds" folds
for mode in policy folds; do
  cargo build --release --locked --manifest-path "$work/$mode/Cargo.toml"
done
taskset -c 8-11 "$work/policy/target/release/consumer-simd" > "$work/policy.csv"
BLOCKS=4 taskset -c 8-11 "$work/folds/target/release/consumer-simd" > "$work/folds.csv"
python3 benches/consumer_simd/summarize.py "$work/policy.csv" "$work/folds.csv"
```

For the focused repeat, prepare a separate policy build. At the start of
`Bench::measure`, return early unless `case == "shrinkage,row,536,1024,fit"`
and `self.threads == 4`. Rebuild and run with `BLOCKS=40`.
