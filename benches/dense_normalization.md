# Dense normalization fitting and eager conversion

The [benchmark](dense_normalization.rs) uses row-major and column-major ndarray
storage in both scalar types. The two shapes are 256 × 64 and 8,192 × 256.
Fitting times include constructing the lazy operator. Eager times reuse a
same-layout output buffer and fitted parameters. The chain fits row
standardization followed by column standardization. The other fitting cases
cover means, standard deviations, centered L1 and L2 norms, and range scaling.

```sh
taskset -c 10 cargo bench --locked --bench dense_normalization --features ndarray
```

Add `RUSTFLAGS="-C target-cpu=native"` to compare with a host-specific build.
Use `-- 'row/8192x256/(fit_mean|fit_sd|eager_rows|eager_chain)$'` to focus the
comparison. These are serial runs with Rust 1.100.1, ndarray 0.17.2, and an
AMD Ryzen 7 8700G.

## CPU profiles

Build with `CARGO_PROFILE_RELEASE_DEBUG=1`, `CARGO_PROFILE_RELEASE_STRIP=none`,
and `RUSTFLAGS="-Cforce-frame-pointers=yes"` in a separate target directory.
Use the executable printed by `cargo bench --no-run` as `$bench` below.

```sh
perf record -e cpu-cycles:u --user-callchains --call-graph fp -F 499 \
  -o fit-sd.data -- taskset -c 10 "$bench" --bench \
  '^dense_norm/f64/row/8192x256/fit_sd$' --profile-time 3 --noplot
perf report --stdio --no-children -n -i fit-sd.data
```

At baseline `60bf2e6`, the two largest frames in row-major `f64` column
standardization were column means (61% of sampled cycles) and centered sums
of squares (29%). Both scanned strided columns. Fitting the ordered chain
spent 91% of sampled cycles in traversal of its logical intermediate.
Row and chain eager conversion of row-major ndarray inputs also traversed
columns, forcing strided reads and writes even when both arrays were row-major.
In contrast, column eager conversion already followed the output layout and
took about 1 ms for the large row-major `f64` case.

## Results

The row-major mean and standard deviation kernels scan contiguous rows and
accumulate across independent columns. They preserve the summation order
within each column, detect exact finite constants, and use O(ncols) scratch.
The generic x86-64 build emits packed adds, subtracts, and multiplies. Large
row-major ndarray rectangles also visit consecutive columns within each row,
which accelerates row and chain eager conversion. For rectangles under 32,768
entries, the column walk avoids a small-case eager conversion regression.

The table reports time in milliseconds at 8,192 × 256 with generic compilation.
Each range contains point estimates from two runs in baseline, candidate,
candidate, baseline order. Criterion used 12 samples per case after a 100 ms
warmup with a requested 250 ms measurement window. The absolute baseline times
varied, especially for the large strided `f32` reads.

| Phase | Type | Baseline range (ms) | Candidate range (ms) |
| --- | --- | ---: | ---: |
| Fit column means | `f32` | 1.73–3.34 | 0.31–0.31 |
| Fit column standardization | `f32` | 5.25–8.35 | 0.80–0.85 |
| Convert row-normalized matrix | `f32` | 4.75–7.21 | 1.36–1.48 |
| Convert ordered chain | `f32` | 6.34–8.30 | 4.07–4.31 |
| Fit column means | `f64` | 6.47–8.69 | 0.82–0.84 |
| Fit column standardization | `f64` | 18.92–25.01 | 2.01–2.15 |
| Convert row-normalized matrix | `f64` | 14.01–16.69 | 1.99–2.05 |
| Convert ordered chain | `f64` | 16.84–17.50 | 4.16–4.52 |

With native compilation, large row-major standardization dropped from
8.75 to 0.50 ms for `f32` and from 27.03 to 1.15 ms for `f64` in a separate
run pinned to CPU 11. The native build vectorizes the same reduction loops.

## Row fitting in column-major storage

The dense adapters now fit mean-only rows, standard deviations, and row
standardization by scanning unit-stride columns over panels of up to 1,024
rows. Each panel keeps independent sums and constant flags, followed by a
centered sum-of-squares pass when standard deviations are requested. The
accumulation loops are shared with the row-major ndarray column fitting
kernels. Parallel fitting distributes disjoint row ranges and uses the same
panel kernel in each worker. The scratch space per worker is bounded by the
panel size, in addition to the fitted parameter vectors.

Each row retains its original addition order. Exact finite constants remain
exact even when an ordinary sum of the entries would overflow. The dense
indexed and CSR fallback paths also preserve exact constant means, giving
consistent constant-row fitted parameters across storage orientations.

The [row fitting measurements](dense_normalization_rows.csv) use the same
fixture and Criterion settings as above, with additional mean-only row fits
and standard deviation fits without centering. The baseline is `6aaab2b`, and
the two builds use Rust 1.100.1, ndarray 0.17.2, generic release compilation,
and CPU 10 of the Ryzen 7 8700G. Each range contains the Criterion median
point estimates from two runs in baseline, candidate, candidate, baseline
order. The CSV also records the per-run standard deviation reported by
Criterion in bencher output.

```sh
taskset -c 10 cargo bench --locked --bench dense_normalization --features ndarray_v0_17 \
  -- 'fit_rows$|fit_row_means$|fit_row_sds$|row/8192x256/(fit_mean|fit_sd)$' \
  --noplot --output-format bencher
```

The generic x86-64 build emits packed additions, subtractions, and
multiplications in the panel kernel for both scalar types.

| Phase at 8,192 × 256 | Type | Baseline range (ms) | Candidate range (ms) |
| --- | --- | ---: | ---: |
| Fit row means | `f32` | 11.97–12.21 | 0.72–0.74 |
| Fit row standard deviations | `f32` | 22.30–23.76 | 1.05–1.17 |
| Fit row standardization | `f32` | 21.91–22.73 | 1.03–1.18 |
| Fit row means | `f64` | 12.01–12.08 | 1.84–1.90 |
| Fit row standard deviations | `f64` | 22.62–22.95 | 2.45–2.64 |
| Fit row standardization | `f64` | 22.73–22.79 | 2.43–2.44 |

At 256 × 64, column-major row fits also improved by 68–82% across the two
scalar types and three recipes. The additional constant checks in the
row-major fallback increased small mean-only fit times by approximately 7%
and small standardization times by 3–4%. Large row-major standardization
times stayed within 1% of the baseline on average. The measurements cover
ndarray, while the shared panel kernel also serves faer and nalgebra.

## Mixed-chain column fitting

An [earlier Intel Core Ultra 7 155U experiment](dense_normalization_chain_intel.csv)
compared the same baseline with a different kernel at `6e79461`. That kernel
gathered one row of up to 64 logical entries at a time. The measurements used
CPU 2, Rust 1.100.1, ndarray 0.17.2, and the same Criterion settings and run
order as the tiled experiment below. The two datasets use different processors
and cannot directly establish which kernel is faster.

Column mean and standard deviation stages in mixed chains now gather the
logical output of their fitted predecessors into a reusable 32 × 32 tile.
The tile stores neighboring columns contiguously within each row, and fitting
uses the same independent-lane reductions as the dense row and column
statistics kernels. Each column retains its original summation order. The
standard deviation pass subtracts fitted means from the logical entries
before accumulating squared deviations. Constant detection also operates
on the transformed values, including when a finite constant would overflow
its sum. Parallel fitting partitions columns and gives each worker its own
tile and accumulators. The scratch space per worker is bounded by the tile
size, in addition to the fitted parameter vectors.

The [mixed-chain measurements](dense_normalization_chains.csv) compare the
complete row-standardization-then-column-standardization fit against
`f527abe`, using the generic build, CPU 10, and Criterion settings above.
The builds were run in baseline, candidate, candidate, baseline order.
The generic x86-64 kernel emits packed adds, subtracts, and multiplies
in both scalar types.

```sh
taskset -c 10 cargo bench --locked --bench dense_normalization --features ndarray_v0_17 \
  -- 'fit_chain$' --noplot --output-format bencher
```

| Layout at 8,192 × 256 | Type | Baseline range (ms) | Candidate range (ms) |
| --- | --- | ---: | ---: |
| Row-major | `f32` | 22.64–23.28 | 6.25–6.46 |
| Row-major | `f64` | 63.65–63.86 | 8.62–9.15 |
| Column-major | `f32` | 39.48–40.19 | 23.43–23.74 |
| Column-major | `f64` | 39.37–39.53 | 24.74–24.86 |

At 256 × 64, complete mixed-chain fitting was 2.3–4.2 times faster.
At this revision, row stages within mixed chains used generic indexed
fitting, which required strided scans of column-major storage. The
[backend comparison](#faer-and-nalgebra) measures the subsequent change
to the leading row stage. The remaining column recipes continue
to use the existing logical statistics implementation.

## Dense column reductions

For contiguous row-major ndarray inputs with at least 16 columns, the
norm and extrema kernels scan each row and update independent column
accumulators. Each column keeps its original addition order. The generic
x86-64 build emits packed arithmetic, comparisons, minima, and maxima
for both scalar types. The range kernel propagates NaNs through the
minimum and uses the same signed-zero tie rules as the column scan.

Column-major storage already provides contiguous column scans. The
ordered L1 and L2 sums have a dependency between consecutive entries.
The benchmark includes these scans as controls, along with ordinary
means, standardization, and means of columns filled with 0.1. The existing
column-major constant check can stop comparing at the first mismatch
and skip summation for finite constants. Row-major means check all
columns for constancy during the sum.

The [measurements](dense_normalization_reductions.csv) compare the
same benchmark harness on the optimized build and baseline `8fe7e1f`
in that order. Each entry reports the Criterion median and standard
deviation for 12 samples using the generic build and CPU 10 described
above. Centered fits include estimation of the column means.

```sh
taskset -c 10 cargo bench --locked --bench dense_normalization --features ndarray_v0_17 \
  -- '/8192x256/(fit_mean|fit_sd|fit_l1|fit_l2|fit_range|raw_l1|raw_l2|maxabs|constant_mean)$' \
  --noplot --output-format bencher
```

| Row-major fit at 8,192 × 256 | Baseline f32 (ms) | Optimized f32 (ms) | Baseline f64 (ms) | Optimized f64 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Raw L1 | 1.906 | 0.123 | 6.235 | 0.339 |
| Raw L2 | 1.904 | 0.122 | 6.213 | 0.334 |
| Mean and L1 | 2.257 | 0.491 | 6.990 | 1.196 |
| Mean and L2 | 2.234 | 0.492 | 6.886 | 1.196 |
| Mean and maximum absolute deviation | 2.519 | 0.592 | 9.299 | 1.341 |
| Minimum and range | 6.656 | 0.762 | 19.957 | 1.575 |

Column-major medians differed by less than 1% between builds. Constant
columns took about 0.82 ms to fit in column-major storage, compared with
1.22 ms for varying columns. Row-major constant and varying columns took
about the same time within each scalar type.

## Contiguous eager conversion

Row and chain conversion process one contiguous row or column at a time
when ndarray input and output share the same forward layout. The first
standardization stage combines the copy, subtraction, and division.
Later stages operate on the destination in fitted order. In-place
conversion applies all stages directly to each lane. The generic x86-64
build emits packed subtraction and division for both scalar types.
Strided views and mismatched layouts use the indexed or traversal paths.

The [serial measurements](dense_normalization_eager.csv) compare baseline
`bfceb38` and the optimized build with the same benchmark harness on CPU 10.
Each case uses 12 Criterion samples and the generic build settings above.
Fitting takes place outside the timer. Eager conversion reuses an output
buffer and copies the fitted metadata. Each in-place iteration starts
with a fresh clone prepared outside the timer and borrows the parameters.

```sh
taskset -c 10 cargo bench --locked --bench dense_normalization --features ndarray_v0_17 \
  -- '/8192x256/(eager|in_place)_' --noplot --output-format bencher
```

| Chain at 8,192 × 256 | Layout | Baseline f32 (ms) | Optimized f32 (ms) | Baseline f64 (ms) | Optimized f64 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | Row-major | 4.060 | 0.628 | 4.155 | 2.053 |
| In-place | Row-major | 2.957 | 0.619 | 3.876 | 2.032 |
| Eager | Column-major | 2.727 | 0.805 | 4.014 | 2.470 |
| In-place | Column-major | 2.923 | 0.680 | 4.004 | 2.435 |

Row-only in-place conversion was 1.6–5.4 times faster. Row-only eager
conversion improved on row-major inputs and took 1–3% longer on
column-major inputs. The column-only controls varied by up to 3%.

## Faer and nalgebra

A leading row stage now uses the same fitter as standalone row
normalization on faer, nalgebra, and ndarray. Subsequent stages still
fit the logical output of their predecessors. The conversion kernels
borrow one contiguous row or column at a time, so gaps between columns
and alignment padding stay outside the slices. Strided lanes use the
indexed fallback. In-place column normalization also uses the shared
lane kernel for contiguous faer and nalgebra columns.

The [backend measurements](dense_normalization_backends.csv) compare
baseline `6f99b03` with the optimized kernels on column-major faer 0.24.4
and nalgebra 0.34.2 matrices. The two builds used the same seeded inputs
and 12-sample Criterion settings above, with one Rayon worker on CPU 10.
The table reports median times in milliseconds for row standardization
followed by column standardization. The CSV includes standard deviations
and separate fitting and conversion controls.

```sh
RAYON_NUM_THREADS=1 taskset -c 10 cargo bench --locked --bench dense_normalization \
  --features ndarray_v0_17,faer_v0_24,nalgebra_v0_34,sprs_v0_11,parallel \
  -- '/(faer|nalgebra)/8192x256/' --noplot --output-format bencher
```

| Backend | Phase at 8,192 × 256 | Baseline f32 | Optimized f32 | Baseline f64 | Optimized f64 |
| --- | --- | ---: | ---: | ---: | ---: |
| faer | Fit chain | 20.393 | 4.225 | 21.965 | 6.929 |
| faer | Eager chain | 2.651 | 0.790 | 4.027 | 2.444 |
| faer | In-place chain | 2.898 | 0.641 | 3.993 | 2.259 |
| nalgebra | Fit chain | 20.708 | 4.336 | 23.774 | 6.959 |
| nalgebra | Eager chain | 2.487 | 0.800 | 3.998 | 2.479 |
| nalgebra | In-place chain | 2.671 | 0.674 | 4.051 | 2.453 |

Standalone row fitting already used the panel kernel. Its medians varied
by up to 4% across the two runs. Column-only in-place conversion on
nalgebra improved from 1.24 to 0.31 ms for `f32` and from 1.92 to 1.02 ms
for `f64`. The corresponding faer timings were stable.

## Runtime AVX2 experiment

The [72 measurements](dense_normalization_avx2.csv) compare commit `a934209`
with an [experimental patch](dense_normalization_avx2.patch) on an AMD Ryzen 7
8700G, pinned to logical CPU 10. Both builds used Rust 1.100.1, ndarray 0.17.2,
and the generic x86-64 target. The patch checks AVX2 support at runtime and
lets LLVM vectorize the same loops with `#[target_feature(enable = "avx2")]`.
The timings include dispatch. Disassembly showed YMM instructions in all seven
specialized function families.

Speedups below divide baseline median time by AVX2 median time for 8,192 × 256
row-major matrices. Values below one indicate a slowdown.

| Operation | f32 | f64 |
| --- | ---: | ---: |
| Column means | 1.58× | 1.72× |
| Standard deviation fit | 1.49× | 1.59× |
| Mean-centered L1 fit | 1.51× | 1.57× |
| Mean-centered L2 fit | 1.50× | 1.58× |
| Mean-centered maximum absolute deviation | 0.62× | 1.11× |
| Minimum and range fit | 0.89× | 1.38× |
| Eager row conversion | 1.34× | 1.52× |
| In-place row conversion | 1.83× | 1.77× |
| Eager chain conversion | 1.57× | 2.00× |
| In-place chain conversion | 1.88× | 1.99× |

Conversion improved across both layouts and sizes. Fitting the full chain on
large column-major inputs gained only 1.07× for f32 and 1.19× for f64.
Combined fits include earlier stages, so these timings cannot isolate the
benefit of each stage. Both f32 extrema cases regressed at both sizes.
Uncentered f32 L1 and L2 on large inputs reversed direction between a quick
screening run and the full run. Repeat those measurements before choosing a
dispatch policy.

To reproduce in a disposable checkout of `a934209`, save the patch outside
the checkout and set `PATCH` to its absolute path. The patch targets generic
x86-64 builds only. Run with default compiler flags. Criterion uses 12 samples,
a 100 ms warmup, and a requested 250 ms measurement window per case.

```sh
filter='row/[0-9]+x[0-9]+/(fit_mean|fit_sd|raw_l1|raw_l2|maxabs|fit_l1|fit_l2|fit_range|eager_rows|in_place_rows|eager_chain|in_place_chain)$|column/[0-9]+x[0-9]+/(fit_rows|fit_chain|eager_rows|in_place_rows|eager_chain|in_place_chain)$'
run_normalization_bench() {
  taskset -c 10 cargo bench --locked --features ndarray_v0_17 \
    --bench dense_normalization -- "$filter" --noplot --output-format bencher
}
git apply --unidiff-zero "$PATCH"
run_normalization_bench > avx2.txt
git apply --unidiff-zero --reverse "$PATCH"
run_normalization_bench > baseline.txt
```

## Runtime AVX2 across shapes and layouts

The [shape sweep](dense_normalization_shapes.csv) covers 17 shapes, both
ndarray layouts, both scalar types, and all 19 operations. Transposed pairs
keep element counts constant while changing the length of contiguous slices.
For row-major matrices that length is the column count. For column-major
matrices it is the row count. The sweep includes short slices, uneven lengths,
and square matrices.

The host, compiler, patch, and CPU affinity match the experiment above.
The four passes ran in baseline, AVX2, AVX2, baseline order. Each CSV row
contains four Criterion medians in nanoseconds. Speedup is the geometric
mean of the two paired baseline-to-AVX2 ratios. A repeatable gain here means
both ratios exceeded 1.10. A repeatable regression means both fell below
0.90. These cutoffs summarize the sweep and do not establish significance.

To repeat the sweep, use a clean disposable checkout containing this benchmark
and run the following commands with generic x86-64 compiler flags.

```sh
export LAZYMATRIX_SHAPE_SWEEP=1
run_sweep() {
  taskset -c 10 cargo bench --locked --features ndarray_v0_17 \
    --bench dense_normalization -- --noplot --output-format bencher
}
run_sweep > baseline1.txt
git apply --unidiff-zero benches/dense_normalization_avx2.patch
run_sweep > avx2_1.txt
run_sweep > avx2_2.txt
git apply --reverse --unidiff-zero benches/dense_normalization_avx2.patch
run_sweep > baseline2.txt
```

The sweep requests a 5 ms warmup and 15 ms measurement window for 12 samples.
The recorded runs used 1,000 bootstrap resamples. The harness now uses 2,000
to avoid a Criterion warning. Resampling affects confidence intervals, while
the CSV uses the observed medians. Use longer runs to confirm individual cases
before setting dispatch thresholds.

### Findings

For eager and in-place conversion of rows and chains, contiguous length
predicted the direction of the effect. Each entry below is the median speedup
across the indicated cases, pooling both scalar types and both layouts.

| Contiguous elements | Row conversion | Chain conversion | Column conversion |
| --- | ---: | ---: | ---: |
| 3 or 8 | 0.67× | 0.64× | 0.97× |
| 17, 31, or 33 | 0.98× | 0.95× | 0.96× |
| 64 | 1.50× | 1.51× | 0.97× |
| 256 and above | 1.82× | 1.79× | 0.98× |

For example, in-place chain conversion of a 4,096 × 8 f32 matrix measured
0.60× in row-major storage and 1.96× in column-major storage. Transposing
the shape to 8 × 4,096 reversed the pattern at 1.73× and 0.48× respectively.
All 48 row and chain conversion cases with at most eight contiguous elements
regressed in both comparisons. At 64 or more, 164 of 192 showed repeatable
gains and none showed repeatable regressions. A cutoff of 64 is a candidate
for further testing. The sweep leaves the interval from 34 to 63 unmeasured.

Fitting also depended on which axis the kernel traversed. With at least 64
contiguous elements, row-major column means and standardization had median
speedups of 1.43× and 1.34×. Column-major row means and standardization reached
1.55× and 1.46×. Full chain fitting stayed close to parity overall.
For row-major f32 with at least 64 columns, centered maximum absolute deviation
regressed in all 12 cases (median 0.51×), and range fitting had a median of
0.70×. The corresponding f64 medians were 0.99× and 1.07×.

Column-major constant-column means regressed in 32 of 34 cases (median 0.50×).
This path falls back to the existing column iterator. The comparison measures
the entire patched binary, so it cannot identify the cause of this slowdown.
Isolate the wrapper and compiler effects before adopting the fitting changes.

## Conversion lane cutoffs

The [conversion sweep](dense_normalization_lanes.csv) compares three generic
x86-64 builds. The baseline uses `58402fe`. The probe enables AVX2 at 32
elements for both scalar types. The selected build starts at 32 for `f64`
and 64 for `f32`. The length is the number of contiguous elements in one
output row or column. Standalone column normalization remains portable.

Each case converts 256 contiguous slices of the specified length. Both
ndarray layouts use the same seeded data generator. Fitting and in-place
input cloning happen outside the timer. The benchmark uses Rust 1.100.1,
ndarray 0.17.2, and logical CPU 10 on a Ryzen 7 8700G. Criterion runs 12
samples with 5 ms warmup and a requested 15 ms measurement window per case.

The CSV records Criterion's bencher output in nanoseconds per conversion.
The second pass reverses the order of the three builds. For each case,
take the geometric mean of the two baseline-to-candidate ratios. The table
reports the median across both layouts, row and chain normalization, and
eager and in-place conversion.

| Elements | f32 probe | f32 selected | f64 selected |
| ---: | ---: | ---: | ---: |
| 32 | 0.96× | 1.01× | 1.93× |
| 40 | 1.00× | 1.01× | 2.00× |
| 48 | 1.08× | 1.00× | 1.99× |
| 56 | 1.18× | 0.99× | 1.98× |
| 63 | 1.18× | 1.00× | 1.79× |
| 64 | 1.31× | 1.32× | 2.06× |
| 257 | 1.89× | 1.86× | 1.96× |

Across the 104 cases eligible for AVX2, the selected build reached a median
1.90× speedup. In 103 cases both passes exceeded 1.10×. For example, an
in-place row-major f64 chain with 32 columns took 4.00–4.02 µs per conversion,
down from 8.01 µs. Shorter slices and standalone column conversion each had
a median ratio of 1.00×. No case fell below 0.90× in both passes.

The f32 probe also gained at 56 and 63 elements on this CPU. The provisional
64-element cutoff leaves those gains open for confirmation on another CPU.
Run the [manual workflow](../.github/workflows/avx2-conversion.yml) or use
the following command on Linux with AVX2 and generic compiler flags.

```sh
bash scripts/bench-conversion-lanes.sh /tmp/conversion-lanes
```

## Double-precision conversion and scalar tails

The [first Xeon run](https://github.com/jolars/lazymatrix/actions/runs/50692934113)
used the same sweep as the Ryzen above. At the selected cutoffs, the 24
eligible f32 cases had a median speedup of 1.18× on the Xeon and 1.35× on
the Ryzen. For the 80 eligible f64 cases the medians were 1.00× and 1.94×.
At lengths 47 and 63, all 16 Xeon f64 cases fell below 0.90× in both passes.

The [extended benchmark](https://github.com/jolars/lazymatrix/tree/b908199bc954c5b8e6d3d48508eceaaa36dd296d)
compares `58402fe` and `c4c8a0c` on 35 lengths from 32 to 4,096. It separates
centering and scaling from standardization and the row-then-column chain.
The [timings](dense_normalization_f64.csv) cover 256 slices per case, both
ndarray layouts, and eager and in-place conversion. Each machine ran the
baseline, AVX2, AVX2, and baseline builds in that order. The harness uses
the same Criterion settings and paired ratios as the conversion sweep.
Criterion extended the sampling window for some larger inputs.

The baseline already vectorizes the standardization loop. It uses
`divpd` on pairs of doubles, while the AVX2 build uses `vdivpd` on groups
of four. Both finish with scalar divisions. At length 47, the baseline
executes 23 packed divisions and one scalar division per slice. The AVX2
loop executes 11 packed divisions and three scalar divisions. At length
48 neither has a scalar tail.

Both machines used Rust 1.100.1 with generic x86-64 flags. The disassembly
from the [Xeon 6975P-C run](https://github.com/jolars/lazymatrix/actions/runs/50693956679)
and the Ryzen 7 8700G shows the same vector widths and scalar loops. The
table gives median speedups for row standardization and chains. The first
four groups divide lengths 32–68 by the remainder after division by four.

| Contiguous length | Cases | Ryzen | Xeon |
| --- | ---: | ---: | ---: |
| 32–68, remainder 0 | 56 | 2.02× | 1.00× |
| 32–68, remainder 1 | 40 | 1.93× | 0.96× |
| 32–68, remainder 2 | 40 | 1.80× | 0.90× |
| 32–68, remainder 3 | 40 | 1.77× | 0.86× |
| 127–511 | 72 | 1.98× | 0.99× |
| 512–4,096 | 32 | 1.98× | 1.00× |

For 256 rows of length 47, in-place row standardization on the Xeon took
6.40–6.41 µs with the baseline and 7.46–7.51 µs with AVX2. All 40 short
cases with three remaining elements fell below 0.90× in both Xeon passes.
The larger cases show that the tail cost diminishes with length, but wider
division still gives little benefit on this Xeon.

Scaling alone reproduced the difference at lengths of 512 and above
(1.83× Ryzen, 1.00× Xeon). Centering alone reached 1.29× and 1.02×.
This is consistent with different packed division throughput. The timings
do not isolate hardware divider cycles. Short single-stage operations also
need separate checks. For example, eager scaling at lengths 34 and 38
regressed in both layouts on the Ryzen.

To repeat on another Linux x86-64 machine with AVX2, use the benchmark
commit in a separate worktree. The script needs both revisions in the local
history, Rust 1.100.1, Python 3, jq, taskset, and objdump.

```sh
git fetch origin experiment/f64-lanes
git worktree add --detach ../lazymatrix-f64 b908199
cd ../lazymatrix-f64
bash scripts/bench-conversion-lanes.sh /tmp/f64-lanes
```

## Selective AVX2 fitting

The [original sweep](dense_normalization_shapes.csv) found a slowdown for
constant columns in column-major ndarray storage. Rerunning the original
binaries on a 4,096 × 64 constant f64 matrix reproduced it. The baseline
took 104 µs and the patched build took 205 µs. Neither reached the AVX2
row-major kernel. The baseline emitted a separate `entry_mean` function
for the ndarray iterator. The patched binary inlined the scan into the
column loop.

The [isolation runs](dense_fitting_variants.csv) use `1041d0e` and individual
parts of the [experimental patch](dense_normalization_avx2.patch). Each
variant uses the same generic x86-64 build settings. The means variant
changes row-major means and standard deviations. The outline control makes
the same changes with the AVX2 branch disabled. The norms variant changes
norms and extrema, and the rows variant changes contiguous row fitting.
The combined variant applies the patch except for materialization.

With only the means changes, constant f32 columns slowed down in all four
column-major shapes, while nonconstant columns stayed near parity. The
outline control showed no repeatable slowdown. The magnitude varied between
builds, consistent with sensitivity to code generation in the iterator
fallback. Contiguous columns now use a slice iterator for the constant
check and ordered sum. Strided columns retain the ndarray iterator.

In isolation, enabling AVX2 for norms and extrema reduced the median speedup
for centered maximum absolute deviation to 0.57× for f32 and 0.88× for f64.
The selected implementation keeps extrema portable and dispatches additive
reductions once per fitting pass or worker range. It uses the contiguous
column count for row-major column statistics and the row panel length for
column-major row fitting. The minimum widths are 64 for f32 and 32 for f64.

The [selected build](dense_fitting_dispatch.csv) ran against `1041d0e` on
logical CPU 10 of a Ryzen 7 8700G with Rust 1.100.1 and ndarray 0.17.2.
Each case uses the geometric mean of the two paired baseline-to-selected
time ratios. The table shows medians over shapes that meet the width
threshold, except for the last two controls, which include all 11 shapes.

| Operation | f32 | f64 |
| --- | ---: | ---: |
| Row-major column means | 1.49× | 1.86× |
| Row-major column standardization | 1.44× | 1.70× |
| Raw L1 norm | 1.27× | 1.42× |
| Raw L2 norm | 1.29× | 1.32× |
| Mean centering and L1 norm | 1.45× | 1.68× |
| Mean centering and L2 norm | 1.44× | 1.69× |
| Column-major row means | 1.37× | 1.73× |
| Column-major row standardization | 1.33× | 1.63× |
| Column-major constant column means | 1.38× | 1.33× |
| Column-major nonconstant column means | 1.00× | 1.00× |

Below the width thresholds, the median ratios were 0.98× for f32 and 1.00×
for f64. None of the 308 cases fell below 0.90× in both passes. The
column-major 4,096 × 64 constant f64 case took 78 µs, down from 103 µs.
These results cover one CPU and serial fitting. Centered norms include
fitting the means.

To reproduce, build the benchmark separately at each revision with default
compiler flags. Run the binaries in baseline, selected, selected, baseline
order. The isolation runs also reversed build order on the second pass.
All runs used 12 samples, a 5 ms warmup, and a requested 15 ms measurement
window per case. CSV times are Criterion bencher estimates in nanoseconds.

```sh
shapes='(31x33|64x64|256x64|64x256|4096x17|4096x64|17x4096|511x513|512x512|8192x256|256x8192)'
filter="row/$shapes/(fit_mean|fit_sd|raw_l1|raw_l2|fit_l1|fit_l2|maxabs|fit_range|constant_mean)$|column/$shapes/(fit_row_means|fit_rows|fit_row_sds|constant_mean|fit_mean)$"
LAZYMATRIX_SHAPE_SWEEP=1 taskset -c 10 cargo bench --locked --features ndarray_v0_17 \
  --bench dense_normalization -- "$filter" --noplot --discard-baseline --output-format bencher
```
