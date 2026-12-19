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
Row stages within mixed chains still use generic indexed fitting, which
can require strided scans of column-major storage. This limits the
end-to-end gain for those layouts. The remaining column recipes continue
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
