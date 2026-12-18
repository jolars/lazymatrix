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

The profiles also identified fitting columns of the logical intermediate in a
mixed chain as a dense hotspot. The column-major column reductions, L1 and L2
fitting, extrema, and in-place conversion remain candidates for profiling and
optimization.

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

## Column fitting in mixed normalization chains

Mixed dense chains fit column means and standard deviations over panels of up
to 64 columns. A reusable row buffer holds the logical entries after applying
all preceding stages in order. The shared lane reductions accumulate means
and centered sums of squares in row order, preserving exact finite constants
and the handling of zero scales and nonfinite values. With `parallel`, workers
fit disjoint column ranges using the same kernel. Each worker uses at most
64 entries in each of four scalar buffers and one constant-flag buffer, in
addition to the fitted parameter vectors. The generic x86-64 build emits
packed additions, subtractions, multiplications, and comparisons for both
scalar types.

A 3-second cycle profile of the large row-major `f64` chain at 499 Hz
attributed 92% of baseline performance-core cycles to the traversal of
logical entries (1,473 samples). With the panel kernel, the inlined column
fitting function accounted for 81% of cycles (1,263 samples), and row fitting
accounted for approximately 15%.

The [chain fitting measurements](dense_normalization_chain.csv) compare
baseline `f527abe` with the panel kernel using Rust 1.100.1, ndarray 0.17.2,
generic release compilation, and CPU 2 of an Intel Core Ultra 7 155U.
The benchmark fits row standardization followed by column standardization,
including construction of the lazy operator. The ranges report Criterion
median estimates from two runs in baseline, candidate, candidate, baseline
order, using 12 samples, a 100 ms warmup, and a requested 250 ms measurement
window. The CSV records each run's median and standard deviation.

```sh
taskset -c 2 cargo bench --locked --bench dense_normalization --features ndarray_v0_17 \
  -- 'fit_chain$' --noplot --output-format bencher
```

| Shape | Layout | Type | Baseline (ms) | Candidate (ms) |
| --- | --- | --- | ---: | ---: |
| 256 × 64 | Row | `f32` | 0.223–0.241 | 0.061–0.062 |
| 256 × 64 | Row | `f64` | 0.221–0.251 | 0.070–0.071 |
| 256 × 64 | Column | `f32` | 0.224–0.247 | 0.068–0.069 |
| 256 × 64 | Column | `f64` | 0.242–0.253 | 0.083–0.084 |
| 8,192 × 256 | Row | `f32` | 40.77–53.79 | 8.87–9.14 |
| 8,192 × 256 | Row | `f64` | 87.98–89.40 | 13.61–13.97 |
| 8,192 × 256 | Column | `f32` | 30.56–33.83 | 10.93–11.03 |
| 8,192 × 256 | Column | `f64` | 33.98–36.48 | 13.66–14.33 |

Quantile and other reduction recipes continue to use the logical statistics
path.
