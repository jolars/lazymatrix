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

The remaining large dense hotspots are fitting row statistics on column-major
storage and fitting columns of the logical intermediate in a mixed chain.
The column-major normalization reductions, L1 and L2 fitting, extrema, and
in-place conversion remain candidates for separate profiling and optimization.
