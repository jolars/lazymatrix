# Dispatch across centered column sweeps

Dispatching once per sweep gave the largest median speedup on complete
Shrinkage paths. The improvement over the matched control was 1.4% across
five shapes. Global and per-matrix function pointers gained 0.8% each.
These small differences on one CPU give little reason to store pointers on
every matrix. Start with loops that already visit many columns of equal length.

## Results

Speedups use elapsed time for the current public column methods divided by
the variant's time. Each case uses the median of 12 paired ratios, then each
operation uses the median across shapes. The last column changes the reference
to the matched control.

| Implementation | Dots | Updates | Lasso paths | Paths vs. matched |
| --- | ---: | ---: | ---: | ---: |
| Current public column methods | 1.000× | 1.000× | 1.000× | 0.992× |
| Matched per-call dispatch | 1.172× | 1.133× | 1.008× | 1.000× |
| AVX2 flag per matrix | 1.177× | 1.209× | 1.020× | 1.012× |
| Global function pointers | 1.158× | 1.206× | 1.018× | 1.008× |
| Dispatch once per sweep | 1.205× | 1.215× | 1.022× | 1.014× |
| Function pointers per matrix | 1.165× | 1.232× | 1.017× | 1.008× |

The matched control extracts contiguous entries and applies the same scaling
as the four prototypes, then calls the existing dispatchers for each column.
This controls for bypassing some view checks and policy handling. Relative to
that control, moving dispatch outside the loop yielded 1.054× for dots and
1.065× for updates. For dots the speedup was 1.110× at 16–65 rows and
1.022× at 129–5,000 rows. The comparison includes compiler effects such as
inlining. It cannot isolate the cost of a single feature lookup.

| Rows × columns | Current path median (ms) | Sweep vs. current | Sweep vs. matched | Wins vs. matched |
| --- | ---: | ---: | ---: | ---: |
| 32 × 128 | 5.24 | 1.024× | 1.017× | 12/12 |
| 64 × 512 | 2.48 | 1.094× | 1.056× | 10/12 |
| 536 × 128 | 1.42 | 1.022× | 1.009× | 11/12 |
| 536 × 4,096 | 31.99 | 1.021× | 1.014× | 10/12 |
| 5,000 × 256 | 26.29 | 1.007× | 0.999× | 5/12 |

## Scope and reproduction

The [probe](probe.rs) runs on generic x86-64 with automatic SIMD, serial
execution, and dense column-major ndarray 0.17.2 inputs of type `f64`.
It uses LazyMatrix's AVX2 kernels at 32 rows for centered dots and 64 for
centered updates. The flag and global table retain the length check per
column. Prepared pointers resolve both CPU support and length at matrix
construction. The outer loop checks once before a sweep. All modes share the
same instrumented matrix layout and one mode selection per sweep. Only the
solver timing includes matrix preparation.

The [microbenchmark](micro.rs) checks each sweep against public column
operations before timing. The [path benchmark](../centered_path.rs) fits
24 Lasso strengths with standardization, an intercept, and Gram caching
disabled. Only the full correlation sweeps in Shrinkage's `column_products.rs`
change. Individual coordinate visits and Shrinkage's own residual updates
stay unchanged. Every fit must converge and pass independent objective and
KKT checks. Sweeps, feature visits, maximum KKT violation, summed objectives,
and coefficient checksums agreed across all modes and blocks.

The [timings](timings.csv) record nanoseconds per column for dots and updates
and per complete path for fits. Runs used Rust 1.100.1, a Ryzen 7 8700G, and
logical CPU 10. Two balanced cycles vary process order within each block.
Run from this directory on Linux with the recorded revisions available in
both repositories. The setup script exports disposable copies of LazyMatrix
at `64948be` and Shrinkage at `70cdd62`. The runner writes its CSV in the
working directory.

```sh
work=$(mktemp -d)
python3 setup.py "$work" ../../../../shrinkage
scripts=$PWD
cd "$work"
python3 "$scripts/run.py" "$work/target/release" 10
python3 "$scripts/summarize.py"
```
