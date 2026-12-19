# SIMD dispatch in matrix products

Keep the existing dispatch inside the product kernels. Moving the CPU check
outside the loop had little effect on these workloads. The specialized-loop
executable was about 8% larger than the baseline for this benchmark.

| Operation | Cases | Cached flag | Specialized loop |
| --- | ---: | ---: | ---: |
| Centered forward product | 16 | 1.001× | 1.001× |
| Centered transpose product | 16 | 1.004× | 1.001× |
| Indexed weighted Gram | 16 | 1.001× | 1.002× |
| All | 48 | 1.002× | 1.001× |

A second complete run from fresh builds measured 0.998× for the cached
flag and 0.999× for the specialized loop across all 48 cases. The small
aggregate gains changed sign. The smallest f32 forward product again
slowed down, measuring 0.926× and 0.936× respectively.

The [baseline](../../../src/matmat.rs) consults the cached CPU capabilities
and active SIMD policy on each eligible output tile or Gram input panel.
The [cached variant](cache.patch) resolves AVX2 eligibility once per batched
product or once per Gram output tile. The [specialized variant](outer.patch)
also selects a separate loop for the resolved flag. Both preserve the size
checks for partial tiles and short final panels. Neither variant exceeded
1.05× on any case. For the 31 × 17 f32 forward product with four responses,
the ratios dropped to 0.932× and 0.927×. Four responses fall below the f32
AVX2 threshold, so this case also captures changes to generated fallback code.

## Measurement

The [harness](products.rs) uses column-major ndarray matrices with nonzero
centers and nonunit scales. Batched products use 4–32 responses, indicated
by the suffix in the operation name. The Gram cases reverse the column
indices and use signed weights. All cases run serially. The two largest
shapes also run with automatic scheduling in a four-thread Rayon pool.
The harness checks each automatic SIMD result against the portable result
with the same scheduling policy before timing. Timings include dispatch
and reuse the output buffer.

The [measurements](timings.csv) used generic x86-64 release builds of
LazyMatrix at `f58e809`, Rust 1.100.1, ndarray 0.17.2, and an AMD Ryzen 7
8700G restricted to logical CPUs 8–11. Each block runs all three binaries.
Each of the six possible orders occurs twice. Each timing is mean nanoseconds
per operation over at least three calls and at least 12 ms. For each case,
take the median of the 12 paired baseline-to-variant ratios. The table gives
the median across cases with equal weight per case. Differences near unity
are small enough that the ordering can change between runs.

Run from this directory on Linux with generic compiler flags. The script
exports three disposable checkouts and writes to a new CSV file.

```sh
python3 run.py /tmp/product-dispatch.csv
python3 summarize.py /tmp/product-dispatch.csv
```
