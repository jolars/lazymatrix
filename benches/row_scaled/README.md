# Row-scaled CSC products

The benchmark compares `RowScaled` with manual scaling loops on the same `f64`
sprs CSC matrices. Both use a `LazyMatrix` fitted with
`ColumnNormalization::standardize()` and reuse output and row-scaling buffers.
Fused products use `alpha = 1.5` and `beta = -0.5`. The benchmark checks each
product against the manual loop before timing and samples allocations
separately. [Benchmark source](../row_scaled.rs)

## Timings

Rust 1.98.1, sprs 0.11.6, and an AMD Ryzen 9 7900 pinned to logical CPU 10. The
8,192 × 128 matrix has 10,326 stored entries and the 1,024 × 256 matrix has
26,055. Criterion used 30 samples per case after a one-second warmup. Each cell
lists the median in microseconds from the manual-first and wrapper-first runs,
in that order. The widest 95% confidence interval for a median spanned about
0.04 µs.

  | Shape       | Product         | Manual (µs)    | `RowScaled` (µs) |
  | ----------- | --------------- | -------------: | ---------------: |
  | 8,192 × 128 | Forward         |   6.711, 6.796 |     6.716, 6.811 |
  | 8,192 × 128 | Transpose       |   6.287, 6.303 |     6.359, 6.314 |
  | 8,192 × 128 | Fused forward   |   7.465, 7.094 |     7.678, 7.044 |
  | 8,192 × 128 | Fused transpose |   6.346, 6.370 |     6.423, 6.351 |
  | 1,024 × 256 | Forward         | 10.482, 10.083 |   10.494, 10.090 |
  | 1,024 × 256 | Transpose       | 11.273, 10.885 |   11.038, 10.912 |
  | 1,024 × 256 | Fused forward   |  10.309, 9.874 |   10.510, 10.163 |
  | 1,024 × 256 | Fused transpose | 11.291, 10.983 |   11.204, 10.962 |

`RowScaled` medians were within 3% of the manual loops in both runs. Fused
forward was 2–3% slower for the 1,024 × 256 matrix in both orders.

## Allocations

The wrapper with reusable workspace matched the manual loop's allocation count
for every product. Ordinary transpose made no allocations. Ordinary forward and
both fused products each allocated one `ncols` vector inside the normalized
operator. The convenience methods for ordinary transpose and both fused products
each added one `nrows` vector, or 65,536 bytes and 8,192 bytes for the
respective shapes. Fused convenience calls with zero `alpha` made no
allocations.

## Reproduce

```sh
devenv shell -- taskset -c 10 cargo bench --locked --features sprs_v0_11 \
  --bench row_scaled -- --warm-up-time 1 --measurement-time 1 \
  --sample-size 30 --nresamples 10000 --noplot
```

Set `ROW_SCALED_REVERSE=1` to time the wrapper first in each pair.
