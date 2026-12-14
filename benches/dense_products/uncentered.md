# Raw and scale-only dense products

The pure-Rust forward product uses 128-output stack panels when columns run
along the shorter storage stride. The transpose product chooses traversal from
the transposed strides. Processing a panel keeps each output's accumulation
order and avoids a normalized matrix copy. Scale-only products continue to
divide the input coefficients before the forward product and the output
coefficients after the transpose product.

The ndarray adapter selects this path for contiguous column-major forward and
row-major transpose products. It uses ndarray's native reductions for the
other layouts and honors the matching LazyMatrix BLAS feature for GEMV.

## Product timings

The benchmark uses a deterministic 8,192 × 256 `f64` design and checks every
product against a scalar reference. Matrix and vector allocation stay outside
timing. Every case reuses output and scaling workspace. The ndarray
`borrowed` case wraps slices in array views. The `copied` case includes copying
the input into and the output out of a reusable backend vector, as in
Shrinkage's proximal adapter. The `owned` case starts with backend vectors.

Measurements use one hardware thread of a Ryzen 9 7900 (CPU 10), Rust 1.98.1,
faer 0.24.4, nalgebra 0.35.0, ndarray 0.17.2, and Criterion 0.8.2 in release
mode. The baseline uses the kernels at `77992a9`. The control enables
`ndarray-blas` and links LP64 OpenBLAS 0.3.33 with one thread. The table shows
median microseconds per product with owned vectors. The
[CSV](uncentered_timings.csv) contains all medians and interquartile ranges
from 20 Criterion samples per case.

| Backend and layout    | Product   | Raw before → after | Scale-only before → after |
| --------------------- | --------- | -----------------: | ------------------------: |
| ndarray column-major  | Forward   |        7,085 → 388 |               7,024 → 390 |
| ndarray row-major     | Transpose |        6,790 → 445 |               6,871 → 442 |
| faer column-major     | Forward   |        6,982 → 387 |               6,991 → 382 |
| nalgebra column-major | Forward   |        7,204 → 389 |               7,219 → 379 |

For ndarray's raw column-major forward product, borrowed, owned, and copied
buffers take 385, 388, and 390 μs respectively. OpenBLAS takes 190 μs
with owned buffers. The layout change accounts for most of the time saved
on this design. Differences of a few microseconds depend on the fixture and
sample spread.

In the original column-major raw forward profile, 90% of 633 user-space cycle
samples land in ndarray's row-by-row product. With panels, 95% of 873 samples
land in the new kernel. The transpose already reads contiguous columns.
Unrolled ndarray dot products account for 87% of 689 samples before and
94% of 752 samples after. For the row-major transpose, 94% of 990 samples
land in the original fallback and 96% of 958 samples land in the panels.

```sh
devenv shell -- taskset -c 10 cargo bench --locked --bench uncentered_dense_products \
  --features ndarray,faer,nalgebra -- \
  --sample-size 20 --warm-up-time 0.3 --measurement-time 0.8
```

## Shrinkage fit

The prestandardized Gaussian proximal-gradient workload uses the same
8,192 × 256 design shape with `normalization="none"`. The Python builds use the
ndarray and faer snapshots from the backend study. Scratch rebuilds replace
LazyMatrix 0.13 with the panels and use the same Shrinkage solver, Rust 1.100.1,
and one hardware thread (CPU 8). Timings include input copying and validation.
Each variant completes two warm-up fits, followed by nine timed fits
interleaved within its backend comparison.

| Backend            | Median (ms) | Interquartile range (ms) |
| ------------------ | ----------: | -----------------------: |
| ndarray 0.17       |      827.34 |            826.47–827.53 |
| ndarray + panels   |       23.50 |              23.37–23.54 |
| ndarray + OpenBLAS |       19.82 |              19.74–19.86 |
| faer 0.24          |      718.02 |            717.15–718.73 |
| faer + panels      |       29.64 |              29.48–29.68 |

All variants take 65 updates and reach objective `0.6603677469`. Independent
checks of the fitted coefficients and intercept give a maximum KKT violation
of approximately `8.76e-8` for each variant.
