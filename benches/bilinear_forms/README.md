# Bilinear forms

The [benchmark](../bilinear_forms.rs) evaluates `uᵀ A v` on centered
`f64` matrices. The two LazyMatrix baselines compute either `A v` or
`Aᵀ u` into a reusable buffer, then take the remaining dot product.
Armadillo's general [scalar evaluator](https://arma.sourceforge.net/docs.html#as_scalar)
chooses the smaller intermediate. The two baseline orders also show how
much traversal costs differ for a given layout.

The prototypes compute one dot per row for row-major ndarray and sprs CSR,
or one per column for column-major ndarray and sprs CSC. Both split the
same lanes into equal contiguous ranges. Each worker in the buffered
prototype writes its lane dots into a shared vector's disjoint slice, then
reduces that slice against the corresponding operand. The fused prototype
accumulates the scalar directly as it finishes each lane dot. Both reduce
one scalar per range. The buffered timing includes reading and writing the
intermediate, and both timings include worker dispatch and final reduction.
Both sparse prototypes compute their centering correction once per call and
include that cost in the timings.

The fixtures include small, tall, and wide matrices and a 128 MiB dense
matrix. Sparse fixtures use canonical indices. The skewed fixtures place
75% of the entries in the first quarter of the rows, so equal lane ranges
can have unequal work in CSR. CSC uses the same entries and distributes
that row skew across columns. A seeded ChaCha8 generator supplies values,
vectors, and centers. Every method and thread count is checked against the
serial forward result at an absolute and relative tolerance of `1e-10`.
The prototypes cover moderate finite inputs and column centering.

## Reproduce

```sh
devenv shell -- taskset -c 4-11 cargo bench --locked --bench bilinear_forms \
  --features ndarray_v0_17,sprs_v0_11,parallel > /tmp/bilinear-forms.csv
```

[Raw samples](timings.csv) use Rust 1.98.1, the lockfile at `5ef81da`, and
an AMD Ryzen 9 7900 with the benchmark process restricted to eight physical
cores. The build uses the standard Cargo bench profile, ndarray 0.17.2
without BLAS, sprs 0.11.6, and Rayon 1.12.0. The 1-, 2-, 4-, and 8-thread
pools are constructed outside timing.
Each pool runs the LazyMatrix baselines with automatic dispatch. The
prototypes use one range per thread, including on small inputs. Each
fixture and thread count uses nine samples per method, rotating the order
and measuring repeated calls for at least 12 ms per sample. Matrix and
buffer construction and correctness checks are outside the timer.

## Results

Times are in microseconds, reported as median [minimum–maximum] of nine
samples. The product columns include the final dot.

| Fixture | Shape | Workers | Forward | Transpose | Buffered lanes | Fused lanes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense row-major | 4,096 × 32 | 4 | 127.88 [127.38–134.10] | 31.24 [30.92–45.56] | 15.03 [14.80–17.37] | 14.98 [14.57–15.29] |
| Dense column-major | 32,768 × 32 | 4 | 80.38 [74.00–113.89] | 172.58 [165.58–238.63] | 172.39 [164.46–189.55] | 167.89 [162.92–197.10] |
| Dense row-major | 128 × 8,192 | 4 | 174.56 [170.42–250.45] | 78.76 [75.71–85.39] | 167.25 [161.97–241.04] | 165.12 [161.68–168.28] |
| CSR, row skew | 32,768 × 512 | 4 | 109.31 [106.89–115.28] | 131.60 [130.26–132.76] | 82.97 [80.87–88.76] | 80.17 [78.33–83.99] |
| CSR, row skew | 262,144 × 512 | 4 | 1,002.11 [660.36–1,858.07] | 837.79 [631.96–1,219.62] | 1,152.00 [1,068.38–2,024.89] | 1,116.86 [1,049.09–1,844.76] |
| CSC, uniform | 512 × 8,192 | 4 | 17.27 [17.14–19.97] | 18.89 [18.76–30.50] | 13.58 [13.13–19.71] | 10.06 [9.93–10.26] |

The better product order depends on the layout and shape. In the tall
column-major case the forward product wins despite producing a longer
intermediate. In the wide row-major case the transpose product wins for
the same reason the forward product can win on column-major inputs: it
can traverse the matrix efficiently in its native layout.

The 4,096 × 32 dense and 32,768 × 512 sparse fixtures fall below
the production vector cutoff of 262,144 dense or stored entries. Earlier
dispatch and the choice of lane kernel account for most of the prototype
advantage there. Fusion alone reduced the wide uniform CSC median from
13.58 to 10.06 µs with four workers, about 26%. The intermediate in that
case is 64 KiB, and the matched buffered implementation writes and then
reads it on every call. Across the representative dense cases, the
matched timings mostly overlap. Small sparse inputs favor the existing
serial kernels. On the largest row-skewed CSR case, equal lane ranges left
the prototypes with uneven work and the existing transpose composition
had the lowest median.

Keep the general bilinear form as a composition for now. Revisit scalar
fusion if a consumer repeatedly reduces sparse projections, or if the
length of the intermediate is a memory constraint. A follow-up should
balance sparse ranges by stored entries and compare dispatch thresholds on
the actual workload.
