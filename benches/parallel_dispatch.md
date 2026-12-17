# Parallel dispatch audit

The [dispatch sweep](parallel_dispatch.rs) runs products with reusable output
buffers and a complete multiresponse least-squares fit with an intercept.
It covers row- and column-major ndarray, dense faer and nalgebra, and uniform
and skewed CSC and CSR inputs. The nested cases run eight independent calls in
the same Rayon pool. They report time per call as batch wall time divided by eight.
The fit uses orthogonal predictors and checks the recovered coefficients and
gradient norm against an independent solution.

## Reproduce the sweep

Build with Rust 1.98.1 in the repository's development environment.

```sh
cargo bench --locked --features ndarray,nalgebra,faer,sprs,parallel \
  --bench parallel_dispatch --no-run
```

Run the printed executable directly. It accepts a substring filter and writes
CSV. Compare against `6af2fc4` using the same harness and dependencies. Use
separate Cargo target directories for the two builds.

```sh
taskset -c 4-11 ./baseline 'batch/ndarray-c/4096x513x32/centered/'
taskset -c 4-11 ./tuned 'batch/ndarray-c/4096x513x32/centered/'
```

For the BLAS comparison, build with `ndarray-blas` and link LP64 OpenBLAS.

```sh
cargo rustc --locked --profile bench --features ndarray-blas,nalgebra,faer,sprs,parallel \
  --bench parallel_dispatch -- -L "native=$OPENBLAS_LP64_LIB" -l dylib=openblas \
  -C "link-arg=-Wl,-rpath,$OPENBLAS_LP64_LIB"
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  taskset -c 4-11 ./blas 'batch/ndarray-c/4096x513x32/raw/'
```

Both machines ran the same optimized binaries. The Ryzen 9 7900 ran on CPUs
4–11, eight of its twelve physical cores. The Ryzen 7 8700G in `cirrus7-dev`
ran on CPUs 0–7, one logical CPU per physical core. The 7900 has two 32 MiB L3
caches. The 8700G shares a 16 MiB L3 cache. The sweep rotates serial and
one-, two-, four-, and eight-worker configurations over seven samples.
Confirmation cases alternate the baseline and tuned executables in two
blocks of seven samples each.

## Kernel results

Times are medians in milliseconds with sample minima and maxima in brackets.
The worker count is the size of the active Rayon pool.

| Operation | Workers | Ryzen 9 baseline | Ryzen 9 tuned | 8700G baseline | 8700G tuned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Column-major centered forward vector, 2,048 × 128 | 2 | 0.100 [0.096–0.105] | 0.026 [0.024–0.028] | 0.105 [0.096–0.128] | 0.027 [0.026–0.031] |
| Column-major centered forward vector, 32,768 × 512 | 4 | 4.977 [4.786–5.129] | 3.482 [3.003–3.721] | 6.580 [6.114–6.921] | 4.325 [4.121–4.721] |
| Row-major centered forward batch, 4,096 × 513 × 32 | 4 | 4.839 [4.766–5.541] | 3.266 [3.110–3.537] | 6.478 [6.199–7.253] | 4.291 [3.978–6.735] |
| Row-major centered transpose batch, 4,096 × 513 × 32 | 8 | 7.342 [6.821–7.829] | 2.347 [2.216–4.035] | 7.682 [6.763–8.323] | 7.128 [5.640–10.095] |
| Row-major weighted Gram, 384 × 65 | 4 | 0.206 [0.204–0.224] | 0.104 [0.102–0.110] | 0.263 [0.245–0.288] | 0.147 [0.127–0.189] |

The centered column-major forward product indexes contiguous matrix storage
directly when processing independent output ranges. The common vector cutoff
is 262,144 entries. On the 8700G the tuned 128 MiB forward product took 4.33 ms
with four workers and 4.63 ms with eight. The skewed CSC forward sweep also
showed cases where two workers beat four, since the partial output merge
adds work in the scatter direction.

Centered batches enter the parallel path at one million estimated
multiply-add terms, with at least two output tiles and two workers. On the
8700G, a 960 × 129 × 8 forward batch took about 0.62 ms on the serial path.
At 1,024 × 129 × 8, the tuned build took 0.71 ms forced serial and 0.093 ms
with eight workers. Those boundary probes compare policies within the tuned
build. Each task can compute up to four tiles from a packed input panel.
Short output axes use smaller batches. When the row tiles can occupy the
pool, a short final response panel has its own batch. The depth of each
packed panel is capped at 1,024. Output writes run on the calling thread
and each output entry retains its summation order.

Dense-work Gram dispatch begins at 1.5 million estimated terms
(`nrows × ncols²`). The tile scheduler uses up to four workspaces below
two million terms and up to eight above that range. The 352 × 65
row-major case stayed on the serial path. A separate trial grouped the
edge tiles at the end and gave mixed results across widths and machines.
The scheduler uses the regular upper-triangle order.

## OpenBLAS

The BLAS build links OpenBLAS 0.3.33. The following medians use a four-worker
Rayon pool and either one or four OpenBLAS threads. Raw ndarray batches and
native ndarray Gram delegate their dense tile multiplies to the configured
provider and skip outer Rayon tiling. Centered batch products use the
direct Rust kernel.

| Operation | Ryzen 9, BLAS 1 | Ryzen 9, BLAS 4 | 8700G, BLAS 1 | 8700G, BLAS 4 |
| --- | ---: | ---: | ---: | ---: |
| Raw forward batch, 4,096 × 513 × 32 | 6.65 ms | 6.58 ms | 9.60 ms | 11.17 ms |
| Raw transpose batch, 4,096 × 513 × 32 | 8.54 ms | 8.57 ms | 11.77 ms | 13.48 ms |
| Row-major weighted Gram, 4,096 × 352 | 34.53 ms | 34.47 ms | 42.28 ms | 41.06 ms |

Four OpenBLAS threads gave little benefit for these bounded tile sizes.
The non-BLAS results depend on the Rayon pool, while the provider controls
its own threading in a BLAS build.

## Composed calls and complete fits

The nested results depend on the batch shape. With eight calls sharing
eight workers, the 1,024 × 129 × 17 forward batch went from 0.108 to 0.081 ms
per call on the Ryzen 9 and from 0.111 to 0.110 ms on the 8700G. For the 4,096 × 65 × 17
batch, the Ryzen 9 medians were 0.173 to 0.221 ms with overlapping sample
ranges. The 8700G medians were 0.195 to 0.181 ms per call. The same
4,096 × 65 × 17 batch in isolation with four workers took 1.055 to 0.515 ms on
the Ryzen 9 and 0.747 to 0.450 ms on the 8700G.

| Complete fit with four workers | Ryzen 9 baseline | Ryzen 9 tuned | 8700G baseline | 8700G tuned |
| --- | ---: | ---: | ---: | ---: |
| 512 × 64 with 8 responses | 26.3 [26.0–27.2] | 26.5 [26.2–27.0] | 31.8 [31.1–33.3] | 32.1 [31.2–35.3] |
| 2,048 × 128 with 17 responses | 161.9 [122.0–200.7] | 76.0 [67.7–107.6] | 112.0 [88.9–120.9] | 87.2 [71.1–99.3] |

Fit times include all iterations, prediction and gradient products, and
the solution check. The larger fit reached the same gradient norm of
9.35 × 10⁻⁹ on both hosts. The Ryzen 9 absolute timings varied
across runs, and the table uses the interleaved confirmation samples.

An execution-policy regression test wraps a centered operator in an adapter
that uses the default batch methods, adds a serial policy, and calls through
a transposed view with automatic execution. Both directions leave the global
Rayon pool uninitialized.
