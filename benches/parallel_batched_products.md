# Parallel batched products

The [benchmark](parallel_batched_products.rs) measures forward and transpose
products with reused output. The fixtures use row-major ndarray coefficients and
output, and the left operand uses the backend's own storage. Timing includes
packing and writing the result. Matrix construction and Rayon pool creation
are outside the timer.

These runs used Rust 1.98.1 on eight physical cores of an AMD Ryzen 9 7900
(CPUs 4–11). The benchmarks use `f64`, faer 0.24.4, nalgebra 0.35.0 with
nalgebra-sparse 0.12.0, ndarray 0.17.2, and sprs 0.11.6. BLAS was disabled.
Times are medians in milliseconds, with 95% bootstrap confidence intervals
for the median in brackets. Each estimate uses 12 Criterion samples after
a 60 ms warmup, with a target measurement time of 200 ms.

## Uncentered dense batches

The baseline is revision `1416473`. Faer's native threading in the baseline
runs inside each packed tile, with up to 128 output rows, 128 input rows, and
16 responses per tile. The new path distributes output tiles across Rayon
workers and calls sequential backend kernels. Each worker packs its own
matrix tile. Workers share the packed coefficients for the current depth and
response tile.

The measured cases range from 512 × 129 with eight responses to 2,048 × 2,048
with 64 responses. The cutoff is 12 million multiply-add terms and at least
two output tiles. The worker count also depends on the active pool, the number
of output tiles, and the estimated work per worker. At most eight workers take part.
The matching ndarray BLAS feature delegates threading to the BLAS provider.

The 4,096 × 512 case with 32 responses illustrates the larger workloads.
The baseline eight-worker column uses native faer threading and serial
backend kernels for nalgebra and ndarray. Faer’s native threading timings
varied across runs.

| Backend and direction | Baseline serial | Baseline, 8 workers | New serial | Output tiles, 8 workers |
| --------------------- | --------------: | ------------------: | ---------: | ----------------------: |
| faer forward | 25.608 [25.435–25.878] | 61.636 [34.349–84.145] | 15.443 [15.318–15.562] | 4.772 [4.292–4.963] |
| faer transpose | 11.149 [10.555–11.518] | 56.034 [41.460–73.317] | 9.846 [9.450–10.850] | 6.206 [5.844–6.257] |
| nalgebra forward | 13.980 [13.975–14.037] | 13.950 [13.855–14.014] | 13.836 [13.828–13.852] | 3.043 [2.581–3.442] |
| nalgebra transpose | 9.468 [9.059–9.739] | 8.268 [8.251–8.303] | 9.087 [9.046–9.172] | 4.070 [4.024–4.262] |
| ndarray forward | 11.799 [11.591–11.861] | 11.487 [11.205–12.541] | 11.762 [11.655–11.909] | 3.725 [3.435–4.051] |
| ndarray transpose | 23.289 [22.906–23.359] | 23.390 [23.179–23.630] | 21.965 [21.777–22.774] | 5.922 [5.774–6.078] |

## Sparse batches

The sparse fixtures use 16, 64, or 128 stored entries per column and 8 to 96
responses. One skewed fixture puts 512 entries in every eighth column and one
in each remaining column. The variants use the same stored entries in CSR
and CSC.

CSR forward and CSC transpose can split the native storage axis at output
row boundaries. Workers read one packed coefficient panel and share the
sparse traversal across the responses in that panel. The response-panel
alternative assigns each worker a separate subset of responses and has each
worker scan the whole pattern. For CSC forward and CSR transpose, the
storage-axis alternative gives each worker a full private output panel and
then reduces the partial results. The prototype bounds the combined coefficient
and partial output buffers to 8 MiB. A reordered reduction in production would
also require exceptional-arithmetic checks.

The table compares both strategies using faer CSC on four or eight workers.
The input is 8,192 × 2,048 except for the final row, which uses
16,384 × 4,096. The response-panel prototype requires at least 16 responses,
so its eight-response case uses the serial kernel. The production path also
supports splitting eight-response batches.

| Direction and responses | Response panels, 4 workers | Storage axis, 4 workers | Response panels, 8 workers | Storage axis, 8 workers |
| ----------------------- | -------------------------: | ----------------------: | -------------------------: | ----------------------: |
| Transpose, 8            |        0.670 [0.667–0.679] |     0.253 [0.245–0.254] |        0.663 [0.662–0.665] |     0.252 [0.251–0.254] |
| Transpose, 32, skewed   |        0.637 [0.636–0.640] |     0.401 [0.396–0.404] |        0.809 [0.796–0.815] |     0.410 [0.406–0.416] |
| Forward, 8              |        0.717 [0.714–0.718] |     0.198 [0.197–0.199] |        0.718 [0.717–0.720] |     0.222 [0.218–0.400] |
| Forward, 96             |        1.529 [1.509–1.555] |     1.608 [1.594–1.638] |        1.345 [1.336–1.372] |     2.205 [2.169–2.274] |
| Forward, 32, large      |        1.746 [1.737–1.766] |     2.102 [2.092–2.117] |        2.082 [2.063–2.108] |  12.498 [12.425–12.630] |

The production path uses storage partitions for CSR forward and CSC
transpose, and response panels for CSC forward and CSR transpose. Private
storage-axis outputs helped the narrow scatter case. The reduction and
smaller panels required by the scratch limit cost time on wider outputs.
Response panels also preserve the serial accumulation order for each output
entry. The production parallel kernels require at least eight responses and
524,288 stored-entry and response pairs. Packed input and output buffers use
at most 8 MiB.

Production results for the 8,192 × 2,048 fixture with 131,072 stored
entries and 32 responses:

| Backend and product | Serial | 4 workers | 8 workers |
| ------------------- | -----: | --------: | --------: |
| faer CSR forward     | 4.721 [4.716–4.723] | 0.556 [0.553–0.563] | 0.645 [0.605–0.669] |
| faer CSC forward     | 6.704 [6.701–6.740] | 0.720 [0.719–0.722] | 0.924 [0.921–0.931] |
| nalgebra CSR forward | 5.026 [5.023–5.032] | 0.817 [0.802–0.826] | 0.586 [0.578–0.617] |
| nalgebra CSC forward | 15.234 [15.203–15.330] | 0.922 [0.915–0.975] | 0.934 [0.926–0.998] |
| sprs CSR forward     | 4.265 [3.128–5.906] | 0.930 [0.802–1.060] | 0.598 [0.587–0.728] |
| sprs CSC forward     | 3.952 [3.927–4.417] | 0.949 [0.939–1.089] | 0.753 [0.741–0.838] |

## Reproduce the production measurements

```sh
taskset -c 4-11 cargo bench --locked --features parallel,faer,nalgebra,ndarray,sprs \
  --bench parallel_batched_products -- 'raw_batch|sparse_batch' \
  --warm-up-time 0.06 --measurement-time 0.20 --sample-size 12 --noplot
```
