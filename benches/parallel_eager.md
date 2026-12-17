# Parallel eager conversion

The [harness](parallel_eager.rs) times conversion with supplied column centers
and scales. Dense ndarray fixtures use both row-major and column-major storage.
Canonical sprs CSR and CSC fixtures store about 7% of their entries. The
inputs contain `f64` values and use the same centers and scales across paths.
Applying the in-place transformation twice restores the input, so each timed
iteration can reuse the same storage. A separate copy measures the rate of
writing the same number of output bytes.

```sh
RAYON_NUM_THREADS=8 taskset -c 4-11 cargo bench --locked \
  --features parallel,ndarray,sprs --bench parallel_eager -- 'eager/' --noplot
```

The runs used Rust 1.98.1 on eight physical cores of an AMD Ryzen 9 7900,
ndarray 0.17.2, and sprs 0.11.6. Each run used 12 Criterion samples after a
70 ms warmup, with a 240 ms measurement target. The baseline uses the same
conversion cases at `a239049` with serial execution. Fixture construction,
fitting, and dense destination allocation are outside the timer. The reusable
output API still clones the fitted parameters. The copy uses a preallocated
slice. Reported throughput counts only output bytes, even when a kernel also
reads a dense input or allocates workspace.

## Results

The table reports median milliseconds with 95% bootstrap confidence intervals
at 8,192 × 1,025, about 64 MiB of dense storage. Automatic execution uses an
eight-thread Rayon pool.

| Operation | Baseline serial | New serial | Automatic |
| --- | ---: | ---: | ---: |
| Row-major in place | 20.998 [20.768–22.158] | 4.120 [4.116–4.125] | 2.278 [2.227–2.320] |
| Column-major in place | 4.263 [4.254–4.296] | 4.276 [4.270–4.289] | 2.178 [2.020–2.246] |
| Dense to row-major | 33.721 [33.357–34.330] | 4.816 [4.783–4.841] | 3.485 [3.444–3.517] |
| Dense to column-major | 4.567 [4.546–4.654] | 4.548 [4.544–4.553] | 3.509 [3.453–3.596] |
| Dense to indexed output | 33.144 [33.039–33.330] | 4.945 [4.879–5.020] | 5.101 [5.009–5.128] |
| CSR to row-major | 10.404 [10.391–10.446] | 6.048 [6.035–6.068] | 2.087 [1.949–2.134] |
| CSC to row-major | 21.808 [21.644–22.145] | 18.502 [18.468–18.554] | 8.760 [8.457–8.813] |
| CSC to column-major | 10.183 [10.162–10.192] | 5.841 [5.810–5.847] | 2.057 [2.011–2.082] |
| CSC to indexed output | 21.123 [21.056–21.356] | 18.754 [18.696–18.784] | 19.384 [19.262–20.194] |
| Slice copy | 3.892 [3.847–4.002] | 3.821 [3.799–3.836] | — |

The row-major in-place serial loop follows the storage layout. It took
4.12 ms on the 64 MiB fixture, down from 21.00 ms with the old column loop.
Eight-thread in-place conversion took 2.28 ms, or about 27 GiB/s in output
bytes. The serial slice copy wrote about 16 GiB/s. Dense copies read the
entire input, so their times were closer to that bandwidth reference. At
2,048 × 513, automatic dense copying used the layout-aware serial loop.

The indexed output prototype uses 512 KiB panels. Times are median milliseconds
for direct writes and bounded panels using the automatic policy.

| Input | Shape | Direct indexed writes | One panel worker | Eight panel workers |
| --- | --- | ---: | ---: | ---: |
| Dense | 2048 × 513 | 0.494 | 1.691 | 1.167 |
| Dense | 8192 × 1025 | 5.101 | 18.112 | 7.848 |
| CSC | 2048 × 513 | 1.289 | 1.665 | 1.396 |
| CSC | 8192 × 1025 | 19.384 | 22.474 | 17.482 |

Panel computation can overlap across workers, and the final output pass still
runs serially. The large CSC case benefited modestly from panel packing. The
smaller CSC case and both dense cases were faster with direct indexed writes.

## Scheduling

In-place conversion and sparse-to-dense writes can use up to eight workers
from 1,048,576 output cells. Direct dense copies use a 4,194,304-cell cutoff.
Dense kernels prefer the destination's contiguous axis. Sparse kernels split
native rows or columns and coalesce duplicates before applying the fitted
stages. Estimates for sparse workspace are capped at 8 MiB per conversion.
Source and destination policies both honor `Execution::serial()`.

Generic destinations with only indexed writes use a serial kernel. The
prototype in the harness gathers 512 KiB panels on workers and commits them
serially through the destination's write interface. The prototype includes
panel allocation and the extra copy. It uses row panels for dense sources and
column panels for CSC. Out-of-core conversion keeps its serial storage scans.
