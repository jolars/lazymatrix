# Parallel normalization fitting

The [harness](parallel_fitting.rs) times column and row fitting, direct
column means and medians, and L2 scales fitted with supplied centers.
Each call includes allocating its fitted parameters and any working
buffers. Fixture construction, layout conversion, and Rayon pool creation
are outside the timer.

```sh
taskset -c 4-11 cargo bench --locked --bench parallel_fitting \
  --features parallel,ndarray,sprs -- '8192x512' --noplot
```

These `f64` runs used Rust 1.98.1 on eight physical cores of an AMD Ryzen 9 7900
(CPUs 4–11), with ndarray 0.17.2 and sprs 0.11.6. Each estimate uses
12 Criterion samples after a 70 ms warmup, with a target measurement time of
220 ms. The dense fixture has an offset of `1e12`. The uniform sparse fixture
stores about one eighth of its entries. The skewed fixture stores 90% of the
entries in the first eighth of its columns and 1.5% in the others.

The baseline executable uses the library at `c3386aa` with the same fitting
harness. Times are median milliseconds, with 95% bootstrap confidence
intervals. The table uses the 8,192 × 512 fixture.

| Storage | Operation | Baseline serial | New serial | 4 workers | 8 workers |
| --- | --- | ---: | ---: | ---: | ---: |
| Column-major ndarray | Standardize | 8.745 [8.487–8.778] | 8.461 [8.181–8.714] | 2.296 [1.945–2.798] | 1.944 [1.354–2.041] |
| Column-major ndarray | Median and IQR | 47.191 [46.998–47.491] | 46.712 [46.572–47.026] | 11.825 [11.779–11.925] | 6.463 [6.399–6.541] |
| Column-major ndarray | Direct means | 2.418 [2.396–2.441] | 2.874 [2.795–2.916] | 0.739 [0.733–0.748] | 0.354 [0.332–0.389] |
| Column-major ndarray | Direct medians | 47.021 [46.781–47.256] | 46.041 [45.989–46.091] | 12.101 [12.013–12.198] | 8.536 [7.445–10.013] |
| Column-major ndarray | Supplied centers and L2 | 2.531 [2.508–2.558] | 2.454 [2.451–2.457] | 0.689 [0.683–0.701] | 0.347 [0.332–0.364] |
| Skewed CSC | Standardize | 0.887 [0.885–0.890] | 0.894 [0.886–0.982] | 0.248 [0.247–0.253] | 0.226 [0.221–0.230] |
| Skewed CSC | Median and IQR | 9.881 [9.863–9.912] | 10.385 [10.299–10.438] | 4.125 [2.955–5.574] | 2.680 [2.361–2.745] |
| Skewed CSC | Direct means | 0.291 [0.289–0.291] | 0.294 [0.293–0.297] | 0.086 [0.085–0.087] | 0.078 [0.077–0.079] |
| Skewed CSC | Direct medians | 9.876 [9.860–9.885] | 10.632 [10.530–10.800] | 2.987 [2.905–3.726] | 2.527 [2.111–2.589] |
| Skewed CSC | Supplied centers and L2 | 0.303 [0.303–0.304] | 0.310 [0.307–0.313] | 0.092 [0.090–0.095] | 0.079 [0.079–0.080] |
| Row-major ndarray rows | Standardize | 4.720 [4.705–4.757] | 4.798 [4.691–4.865] | 2.415 [2.053–2.430] | 1.265 [1.230–1.291] |
| Row-major ndarray rows | Median and IQR | 36.726 [36.645–36.836] | 36.585 [36.219–37.852] | 12.724 [11.926–17.812] | 9.517 [8.773–10.352] |
| Uniform CSR rows | Standardize | 2.086 [2.082–2.090] | 0.907 [0.907–0.908] | 0.260 [0.260–0.264] | 0.274 [0.271–0.279] |
| Uniform CSR rows | Median and IQR | 5.284 [5.279–5.288] | 4.038 [4.036–4.041] | 1.096 [1.077–1.255] | 0.572 [0.566–0.592] |

The scheduler uses up to eight workers. Ordinary reductions require at least
262,144 values. Exact median and quantile-range fitting requires at least
65,536 values. Sparse cases count stored entries. A fit also needs at least two
independent ranges that fit within an 8 MiB budget for estimated concurrent
working buffers. This budget excludes fitted parameter vectors and the
metadata used to partition work. A fit that exceeds the budget with two
working buffers uses the serial kernel.

CSC column fitting partitions by stored entries. In a separate run on the
skewed 8,192 × 512 fixture, standardization with eight workers took 0.852 ms with equal column
counts per range and 0.214 ms with entry-balanced ranges. The uniform fixture
took about 0.25 ms with either split. Exact quantiles reuse the serial
order-statistic routines in each range, preserving implicit zeros and
coalescing duplicates before sorting.

CSR row fitting borrows each storage row and reuses a value buffer. It copies
canonical rows directly and coalesces duplicate cells in storage order for
noncanonical rows. On the 2,048 × 128 uniform fixture, CSR standardization
stayed serial and fell from 0.136 ms to 0.061 ms.
