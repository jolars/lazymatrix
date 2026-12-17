# Parallel column statistics on CSR and indexed rows

The [harness](parallel_column_stats.rs) times direct column means,
standardization, and L2 scales fitted with supplied centers. It measures
median and interquartile range (IQR) separately. Each call includes its
working and output allocations. The timer excludes fixture construction,
sparse storage conversion, and Rayon pool creation.

```sh
taskset -c 4-11 cargo bench --locked --features parallel,ndarray,sprs \
  --bench parallel_column_stats -- '4096x129|8192x513' --noplot
```

These `f64` runs used Rust 1.98.1 on eight physical cores of an AMD Ryzen 9
7900, ndarray 0.17.2, and sprs 0.11.6. Each run used 12 Criterion samples,
a 70 ms warmup, and a 200 ms measurement target. The dense row-major fixture
has an offset of `1e12`. Uniform sparse fixtures store about 13% of entries.
Skewed fixtures store about 95% of entries in the first eighth of the rows
and 1.3% in the rest. Indexed fixtures select three rows out of every four.

## Mergeable reductions

CSR ranges balance the number of stored entries and keep one summary per
column per worker. Workers coalesce duplicates within each row. Merging
counts gives the number of implicit zeros per column. Standard deviations
use a second pass over centered values. Dense indexed scans split selected
rows, and CSC indexed scans split source columns by stored entries. The
CSR workspace remains O(ncols) because the worker count is capped.

Reductions require at least 262,144 visited values, counting stored entries
for sparse sources. The scheduler uses up to eight workers within an 8 MiB
budget for estimated concurrent working buffers. A sparse fixture at
4,096 × 129 stays serial because it stores fewer than 262,144 values. Dense
indexed standardization at that size took 3.23 ms serial and 1.12 ms with an
eight-thread pool. `Execution::serial()` forces serial traversal at any size.

At 8,192 × 513, a CSC row-partition prototype scanned each source column
once per range. Standardization took a median of 7.51 ms with an eight-thread
pool. Giving each column to a single worker brought this to 4.01 ms, with a
serial median of 17.90 ms.

The baseline executable uses the library at `f422145` with the same harness.
The table reports median milliseconds with 95% bootstrap confidence intervals
at 8,192 × 513. Pool size is the upper limit on the number of workers.

| Storage | Operation | Baseline serial | New serial | Pool of 4 | Pool of 8 |
| --- | --- | ---: | ---: | ---: | ---: |
| Indexed dense | Means | 23.164 [22.033–24.261] | 22.658 [22.237–24.627] | 8.446 [8.218–8.599] | 2.722 [2.465–2.947] |
| Indexed dense | Standardize | 44.504 [44.439–44.703] | 49.055 [48.548–49.291] | 16.685 [16.134–17.118] | 5.446 [4.848–6.328] |
| Indexed dense | Supplied centers and L2 | 22.234 [22.095–22.303] | 24.562 [24.139–24.956] | 8.286 [8.037–8.529] | 2.627 [2.516–3.326] |
| Uniform CSR | Means | 0.458 [0.457–0.461] | 0.490 [0.485–0.495] | 0.419 [0.416–0.421] | 0.203 [0.201–0.208] |
| Uniform CSR | Standardize | 1.230 [1.226–1.236] | 0.859 [0.853–0.867] | 0.625 [0.601–0.669] | 0.332 [0.305–0.349] |
| Uniform CSR | Supplied centers and L2 | 0.305 [0.304–0.307] | 0.375 [0.373–0.377] | 0.180 [0.144–0.187] | 0.093 [0.091–0.094] |
| Skewed CSR | Means | 0.460 [0.459–0.465] | 0.487 [0.484–0.491] | 0.254 [0.250–0.262] | 0.237 [0.219–0.270] |
| Skewed CSR | Standardize | 1.262 [1.255–1.271] | 0.880 [0.878–0.883] | 0.373 [0.362–0.390] | 0.404 [0.366–0.415] |
| Skewed CSR | Supplied centers and L2 | 0.287 [0.285–0.288] | 0.361 [0.357–0.501] | 0.175 [0.136–0.185] | 0.116 [0.114–0.118] |
| Indexed uniform CSR | Means | 1.733 [1.699–1.764] | 1.644 [1.632–1.654] | 0.480 [0.473–0.781] | 0.470 [0.462–0.486] |
| Indexed uniform CSR | Standardize | 3.490 [3.427–3.519] | 3.519 [3.430–3.682] | 1.231 [0.976–1.720] | 0.974 [0.953–0.996] |
| Indexed uniform CSR | Supplied centers and L2 | 1.805 [1.772–1.833] | 1.865 [1.814–1.890] | 0.834 [0.515–0.885] | 0.497 [0.489–0.549] |
| Indexed skewed CSR | Means | 1.635 [1.620–1.781] | 1.648 [1.635–1.693] | 0.812 [0.802–0.842] | 0.455 [0.444–0.465] |
| Indexed skewed CSR | Standardize | 3.318 [3.292–3.381] | 3.298 [3.285–3.330] | 0.949 [0.937–0.969] | 0.938 [0.931–0.944] |
| Indexed skewed CSR | Supplied centers and L2 | 1.652 [1.644–1.658] | 1.707 [1.683–1.732] | 0.467 [0.459–0.470] | 0.466 [0.464–0.475] |
| Indexed CSC | Means | 9.141 [9.032–9.255] | 8.915 [8.892–8.931] | 2.765 [2.328–3.880] | 2.002 [1.954–2.220] |
| Indexed CSC | Standardize | 18.274 [18.220–18.307] | 17.901 [17.850–18.015] | 5.875 [4.644–8.767] | 4.012 [3.976–4.067] |
| Indexed CSC | Supplied centers and L2 | 9.062 [9.056–9.074] | 8.931 [8.911–8.943] | 2.309 [2.269–2.447] | 2.025 [1.992–2.049] |

Sharing column means between the two standardization passes also speeds up
forced-serial CSR fitting. Forced-serial CSR fitting with supplied centers
was slower in these runs, from 0.305 ms to 0.375 ms on the uniform fixture.

## Exact streaming quantiles

CSR and indexed-row median and IQR fitting still use shared, serial repeated
scans. Their order statistics depend on the data, and each pass updates the
range of values needed by the next pass.

The table reports median milliseconds at 4,096 × 129.

| Storage | Forced serial | Automatic, eight-thread pool |
| --- | ---: | ---: |
| Indexed dense | 65.86 | 67.27 |
| Uniform CSR | 10.51 | 10.53 |
| Indexed uniform CSR | 7.66 | 7.69 |
| Indexed CSC | 16.92 | 16.19 |
