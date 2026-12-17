# Parallel row normalization and ordered chains

The [harness](parallel_pipelines.rs) measures fitting and reusable products on
row-standardized dense and CSR matrices, a dense row–column–row chain, and a
CSC column-only chain. Dense fixtures are row-major. The sparse fixtures store
about 17% of their entries. The mixed chain standardizes each stage. The CSC
chain standardizes columns and then fits L2 scales to those columns. Batches
have 16 responses. Weighted products include negative weights, and submatrix
products select the last three quarters of both axes. The timer excludes
fixture creation, allocation of reusable outputs, and fitting for product runs.

```sh
RAYON_NUM_THREADS=8 taskset -c 4-11 cargo bench --locked \
  --features parallel,ndarray,sprs --bench parallel_pipelines \
  -- '512x65|8192x257' --noplot
```

The `f64` runs used Rust 1.98.1 on eight physical cores of an AMD Ryzen 9 7900,
ndarray 0.17.2, and sprs 0.11.6. Each run used 12 Criterion samples after a
70 ms warmup, with a 220 ms measurement target. The baseline uses the same
harness with the library at `47e516b` and `Execution::serial()`.

## Results

The table reports median milliseconds with 95% bootstrap confidence intervals
at 8,192 × 257. The automatic column uses an eight-thread Rayon pool.

| Storage | Operation | Baseline serial | New serial | Automatic |
| --- | --- | ---: | ---: | ---: |
| Dense rows | Fit | 2.085 [2.019–2.097] | 2.003 [2.002–2.005] | 0.362 [0.340–0.438] |
| CSR rows | Fit | 0.633 [0.632–0.633] | 0.628 [0.628–0.629] | 0.267 [0.266–0.270] |
| Dense mixed chain | Fit | 35.557 [34.671–36.072] | 35.267 [34.677–35.601] | 6.036 [5.977–6.830] |
| CSC column chain | Fit | 2.506 [2.502–2.510] | 2.543 [2.541–2.546] | 0.900 [0.887–0.909] |
| Dense rows | Forward | 2.199 [2.186–2.219] | 2.189 [2.171–2.214] | 1.238 [1.027–1.338] |
| Dense rows | Batch | 46.660 [46.533–46.703] | 46.504 [46.458–46.757] | 10.532 [10.479–10.653] |
| Dense rows | Weighted Gram | 78.228 [78.032–78.340] | 71.609 [71.244–71.976] | 13.288 [13.207–13.668] |
| CSR rows | Forward | 16.893 [16.879–16.915] | 16.929 [16.900–16.985] | 6.108 [6.086–6.170] |
| CSR rows | Submatrix forward | 8.893 [8.882–8.903] | 9.000 [8.955–9.010] | 3.214 [3.172–3.305] |
| CSR rows | Batch | 232.014 [231.753–232.181] | 228.665 [228.470–228.983] | 40.173 [40.141–40.251] |
| Dense mixed chain | Forward | 5.952 [5.934–5.976] | 5.829 [5.821–5.859] | 1.243 [1.187–1.301] |
| Dense mixed chain | Transpose | 8.216 [8.129–8.312] | 8.171 [8.084–8.253] | 1.469 [1.464–1.538] |
| Dense mixed chain | Submatrix forward | 5.648 [5.641–5.656] | 5.654 [5.650–5.668] | 0.699 [0.682–0.708] |
| Dense mixed chain | Batch | 56.234 [56.063–56.461] | 56.674 [56.618–56.839] | 14.307 [14.258–14.330] |
| Dense mixed chain | Weighted sums | 10.303 [10.219–10.612] | 11.142 [10.688–11.761] | 1.483 [1.474–1.509] |
| Dense mixed chain | Weighted Gram | 117.516 [116.882–117.985] | 118.690 [117.775–119.758] | 21.585 [21.359–22.097] |
| CSC column chain | Transpose | 28.800 [28.787–28.833] | 29.557 [29.551–29.682] | 10.295 [10.229–10.421] |
| CSC column chain | Weighted sums | 42.748 [42.734–42.927] | 42.621 [42.593–42.642] | 14.789 [14.673–14.989] |
| CSC column chain | Weighted Gram | 439.189 [438.714–441.714] | 428.057 [427.068–430.660] | 115.257 [106.956–120.075] |

At 512 × 65, mixed-chain fitting stayed serial at 0.52 ms under either policy.
The mixed-chain Gram product met the 2 million operation cutoff and took
0.59 ms serial and 0.34 ms with automatic execution.

## Scheduling

Each fitting stage reads the output of its saved prefix. Dense row stages split
rows, and mergeable dense and CSC column stages split columns. Dense row
quantiles can use the existing independent-row fitting kernel. Exact streaming
column quantiles over a fitted prefix use serial scans.

Vector products split independent outputs at 262,144 values. Batched products
use the same split with a work estimate of at least 2 million multiply-adds per
response panel, and reuse the normalized entry within that panel. CSR forward
and CSC transpose workers split native outer storage by stored-entry counts.
The opposite sparse orientations use the serial kernels, which can scan their
native storage once per response panel. Workers use the parent's row and column
indices when looking up fitted parameters for a submatrix.

Weighted sums split eligible column ranges. Weighted Gram work distributes
independent symmetric tiles at the dense Gram cutoff. At most eight workers
use bounded buffers. Fitting and output ranges also use an 8 MiB budget for
estimated concurrent scratch. Out-of-core traversal uses its serial storage
kernels. `Execution::serial()` applies to each of these operations.
