# Dense kernels with pulp

Keep the existing dispatchers for now. Explicit vectors are worth pursuing
for paired weighted reductions and Gram panels. The dispatch-only prototype
did not consistently improve the five kernels. Compiler settings sometimes
reversed the result even when both variants used the same Rust loop.

The [comparison with standard intrinsics](std-arch.md) follows up with
matching AVX2 kernels. The dispatch measurements below use the original
probe from commit `06876c6`.

## Results

The table shows percentage changes in time relative to LazyMatrix
`4518d2b` on a Ryzen 7 8700G with Rust 1.100.1. Negative values mean faster
execution. Each cell gives the median across eligible shapes of the median
paired change for each shape. These runs used separate executables, 16
codegen units, and six rounds. Each executable ran twice in each position.
The [per-shape summary](summary.csv) and [paired timings](samples.csv) also
cover two builds that put all three variants in one executable.

| Kernel | Type | Generic dispatch | Generic explicit | Native dispatch | Native explicit |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw dot | `f32` | −1.4% | −2.2% | +1.6% | +2.6% |
| Raw dot | `f64` | +15.7% | +0.5% | +5.3% | +0.9% |
| Centered dot | `f32` | −0.2% | −1.5% | +0.5% | +0.8% |
| Centered dot | `f64` | +0.2% | −1.5% | +1.6% | +2.7% |
| Checked scaled addition | `f32` | +1.1% | +3.1% | +4.3% | +10.7% |
| Checked scaled addition | `f64` | +1.7% | +3.8% | +1.1% | +3.6% |
| Weighted sum and squared norm | `f32` | −69.7% | −69.6% | +1.0% | +2.3% |
| Weighted sum and squared norm | `f64` | −24.0% | −23.4% | +0.1% | +0.9% |
| Weighted Gram panel | `f32` | +6.0% | −6.9% | −7.5% | −51.2% |
| Weighted Gram panel | `f64` | +6.6% | +39.1% | +3.6% | −24.5% |

### Sensitivity to code generation

On generic x86-64, a 536-row `f32` weighted pair took about 46 ns with
explicit vectors across all three builds. The current kernel took 46 ns
with one codegen unit and 152 ns with 16. The dispatch-only loop moved
in the opposite direction. Its slow build mixed scalar multiplies with
packed divisions. The explicit loop kept both operations packed.

For the 536-row generic `f64` raw dot, the single-unit build took 74.70 ns
with current dispatch, 39.67 ns with pulp dispatch, and 38.73 ns with
explicit vectors. Separate executables took 37.89, 74.70, and 39.03 ns,
respectively. Disassembly showed the slower loop repeatedly extracting
and rebuilding packed accumulators. The faster loop kept four packed
accumulators across iterations. The difference includes LLVM's decisions
about the loop body as well as dispatch overhead.

Gram results depend on panel shape and build target. Explicit vectors
reduced native `f32` time on all five eligible shapes. On generic x86-64
they saved 8.8% on a full off-diagonal panel but added 52.2% on a
29 × 17 × 26 edge panel. The grouped production loop compiled to scalar
arithmetic in the generic single-unit build, inflating the apparent gain
from both prototypes. With 16 units the production loop used packed
arithmetic. Panel timings exclude packing, normalization, and output writes
to the final matrix.

Short fallback paths also matter. At 31 rows the generic `f32` centered dot
took 5.63 ns with current dispatch and about 15.9 ns with either prototype.
All three used portable arithmetic. The summary marks these controls with
`eligible=0`. Treat small differences cautiously. These measurements cover
one processor, one compiler, and isolated kernels.

## Implementations and checks

[Preparation](prepare.py) copies the library sources and root lockfile to
a temporary crate. The [probe](probe.rs) calls the private production
dispatchers, or selects a cached `pulp::Arch::V3` and enters its
`Simd::vectorize` boundary. The dispatch-only variant reuses LazyMatrix's
ordinary Rust loops. The [explicit variant](explicit.rs) uses pulp 0.22.3
with 256-bit registers. Both use the `std` and `x86-v3` features and honor
the portable policy. Native compilation can also use AVX-512 on this host.
The probe does not evaluate pulp's optional V4 backend or ARM.

- The raw `f64` dot preserves 16 fused accumulators, the four-entry
  remainder loop, the scalar tail, and the retry on a nonfinite sum.
  Raw `f32` and centered dots preserve the eight-entry reduction tree.
- Checked updates use zero offset and separate multiplication and addition.
  Explicit vectors combine comparison masks and always finish the tail.
- Weighted pairs subtract the center and divide by the scale before
  applying signed weights. Both outputs preserve the eight-entry tree.
- Explicit Gram panels accumulate four rows per group, then handle the
  remaining rows. Each output follows input row order. The current and
  dispatch-only native `f32` kernels use the existing single-row AVX-512
  path, so this comparison includes the grouping choice.

The [harness](measure.rs) compares outputs exactly, including signed zeros,
and accepts any NaN payload when both results are NaN. It exercises
misaligned slices, lengths around cutoffs, overflow, infinities, scalar
tails, and untouched Gram entries with both SIMD policies. The
[separate builds](separate.py) compare validation traces across executables
and check their symbols to ensure only the selected variant is present.

## Reproduction

Run from the repository root on x86-64-v3 Linux with Python 3, GNU
`nm`, and `taskset`. Select an available core with `CPU` and use a new
directory outside the repository.

```sh
out=$(mktemp -d)
devenv shell -- env CPU=4 bash benches/pulp/run.sh "$out"
```

The [runner](run.sh) builds release binaries for `target-cpu=x86-64`
and `target-cpu=native`. Combined binaries use one and 16 codegen units
and run all six variant orders twice. Separate binaries use 16 units
and all six process orders once. Each case warms up before timing.
[Summarization](summarize.py) writes both CSV files under the output
directory. Each sample records nanoseconds per column or panel.

ChaCha8 uses seed 7219. The vector cases sweep contiguous columns with a
shared second vector, alternating signs for updates. The harness targets
four million elements with at least two passes. The largest matrix has
536 rows and 17,322 columns. Gram cases use prepacked 32 × 32 buffers,
including full, partial, diagonal, and below-cutoff panels. In the CSV,
`rows` counts input rows, `cols` counts left columns, and `right` counts
right columns for Gram cases. Each panel case targets 12 million products
before accounting for diagonal skips.
