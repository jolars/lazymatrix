#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=${1:?Specify an empty directory}
mkdir -p "$work"
work=$(realpath "$work")
mkdir "$work"/{lm,shrinkage,src}
git archive 96c1c74 | tar -x -C "$work/lm"
# Restore the benchmark's pre-release package version so the pinned Shrinkage
# checkout and the probe use the same local LazyMatrix build.
sed -i 's/^version = "0.16.0"$/version = "0.15.0"/' "$work/lm/Cargo.toml"
git -C "${SHRINKAGE:-../shrinkage}" archive e227fa3 | tar -x -C "$work/shrinkage"
# Keep the adapter through parameters(), excluding the solver export below it.
git -C "${CLUSTLASSO:-$HOME/research/clustlasso-cd}" show eeae179:rust/normalized.rs |
    sed '/^    pub(crate) fn solver_shape/,$d' > "$work/src/normalized.rs"
sed -i '$d' "$work/src/normalized.rs"
echo 'include!("clust.rs");' >> "$work/src/normalized.rs"
cp benches/consumer_simd/clust.rs "$work/src/"
cp benches/consumer_simd/Cargo.toml.in "$work/Cargo.toml"
cp benches/consumer_simd/Cargo.lock.in "$work/Cargo.lock"
cp benches/consumer_simd/probe.rs "$work/src/main.rs"
# The same workers run both policies, even for newly allocated fold matrices.
cat >> "$work/lm/src/execution.rs" <<'RUST'

impl Simd {
    #[doc(hidden)]
    pub fn bench_set(self) {
        PORTABLE.set(self == Self::Portable);
        assert_eq!(Self::current(), self);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            Self::Auto.supports(crate::dense_kernels::dispatch::InstructionSet::Avx2Fma),
            self == Self::Auto && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        );
    }
}
RUST
# Only the optional diagnostic changes MatrixOwned::zeros in the copied tree.
probe=false
if [[ ${2:-} == folds ]]; then
    probe=true
    file="$work/lm/src/backends/ndarray/dense.rs"
    grep -Fq 'Self::from_elem((nrows, ncols), F::zero())' "$file"
    sed -i '/Self::from_elem((nrows, ncols), F::zero())/c\        use ndarray::ShapeBuilder;\n        let column = crate::COLUMN_FOLDS.load(std::sync::atomic::Ordering::Relaxed);\n        Self::from_elem((nrows, ncols).set_f(column), F::zero())' "$file"
fi
cat >> "$work/lm/src/lib.rs" <<RUST

#[doc(hidden)]
pub const FOLD_PROBE: bool = $probe;
#[doc(hidden)]
pub static COLUMN_FOLDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
RUST
