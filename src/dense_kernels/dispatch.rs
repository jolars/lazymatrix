//! CPU capabilities shared by dense kernel dispatchers.

pub(crate) use crate::Simd as Dispatch;

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
pub(crate) fn meets_minimum<F>(len: usize, f32_min: usize, f64_min: usize) -> bool {
    match std::mem::size_of::<F>() {
        4 => len >= f32_min,
        8 => len >= f64_min,
        _ => false,
    }
}

// Specialize the whole fitting pass so feature detection stays outside the
// row and panel loops. Each operation still chooses its layout and lane length.
#[cfg(any(
    feature = "ndarray_all",
    feature = "faer_all",
    feature = "nalgebra_all"
))]
#[inline]
pub(crate) fn fit_lanes<F, T>(len: usize, fit: impl FnOnce() -> T) -> T {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<T>(fit: impl FnOnce() -> T) -> T {
            fit()
        }

        if meets_minimum::<F>(len, 64, 32) && Dispatch::Auto.supports(InstructionSet::Avx2) {
            // SAFETY: Runtime detection checked AVX2 and the active SIMD policy.
            return unsafe { avx2(fit) };
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    let _ = (len, std::mem::size_of::<F>());
    fit()
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) enum InstructionSet {
    #[cfg(any(not(target_feature = "avx2"), test))]
    Avx2,
    Avx2Fma,
}

#[cfg(target_arch = "x86_64")]
struct X86Features {
    avx2: bool,
    fma: bool,
}

#[cfg(target_arch = "x86_64")]
impl X86Features {
    fn detect() -> Self {
        Self {
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
        }
    }

    #[inline]
    fn supports(&self, instructions: InstructionSet) -> bool {
        match instructions {
            #[cfg(any(not(target_feature = "avx2"), test))]
            InstructionSet::Avx2 => self.avx2,
            InstructionSet::Avx2Fma => self.avx2 && self.fma,
        }
    }
}

#[cfg(target_arch = "x86_64")]
static X86_FEATURES: std::sync::LazyLock<X86Features> =
    std::sync::LazyLock::new(X86Features::detect);

#[cfg(target_arch = "x86_64")]
impl Dispatch {
    /// Check the requirements of one kernel against the actual CPU.
    #[inline]
    pub(crate) fn supports(self, instructions: InstructionSet) -> bool {
        match self {
            Self::Auto => {
                crate::Simd::current() == crate::Simd::Auto && X86_FEATURES.supports(instructions)
            }
            Self::Portable => false,
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{Dispatch, InstructionSet, X86Features};

    #[cfg(not(target_feature = "avx2"))]
    #[test]
    fn length_cutoffs_follow_scalar_width() {
        use super::meets_minimum;
        assert!(!meets_minimum::<f32>(63, 64, 32));
        assert!(meets_minimum::<f32>(64, 64, 32));
        assert!(!meets_minimum::<f64>(31, 64, 32));
        assert!(meets_minimum::<f64>(32, 64, 32));
        assert!(!meets_minimum::<[u8; 3]>(1024, 64, 32));
    }

    #[test]
    fn instruction_requirements_use_independent_cpu_features() {
        for avx2 in [false, true] {
            for fma in [false, true] {
                let features = X86Features { avx2, fma };
                assert_eq!(features.supports(InstructionSet::Avx2), avx2);
                assert_eq!(features.supports(InstructionSet::Avx2Fma), avx2 && fma);
            }
        }
    }

    #[test]
    fn dispatch_respects_runtime_features_and_portable_selection() {
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        for (instructions, supported) in [
            (InstructionSet::Avx2, avx2),
            (InstructionSet::Avx2Fma, avx2 && fma),
        ] {
            assert_eq!(Dispatch::Auto.supports(instructions), supported);
            assert!(!Dispatch::Portable.supports(instructions));
        }
    }
}
