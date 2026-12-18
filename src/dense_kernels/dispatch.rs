//! CPU capabilities shared by dense kernel dispatchers.

// Test overrides apply to individual calls, so tests can run concurrently.
#[derive(Clone, Copy)]
pub(super) enum Dispatch {
    Auto,
    #[cfg(test)]
    Portable,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) enum InstructionSet {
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
    pub(super) fn supports(self, instructions: InstructionSet) -> bool {
        match self {
            Self::Auto => X86_FEATURES.supports(instructions),
            #[cfg(test)]
            Self::Portable => false,
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{Dispatch, InstructionSet, X86Features};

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
