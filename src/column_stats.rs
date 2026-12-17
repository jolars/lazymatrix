//! Shared mean reductions for exact finite constants.

use crate::Scalar;

pub(crate) fn mean_from_extrema<F: Scalar>(min: F, max: F, sum: F, nrows: usize) -> F {
    if min == max && min.is_finite() {
        F::zero() + min
    } else {
        sum / F::from_usize(nrows).unwrap()
    }
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "ndarray_all",
    feature = "sprs_all"
))]
pub(crate) fn entry_mean<F: Scalar>(
    values: impl ExactSizeIterator<Item = F> + Clone,
    nrows: usize,
) -> F {
    // Most nonconstant columns differ at the first few entries. Keep their
    // original summation loop and skip the sum altogether for exact constants.
    if values.len() == nrows {
        let mut entries = values.clone();
        if let Some(first) = entries
            .next()
            .filter(|&first| first.is_finite() && entries.all(|value| value == first))
        {
            return F::zero() + first;
        }
    }
    values.sum::<F>() / F::from_usize(nrows).unwrap()
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
mod streaming {
    use super::Scalar;

    #[derive(Clone, Copy)]
    enum Constant<F> {
        Empty,
        Value(F),
        Varies,
    }

    #[derive(Clone, Copy)]
    pub(crate) struct ColumnMean<F> {
        sum: F,
        constant: Constant<F>,
    }

    impl<F: Scalar> ColumnMean<F> {
        pub(crate) fn new() -> Self {
            Self {
                sum: F::zero(),
                constant: Constant::Empty,
            }
        }

        pub(crate) fn add(&mut self, value: F) {
            self.sum = self.sum + value;
            match self.constant {
                Constant::Empty => self.constant = Constant::Value(value),
                Constant::Value(first) if first != value => self.constant = Constant::Varies,
                _ => {}
            }
        }

        #[cfg(all(
            feature = "parallel",
            any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
        ))]
        pub(crate) fn total(self) -> F {
            self.sum
        }

        #[cfg(all(
            feature = "parallel",
            any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all")
        ))]
        pub(crate) fn merge(self, other: Self) -> Self {
            let constant = match (self.constant, other.constant) {
                (Constant::Empty, other) => other,
                (this, Constant::Empty) => this,
                (Constant::Value(a), Constant::Value(b)) if a == b => Constant::Value(a),
                _ => Constant::Varies,
            };
            Self {
                sum: self.sum + other.sum,
                constant,
            }
        }

        pub(crate) fn finish(self, nrows: usize, missing: usize) -> F {
            match self.constant {
                Constant::Value(value) if missing == 0 && value.is_finite() => F::zero() + value,
                _ => self.sum / F::from_usize(nrows).unwrap(),
            }
        }
    }
}

#[cfg(any(
    feature = "faer_all",
    feature = "nalgebra_all",
    feature = "sprs_all",
    feature = "zarrs_all"
))]
pub(crate) use streaming::ColumnMean;
