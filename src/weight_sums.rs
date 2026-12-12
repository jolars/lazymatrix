//! Additive sums over row-weight ranges.

use crate::{Scalar, VectorView};

// Range sums use additions only. Subtracting a nearly equal stored-weight
// sum from the total could discard the entire implicit-zero contribution.
pub(crate) struct WeightSums<F> {
    nodes: Vec<F>,
    len: usize,
    ranges: Vec<F>,
}

impl<F> WeightSums<F> {
    pub(crate) const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            len: 0,
            ranges: Vec::new(),
        }
    }
}

impl<F: Scalar> WeightSums<F> {
    #[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
    pub(crate) fn new<W: VectorView<F> + ?Sized>(weights: &W) -> Self {
        let mut sums = Self::empty();
        sums.rebuild(weights, 0);
        sums
    }

    pub(crate) fn rebuild<W: VectorView<F> + ?Sized>(&mut self, weights: &W, max_levels: usize) {
        let len = weights.len();
        self.len = len;
        self.nodes.resize(2 * len, F::zero());
        for i in 0..len {
            self.nodes[len + i] = weights.get(i);
        }
        for i in (1..len).rev() {
            self.nodes[i] = self.nodes[2 * i] + self.nodes[2 * i + 1];
        }

        let levels = (usize::BITS - len.saturating_sub(1).leading_zeros()) as usize;
        self.ranges.resize(len * levels.min(max_levels), F::zero());
        let leaves = &self.nodes[len..];
        for (level, values) in self.ranges.chunks_mut(len.max(1)).enumerate() {
            let half = 1usize << level;
            for (values, weights) in values.chunks_mut(2 * half).zip(leaves.chunks(2 * half)) {
                let middle = half.min(values.len());
                let (left, right) = values.split_at_mut(middle);
                let (left_weights, right_weights) = weights.split_at(middle);
                let mut total = F::zero();
                for (dst, &weight) in left.iter_mut().zip(left_weights).rev() {
                    total = weight + total;
                    *dst = total;
                }
                total = F::zero();
                for (dst, &weight) in right.iter_mut().zip(right_weights) {
                    total = total + weight;
                    *dst = total;
                }
            }
        }
    }

    #[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
    pub(crate) fn new_fast<W: VectorView<F> + ?Sized>(weights: &W) -> Self {
        let n = weights.len();
        let levels = (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize;
        // The disjoint table removes per-gap tree walks when sparse column
        // pairs make many range queries. Keep its workspace bounded.
        if n.checked_mul(levels)
            .and_then(|entries| entries.checked_mul(std::mem::size_of::<F>()))
            .is_none_or(|bytes| bytes > 64 * 1024 * 1024)
        {
            return Self::new(weights);
        }
        let mut sums = Self::empty();
        sums.rebuild(weights, levels);
        sums
    }

    #[cfg(any(feature = "faer_all", feature = "nalgebra_all", feature = "sprs_all"))]
    pub(crate) fn is_finite(&self) -> bool {
        self.nodes.iter().chain(&self.ranges).all(|x| x.is_finite())
    }

    pub(crate) fn sum(&self, start: usize, end: usize) -> F {
        if !self.ranges.is_empty() {
            if start == end {
                return F::zero();
            }
            if start + 1 == end {
                return self.nodes[self.len + start];
            }
            let level = (usize::BITS - 1 - (start ^ (end - 1)).leading_zeros()) as usize;
            let offset = level * self.len;
            if let Some(sums) = self.ranges.as_slice().get(offset..offset + self.len) {
                return sums[start] + sums[end - 1];
            }
        }
        let (mut l, mut r) = (start + self.len, end + self.len);
        let mut sum = F::zero();
        while l < r {
            if l % 2 == 1 {
                sum = sum + self.nodes[l];
                l += 1;
            }
            if r % 2 == 1 {
                r -= 1;
                sum = sum + self.nodes[r];
            }
            l /= 2;
            r /= 2;
        }
        sum
    }
}
