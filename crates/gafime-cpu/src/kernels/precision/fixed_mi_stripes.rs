//! Bounded scratch for the existing fixed-width MI estimator.

use super::{clear_fixed_histograms, fixed_bin_f64, resize_fixed_histograms, FixedMiScratch};

#[cfg(test)]
mod tests;

const STRIPE_ROWS: usize = 16_384;

pub(super) fn for_rows(rows: usize) -> Option<usize> {
    // Every final histogram cell, marginal, and sum is at most the admitted
    // number of rows. The existing scorer's count domain remains uint32.
    (rows > STRIPE_ROWS && u32::try_from(rows).is_ok()).then_some(STRIPE_ROWS)
}

struct PairBounds<T> {
    x: (T, T),
    y: (T, T),
    all_finite: bool,
}

fn finite_pair_bounds<T: Copy + PartialOrd>(
    x: &[T],
    y: &[T],
    known: Option<[(T, T); 2]>,
    empty_range: (T, T),
    finite: impl Fn(T) -> bool,
    observe: impl Fn((T, T), T) -> (T, T),
) -> Option<PairBounds<T>> {
    if x.len() != y.len() {
        return None;
    }
    if let Some([x, y]) = known {
        return (x.0 < x.1 && y.0 < y.1).then_some(PairBounds {
            x,
            y,
            all_finite: true,
        });
    }
    let mut bounds = PairBounds {
        x: empty_range,
        y: empty_range,
        all_finite: true,
    };
    for (&a, &b) in x.iter().zip(y) {
        if finite(a) && finite(b) {
            bounds.x = observe(bounds.x, a);
            bounds.y = observe(bounds.y, b);
        } else {
            bounds.all_finite = false;
        }
    }
    (bounds.x.0 < bounds.x.1 && bounds.y.0 < bounds.y.1).then_some(bounds)
}

pub(super) fn fill_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    known: Option<[(f32, f32); 2]>,
) -> bool {
    let Some(bounds) = finite_pair_bounds(
        x,
        y,
        known,
        (f32::INFINITY, f32::NEG_INFINITY),
        f32::is_finite,
        |(min, max), value| (min.min(value), max.max(value)),
    ) else {
        return false;
    };
    let (min_x, max_x) = bounds.x;
    let (min_y, max_y) = bounds.y;
    let inv_x = bins as f32 / (max_x - min_x);
    let inv_y = bins as f32 / (max_y - min_y);
    let FixedMiScratch {
        hist_x,
        hist_y,
        joint,
        ..
    } = scratch;
    resize_fixed_histograms(hist_x, hist_y, joint, bins);
    clear_fixed_histograms(hist_x, hist_y, joint);
    for (x, y) in x.chunks(stripe_rows).zip(y.chunks(stripe_rows)) {
        crate::simd::accumulate_fixed_bin_histogram2d(
            x,
            y,
            bounds.all_finite,
            min_x,
            inv_x,
            min_y,
            inv_y,
            bins as u32,
            hist_x,
            hist_y,
            joint,
        );
    }
    true
}

pub(super) fn fill_f64(
    x: &[f64],
    y: &[f64],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    known: Option<[(f64, f64); 2]>,
) -> bool {
    let Some(bounds) = finite_pair_bounds(
        x,
        y,
        known,
        (f64::INFINITY, f64::NEG_INFINITY),
        f64::is_finite,
        |(min, max), value| (min.min(value), max.max(value)),
    ) else {
        return false;
    };
    let (min_x, max_x) = bounds.x;
    let (min_y, max_y) = bounds.y;
    let inv_x = bins as f64 / (max_x - min_x);
    let inv_y = bins as f64 / (max_y - min_y);
    let FixedMiScratch {
        hist_x,
        hist_y,
        joint,
        ..
    } = scratch;
    resize_fixed_histograms(hist_x, hist_y, joint, bins);
    clear_fixed_histograms(hist_x, hist_y, joint);
    for (x, y) in x.chunks(stripe_rows).zip(y.chunks(stripe_rows)) {
        for (&a, &b) in x.iter().zip(y) {
            if bounds.all_finite || (a.is_finite() && b.is_finite()) {
                let i = fixed_bin_f64((a - min_x) * inv_x, bins) as usize;
                let j = fixed_bin_f64((b - min_y) * inv_y, bins) as usize;
                hist_x[i] += 1;
                hist_y[j] += 1;
                joint[i * bins + j] += 1;
            }
        }
    }
    true
}
