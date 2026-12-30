//! Bounded scratch for the existing fixed-width MI estimator.

use super::{clear_fixed_histograms, fixed_bin_f64, resize_fixed_histograms, FixedMiScratch};

#[cfg(test)]
mod tests;

const STRIPE_ROWS: usize = 16_384;

pub(super) fn for_rows(rows: usize) -> Option<usize> {
    // The caller handles wider populations before entering the u32 path.
    (rows > STRIPE_ROWS && !super::wide_counts(rows)).then_some(STRIPE_ROWS)
}

// Only verified unary ranges establish completeness without a paired scan.
// Require a narrow striped population at the actual template density
// and the AVX2 mapper. Joint-only scatter regressed on the scalar path
// for binary inputs, even in populations much larger than one stripe.
// Each pair contributes to one cell, so either marginal sums to the exact
// u32 total even if a finite input overflowed during bin scaling.
pub(super) fn dense_unary_f32(rows: usize, bins: usize, known: bool) -> bool {
    dense_shape(rows, bins, known) && crate::simd::fixed_bins_use_avx2(bins as u32)
}

fn dense_shape(rows: usize, bins: usize, known: bool) -> bool {
    known
        && for_rows(rows).is_some()
        && rows >= super::MI_SAMPLES_PER_JOINT_BIN as usize * bins * bins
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

fn bounds_f32(x: &[f32], y: &[f32], known: Option<[(f32, f32); 2]>) -> Option<PairBounds<f32>> {
    finite_pair_bounds(
        x,
        y,
        known,
        (f32::INFINITY, f32::NEG_INFINITY),
        f32::is_finite,
        |(min, max), value| (min.min(value), max.max(value)),
    )
}

pub(super) fn fill_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    known: Option<[(f32, f32); 2]>,
) -> bool {
    let Some(bounds) = bounds_f32(x, y, known) else {
        return false;
    };
    if dense_unary_f32(x.len(), bins, known.is_some()) {
        count_dense_f32(x, y, bins, scratch, stripe_rows, &bounds);
    } else {
        count_f32(x, y, bins, scratch, stripe_rows, &bounds);
    }
    true
}

// The full unary and its verified target permutation have the same bounds.
// Rebuild the joint table for each call, then recover both axes just once.
fn count_dense_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    bounds: &PairBounds<f32>,
) {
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
    joint.fill(0);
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
            None,
            joint,
        );
    }
    recover_marginals(joint, hist_x, hist_y);
}

// Each partial sum is bounded by the narrow population. Replace the
// scratch contents even for empty rows and columns.
fn recover_marginals(joint: &[u32], x: &mut [u32], y: &mut [u32]) {
    debug_assert_eq!(joint.len(), x.len() * y.len());
    y.fill(0);
    for (row, cells) in x.iter_mut().zip(joint.chunks_exact(y.len())) {
        let mut sum = 0;
        for (&cell, col) in cells.iter().zip(y.iter_mut()) {
            sum += cell;
            *col += cell;
        }
        *row = sum;
    }
}

fn count_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    bounds: &PairBounds<f32>,
) {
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
            Some((hist_x.as_mut_slice(), hist_y.as_mut_slice())),
            joint,
        );
    }
}

fn bounds_f64(x: &[f64], y: &[f64], known: Option<[(f64, f64); 2]>) -> Option<PairBounds<f64>> {
    finite_pair_bounds(
        x,
        y,
        known,
        (f64::INFINITY, f64::NEG_INFINITY),
        f64::is_finite,
        |(min, max), value| (min.min(value), max.max(value)),
    )
}

pub(super) fn fill_f64(
    x: &[f64],
    y: &[f64],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    known: Option<[(f64, f64); 2]>,
) -> bool {
    let Some(bounds) = bounds_f64(x, y, known) else {
        return false;
    };
    count_f64(x, y, bins, scratch, stripe_rows, &bounds);
    true
}

fn count_f64(
    x: &[f64],
    y: &[f64],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    bounds: &PairBounds<f64>,
) {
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
}

// One global set of paired extrema governs every group, even a singleton
// or a group with no finite pair. A group's cell and marginal counts are
// at most group_rows. The caller derives both marginals, the correction
// and the normalizer once from the merged joint table.
fn wide_joint<T>(
    x: &[T],
    y: &[T],
    bins: usize,
    scratch: &mut FixedMiScratch,
    group_rows: u32,
    count: impl Fn(&[T], &[T], &mut FixedMiScratch),
) -> Vec<u64> {
    let mut joint = vec![0u64; bins * bins];
    let rows = group_rows as usize;
    for (x, y) in x.chunks(rows).zip(y.chunks(rows)) {
        count(x, y, scratch);
        merge_joint(&mut joint, &scratch.joint);
    }
    joint
}

pub(super) fn merge_joint(joint: &mut [u64], group: &[u32]) {
    assert_eq!(joint.len(), group.len());
    for (global, &partial) in joint.iter_mut().zip(group) {
        *global = global
            .checked_add(u64::from(partial))
            .expect("counts from disjoint MI groups fit the source slice length");
    }
}

#[inline(never)]
pub(super) fn wide_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    known: Option<[(f32, f32); 2]>,
    group_rows: u32,
) -> Option<Vec<u64>> {
    let bounds = bounds_f32(x, y, known)?;
    Some(wide_joint(
        x,
        y,
        bins,
        scratch,
        group_rows,
        |x, y, scratch| {
            count_f32(x, y, bins, scratch, STRIPE_ROWS, &bounds);
        },
    ))
}

#[inline(never)]
pub(super) fn wide_f64(
    x: &[f64],
    y: &[f64],
    bins: usize,
    scratch: &mut FixedMiScratch,
    known: Option<[(f64, f64); 2]>,
    group_rows: u32,
) -> Option<Vec<u64>> {
    let bounds = bounds_f64(x, y, known)?;
    Some(wide_joint(
        x,
        y,
        bins,
        scratch,
        group_rows,
        |x, y, scratch| {
            count_f64(x, y, bins, scratch, STRIPE_ROWS, &bounds);
        },
    ))
}
