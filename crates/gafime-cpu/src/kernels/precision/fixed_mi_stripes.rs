//! Bounded scratch for the existing fixed-width MI estimator.

use super::{
    clear_fixed_histograms, fixed_bin_f64, recover_fixed_marginals, resize_fixed_histograms,
    use_joint_only_f32, FixedMiScratch,
};

#[cfg(test)]
mod tests;

const STRIPE_ROWS: usize = 16_384;

pub(super) fn for_rows(rows: usize) -> Option<usize> {
    // The caller handles wider populations before entering the u32 path.
    (rows > STRIPE_ROWS && !super::wide_counts(rows)).then_some(STRIPE_ROWS)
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
    let joint_only = count_f32(x, y, bins, scratch, stripe_rows, &bounds);
    if joint_only {
        recover_fixed_marginals(&scratch.joint, &mut scratch.hist_x, &mut scratch.hist_y);
    }
    true
}

// Return whether the caller still needs marginals. Wide groups contribute
// only their joint counts, so wide_f32 leaves recovery to the u64 finalizer.
fn count_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: usize,
    bounds: &PairBounds<f32>,
) -> bool {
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
    // The cost heuristic uses streamed rows, not an extra reduction in
    // the extrema pass. Normalization uses the actual paired counts.
    let joint_only = use_joint_only_f32(x.len(), bins);
    for (x, y) in x.chunks(stripe_rows).zip(y.chunks(stripe_rows)) {
        if joint_only {
            crate::simd::accumulate_fixed_joint(
                x,
                y,
                bounds.all_finite,
                min_x,
                inv_x,
                min_y,
                inv_y,
                bins as u32,
                joint,
            );
        } else {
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
    }
    joint_only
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
