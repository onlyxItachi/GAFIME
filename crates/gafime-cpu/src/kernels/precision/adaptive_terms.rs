//! Mutual information on counts from one paired population. Reuse evaluations,
//! never multiplicities. Even equal terms must be added in cell order.

use super::{MiCount, MAX_ADAPTIVE_BINS};
use core::ops::{AddAssign, Mul};

const MIN_AXIS: usize = 16;
const MAX_AXIS: usize = MAX_ADAPTIVE_BINS as usize;
const WIDTH: usize = 64;
const SLOTS: usize = 2 * 2 * WIDTH;
const _: () = assert!(WIDTH.is_power_of_two());

/// Labels in an adaptive partition are compact and occupied. Its bins often
/// differ in population by one. Ties can break that pattern, so check the
/// actual integers. An empty bin or third population selects the plain loop.
fn classes<C: MiCount>(axis: &[C]) -> Option<[u8; MAX_AXIS]> {
    let first = axis[0];
    let mut second = C::ZERO;
    let mut ids = [0; MAX_AXIS];
    for (&n, id) in axis.iter().zip(&mut ids) {
        if n == C::ZERO {
            return None;
        }
        if n != first {
            if second != C::ZERO && second != n {
                return None;
            }
            second = n;
            *id = 1;
        }
    }
    Some(ids)
}

#[inline]
pub(super) fn sum<C, F>(
    joint: &[C],
    rows: &[C],
    cols: &[C],
    adaptive: bool,
    probability: impl Fn(C) -> F,
    term: impl Fn(F, F) -> F,
) -> F
where
    C: MiCount,
    F: Copy + Default + AddAssign + Mul<Output = F>,
{
    if adaptive
        && (MIN_AXIS..=MAX_AXIS).contains(&rows.len())
        && (MIN_AXIS..=MAX_AXIS).contains(&cols.len())
    {
        if let Some(value) = tagged(joint, rows, cols, &probability, &term) {
            return value;
        }
    }
    let mut mi = F::default();
    for (r, &x) in rows.iter().enumerate() {
        for (c, &y) in cols.iter().enumerate() {
            let count = joint[r * cols.len() + c];
            if count != C::ZERO {
                mi += term(probability(count), probability(x) * probability(y));
            }
        }
    }
    mi
}

// Isolate scratch from the usual fixed-bin path. Up to 4 KiB in tags
// and terms, plus one probability and two byte indices per axis position.
#[inline(never)]
fn tagged<C, F>(
    joint: &[C],
    rows: &[C],
    cols: &[C],
    probability: &impl Fn(C) -> F,
    term: &impl Fn(F, F) -> F,
) -> Option<F>
where
    C: MiCount,
    F: Copy + Default + AddAssign + Mul<Output = F>,
{
    let row_ids = classes(rows)?;
    let col_ids = classes(cols)?;
    let mut py = [F::default(); MAX_AXIS];
    for (&y, dest) in cols.iter().zip(&mut py) {
        *dest = probability(y);
    }
    let mut tag = [C::ZERO; SLOTS];
    let mut value = [F::default(); SLOTS];
    let mut mi = F::default();
    for (r, &x) in rows.iter().enumerate() {
        let px = probability(x);
        let row = usize::from(row_ids[r]) * 2;
        for c in 0..cols.len() {
            let count = joint[r * cols.len() + c];
            if count == C::ZERO {
                continue;
            }
            // One ordered pair of exact marginal counts per bank. A hit
            // also requires the full joint count, even for wide counters.
            // Total and precision are constant for this invocation only.
            let bank = row + usize::from(col_ids[c]);
            let key: u64 = count.into();
            let slot = bank * WIDTH + ((key - 1) & (WIDTH - 1) as u64) as usize;
            if tag[slot] != count {
                value[slot] = term(probability(count), px * py[c]);
                tag[slot] = count;
            }
            mi += value[slot];
        }
    }
    Some(mi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::precision::{corrected_mi_f32, corrected_mi_f64, mi_marginals};
    use std::cell::Cell;

    // The original row-major fold in both reduction types. In particular
    // these casts are integer -> profile, not integer -> f64 -> f32.
    fn check<C: MiCount>(joint: &[C], nx: usize, ny: usize) {
        let (rows, cols, total) = mi_marginals(joint, nx, ny);
        let used_x = rows.iter().filter(|&&n| n != C::ZERO).count();
        let used_y = cols.iter().filter(|&&n| n != C::ZERO).count();
        assert!(used_x > 1 && used_y > 1);
        macro_rules! compare {
            ($cast:ident, $score:ident, $float:ty) => {{
                let n = total.$cast();
                let mut expected = 0.0 as $float;
                for (r, &x) in rows.iter().enumerate() {
                    for (c, &y) in cols.iter().enumerate() {
                        let count = joint[r * ny + c];
                        if count == C::ZERO {
                            continue;
                        }
                        let pxy = count.$cast() / n;
                        let px = x.$cast() / n;
                        let py = y.$cast() / n;
                        expected += pxy * (pxy / (px * py)).ln();
                    }
                }
                // Also check the raw sum, before clamping can hide a difference.
                let raw = sum(
                    joint,
                    &rows,
                    &cols,
                    true,
                    |k| k.$cast() / n,
                    |p, q| p * (p / q).ln(),
                );
                assert_eq!(raw.to_bits(), expected.to_bits());
                let correction = ((used_x - 1) as $float * (used_y - 1) as $float) / (2.0 * n);
                let result = (expected - correction).max(0.0);
                assert_eq!($score(joint, nx, ny, false).to_bits(), result.to_bits());
                let fixed = result / (used_x.min(used_y) as $float).ln();
                assert_eq!($score(joint, nx, ny, true).to_bits(), fixed.to_bits());
            }};
        }
        compare!(to_f32, corrected_mi_f32, f32);
        compare!(to_f64, corrected_mi_f64, f64);
    }

    #[test]
    fn equal_populations_reuse_terms_but_preserve_every_addition() {
        for (nx, ny) in [(15, 96), (16, 17), (48, 32), (96, 96), (97, 16)] {
            let mut joint = vec![1u32; nx * ny];
            let calls = |table: &[u32], adaptive| {
                let (rows, cols, total) = mi_marginals(table, nx, ny);
                let count = Cell::new(0);
                sum(
                    table,
                    &rows,
                    &cols,
                    adaptive,
                    |n| f64::from(n) / f64::from(total),
                    |p, q| {
                        count.set(count.get() + 1);
                        p * (p / q).ln()
                    },
                );
                count.get()
            };
            let eligible = (16..=96).contains(&nx);
            assert_eq!(calls(&joint, false), joint.len());
            assert_eq!(calls(&joint, true), if eligible { 1 } else { joint.len() });
            joint[0] += 1;
            check(&joint, nx, ny);
            // One exception creates four ordered class pairs.
            assert_eq!(calls(&joint, true), if eligible { 4 } else { joint.len() });
            joint[ny + 1] += 2;
            check(&joint, nx, ny);
            assert_eq!(calls(&joint, true), joint.len());
            joint[ny + 1] -= 2;
            joint[ny..2 * ny].fill(0);
            check(&joint, nx, ny);
            assert_eq!(calls(&joint, true), joint.len() - ny);
        }
    }

    #[test]
    fn collision_rechecks_the_full_width_count_for_each_bank() {
        // These two keys alias in every low bit through bit 31, but a hit
        // for the other population would double the score. No huge allocation.
        let mut aliased = [0u64; 16 * 16];
        for r in 0..16 {
            aliased[r * 16 + r] = (1u64 << 32) + 1;
            aliased[r * 16 + (r + 1) % 16] = 1;
        }
        check(&aliased, 16, 16);

        for n in [16, 31, 64, 96] {
            let mut joint = Vec::new();
            for r in 0..n {
                for c in 0..n {
                    let value = match (c + n - r) % n {
                        0 => 1 + u64::from(r < n / 2),
                        1 => 65,
                        2 => 1,
                        3 => 129,
                        4 => (1u64 << 53) + (1 << 29) + 1,
                        _ => 0,
                    };
                    joint.push(value);
                }
            }
            check(&joint, n, n);
            let small: Vec<u32> = joint.iter().map(|&k| k.min(193) as u32).collect();
            check(&small, n, n);
        }
    }
}
