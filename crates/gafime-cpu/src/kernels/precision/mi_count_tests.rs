//! Exercise the wide counter branch without allocating billions of samples.

use super::*;
use fixed_mi_stripes::{merge_joint, wide_f32, wide_f64};

#[test]
fn count_width_boundary_and_direct_profile_rounding() {
    assert!(!wide_counts(0));
    assert!(!wide_counts(u32::MAX as usize));
    #[cfg(target_pointer_width = "64")]
    {
        assert!(wide_counts(u32::MAX as usize + 1));
        assert!(wide_counts(usize::MAX));
    }
    // One above the binary32 rounding midpoint. Going through binary64
    // would turn this into an exact tie and round it the wrong way.
    let above = (1u64 << 53) + (1 << 29) + 1;
    assert_ne!(above.to_f32().to_bits(), (above as f64 as f32).to_bits());
    assert_eq!(above.to_f32().to_bits(), (above as f32).to_bits());
    assert_eq!(above.to_f64().to_bits(), (above as f64).to_bits());
}

#[cfg(target_pointer_width = "64")]
#[test]
fn first_wide_population_keeps_the_midpoint_below_the_bin_boundary() {
    // With three distinct values and two bins, the middle tie spans
    // positions 2^31 - 1 and 2^31. Its exact midpoint lies in bin zero.
    let side = (1usize << 31) - 1;
    let counts = [side, 2, side];
    let rows = counts.iter().sum::<usize>();
    let twice = counts[0] as u128 + (counts[0] + counts[1] - 1) as u128;
    assert_eq!(rows, 1usize << 32);
    assert_eq!(twice, (1u128 << 32) - 1);
    assert_eq!(midpoint_bin(twice, 2, rows), 0);
    // Reusing the f32 Spearman rank would incorrectly move the whole tie.
    let rounded = <f32 as Reduction>::from_twice_rank(twice as u64);
    assert_eq!((rounded * 2.0 / rows as f32) as usize, 1);
}

#[test]
fn last_narrow_population_keeps_the_original_profile_arithmetic() {
    let third = u32::MAX / 3;
    let counts = [third, 0, 0, 2 * third];
    let wide = counts.map(u64::from);
    let axis = [third, 2 * third];
    // Evaluate the two occupied cells independently in the original order.
    let term32 = |p: f32| p * (p / (p * p)).ln();
    let term64 = |p: f64| p * (p / (p * p)).ln();
    let f = term32(1.0 / 3.0) + term32(2.0 / 3.0) - 1.0 / (2.0 * u32::MAX as f32);
    let d = term64(1.0 / 3.0) + term64(2.0 / 3.0) - 1.0 / (2.0 * f64::from(u32::MAX));
    assert_eq!(
        corrected_mi_f32(&counts, 2, 2, false).to_bits(),
        f.to_bits()
    );
    assert_eq!(
        corrected_mi_f64(&counts, 2, 2, false).to_bits(),
        d.to_bits()
    );
    assert_eq!(corrected_mi_f32(&wide, 2, 2, false).to_bits(), f.to_bits());
    assert_eq!(corrected_mi_f64(&wide, 2, 2, false).to_bits(), d.to_bits());
    assert_eq!(
        corrected_mi_f32_with_marginals(&counts, &axis, &axis, true).to_bits(),
        (f / 2.0f32.ln()).to_bits()
    );
    assert_eq!(
        corrected_mi_f64_with_marginals(&counts, &axis, &axis, true).to_bits(),
        (d / 2.0f64.ln()).to_bits()
    );
}

#[test]
fn the_total_can_overflow_before_any_cell_or_marginal() {
    // Perfectly correlated, equally likely binary outcomes. At 2^32
    // observations every cell and marginal still fits u32, but the old
    // wrapping total was zero. At 2^33 even the occupied cells are wider.
    for half in [1u64 << 31, 1u64 << 32, 1u64 << 39] {
        let joint = [half, 0, 0, half];
        let total = 2 * half;
        let expected = (vec![half, half], vec![half, half], total);
        assert_eq!(mi_marginals(&joint, 2, 2), expected);
        let f = 2.0f32.ln() - 0.5 / total as f32;
        let d = 2.0f64.ln() - 0.5 / total as f64;
        assert_eq!(corrected_mi_f32(&joint, 2, 2, false).to_bits(), f.to_bits());
        assert_eq!(corrected_mi_f64(&joint, 2, 2, false).to_bits(), d.to_bits());
        assert_eq!(
            corrected_mi_f32(&joint, 2, 2, true).to_bits(),
            (f / 2.0f32.ln()).to_bits()
        );
        assert_eq!(
            corrected_mi_f64(&joint, 2, 2, true).to_bits(),
            (d / 2.0f64.ln()).to_bits()
        );
    }
}

#[test]
fn group_merges_and_marginals_count_every_pair_exactly() {
    let mut joint = [0u64; 4];
    let max = u64::from(u32::MAX);
    merge_joint(&mut joint, &[u32::MAX, 0, 0, 0]);
    merge_joint(&mut joint, &[0, 5, 7, 11]);
    // Both the first row and first column exceed u32 while all cells fit.
    assert_eq!(
        mi_marginals(&joint, 2, 2),
        (vec![max + 5, 18], vec![max + 7, 16], max + 23)
    );
    merge_joint(&mut joint, &[u32::MAX, 0, 0, 0]);
    assert_eq!(joint, [2 * max, 5, 7, 11]);
    assert_eq!(
        mi_marginals(&joint, 2, 2),
        (vec![2 * max + 5, 18], vec![2 * max + 7, 16], 2 * max + 23)
    );
    let constant = [2 * max, 0, 0, 0];
    assert_eq!(corrected_mi_f32(&constant, 2, 2, true).to_bits(), 0);
    assert_eq!(corrected_mi_f64(&constant, 2, 2, false).to_bits(), 0);
}

#[test]
fn adaptive_wide_labels_preserve_matched_pairs_and_old_bits() {
    let mut x: Vec<_> = (0..4096).map(|i| (i % 29) as f32).collect();
    let mut y: Vec<_> = x.iter().map(|v| (v / 4.0).floor()).collect();
    x.extend([-0.0, 0.0, f32::NAN, f32::MAX, f32::NEG_INFINITY]);
    y.extend([0.0, -0.0, f32::MIN, f32::INFINITY, 2.0]);
    let (a, b) = finite_pairs_f32(&x, &y);
    let x64: Vec<_> = x.iter().copied().map(f64::from).collect();
    let y64: Vec<_> = y.iter().copied().map(f64::from).collect();
    for requested in [2, 12, 96] {
        let bins = select_adaptive_mi_bins(a.len(), requested);
        let (left, nx) = adaptive_bin_indices(&a, bins);
        let (right, ny) = adaptive_bin_indices(&b, bins);
        let f = adaptive_from_labels::<u64, f32>(&left, &right, nx, ny);
        let d = adaptive_from_labels::<u64, f64>(&left, &right, nx, ny);
        assert!(f > 0.0 && d > 0.0);
        assert_eq!(f.to_bits(), mutual_info_f32(&x, &y, requested).to_bits());
        assert_eq!(d.to_bits(), mutual_info_mixed(&x, &y, requested).to_bits());
        assert_eq!(
            d.to_bits(),
            mutual_info_f64(&x64, &y64, requested).to_bits()
        );
    }
}

#[test]
fn wide_fixed_matches_legacy_finite_pairs_and_f64_estimator() {
    let mut scratch = FixedMiScratch::default();
    let mut check = |x: &[f32], y: &[f32], requested: u32| {
        let expected = crate::kernels::mutual_info_fixed(x, y, requested);
        let mixed = mutual_info_fixed_mixed(x, y, requested) as f32;
        assert_eq!(mixed.to_bits(), expected.to_bits());
        let bins = sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, requested) as usize;
        for group_rows in [1, 8, u32::MAX] {
            let score = wide_f32(x, y, bins, &mut scratch, None, group_rows)
                .map_or(0.0, |joint| corrected_mi_f64(&joint, bins, bins, true));
            assert_eq!((score as f32).to_bits(), expected.to_bits());
        }
        expected
    };

    // Nine finite pairs give [[1, 6], [1, 1]]. Exclude the two unmatched
    // extrema before computing either range, including in a SIMD tail.
    let pairs = [
        (-0.0, 0.0),
        (0.0, 1.0),
        (0.0, 1.0),
        (f32::MAX, f32::INFINITY),
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
        (1.0, -0.0),
        (1.0, 1.0),
        (f32::NAN, f32::MIN),
    ];
    let x = pairs.map(|(a, _)| a);
    let y = pairs.map(|(_, b)| b);
    let legacy = check(&x, &y, 0);
    assert!(legacy > 0.0);
    assert_ne!(legacy.to_bits(), mutual_info_fixed_f32(&x, &y, 0).to_bits());
    let ladder: Vec<_> = (0..128).map(|i| (i % 37) as f32).collect();
    let levels: Vec<_> = ladder.iter().map(|v| (v / 6.0).floor()).collect();
    assert!(check(&ladder, &levels, 20) > 0.0);
    check(&x.map(|v| v * f32::from_bits(1)), &y, u32::MAX);
    check(&[f32::MIN, 0.0, f32::MAX], &[0.0, 1.0, 2.0], 8);
    check(&x[..2], &y[..2], 2);
    check(&x, &y[..2], 2);
    check(&[f32::NAN], &[1.0], 2);
}

#[test]
fn fixed_wide_groups_keep_global_bounds_for_masks_tails_and_singletons() {
    // Each three-row group is constant or entirely excluded. Per-group
    // extrema or independent MI corrections would erase the signal.
    let x = [-0.0, 0.0, -0.0, f32::NAN, f32::MIN, f32::MAX, 1.0, 1.0, 1.0];
    let y = [
        0.0,
        -0.0,
        0.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
        1.0,
        1.0,
        1.0,
    ];
    let mut scratch = FixedMiScratch::default();
    for rows in [1, 3, 4, 8] {
        let joint = wide_f32(&x, &y, 2, &mut scratch, None, rows).unwrap();
        assert_eq!(joint, [3, 0, 0, 3]);
        assert_eq!(
            wide_f64(
                &x.map(f64::from),
                &y.map(f64::from),
                2,
                &mut scratch,
                None,
                rows
            )
            .unwrap(),
            joint
        );
    }
    let x = [0.0, 0.0, 1.0, 1.0];
    let ranges = Some([(0.0, 1.0); 2]);
    assert_eq!(
        wide_f32(&x, &x, 2, &mut scratch, ranges, 2).unwrap(),
        [2, 0, 0, 2]
    );
    assert!(wide_f32(&x, &x[..3], 2, &mut scratch, ranges, 2).is_none());
    assert!(wide_f32(&x, &[0.0; 4], 2, &mut scratch, None, 2).is_none());
    assert!(wide_f64(&[f64::NAN], &[1.0], 2, &mut scratch, None, 1).is_none());
}

#[test]
fn fixed_wide_joint_and_scores_match_original_u32_profiles() {
    let rows = 32_803;
    let mut x: Vec<_> = (0..rows).map(|i| ((i * 37) % 257) as f32).collect();
    let mut y: Vec<_> = x.iter().map(|v| (v / 4.0).floor()).collect();
    for index in [7, 8, 16_383, 16_384, 16_385, rows - 1] {
        x[index] = f32::MAX;
        y[index] = f32::NAN;
    }
    // All valid binary64 values collapse to 1.0 if a bin path narrows.
    let scale = |&v: &f32| 1.0 + f64::from(v) * 2.0f64.powi(-44);
    let x64: Vec<_> = x.iter().map(scale).collect();
    let y64: Vec<_> = y.iter().map(scale).collect();
    let mut old = FixedMiScratch::default();
    let mut wide = FixedMiScratch::default();
    for bins in [2, 12, 96] {
        assert!(fill_fixed_histogram_f32(&x, &y, bins, &mut old, None, None));
        let joint = wide_f32(&x, &y, bins, &mut wide, None, 16_385).unwrap();
        assert!(joint
            .iter()
            .copied()
            .eq(old.joint.iter().copied().map(u64::from)));
        assert_eq!(joint.iter().sum::<u64>(), (rows - 6) as u64);
        assert_eq!(
            corrected_mi_f32(&joint, bins, bins, true).to_bits(),
            mutual_info_fixed_f32(&x, &y, bins as u32).to_bits()
        );
        assert_eq!(
            corrected_mi_f64(&joint, bins, bins, true).to_bits(),
            mutual_info_fixed_mixed(&x, &y, bins as u32).to_bits()
        );
        assert!(fill_fixed_histogram_f64(
            &x64, &y64, bins, &mut old, None, None
        ));
        let joint = wide_f64(&x64, &y64, bins, &mut wide, None, 16_385).unwrap();
        assert!(joint
            .iter()
            .copied()
            .eq(old.joint.iter().copied().map(u64::from)));
        let expected = mutual_info_fixed_f64(&x64, &y64, bins as u32);
        assert!(expected > 0.0);
        assert_eq!(
            corrected_mi_f64(&joint, bins, bins, true).to_bits(),
            expected.to_bits()
        );
    }
    assert_eq!(
        wide.finite_f32_x.capacity() + wide.finite_f32_y.capacity(),
        0
    );
    assert_eq!(
        wide.finite_f64_x.capacity() + wide.finite_f64_y.capacity(),
        0
    );
}
