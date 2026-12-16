//! Exact labels matter even when the correction clips both scores to zero.
use super::*;
use gafime_orchestrator::plan::combos::select_adaptive_mi_bins_for_backend;

#[test]
fn exact_labels_keep_rare_values_and_both_signs_of_zero() {
    let next = f64::from_bits(1.0f64.to_bits() + 1);
    let values = [next, -0.0, 1.0, 0.0, -0.0, 0.0, -0.0, 0.0];
    assert_eq!(
        adaptive_bin_indices(&values, 4),
        (vec![2, 0, 1, 0, 0, 0, 0, 0], 3)
    );
    assert_eq!(adaptive_bin_indices(&[0.0, -0.0], 2), (vec![0, 0], 1));
    assert_eq!(adaptive_bin_indices::<f32>(&[], 2), (vec![], 0));
}

#[test]
fn midrank_keeps_crossing_ties_whole_and_compacts_skipped_bins() {
    // With four bins, the eleven threes occupy positions 3..=13. Their
    // midpoint 8 falls exactly in raw bin 2. Raw bin 1 stays empty.
    let mut values = [3.0; 16];
    values[..5].copy_from_slice(&[5.0, 2.0, 0.0, 1.0, 4.0]);
    let mut expected = vec![1; 16];
    expected[..5].copy_from_slice(&[2, 0, 0, 0, 2]);
    assert_eq!(adaptive_bin_indices(&values, 4), (expected, 3));
}

// The separate legacy Core helper retains the original sort/dedup, binary
// search and stable (value, row) ordering. Compare its labels directly and
// use the precision estimators below, since legacy reduction widths differ.
fn original_labels(values: &[f32], bins: u32) -> (Vec<usize>, usize) {
    crate::kernels::adaptive_bin_indices(values, bins, true)
}

#[test]
fn labels_match_original_on_both_sides_of_each_template() {
    for &bins in MI_TEMPLATE_BIN_LEVELS {
        for cardinality in [1, bins - 1, bins, bins + 1, bins * 5 + 1] {
            let mut x: Vec<_> = (0..cardinality).rev().map(|i| i as f32).collect();
            x.extend((0..257).map(|i| ((i * 73) % cardinality) as f32));
            x.extend([-0.0, 0.0, -0.0]);
            let (labels, count) = original_labels(&x, bins);
            let expected = (
                labels.into_iter().map(|v| v as u8).collect::<Vec<_>>(),
                count,
            );
            assert_eq!(adaptive_bin_indices(&x, bins), expected);
            let wide: Vec<_> = x.iter().copied().map(f64::from).collect();
            assert_eq!(adaptive_bin_indices(&wide, bins), expected);
        }
    }
}

#[test]
fn public_scores_match_original_bits_after_joint_filtering() {
    // A missing pair can cross the 8 * bins^2 density boundary. The
    // requested ceiling is a u32 even though the largest template is 96.
    for (rows, requested) in [
        (0, 0),
        (1, 2),
        (127, 4),
        (128, 4),
        (2049, 20),
        (73728, u32::MAX),
    ] {
        let mut x: Vec<_> = (0..rows).map(|i| ((i * 53) % 257) as f32).collect();
        let mut y: Vec<_> = x.iter().map(|v| (v / 4.0).floor()).collect();
        let bins = select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CPU, rows as u64, requested);
        let (a, nx) = original_labels(&x, bins);
        let (b, ny) = original_labels(&y, bins);
        let mut joint = vec![0u32; nx * ny];
        for (a, b) in a.into_iter().zip(b) {
            joint[a * ny + b] += 1;
        }
        let narrow = corrected_mi_f32(&joint, nx, ny, false);
        let wide = corrected_mi_f64(&joint, nx, ny, false);
        if rows > 1 {
            assert!(narrow > 0.0 && wide > 0.0);
        }
        x.extend([f32::MAX, f32::NEG_INFINITY, f32::NAN]);
        y.extend([f32::INFINITY, f32::MIN, 0.0]);
        let x64: Vec<_> = x.iter().copied().map(f64::from).collect();
        let y64: Vec<_> = y.iter().copied().map(f64::from).collect();
        assert_eq!(
            mutual_info_f32(&x, &y, requested).to_bits(),
            narrow.to_bits()
        );
        assert_eq!(
            mutual_info_mixed(&x, &y, requested).to_bits(),
            wide.to_bits()
        );
        assert_eq!(
            mutual_info_f64(&x64, &y64, requested).to_bits(),
            wide.to_bits()
        );
    }
}

#[test]
fn integer_midpoint_precedes_rank_rounding_at_an_fp32_boundary() {
    // Three ordered blocks of sizes 8_388_609, 2, 8_388_609. The middle
    // block changes bin if its midpoint passes through the f32 rank lane.
    let rows = 16_777_220;
    let twice = 8_388_609 + 8_388_610;
    let rounded = f32::from_twice_rank(twice) * 2.0;
    assert_eq!(midpoint_bin(u128::from(twice), 2, rows), 0);
    assert_eq!(midpoint_bin(rounded as u128, 2, rows), 1);
    assert_eq!(f64::from_twice_rank(twice), 8_388_609.5);
}

#[test]
fn repeated_metrics_share_one_ordering_and_one_pearson_per_candidate() {
    use std::cell::Cell;
    use MetricKernel::{MutualInfo, Pearson, Spearman, R2};
    let pearson_calls = Cell::new(0);
    let adaptive_calls = Cell::new(0);
    let mut out = Vec::new();
    score_metrics(
        &[R2, MutualInfo, Spearman, MutualInfo, Pearson, Spearman],
        false,
        &mut out,
        || {
            pearson_calls.set(pearson_calls.get() + 1);
            -0.5f32
        },
        || panic!("repeated the standalone Spearman sort"),
        || panic!("used fixed-width MI for an adaptive request"),
        |share| {
            assert!(share);
            adaptive_calls.set(adaptive_calls.get() + 1);
            AdaptiveScores {
                mi: 0.75,
                spearman: Some(-1.0),
            }
        },
    );
    assert_eq!(out, [0.25, 0.75, -1.0, 0.75, -0.5, -1.0]);
    assert_eq!(pearson_calls.get(), 1);
    assert_eq!(adaptive_calls.get(), 1);
}

#[test]
fn sharing_preserves_every_rank_and_label_in_original_row_order() {
    let mut x = vec![-0.0, 1.0, 0.0, -0.0, f64::from_bits(1), -f64::from_bits(1)];
    x.extend((0..401).map(|i| ((i * 19) % 17) as f64));
    let ranks = rank_positions_twice(&x);
    for bins in [2, 8, 16, 24, 96] {
        let (labels, wide) = ranked_bins::<_, f64>(&x, bins);
        let (other_labels, narrow) = ranked_bins::<_, f32>(&x, bins);
        assert_eq!(labels, adaptive_bin_indices(&x, bins));
        assert_eq!(labels, other_labels);
        for (i, &position) in ranks.iter().enumerate() {
            assert_eq!(narrow[i].to_bits(), (position as f32 * 0.5).to_bits());
            assert_eq!(wide[i].to_bits(), (position as f64 * 0.5).to_bits());
        }
    }
}

fn score_bits(values: CpuPrecisionSlice<'_>) -> Vec<u64> {
    match values {
        CpuPrecisionSlice::F32(v) => v.iter().map(|n| u64::from(n.to_bits())).collect(),
        CpuPrecisionSlice::F64(v) => v.iter().map(|n| n.to_bits()).collect(),
    }
}

// Compute each metric independently without the joint schedule. MI uses
// the label-only traversal and Spearman uses the original stable sort.
fn standalone_bits(matrix: &CpuPrecisionMatrix, bins: u32, fixed: bool) -> Vec<u64> {
    use CpuPrecisionSlice::{F32, F64};
    match (matrix.profile(), matrix.column(0), matrix.target()) {
        (PrecisionProfile::Fp32, F32(x), F32(y)) => {
            let p = pearson_f32(x, y);
            let mi = if fixed {
                mutual_info_fixed_f32
            } else {
                mutual_info_f32
            };
            score_bits(F32(&[
                p,
                spearman_tests::original_f32(x, y),
                mi(x, y, bins),
                finalize_r2_f32(p),
            ]))
        }
        (PrecisionProfile::Mixed, F32(x), F32(y)) => {
            let p = pearson_mixed(x, y);
            let mi = if fixed {
                mutual_info_fixed_mixed
            } else {
                mutual_info_mixed
            };
            score_bits(F64(&[
                p,
                spearman_tests::original_mixed(x, y),
                mi(x, y, bins),
                crate::simd::finalize_r2_f64(p),
            ]))
        }
        (PrecisionProfile::Fp64, F64(x), F64(y)) => {
            let p = pearson_f64(x, y);
            let mi = if fixed {
                mutual_info_fixed_f64
            } else {
                mutual_info_f64
            };
            score_bits(F64(&[
                p,
                spearman_tests::original_f64(x, y),
                mi(x, y, bins),
                crate::simd::finalize_r2_f64(p),
            ]))
        }
        _ => panic!("incorrect resident profile"),
    }
}

fn compare_schedules(matrix: &CpuPrecisionMatrix, scratch: &mut PrecisionScoreScratch) {
    use MetricKernel::{MutualInfo, Pearson, Spearman, R2};
    let all = [Pearson, Spearman, MutualInfo, R2];
    let orders: &[&[usize]] = &[
        &[0, 1, 2, 3],
        &[2, 3, 1, 0],
        &[2, 1, 2, 1],
        &[1, 2],
        &[0, 3],
        &[1],
        &[2],
        &[],
    ];
    for (bins, fixed) in [(4, false), (u32::MAX, false), (8, true)] {
        let reference = standalone_bits(matrix, bins, fixed);
        for &indices in orders {
            let metrics: Vec<_> = indices.iter().map(|&i| all[i]).collect();
            let expected: Vec<_> = indices.iter().map(|&i| reference[i]).collect();
            let resident =
                score_precision_continuous_combo_into(matrix, &[0], &metrics, bins, fixed, scratch)
                    .unwrap();
            assert_eq!(score_bits(resident), expected, "{metrics:?}, fixed={fixed}");
            let arbitrary = score_precision_signal_metrics_into(
                matrix.profile(),
                matrix.column(0),
                matrix.target(),
                &metrics,
                bins,
                fixed,
                scratch,
            )
            .unwrap();
            assert_eq!(
                score_bits(arbitrary),
                expected,
                "{metrics:?}, fixed={fixed}"
            );
        }
    }
}

#[test]
fn ordered_score_vectors_match_standalone_metrics_across_replacements() {
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let mut scratch = PrecisionScoreScratch::new(profile);
        let mut x: Vec<_> = (0..513).map(|i| ((i * 31) % 67) as f64).collect();
        x[0] = -0.0;
        x[2] = f64::from_bits(1.0f64.to_bits() + 1);
        let y: Vec<_> = x.iter().map(|v| (v / 5.0).floor()).collect();
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            x.len() as u64,
            1,
            x.clone(),
            y.clone(),
        )
        .unwrap();
        compare_schedules(&matrix, &mut scratch);
        assert!(matrix.replace_target_f64(vec![0.0]).is_err());
        compare_schedules(&matrix, &mut scratch);
        for new_target in [vec![0.0; x.len()], vec![f64::NAN; x.len()], x.clone()] {
            matrix.replace_target_f64(new_target).unwrap();
            compare_schedules(&matrix, &mut scratch);
        }
        let mut y = y;
        x[3] = f64::NAN;
        y[3] = 1e9;
        x[17] = -1e9;
        y[17] = f64::INFINITY;
        let filtered =
            CpuPrecisionMatrix::from_row_major_f64(profile, x.len() as u64, 1, x, y).unwrap();
        compare_schedules(&filtered, &mut scratch);
    }
}
