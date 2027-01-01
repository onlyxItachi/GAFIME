use super::*;
use MetricKernel::{MutualInfo, Pearson, Spearman, R2};
use PrecisionProfile::{Fp32, Fp64, Mixed};

fn values(profile: PrecisionProfile, row: CpuPrecisionSlice<'_>) -> Vec<f64> {
    match (profile, row) {
        (Fp32, CpuPrecisionSlice::F32(v)) => v.iter().copied().map(f64::from).collect(),
        (Mixed | Fp64, CpuPrecisionSlice::F64(v)) => v.to_vec(),
        _ => panic!("unexpected score precision"),
    }
}

#[test]
fn empty_or_constant_finite_ranges_survive_arbitrary_paired_masks() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for profile in [Fp32, Mixed, Fp64] {
        let features = [
            [nan, -0.0, 0.1, nan],
            [inf, 0.0, nan, 0.1],
            [-inf, 0.0, 0.1, -inf],
            [nan, -0.0, inf, nan],
            [nan, 0.0, 0.1, inf],
        ];
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            5,
            4,
            features.concat(),
            vec![3., nan, 2., 0., 2.],
        )
        .unwrap();
        let mut scratch = PrecisionScoreScratch::new(profile);
        let mut reference = PrecisionScoreScratch::new(profile);
        for col in 0..4 {
            // Column 0 has no finite values. Column 3 has one, but its
            // corresponding target is missing. Column 2 drops a finite Y.
            let metrics: &[_] = if col == 0 || profile == Mixed {
                &[R2, Spearman, MutualInfo, Pearson, Spearman]
            } else {
                &[Spearman, MutualInfo, Spearman]
            };
            assert!(skip_zero_unary(&m, col, metrics));
            for fixed in [false, true] {
                let scorer = ObservedScorer::new(&m, metrics, fixed, true);
                let row = scorer.score(&[col as u32], 8, &mut scratch).unwrap();
                let direct = score_precision_signal_metrics_into(
                    profile,
                    m.column(col),
                    m.target(),
                    metrics,
                    8,
                    fixed,
                    &mut reference,
                )
                .unwrap();
                for scores in [row, direct] {
                    assert_eq!(scores.len(), metrics.len());
                    assert!(values(profile, scores).iter().all(|v| v.to_bits() == 0));
                }
                if let Some(slot) = &scorer.ranks {
                    assert!(slot.get().is_none());
                }
            }
        }
        assert!(m.adaptive_target().get().is_none());
        assert!(!skip_zero_unary(&m, 4, &[Spearman]));
        let scorer = ObservedScorer::new(&m, &[Spearman], false, true);
        assert!(scorer.score(&[4], 8, &mut scratch).is_err());
        let wrong = if profile == Mixed { Fp32 } else { Mixed };
        assert!(scorer
            .score(&[0], 8, &mut PrecisionScoreScratch::new(wrong))
            .is_err());
    }
}

#[test]
fn constant_unary_keeps_raw_opposite_axis_moment_failures() {
    let metrics = &[R2, Spearman, Pearson, MutualInfo, R2];
    for profile in [Fp32, Mixed, Fp64] {
        let huge = if profile == Fp64 {
            f64::MAX
        } else {
            f64::from(f32::MAX)
        };
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            1,
            vec![0.1; 4],
            vec![huge, -huge, 0., 1.],
        )
        .unwrap();
        assert_eq!(skip_zero_unary(&m, 0, metrics), profile == Mixed);
        let mut scratch = PrecisionScoreScratch::new(profile);
        for fixed in [false, true] {
            let row =
                score_precision_continuous_combo_into(&m, &[0], metrics, 8, fixed, &mut scratch)
                    .unwrap();
            let scores = values(profile, row);
            for (metric, score) in metrics.iter().zip(scores) {
                if profile != Mixed && matches!(metric, Pearson | R2) {
                    assert!(score.is_nan());
                } else {
                    assert_eq!(score.to_bits(), 0);
                }
            }
        }
    }
    for rows in [(1 << 21) - 1, 1 << 21, (1 << 21) + 1, u64::MAX] {
        assert_eq!(zero_score_schedule(Mixed, rows, metrics), rows <= 1 << 21);
    }
}

#[test]
fn one_subnormal_step_prevents_a_constant_unary_proof() {
    for profile in [Fp32, Mixed, Fp64] {
        let step = if profile == Fp64 {
            f64::from_bits(1)
        } else {
            f64::from(f32::from_bits(1))
        };
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            1,
            vec![-0., 0., step, step],
            vec![-1., -1., 1., 1.],
        )
        .unwrap();
        assert!(!skip_zero_unary(&m, 0, &[Spearman]));
        let mut scratch = PrecisionScoreScratch::new(profile);
        let row =
            score_precision_continuous_combo_into(&m, &[0], &[Spearman], 8, false, &mut scratch)
                .unwrap();
        assert_eq!(values(profile, row), [1.]);
    }
}

#[test]
fn constant_unary_mi_keeps_the_range_but_never_publishes_an_order() {
    for profile in [Fp32, Mixed, Fp64] {
        for fixed in [false, true] {
            let mut m = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                4,
                1,
                vec![0.1; 4],
                vec![1., 2., 3., 4.],
            )
            .unwrap();
            score_precision_continuous_combo(&m, &[0], &[Spearman], 8, fixed).unwrap();
            assert!(m.can_reuse_projection());
            score_precision_continuous_combo(&m, &[0], &[MutualInfo, Spearman], 8, fixed).unwrap();
            assert!(!m.can_reuse_projection());
            assert!(m.adaptive_target().get().is_none());
            assert!(m.replace_target_f64(vec![0.]).is_err());
            assert!(!m.can_reuse_projection());
            m.replace_target_f64(vec![4., f64::NAN, 2., 1.]).unwrap();
            score_precision_continuous_combo(&m, &[0], &[MutualInfo, Spearman], 8, fixed).unwrap();
            assert!(m.can_reuse_projection());
        }
    }
}

#[test]
fn constant_mixed_unary_matches_slices_above_exact_midrank_cutoff() {
    // One row beyond the exact centered reduction. Sorted ties keep
    // the ordinary slice oracle cheap even in a debug build.
    let n = 300_080;
    let mut y = vec![f32::MAX; n];
    y[..n / 2].fill(-f32::MAX);
    let m =
        CpuPrecisionMatrix::from_row_major_f32(Mixed, n as u64, 1, vec![f32::MAX; n], y).unwrap();
    let metrics = &[Spearman, MutualInfo, Pearson, R2];
    assert!(skip_zero_unary(&m, 0, metrics));
    let mut scratch = PrecisionScoreScratch::new(Mixed);
    let mut reference = PrecisionScoreScratch::new(Mixed);
    let actual =
        score_precision_continuous_combo_into(&m, &[0], metrics, 8, false, &mut scratch).unwrap();
    let direct = score_precision_signal_metrics_into(
        Mixed,
        m.column(0),
        m.target(),
        metrics,
        8,
        false,
        &mut reference,
    )
    .unwrap();
    for row in [actual, direct] {
        let scores = row.as_f64().unwrap();
        assert_eq!(scores.len(), metrics.len());
        assert!(scores.iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn skipped_unary_leaves_observed_ranks_for_the_first_varying_column() {
    for profile in [Fp32, Mixed, Fp64] {
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            2,
            vec![7., -0., 7., 0., 7., 1., 7., 2.],
            vec![3., 3., 1., 0.],
        )
        .unwrap();
        let scorer = ObservedScorer::new(&m, &[Spearman], false, true);
        let slot = scorer.ranks.as_ref().unwrap();
        let mut scratch = PrecisionScoreScratch::new(profile);
        let first = scorer.score(&[0], 8, &mut scratch).unwrap();
        assert_eq!(values(profile, first)[0].to_bits(), 0);
        assert!(slot.get().is_none());
        let second = scorer.score(&[1], 8, &mut scratch).unwrap();
        assert_eq!(values(profile, second), [-1.]);
        match slot.get().unwrap() {
            AdaptiveTarget::F32(axis) => assert_eq!(axis.ranks, [2.5, 2.5, 1., 0.]),
            AdaptiveTarget::F64(axis) => assert_eq!(axis.ranks, [2.5, 2.5, 1., 0.]),
        }
        assert!(m.adaptive_target().get().is_none());
    }
}

#[test]
fn mixed_constant_mean_has_a_finite_exactness_limit() {
    let metrics = &[Pearson, R2, Spearman, MutualInfo];
    let limit = 1_u64 << 29;
    for rows in [(1 << 21) + 1, limit - 1, limit, limit + 1, u64::MAX] {
        assert_eq!(zero_unary_schedule(Mixed, rows, metrics), rows <= limit);
        assert!(!zero_score_schedule(Mixed, rows, metrics));
        for profile in [Fp32, Fp64] {
            assert!(!zero_unary_schedule(profile, rows, metrics));
        }
    }

    // X = Y = 2^24 - 1. Every proper partial sum is an exact integer
    // in binary64. Only the final addition rounds, regardless of grouping.
    let x = (1_u64 << 24) - 1;
    let n = (1_u64 << 53) / x + 1;
    assert_eq!(n, 536_870_945);
    assert!(!zero_unary_schedule(Mixed, n, &[Pearson, R2]));
    let exact = n * x;
    assert_eq!(exact - x, (1_u64 << 53) - 32);
    let rounded = (exact - x) as f64 + x as f64;
    assert_eq!(rounded as u64, exact + 1);
    let error = rounded / n as f64 - x as f64;
    assert_eq!(error, 1.0 / limit as f64);

    // All three centered moments sum n copies of the exact power 2^-58.
    let moment = n as f64 * (error * error);
    let r = crate::simd::finalize_correlation_f64(moment, moment, moment);
    assert_eq!(r, 1.0);
    assert_eq!(crate::simd::finalize_r2_f64(r), 1.0);
}
