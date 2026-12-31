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
