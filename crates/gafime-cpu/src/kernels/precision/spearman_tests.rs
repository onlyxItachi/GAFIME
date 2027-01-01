//! Original stable rank materialization, kept independent of the fast path.
use super::*;

pub(super) fn original_f32(x: &[f32], y: &[f32]) -> f32 {
    let (x_values, y_values) = finite_pairs_f32(x, y);
    if x_values.is_empty() {
        return 0.0;
    }
    let x_positions = rank_positions_twice(&x_values);
    let y_positions = rank_positions_twice(&y_values);
    let x_ranks = x_positions
        .into_iter()
        .map(|position| position as f32 * 0.5)
        .collect::<Vec<_>>();
    let y_ranks = y_positions
        .into_iter()
        .map(|position| position as f32 * 0.5)
        .collect::<Vec<_>>();
    pearson_f32(&x_ranks, &y_ranks)
}

pub(super) fn original_mixed(x: &[f32], y: &[f32]) -> f64 {
    let (x_values, y_values) = finite_pairs_f32(x, y);
    if x_values.is_empty() {
        return 0.0;
    }
    let x_positions = rank_positions_twice(&x_values);
    let y_positions = rank_positions_twice(&y_values);
    let x_ranks = x_positions
        .into_iter()
        .map(|position| position as f64 * 0.5)
        .collect::<Vec<_>>();
    let y_ranks = y_positions
        .into_iter()
        .map(|position| position as f64 * 0.5)
        .collect::<Vec<_>>();
    pearson_f64(&x_ranks, &y_ranks)
}

pub(super) fn original_f64(x: &[f64], y: &[f64]) -> f64 {
    let (x_values, y_values) = finite_pairs_f64(x, y);
    if x_values.is_empty() {
        return 0.0;
    }
    let x_positions = rank_positions_twice(&x_values);
    let y_positions = rank_positions_twice(&y_values);
    let x_ranks = x_positions
        .into_iter()
        .map(|position| position as f64 * 0.5)
        .collect::<Vec<_>>();
    let y_ranks = y_positions
        .into_iter()
        .map(|position| position as f64 * 0.5)
        .collect::<Vec<_>>();
    pearson_f64(&x_ranks, &y_ranks)
}

fn compare_direct(x: &[f64], y: &[f64]) {
    assert_eq!(spearman_f64(x, y).to_bits(), original_f64(x, y).to_bits());
    let x = x.iter().map(|&v| v as f32).collect::<Vec<_>>();
    let y = y.iter().map(|&v| v as f32).collect::<Vec<_>>();
    assert_eq!(
        spearman_f32(&x, &y).to_bits(),
        original_f32(&x, &y).to_bits()
    );
    assert_eq!(
        spearman_mixed(&x, &y).to_bits(),
        original_mixed(&x, &y).to_bits()
    );
}

#[test]
fn standalone_preserves_old_bits_for_all_small_pair_masks_and_tails() {
    for mask in 0..1024 {
        let mut x = [-0.0, 0.0, 1.0, 1.0 + f64::EPSILON, -2.0];
        let mut y = [9.0, 1.0, 1.0, 0.0, -0.0];
        for (i, (a, b)) in x.iter_mut().zip(&mut y).enumerate() {
            if mask & (1 << i) != 0 {
                *a = f64::NAN;
            }
            if mask & (32 << i) != 0 {
                *b = f64::NEG_INFINITY;
            }
        }
        compare_direct(&x, &y);
    }
    for n in [0, 1, 2, 7, 8, 9, 511, 513, 8193] {
        let mut x = (0..n).map(|i| (i % 101) as f64).collect::<Vec<_>>();
        let y = (0..n).map(|i| (i * 17 % 43) as f64).collect::<Vec<_>>();
        compare_direct(&x, &y);
        compare_direct(&x, &vec![-0.0; n]);
        x.sort_by(f64::total_cmp);
        compare_direct(&x, &y);
        x.push(f64::INFINITY);
        compare_direct(&x, &y);
    }
}

#[test]
fn typed_rank_blocks_match_counts_and_reuse_the_index_buffer() {
    let mut x = vec![-0.0, 0.0, f64::from_bits(1), -f64::from_bits(1), f64::MAX];
    x.extend((0..137).map(|i| ((i * 53) % 7) as f64));
    let mut order = Vec::with_capacity(x.len());
    let addr = order.as_ptr();
    for _ in 0..2 {
        let narrow = rank_axis::<_, f32>(&x, &mut order);
        let wide = rank_axis::<_, f64>(&x, &mut order);
        assert_eq!(addr, order.as_ptr());
        for (i, &v) in x.iter().enumerate() {
            let lower = x.iter().filter(|&&z| z < v).count();
            let ties = x.iter().filter(|&&z| z == v).count();
            let twice = 2 * lower + ties - 1;
            assert_eq!(narrow[i], twice as f32 * 0.5);
            assert_eq!(wide[i], twice as f64 * 0.5);
        }
        x.reverse();
    }
}

fn compare_resident(matrix: &CpuPrecisionMatrix) {
    use MetricKernel::{MutualInfo, Spearman};
    let combos: &[&[u32]] = &[&[0], &[1], &[2], &[0, 1], &[3, 4]];
    for &combo in combos {
        let x = materialize_precision_combo(matrix, combo).unwrap();
        let expected = match (matrix.profile(), &x, matrix.target()) {
            (PrecisionProfile::Fp32, CpuPrecisionValues::F32(x), CpuPrecisionSlice::F32(y)) => {
                u64::from(original_f32(x, y).to_bits())
            }
            (PrecisionProfile::Mixed, CpuPrecisionValues::F32(x), CpuPrecisionSlice::F32(y)) => {
                original_mixed(x, y).to_bits()
            }
            (PrecisionProfile::Fp64, CpuPrecisionValues::F64(x), CpuPrecisionSlice::F64(y)) => {
                original_f64(x, y).to_bits()
            }
            _ => panic!("unexpected storage"),
        };
        for fixed in [false, true] {
            let metrics: &[_] = if fixed {
                &[Spearman, MutualInfo, Spearman]
            } else {
                &[Spearman]
            };
            let scores =
                score_precision_continuous_combo(matrix, combo, metrics, 4, fixed).unwrap();
            for i in [0, metrics.len() - 1] {
                let actual = match &scores {
                    CpuPrecisionValues::F32(v) => u64::from(v[i].to_bits()),
                    CpuPrecisionValues::F64(v) => v[i].to_bits(),
                };
                assert_eq!(actual, expected, "{combo:?} fixed={fixed}");
            }
        }
    }
}

#[test]
fn standalone_handles_warm_orders_filtered_interactions_and_target_changes() {
    use MetricKernel::{MutualInfo, Spearman};
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let huge = if profile == PrecisionProfile::Fp64 {
            1e200
        } else {
            1e21
        };
        let features = (0..513)
            .flat_map(|i| {
                let a = (i % 31) as f64;
                let b = (i * 19 % 71) as f64;
                let c = if i == 0 { f64::INFINITY } else { a };
                let d = match i {
                    0 => huge,
                    1 => -huge,
                    _ => b,
                };
                [a, b, c, d, d]
            })
            .collect();
        let mut y = (0..513).map(|i| (i % 53) as f64).collect::<Vec<_>>();
        y[0] = 1e6;
        let mut matrix =
            CpuPrecisionMatrix::from_row_major_f64(profile, 513, 5, features, y.clone()).unwrap();
        compare_resident(&matrix);
        assert!(matrix.adaptive_target().get().is_none());
        score_precision_continuous_combo(&matrix, &[0], &[Spearman, MutualInfo], 8, false).unwrap();
        assert!(matrix.adaptive_target().get().is_some());
        compare_resident(&matrix);
        y.reverse();
        matrix.replace_target_f64(y.clone()).unwrap();
        score_precision_continuous_combo(&matrix, &[1], &[MutualInfo], 4, false).unwrap();
        assert!(matrix.adaptive_target().get().is_some());
        compare_resident(&matrix);
        y[1] = f64::NAN;
        matrix.replace_target_f64(y).unwrap();
        compare_resident(&matrix);
        assert!(matrix.adaptive_target().get().is_none());
    }
}

#[test]
fn warm_ranks_do_not_escape_to_a_permuted_or_filtered_population() {
    use MetricKernel::{MutualInfo, Spearman};
    let y: Vec<_> = (0..7).map(f64::from).collect();
    let matrix =
        CpuPrecisionMatrix::from_row_major_f64(PrecisionProfile::Fp64, 7, 1, y.clone(), y.clone())
            .unwrap();
    score_precision_continuous_combo(&matrix, &[0], &[Spearman, MutualInfo], 4, false).unwrap();
    assert!(matrix.adaptive_target().get().is_some());
    let mut other = y.clone();
    other.reverse();
    let permuted = score_precision_signal(
        matrix.profile(),
        matrix.column(0),
        CpuPrecisionSlice::F64(&other),
        Spearman,
        4,
        false,
    )
    .unwrap();
    assert_eq!(permuted.f64(), Some(-1.0));

    let mut scratch = PrecisionScoreScratch::new(matrix.profile());
    other[2] = f64::INFINITY;
    let scorer = ObservedScorer::new(&matrix, &[Spearman], false, true);
    let filtered = scorer
        .score_signal(CpuPrecisionSlice::F64(&other), 4, &mut scratch)
        .unwrap();
    assert!(scorer.ranks.as_ref().unwrap().get().is_none());
    let CpuPrecisionSlice::F64(scores) = filtered else {
        panic!("wrong rank precision")
    };
    assert_eq!(scores, &[-1.0]);
}

#[test]
fn observed_workers_share_only_complete_target_ranks_within_one_execution() {
    use MetricKernel::{MutualInfo, Spearman};

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let huge = if profile == PrecisionProfile::Fp64 {
            1e200
        } else {
            1e21
        };
        let features = [
            [-0.0, 0.0, 0.0],
            [0.0, f64::NAN, huge],
            [2.0, 1.0, 1.0],
            [3.0, 2.0, -huge],
        ]
        .concat();
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            3,
            features,
            vec![-0.0, 0.0, 2.0, 3.0],
        )
        .unwrap();
        for sign in [1.0, -1.0] {
            if sign < 0.0 {
                matrix
                    .replace_target_f64(vec![0.0, -0.0, -2.0, -3.0])
                    .unwrap();
            }
            let fixed = sign < 0.0;
            let metrics: &[_] = if fixed {
                &[Spearman, MutualInfo]
            } else {
                &[Spearman]
            };
            let scorer = ObservedScorer::new(&matrix, metrics, fixed, true);
            let slot = scorer.ranks.as_ref().unwrap();
            let score = |combo: &[u32]| {
                let mut scratch = PrecisionScoreScratch::new(profile);
                match scorer.score(combo, 2, &mut scratch).unwrap() {
                    CpuPrecisionSlice::F32(row) => f64::from(row[0]),
                    CpuPrecisionSlice::F64(row) => row[0],
                }
            };

            // Dropping row 1 splits the zero tie. Slicing the global ranks
            // would give [0.5, 2, 3] instead of [0, 1, 2] for the first Y.
            // Squaring column 2 overflows on rows 1 and 3 in every profile.
            assert_eq!(score(&[1]), sign);
            assert_eq!(score(&[2, 2]), sign);
            assert!(slot.get().is_none());
            pool.broadcast(|_| {
                assert_eq!(score(&[0]), sign);
                assert_eq!(score(&[1]), sign);
                assert_eq!(score(&[2, 2]), sign);
            });
            assert!(scorer
                .score(&[0, 3], 2, &mut PrecisionScoreScratch::new(profile))
                .is_err());
            let expected = if sign > 0.0 {
                [0.5, 0.5, 2.0, 3.0]
            } else {
                [2.5, 2.5, 1.0, 0.0]
            };
            match (profile, slot.get().unwrap()) {
                (PrecisionProfile::Fp32, AdaptiveTarget::F32(axis)) => {
                    assert_eq!(axis.ranks, expected.map(|rank| rank as f32));
                }
                (PrecisionProfile::Mixed | PrecisionProfile::Fp64, AdaptiveTarget::F64(axis)) => {
                    assert_eq!(axis.ranks, expected);
                }
                _ => panic!("wrong observed target rank width"),
            }
            assert!(matrix.adaptive_target().get().is_none());
        }
    }
}

#[test]
fn observed_order_respects_payload_and_resident_ownership() {
    use MetricKernel::{MutualInfo, Pearson, Spearman};

    for (profile, bytes) in [
        (PrecisionProfile::Fp32, 4),
        (PrecisionProfile::Mixed, 8),
        (PrecisionProfile::Fp64, 8),
    ] {
        let limit = (MAX_TARGET_ORDER_BYTES / bytes) as u64;
        assert!(fits_observed_ranks(profile, limit));
        assert!(!fits_observed_ranks(profile, limit + 1));
        assert!(!fits_observed_ranks(profile, u64::MAX));
    }
    let y = vec![0.0, 1.0, 2.0, 3.0];
    let mut matrix =
        CpuPrecisionMatrix::from_row_major_f64(PrecisionProfile::Fp64, 4, 1, y.clone(), y).unwrap();
    assert!(ObservedScorer::new(&matrix, &[Spearman], false, false)
        .ranks
        .is_none());
    assert!(ObservedScorer::new(&matrix, &[Pearson], false, true)
        .ranks
        .is_none());
    assert!(
        ObservedScorer::new(&matrix, &[Spearman, MutualInfo], false, true)
            .ranks
            .is_none()
    );
    for metrics in [&[MutualInfo][..], &[Spearman, MutualInfo]] {
        let warm = matrix.clone();
        score_precision_continuous_combo(&warm, &[0], metrics, 2, false).unwrap();
        let resident = warm.adaptive_target().get().unwrap();
        let scorer = ObservedScorer::new(&warm, &[Spearman], false, true);
        let mut scratch = PrecisionScoreScratch::new(warm.profile());
        let CpuPrecisionSlice::F64(scores) = scorer.score(&[0], 2, &mut scratch).unwrap() else {
            panic!("expected fp64 scores");
        };
        assert_eq!(scores[0], 1.0);
        // Prefer reusable ranks. If only labels were retained, share
        // temporary ranks without replacing or extending the resident order.
        assert_eq!(
            scorer.ranks.as_ref().unwrap().get().is_some(),
            !metrics.contains(&Spearman)
        );
        let AdaptiveTarget::F64(axis) = resident else {
            panic!("expected fp64 target order");
        };
        assert_eq!(axis.ranks.is_empty(), !metrics.contains(&Spearman));
        assert_eq!(axis.labels.len(), 4);
    }
    matrix
        .replace_target_f64(vec![0.0, f64::NAN, 2.0, 3.0])
        .unwrap();
    let scorer = ObservedScorer::new(&matrix, &[Spearman], false, true);
    let slot = scorer.ranks.as_ref().unwrap();
    assert!(slot.get().is_none());
    scorer
        .score(&[0], 2, &mut PrecisionScoreScratch::new(matrix.profile()))
        .unwrap();
    let AdaptiveTarget::F64(axis) = slot.get().unwrap() else {
        panic!()
    };
    assert_eq!(axis.ranks, [0.0, 1.0, 2.0]);
    assert!(matrix.adaptive_target().get().is_none());
}

#[test]
fn repeated_standalone_or_fallback_spearman_reduces_once() {
    use std::cell::Cell;
    use MetricKernel::{MutualInfo, Spearman};
    for fixed in [false, true] {
        let calls = Cell::new(0);
        let mut out = Vec::new();
        score_metrics(
            &[Spearman, MutualInfo, Spearman],
            fixed,
            &mut out,
            || panic!("unexpected Pearson"),
            || {
                calls.set(calls.get() + 1);
                -0.25f32
            },
            || 0.0,
            |_| AdaptiveScores::default(),
        );
        assert_eq!(out, [-0.25, 0.0, -0.25]);
        assert_eq!(calls.get(), 1);
    }
}

#[test]
fn coverage_never_confuses_different_subsets_of_the_same_size() {
    // Test the gather separately from the rank oracle, which also uses it.
    for mask in 0..1024 {
        let mut x = [-0.0f64, 0.0, 1.0, 2.0, 1.0];
        let mut y = [9.0, -0.0, 1.0, 0.0, 0.0];
        for i in 0..5 {
            if mask & (1 << i) != 0 {
                x[i] = f64::NAN;
            }
            if mask & (32 << i) != 0 {
                y[i] = f64::NEG_INFINITY;
            }
        }
        let (a, b, covers) = collect_finite_pairs(&x, &y, f64::is_finite);
        let kept = (0..5).filter(|&i| x[i].is_finite() && y[i].is_finite());
        assert!(a
            .iter()
            .map(|x| x.to_bits())
            .eq(kept.clone().map(|i| x[i].to_bits())));
        assert!(b
            .iter()
            .map(|x| x.to_bits())
            .eq(kept.map(|i| y[i].to_bits())));
        assert_eq!(
            covers,
            b.len() == y.iter().filter(|v| v.is_finite()).count()
        );
    }
}

#[test]
fn filtered_target_order_requires_all_its_finite_values_in_source_order() {
    use MetricKernel::{MutualInfo, Spearman};

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let mut m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            3,
            [
                [0.0, 0.0, f64::NAN],
                [1.0, f64::INFINITY, 1.0],
                [2.0, 1.0, 3.0],
                [f64::INFINITY, 2.0, 2.0],
            ]
            .concat(),
            vec![f64::NAN, 1.0, 3.0, 2.0],
        )
        .unwrap();
        for sign in [1.0, -1.0] {
            let fixed = sign < 0.0;
            if fixed {
                m.replace_target_f64(vec![f64::NEG_INFINITY, -1.0, -3.0, -2.0])
                    .unwrap();
            }
            let metrics: &[_] = if fixed {
                &[Spearman, MutualInfo]
            } else {
                &[Spearman]
            };
            let scorer = ObservedScorer::new(&m, metrics, fixed, true);
            let slot = scorer.ranks.as_ref().unwrap();
            let score = |col| {
                let mut scratch = PrecisionScoreScratch::new(profile);
                match scorer.score(&[col], 8, &mut scratch).unwrap() {
                    CpuPrecisionSlice::F32(s) => f64::from(s[0]),
                    CpuPrecisionSlice::F64(s) => s[0],
                }
            };
            // Both drop a finite target. Their two-row orders are opposite.
            assert_eq!(score(0), sign);
            assert_eq!(score(1), -sign);
            assert!(slot.get().is_none());
            // Column two drops only the row that was unusable anyway.
            pool.broadcast(|_| {
                assert_eq!(score(2), sign);
                assert_eq!(score(1), -sign);
                assert_eq!(score(0), sign);
            });
            let expected = if fixed {
                [2.0, 0.0, 1.0]
            } else {
                [0.0, 2.0, 1.0]
            };
            match (profile, slot.get().unwrap()) {
                (PrecisionProfile::Fp32, AdaptiveTarget::F32(axis)) => {
                    assert_eq!(axis.ranks, expected.map(|v| v as f32))
                }
                (PrecisionProfile::Mixed | PrecisionProfile::Fp64, AdaptiveTarget::F64(axis)) => {
                    assert_eq!(axis.ranks, expected)
                }
                _ => panic!("unexpected rank storage"),
            }
            assert!(m.adaptive_target().get().is_none());
        }
    }
}

#[test]
fn overflow_can_only_drop_rows_already_missing_from_a_shared_target() {
    use MetricKernel::Spearman;

    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let huge = if profile == PrecisionProfile::Fp64 {
            1e200
        } else {
            1e21
        };
        let mut m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            6,
            1,
            vec![huge, -huge, 1.0, -1.0, 2.0, -2.0],
            vec![0.0; 6],
        )
        .unwrap();
        let nan = f64::NAN;
        let narrowed = if profile == PrecisionProfile::Fp64 {
            f64::INFINITY
        } else {
            f64::MAX
        };
        for (target, expected, publish) in [
            (vec![nan, 7.0, -0.0, 0.0, 1.0, 1.0], 1.0, false),
            (vec![nan, narrowed, -0.0, 0.0, 1.0, 1.0], 1.0, true),
            (vec![nan, nan, nan, 1.0, nan, nan], 0.0, false),
            (vec![nan; 6], 0.0, false),
        ] {
            m.replace_target_f64(target).unwrap();
            let scorer = ObservedScorer::new(&m, &[Spearman], false, true);
            let mut scratch = PrecisionScoreScratch::new(profile);
            let actual = match scorer.score(&[0, 0], 8, &mut scratch).unwrap() {
                CpuPrecisionSlice::F32(s) => f64::from(s[0]),
                CpuPrecisionSlice::F64(s) => s[0],
            };
            assert_eq!(actual, expected);
            assert_eq!(scorer.ranks.as_ref().unwrap().get().is_some(), publish);
        }
    }
}
