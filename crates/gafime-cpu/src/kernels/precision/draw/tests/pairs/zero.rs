use super::*;
use crate::diagnostics::interaction_diagnostics_precision;
use PrecisionProfile::{Fp32, Fp64, Mixed};
use ProductShortcut::{Empty, ZeroOnFiniteRows};

#[test]
fn centered_zero_scores_preserve_partial_products_masks_and_empty_priority() {
    for profile in [Fp32, Mixed, Fp64] {
        let huge = if profile == Fp64 {
            f64::MAX
        } else {
            f64::from(f32::MAX)
        };
        // Columns 1 and 2 cancel in the mean but overflow when multiplied.
        // Column 3 has finite mean -MAX/8 and overflows on subtraction alone.
        let data = (0..8)
            .flat_map(|i| {
                let x = [huge, -huge, 1., -1., 0., -0., 3., -3.][i];
                let y = [huge, -huge, -huge, 0., 0., 0., 0., 0.][i];
                [3., x, x, y, f64::NAN, if i == 0 { f64::NAN } else { 1. }]
            })
            .collect();
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            8,
            6,
            data,
            (0..8).map(f64::from).collect(),
        )
        .unwrap();
        let metrics = &[MutualInfo, Spearman, Spearman, MutualInfo];
        for bad in [4, 5] {
            assert_eq!(product_shortcut(&matrix, &[bad, 0], metrics), Some(Empty));
            assert_eq!(
                product_shortcut(&matrix, &[0, bad], &[Pearson]),
                Some(Empty)
            );
        }
        for bad in [
            &[][..],
            &[0],
            &[0, 6],
            &[0, 1, u32::MAX],
            &[4, 0, 6],
            &[3, 1],
        ] {
            assert_eq!(product_shortcut(&matrix, bad, metrics), None);
        }
        let cases = [
            (&[0, 1, 2][..], 0),
            (&[1, 2, 0], 2),
            (&[0, 3], 1),
            (&[3, 0], 1),
            (&[0, 0], 0),
            (&[2, 1, 0, 2, 1], 2),
        ];
        for masked in [false, true] {
            if masked {
                matrix
                    .replace_target_f64(vec![f64::NAN, 3., -0., 1., f64::INFINITY, 0., -3., 2.])
                    .unwrap();
            }
            for (combo, overflows) in cases {
                assert_eq!(
                    product_shortcut(&matrix, combo, metrics),
                    Some(ZeroOnFiniteRows)
                );
                let diag =
                    interaction_diagnostics_precision(&matrix, combo, combo.len(), 1).unwrap();
                assert_eq!(diag[0].overflow_row_count, overflows);
                assert_eq!(diag[0].source_nonfinite, masked);
                let signal = materialize_precision_combo(&matrix, combo).unwrap();
                let nonfinite = match view(&signal) {
                    CpuPrecisionSlice::F32(v) => v.iter().filter(|v| !v.is_finite()).count(),
                    CpuPrecisionSlice::F64(v) => v.iter().filter(|v| !v.is_finite()).count(),
                };
                assert_eq!(nonfinite as u64, overflows);
                for fixed in [false, true] {
                    let mut scratch = PrecisionScoreScratch::new(profile);
                    let scores = score_precision_continuous_combo_into(
                        &matrix,
                        combo,
                        metrics,
                        16,
                        fixed,
                        &mut scratch,
                    )
                    .unwrap();
                    assert_eq!(bits(scores), vec![0; metrics.len()]);
                    assert!(
                        scratch.interaction_f32.is_empty() && scratch.interaction_f64.is_empty()
                    );
                    let budget = DrawOrderBudget::new(profile, 8, metrics, fixed, 2);
                    let y = shuffled_target(&matrix, 381);
                    let draw = PermutationTarget::new(
                        profile,
                        view(&y),
                        metrics,
                        16,
                        fixed,
                        DrawOrder::local(&budget),
                    );
                    assert!(!compare_product(&draw, &matrix, combo));
                    assert!(draw.axis.get().is_none());
                }
            }
        }
    }
}

#[test]
fn exact_centered_bound_excludes_tiny_factors_and_rounded_constant_means() {
    for profile in [Fp32, Mixed, Fp64] {
        let tiny = if profile == Fp64 {
            f64::from_bits(1)
        } else {
            f64::from(f32::from_bits(1))
        };
        let y: Vec<_> = (0..10).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect();
        let columns = [
            vec![0.1; 10],
            y.clone(),
            y.iter().map(|v| v * tiny).collect(),
            y.iter().map(|v| v * 0.).collect(),
        ];
        let storage = |v: Vec<f64>| {
            if profile == Fp64 {
                CpuPrecisionValues::F64(v)
            } else {
                CpuPrecisionValues::F32(v.into_iter().map(|x| x as f32).collect())
            }
        };
        let projected = CpuPrecisionMatrix::from_projected_columns(
            profile,
            10,
            4,
            storage(columns.concat()),
            storage(y.clone()),
        )
        .unwrap();
        let transposed = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            10,
            4,
            (0..10)
                .flat_map(|i| columns.each_ref().map(|c| c[i]))
                .collect(),
            y,
        )
        .unwrap();
        for matrix in [&projected, &transposed] {
            let metrics = &[Spearman, MutualInfo, Spearman];
            assert_eq!(product_shortcut(matrix, &[1, 2], metrics), None);
            assert_eq!(
                product_shortcut(matrix, &[1, 3], metrics),
                Some(ZeroOnFiniteRows)
            );
            // FP32 and FP64 row sums of ten copies of 0.1 round away from
            // the stored value. Mixed narrows the wider mean to its input.
            let pair = [0, 1];
            let exact = profile == Mixed;
            assert_eq!(
                product_shortcut(matrix, &pair, metrics),
                exact.then_some(ZeroOnFiniteRows)
            );
            let score =
                score_precision_continuous_combo(matrix, &pair, metrics, 16, false).unwrap();
            let rank = match view(&score) {
                CpuPrecisionSlice::F32(v) => f64::from(v[0]),
                CpuPrecisionSlice::F64(v) => v[0],
            };
            assert_eq!(
                rank,
                match profile {
                    Fp32 => -1.,
                    Mixed => 0.,
                    Fp64 => 1.,
                }
            );
        }
    }
}

#[test]
fn one_subnormal_step_changes_mixed_spearman() {
    // Both inputs are normal. Their exact midpoint narrows to the lower
    // (even) f32. The products -0 and 2^-149 have distinct ranks.
    let lo = f32::MIN_POSITIVE;
    let hi = f32::from_bits(lo.to_bits() + 1);
    let matrix = CpuPrecisionMatrix::from_row_major_f64(
        Mixed,
        2,
        2,
        vec![f64::from(lo), -1., f64::from(hi), 1.],
        vec![-1., 1.],
    )
    .unwrap();
    let combo = [0, 1];
    let metrics = &[Spearman];
    assert_eq!(matrix.column_centered_abs_max_f32(0).unwrap().to_bits(), 1);
    assert_eq!(product_shortcut(&matrix, &combo, metrics), None);
    let scored = score_precision_continuous_combo(&matrix, &combo, metrics, 16, false).unwrap();
    let CpuPrecisionSlice::F64(scores) = view(&scored) else {
        panic!("mixed metrics must retain their f64 output");
    };
    assert_eq!(scores, [1.0]);
}

#[test]
fn zero_product_does_not_hide_an_overflowing_opposite_variance() {
    for profile in [Fp32, Mixed, Fp64] {
        let huge = if profile == Fp64 {
            f64::MAX
        } else {
            f64::from(f32::MAX)
        };
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            4,
            2,
            vec![1., -1., 1., 1., 1., -1., 1., 1.],
            vec![huge, -huge, 0., 1.],
        )
        .unwrap();
        let metrics = &[R2, Spearman, Pearson, MutualInfo, R2];
        let got = score_precision_continuous_combo(&m, &[0, 1], metrics, 16, true).unwrap();
        let values: Vec<_> = match view(&got) {
            CpuPrecisionSlice::F32(v) => v.iter().copied().map(f64::from).collect(),
            CpuPrecisionSlice::F64(v) => v.to_vec(),
        };
        for i in [0, 2, 4] {
            if profile == Mixed {
                assert_eq!(values[i].to_bits(), 0);
            } else {
                assert!(values[i].is_nan());
            }
        }
        assert_eq!(values[1].to_bits() | values[3].to_bits(), 0);
        let budget = DrawOrderBudget::new(profile, 4, metrics, true, 3);
        let draw = PermutationTarget::new(
            profile,
            m.target(),
            metrics,
            16,
            true,
            DrawOrder::local(&budget),
        );
        assert_eq!(compare_product(&draw, &m, &[0, 1]), profile != Mixed);
        assert!(zero_score_schedule(profile, 1 << 21, &[Spearman]));
        assert!(!zero_score_schedule(profile, (1 << 21) + 1, &[Spearman]));
    }
}

#[test]
fn nonzero_constant_product_still_publishes_and_replays_ties() {
    for profile in [Fp32, Mixed, Fp64] {
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            258,
            2,
            [-1., -1., 1., 1.].repeat(129),
            (0..258).map(|i| f64::from(i % 7)).collect(),
        )
        .unwrap();
        let metrics = &[Spearman, MutualInfo];
        assert_eq!(product_shortcut(&m, &[0, 1], metrics), None);
        let mut budget = DrawOrderBudget::new(profile, 258, metrics, false, 3);
        let orders =
            UnaryOrders::for_permutations(&mut budget, &m, Vec::new(), PairOrders::Physical)
                .unwrap();
        for seed in [7, 8] {
            let y = shuffled_target(&m, seed);
            let draw = PermutationTarget::new(
                profile,
                view(&y),
                metrics,
                16,
                false,
                DrawOrder {
                    unary: Some(&orders),
                    seed,
                    ..DrawOrder::local(&budget)
                },
            );
            assert_eq!(compare_product(&draw, &m, &[0, 1]), seed == 7);
            assert_eq!(orders.initialized_pairs(&budget), 1);
        }
    }
}

#[test]
fn zero_pair_skips_only_the_missing_direction_in_a_partial_table() {
    let n = 137;
    let metrics = &[Spearman];
    for profile in [Fp32, Mixed, Fp64] {
        let y: Vec<_> = (0..n).map(|i| (i % 9) as f64).collect();
        let mut x = vec![3.; n * 64];
        for (row, &v) in x.as_chunks_mut::<64>().0.iter_mut().zip(&y) {
            row[62] = v;
        }
        let m = CpuPrecisionMatrix::from_row_major_f64(profile, n as u64, 64, x, y).unwrap();
        let mut budget = DrawOrderBudget::new(profile, n, metrics, false, 2);
        let orders =
            UnaryOrders::for_permutations(&mut budget, &m, Vec::new(), PairOrders::Physical)
                .unwrap();
        // The cold rank source leaves exactly the last directed pair out.
        assert_eq!(budget.pair_slots, 64 * 63 - 1);
        assert!(orders
            .signal_slot(SignalOrder::Pair(63, 62), &budget)
            .is_none());
        for seed in [31, 32] {
            let y = shuffled_target(&m, seed);
            let draw = PermutationTarget::new(
                profile,
                view(&y),
                metrics,
                16,
                false,
                DrawOrder {
                    unary: Some(&orders),
                    seed,
                    ..DrawOrder::local(&budget)
                },
            );
            // Neither publish nor borrow the reverse order, even once warm.
            let before = orders.initialized();
            assert!(!compare_product(&draw, &m, &[63, 62]));
            assert!(draw.axis.get().is_none());
            assert_eq!(orders.initialized(), before);
            assert_eq!(compare_product(&draw, &m, &[62, 63]), seed == 31);
            assert!(draw.cached().is_some());
            assert_eq!(orders.initialized_prefix(&budget), 1);
            assert_eq!(orders.initialized_pairs(&budget), 1);
        }
    }
}

#[test]
fn zero_pair_matches_striped_fixed_mi_with_a_masked_tail() {
    let n = 16_388;
    assert!(fixed_mi_stripes::for_rows(n).is_some());
    let metrics = &[MutualInfo];
    for profile in [Fp32, Mixed, Fp64] {
        // The last two centered columns multiply to Y on every retained
        // row. The first produces both signs of zero with the second.
        let x = [3., 1., 1., 3., 1., -1., 3., -1., 1., 3., -1., -1.].repeat(n / 4);
        let mut y = [1., -1., -1., 1.].repeat(n / 4);
        y[n - 1] = f64::NAN;
        let m = CpuPrecisionMatrix::from_row_major_f64(profile, n as u64, 3, x, y).unwrap();
        let mut scratch = PrecisionScoreScratch::new(profile);
        let control =
            score_precision_continuous_combo_into(&m, &[1, 2], metrics, 16, true, &mut scratch)
                .unwrap();
        assert!(match control {
            CpuPrecisionSlice::F32(v) => v[0].is_finite() && v[0] > 0.,
            CpuPrecisionSlice::F64(v) => v[0].is_finite() && v[0] > 0.,
        });
        let zero =
            score_precision_continuous_combo_into(&m, &[0, 1], metrics, 16, true, &mut scratch)
                .unwrap();
        assert_eq!(bits(zero), [0]);

        let budget = DrawOrderBudget::new(profile, n, metrics, true, 1);
        let draw = PermutationTarget::new(
            profile,
            m.target(),
            metrics,
            16,
            true,
            DrawOrder::local(&budget),
        );
        assert!(!compare_product(&draw, &m, &[0, 1]));
        assert!(compare_product(&draw, &m, &[1, 2]));
    }
}

#[test]
fn repeated_rank_rounding_does_not_displace_the_fp32_tie_check() {
    let n = 8192;
    let rank = (n - 1) as f32 * 0.5;
    assert_ne!((0..n).fold(0.0f32, |sum, _| sum + rank) / n as f32, rank);
    let m = CpuPrecisionMatrix::from_row_major_f32(
        Fp32,
        n as u64,
        2,
        [0., -1., 0., 1.].repeat(n / 2),
        (0..n).map(|i| (i % 7) as f32).collect(),
    )
    .unwrap();
    let metrics = &[Spearman];
    let budget = DrawOrderBudget::new(Fp32, n, metrics, false, 1);
    let draw = PermutationTarget::new(
        Fp32,
        m.target(),
        metrics,
        16,
        false,
        DrawOrder::local(&budget),
    );
    assert!(!compare_product(&draw, &m, &[0, 1]));
    assert_eq!(
        spearman_f32(&vec![0.; n], m.target_f32().unwrap()).to_bits(),
        0
    );
}

#[test]
fn zero_factor_keeps_seeded_family_hits_and_bootstrap_identity() {
    use crate::significance::{
        evaluate_precision_continuous_shortlist, evaluate_precision_with_adaptive_search,
        evaluate_precision_with_null_family, AdaptiveSearchSpec, SignificanceParams,
    };
    use gafime_orchestrator::plan::combos::{build_continuous_plan, ContinuousPlanRequest};
    use gafime_types::{GafimeRankSpec, GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_SPEARMAN};

    // The third column contributes only ties, including the triple. With
    // seed 381 only AB reaches A's absolute rank score, on the last draw.
    let a = [1., -1., 1., -1., 1., -1., 1., -1.];
    let b = [1., 1., -1., -1., 1., 1., -1., -1.];
    let combos = [
        vec![0],
        vec![1],
        vec![2],
        vec![0, 1],
        vec![0, 2],
        vec![1, 2],
        vec![0, 1, 2],
        vec![0, 1, 2],
    ];
    let ids = [41, 12, 9, 17, 22, 5, 2, u64::MAX];
    let search = AdaptiveSearchSpec {
        unary_features: &[2, 1, 0],
        candidate_feature_count: 3,
        max_arity: 3,
        max_combinations_per_arity: 3,
        top_features_for_higher_arity: 3,
        planning_seed_words: &[381],
    };
    for profile in [Fp32, Mixed, Fp64] {
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            8,
            3,
            (0..8).flat_map(|i| [a[i], b[i], 3.]).collect(),
            a.to_vec(),
        )
        .unwrap();
        let plan = build_continuous_plan(ContinuousPlanRequest {
            precision: profile,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: 8,
            n_features: 3,
            max_arity: 3,
            max_combinations_per_arity: 3,
            metric_ids: vec![GAFIME_METRIC_SPEARMAN, GAFIME_METRIC_MUTUAL_INFO],
            mi_bins: 4,
            rank: GafimeRankSpec::default(),
        })
        .unwrap();
        let metrics = &[Spearman, MutualInfo];
        let params = SignificanceParams {
            permutation_tests: 33,
            num_repeats: 4,
            random_seed: 381,
            mi_bins: 4,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        // This reference always materializes the entire family and uses
        // opaque slices, bypassing descriptor proofs and order replay.
        let reference =
            evaluate_precision_continuous_shortlist(&m, &combos, &ids, metrics, &params).unwrap();
        let observed: Vec<_> = combos
            .iter()
            .map(|c| score_precision_continuous_combo(&m, c, metrics, 4, false).unwrap())
            .collect();
        let fixed = evaluate_precision_with_null_family(
            &m, &combos, &observed, &ids, &plan, metrics, &params,
        )
        .unwrap();
        let adaptive = evaluate_precision_with_adaptive_search(
            &m, &combos, &observed, &ids, &plan, metrics, &params, &search,
        )
        .unwrap();
        for actual in [fixed, adaptive] {
            assert_eq!(actual.len(), combos.len());
            for (row, expected) in actual.iter().zip(&reference) {
                assert_eq!(row.candidate_id, expected.candidate_id);
                for (a, b) in [
                    (&row.pvalues, &expected.pvalues),
                    (&row.means, &expected.means),
                    (&row.stds, &expected.stds),
                ] {
                    assert_eq!(bits(view(a)), bits(view(b)));
                }
            }
            match view(&actual[0].pvalues) {
                CpuPrecisionSlice::F32(v) => assert_eq!(v[0], 2. / 34.),
                CpuPrecisionSlice::F64(v) => assert_eq!(v[0], 2. / 34.),
            }
            for row in &actual[6..] {
                match view(&row.pvalues) {
                    CpuPrecisionSlice::F32(v) => assert_eq!(v, &[1., 1.]),
                    CpuPrecisionSlice::F64(v) => assert_eq!(v, &[1., 1.]),
                }
            }
        }
    }
}
