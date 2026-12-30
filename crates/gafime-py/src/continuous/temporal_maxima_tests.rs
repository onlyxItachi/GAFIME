use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const PROFILES: [PrecisionProfile; 3] = [
    PrecisionProfile::Fp32,
    PrecisionProfile::Mixed,
    PrecisionProfile::Fp64,
];

fn state(config: &EngineConfig, features: &[f64], target: &[f64]) -> ContinuousRunState {
    let input = if config.precision == PrecisionProfile::Fp64 {
        OwnedNumericInput::from_f64(config.precision, features.to_vec(), target.to_vec())
    } else {
        OwnedNumericInput::from_f32(
            config.precision,
            features.iter().map(|&x| x as f32).collect(),
            target.iter().map(|&y| y as f32).collect(),
        )
    }
    .unwrap();
    build_continuous_state(
        config,
        target.len() as u64,
        (features.len() / target.len()) as u32,
        input,
    )
    .unwrap()
}

fn compare_ranked<T: HostSignificanceScalar + Send + Sync + Into<f64>>(
    draw: &ContinuousRunState,
    config: &EngineConfig,
    scores: impl for<'a> Fn(CpuPrecisionSlice<'a>) -> Option<&'a [T]> + Sync,
) -> Vec<f64> {
    let complete = draw.complete_family().unwrap();
    let ids = complete.plan().metric_ids();
    let mut reference = vec![T::NEG_INFINITY; ids.len()];
    update_ranked_plan_maxima(&draw.backend, complete, ids, &mut reference).unwrap();

    // Count every borrowed resident score row. Split runs must use their
    // existing unary results and neither repeat nor sort any metric pass.
    let calls = AtomicUsize::new(0);
    let actual = generated_draw_maxima(draw, config, |row| {
        calls.fetch_add(1, Ordering::Relaxed);
        scores(row)
    })
    .unwrap();
    let unary = draw
        .screened
        .as_ref()
        .map_or(0, |s| s.unary_table.row_count());
    assert_eq!(
        calls.load(Ordering::Relaxed) + unary,
        complete.plan().planned_row_count() as usize
    );
    let actual = scores(precision_values_slice(&actual)).unwrap();
    assert_eq!(actual.len(), reference.len());
    // Exact widening preserves every finite f32 bit, signed zero and -inf.
    let actual = actual.iter().copied().map(Into::into).collect::<Vec<f64>>();
    for (&value, expected) in actual.iter().zip(reference) {
        let expected: f64 = expected.into();
        assert_eq!(value.to_bits(), expected.to_bits());
    }
    actual
}

fn check(draw: &ContinuousRunState, config: &EngineConfig) -> Vec<f64> {
    match draw.backend.precision() {
        PrecisionProfile::Fp32 => compare_ranked(draw, config, |row| row.as_f32()),
        PrecisionProfile::Mixed | PrecisionProfile::Fp64 => {
            compare_ranked(draw, config, |row| row.as_f64())
        }
    }
}

#[test]
fn negative_unary_pair_and_triple_winners_survive_screening_and_complete_draws() {
    // Independent balanced signs. Only the chosen product has nonzero
    // correlation with its negation. All other products are orthogonal.
    let features = (0..16)
        .flat_map(|i| (0..4).map(move |bit| if i & (1 << bit) == 0 { -1.0 } else { 1.0 }))
        .collect::<Vec<f64>>();
    for precision in PROFILES {
        let mut config = EngineConfig {
            precision,
            permutation_tests: 1,
            ..Default::default()
        };
        config.budget.max_comb_size = 3;
        config.budget.top_features_for_higher_k = 4;
        config.budget.max_combinations_per_k = 8;
        for k in 1..=3 {
            let target = features
                .as_chunks::<4>()
                .0
                .iter()
                .map(|row| -row[..k].iter().product::<f64>())
                .collect::<Vec<_>>();
            let mut draw = state(&config, &features, &target);
            assert!(draw.screened.is_some());
            let maxima = check(&draw, &config);
            assert_eq!(&maxima[..2], &[1.0, 1.0]);
            // Simulate the admitted combined plan used when retaining both
            // the screening table and higher-only plan costs too much.
            draw.screened = None;
            assert_eq!(check(&draw, &config), maxima);
        }
    }
}

#[test]
fn direct_and_seed_capped_maxima_keep_lanes_masks_and_mi_templates() {
    let mut features = Vec::new();
    let mut target = Vec::new();
    for i in 0..257 {
        target.push(if i == 59 {
            f64::INFINITY
        } else {
            f64::from(i % 37)
        });
        for j in 0..8 {
            features.push(if j >= 5 && i < j {
                f64::NAN
            } else {
                f64::from((i * (j + 2) + i / 7) % 29)
            });
        }
    }
    for precision in PROFILES {
        for (arity, mi_approximate, mi_bins) in
            [(1, false, 96), (3, true, 2), (3, true, 96), (3, false, 96)]
        {
            let mut config = EngineConfig {
                precision,
                permutation_tests: 1,
                random_seed: 71,
                mi_bins,
                mi_approximate,
                ..Default::default()
            };
            config.metric_ids.push(GAFIME_METRIC_PEARSON);
            config.budget.max_comb_size = arity;
            config.budget.top_features_for_higher_k = 5;
            config.budget.max_combinations_per_k = 6;
            let draw = state(&config, &features, &target);
            assert_eq!(draw.screened.is_some(), arity > 1);
            let maxima = check(&draw, &config);
            assert_eq!(maxima[0], maxima[4]);
            assert!(maxima[0].is_finite());
        }
    }
}

#[test]
fn single_metric_mi_distinguishes_planned_bins_and_fixed_normalization() {
    // Exactly 128 points admit four bins. Identical uniform axes yield
    // ln(b) - (b-1)^2/256 before fixed-width normalization by ln(b).
    let axis = (0..128).map(f64::from).collect::<Vec<_>>();
    for precision in PROFILES {
        let score = |mi_bins, mi_approximate| {
            let mut config = EngineConfig {
                precision,
                permutation_tests: 1,
                metric_ids: vec![gafime_types::GAFIME_METRIC_MUTUAL_INFO],
                mi_bins,
                mi_approximate,
                ..Default::default()
            };
            config.budget.max_comb_size = 1;
            check(&state(&config, &axis, &axis), &config)[0]
        };
        let two = score(2, true);
        let four = score(96, true);
        assert!(score(2, false) < four && four < two && two < score(96, false));
    }
}

#[test]
fn empty_pairs_and_constant_zero_are_distinct_from_failed_score_lanes() {
    for precision in PROFILES {
        let mut config = EngineConfig {
            precision,
            permutation_tests: 1,
            ..Default::default()
        };
        config.budget.max_comb_size = 1;
        let zeros = [-0.0, 0.0, -0.0, 0.0];
        let target = [0.0, 1.0, 2.0, 3.0];
        for features in [zeros, [f64::NAN; 4]] {
            let draw = state(&config, &features, &target);
            assert!(check(&draw, &config).iter().all(|x| x.to_bits() == 0));
        }

        // Overflow in the variance is an invalid score, not an empty
        // paired population. Mixed widens before squaring these f32 inputs.
        let huge = if precision == PrecisionProfile::Fp64 {
            f64::MAX
        } else {
            f64::from(f32::MAX)
        };
        let draw = state(&config, &[huge, -huge, huge, -huge], &target);
        let maxima = check(&draw, &config);
        assert!(maxima[1].is_finite());
        for value in [maxima[0], maxima[3]] {
            if precision == PrecisionProfile::Mixed {
                assert!(value.is_finite());
            } else {
                assert_eq!(value, f64::NEG_INFINITY);
            }
        }
    }
}

#[cfg(feature = "local-screened-device-maxima")]
mod screened_device {
    use super::*;
    use gafime_types::GAFIME_METRIC_MUTUAL_INFO;

    fn compare<T: HostSignificanceScalar + Send + Sync + Into<f64>>(
        draw: &ContinuousRunState,
        config: &EngineConfig,
        scores: impl for<'a> Fn(CpuPrecisionSlice<'a>) -> Option<&'a [T]> + Sync,
    ) {
        let full = draw.complete_family().unwrap();
        let ids = &config.metric_ids;
        let split = reusable_generated_screen(draw, full, ids).unwrap();
        assert!(reusable_generated_screen(draw, full, &ids[..ids.len() - 1]).is_none());
        let actual = generated_draw_maxima(draw, config, &scores).unwrap();
        let actual = scores(precision_values_slice(&actual)).unwrap();
        let mut incumbent = vec![T::NEG_INFINITY; ids.len()];
        update_ranked_plan_maxima(&draw.backend, full, ids, &mut incumbent).unwrap();

        // Compare both sets of unranked rows, IDs in seeded order, all score
        // lanes, and the maxima rebuilt without the ranked selection helper.
        let table = execute_prepared_continuous(&draw.backend, full).unwrap();
        let higher = execute_prepared_continuous(&draw.backend, &split.higher).unwrap();
        let mut oracle = vec![f64::NEG_INFINITY; ids.len()];
        let mut row = 0;
        let raw = T::metric_values(&table).unwrap();
        for part in [&split.unary_table, &higher] {
            let values = T::metric_values(part).unwrap();
            assert_eq!(values.len(), part.row_count() * ids.len());
            for j in 0..part.row_count() {
                assert_eq!(
                    combo_from_table(&table, row).unwrap(),
                    combo_from_table(part, j).unwrap()
                );
                for (index, &metric) in ids.iter().enumerate() {
                    let value: f64 = raw[row * ids.len() + index].into();
                    let other: f64 = values[j * ids.len() + index].into();
                    assert_eq!(value.to_bits(), other.to_bits());
                    if value.is_finite() {
                        let strength = match metric {
                            GAFIME_METRIC_PEARSON | GAFIME_METRIC_SPEARMAN => value.abs(),
                            GAFIME_METRIC_R2 | GAFIME_METRIC_MUTUAL_INFO => value,
                            _ => panic!("unknown metric"),
                        };
                        if strength > oracle[index] {
                            oracle[index] = strength
                        }
                    }
                }
                row += 1;
            }
        }
        assert_eq!(row, table.row_count());
        for side in [actual, &incumbent] {
            assert_eq!(side.len(), oracle.len());
            for (&item, &reference) in side.iter().zip(&oracle) {
                assert_eq!(Into::<f64>::into(item).to_bits(), reference.to_bits());
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Witness {
        UnaryWinner,
        PoisonedMeans,
        EmptyFamily,
    }

    // Two feature-only sentinels keep both magnitude bounds at one.
    // The 64 paired rows have independent signs. The first unary has
    // exact r = -1 when its denominator survives the selected lane.
    fn check_rank_presence(backend_kind: u32, precision: PrecisionProfile, witness: Witness) {
        let mut cfg = EngineConfig {
            backend_kind,
            precision,
            permutation_tests: 1,
            metric_ids: vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2],
            ..Default::default()
        };
        cfg.budget.max_comb_size = 2;
        cfg.budget.max_combinations_per_k = 2;
        cfg.budget.top_features_for_higher_k = 2;
        let mut x = vec![1., 1., -1., -1.];
        let mut y = vec![f64::NAN, f64::NAN];
        if witness == Witness::PoisonedMeans {
            // A nonfinite feature enters its resident mean even if the
            // corresponding row is absent from the paired population.
            // This makes every product invalid. With no paired samples
            // the score is finite zero, distinct from denominator failure.
            x.extend([f64::NAN; 4]);
            y.extend([1., -1.]);
        }
        let empty = witness == Witness::EmptyFamily;
        let (ex, ey) = if empty {
            // Keep the individual sums normal. With FP32 both the
            // unary and pair denominator products round to zero (2^-164
            // and 2^-220), so a bogus zero winner cannot hide.
            if precision == PrecisionProfile::Fp32 {
                (-28, -60)
            } else {
                // Give column 0 a nonzero resident mean without changing
                // any paired row. Products are then dominated by the
                // centered offset times column 1. Both unary products
                // (2^-1096) and the smaller pair product underflow.
                assert_eq!(precision, PrecisionProfile::Fp64);
                x[2] = 1.;
                (-494, -60)
            }
        } else {
            // With zero means, target SS = 2^-80. The product with
            // interaction SS is 2^-154 for FP32 storage (retained by
            // mixed), or 2^-1094 for FP64.
            (
                if precision == PrecisionProfile::Fp64 {
                    -255
                } else {
                    -20
                },
                -43,
            )
        };
        let sx = 2.0_f64.powi(ex);
        let sy = 2.0_f64.powi(ey);
        for i in 0..64 {
            let a = if i & 1 == 0 { -1. } else { 1. };
            let b = if i & 2 == 0 { -1. } else { 1. };
            x.extend([a * sx, b * sx]);
            y.push(-a * sy);
        }
        let draw = state(&cfg, &x, &y);
        let full = draw.complete_family().unwrap();
        let split = reusable_generated_screen(&draw, full, &cfg.metric_ids).unwrap();
        assert_eq!(split.higher.plan().planned_row_count(), 1);
        let finite = witness == Witness::PoisonedMeans || precision == PrecisionProfile::Mixed;
        for rank in [
            extremum_rank(GAFIME_METRIC_PEARSON, true),
            extremum_rank(GAFIME_METRIC_PEARSON, false),
            extremum_rank(GAFIME_METRIC_R2, true),
        ] {
            let mut result = PrecisionOwnedResultTable::new(
                precision,
                split.higher.ranked_result_capacity(rank).unwrap(),
                split.higher.result_max_arity(),
                split.higher.result_metric_count(),
            );
            let index =
                execute_extremum_into(&draw.backend, &split.higher, rank, &mut result).unwrap();
            assert_eq!(result.row_count(), usize::from(finite));
            let value = match precision {
                PrecisionProfile::Fp32 => {
                    f64::from(ranked_metric_value::<f32>(&result, index).unwrap())
                }
                _ => ranked_metric_value::<f64>(&result, index).unwrap(),
            };
            assert_eq!(value, if finite { 0. } else { f64::NEG_INFINITY });
        }
        let table = execute_prepared_continuous(&draw.backend, &split.higher).unwrap();
        assert_eq!(table.row_count(), 1);
        let check_score = |value: f64| {
            if finite {
                assert_eq!(value, 0.);
            } else {
                assert!(value.is_nan());
            }
        };
        match precision {
            PrecisionProfile::Fp32 => {
                let raw = f32::metric_values(&table).unwrap();
                assert_eq!(raw.len(), 2);
                for &score in raw {
                    check_score(f64::from(score));
                }
                compare(&draw, &cfg, |v| v.as_f32());
                let maxima = generated_draw_maxima(&draw, &cfg, |v| v.as_f32()).unwrap();
                let expected = if empty { f32::NEG_INFINITY } else { 1. };
                assert_eq!(
                    precision_values_slice(&maxima).as_f32().unwrap(),
                    &[expected; 2]
                );
            }
            _ => {
                let raw = f64::metric_values(&table).unwrap();
                assert_eq!(raw.len(), 2);
                for &score in raw {
                    check_score(score);
                }
                compare(&draw, &cfg, |v| v.as_f64());
                let maxima = generated_draw_maxima(&draw, &cfg, |v| v.as_f64()).unwrap();
                let expected = if empty { f64::NEG_INFINITY } else { 1. };
                assert_eq!(
                    precision_values_slice(&maxima).as_f64().unwrap(),
                    &[expected; 2]
                );
            }
        }
        eprintln!("screened {backend_kind} {precision:?} higher-only {witness:?} passed");
    }

    #[test]
    #[ignore = "requires GAFIME_DRAW_BACKEND with the explicit CUDA or ROCm ABI 1.1 payload"]
    fn generated_screen_matches_ranked_and_complete_tables() {
        let backend_kind = match std::env::var("GAFIME_DRAW_BACKEND").unwrap().as_str() {
            "cuda" => GAFIME_BACKEND_CUDA,
            "rocm" => GAFIME_BACKEND_ROCM,
            _ => panic!("expected cuda or rocm"),
        };
        for precision in PROFILES {
            for witness in [Witness::UnaryWinner, Witness::PoisonedMeans] {
                check_rank_presence(backend_kind, precision, witness);
            }
            if precision != PrecisionProfile::Mixed {
                check_rank_presence(backend_kind, precision, Witness::EmptyFamily);
            }
            for (rows, missing, bins, cap) in [
                (32, false, 2, 8),
                (127, false, 96, 6),
                (128, false, 96, 8),
                (257, true, 24, 6),
                (385, false, 12, 8),
            ] {
                let mut cfg = EngineConfig {
                    backend_kind,
                    precision,
                    permutation_tests: 1,
                    random_seed: 71,
                    mi_bins: bins,
                    mi_approximate: bins != 96,
                    ..Default::default()
                };
                cfg.budget.max_comb_size = 3;
                cfg.budget.max_combinations_per_k = cap;
                cfg.budget.top_features_for_higher_k = 5;
                let mut x = vec![];
                let mut y = vec![];
                for i in 0..rows {
                    let a = if i & 1 == 0 { -1. } else { 1. };
                    let b = if i & 2 == 0 { -1. } else { 1. };
                    let d = if i & 4 == 0 { -1. } else { 1. };
                    let z = f64::from((i * 27 + i / 3) % 31) - 15.;
                    x.extend([
                        a,
                        b,
                        -a,
                        d,
                        z,
                        a * b,
                        if missing && i % 7 == 1 {
                            f64::NAN
                        } else {
                            b * d
                        },
                        0.,
                    ]);
                    y.push(if missing && i == 113 {
                        f64::INFINITY
                    } else if rows % 2 == 0 {
                        -a * b
                    } else {
                        -b * d + z / 32.
                    });
                }
                let draw = state(&cfg, &x, &y);
                require_device_ranking(&draw.backend).unwrap();
                match precision {
                    PrecisionProfile::Fp32 => compare(&draw, &cfg, |v| v.as_f32()),
                    _ => compare(&draw, &cfg, |v| v.as_f64()),
                }
                eprintln!("screened {backend_kind} {precision:?} rows={rows} missing={missing} bins={bins} cap={cap}");
            }
        }
    }
}
