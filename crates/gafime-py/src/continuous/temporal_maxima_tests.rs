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
mod screened_device;
