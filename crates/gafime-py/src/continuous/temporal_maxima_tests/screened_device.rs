use super::super::local_screened_device_maxima::reusable_generated_screen;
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
        let index = execute_extremum_into(&draw.backend, &split.higher, rank, &mut result).unwrap();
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

#[test]
#[ignore = "requires GAFIME_DRAW_BACKEND=cuda and the explicit CUDA ABI 1.1 payload"]
fn screened_cuda_draw_keeps_rank_admission_and_charges_only_actual_growth() {
    assert_eq!(std::env::var("GAFIME_DRAW_BACKEND").unwrap(), "cuda");
    let make_draw = |rows: usize, cols: usize, budget_mb: u64| {
        let mut cfg = EngineConfig {
            backend_kind: GAFIME_BACKEND_CUDA,
            precision: PrecisionProfile::Fp32,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            permutation_tests: 1,
            num_repeats: 1,
            graph_requested: false,
            ..Default::default()
        };
        cfg.budget.max_feature_candidate = -2;
        cfg.budget.max_comb_size = 2;
        cfg.budget.max_combinations_per_k = 5_000;
        cfg.budget.top_features_for_higher_k = 2;
        cfg.budget.vram_budget_mb = budget_mb;

        // All unary correlations are zero. Stable screening retains columns
        // 0 and 1 in either shuffle order. Their only product has r = -1.
        let mut x = vec![0.0_f32; rows * cols];
        let mut y = Vec::with_capacity(rows);
        for (i, row) in x.chunks_exact_mut(cols).enumerate() {
            row[0] = if i & 1 == 0 { -1.0 } else { 1.0 };
            row[1] = if i & 2 == 0 { -1.0 } else { 1.0 };
            y.push(-row[0] * row[1]);
        }
        let input = OwnedNumericInput::from_f32(cfg.precision, x, y).unwrap();
        let draw = build_continuous_state(&cfg, rows as u64, cols as u32, input).unwrap();
        require_device_ranking(&draw.backend).unwrap();
        let split = draw.screened.as_ref().unwrap();
        assert_eq!(split.unary_table.row_count(), cols);
        assert_eq!(split.higher.plan().planned_row_count(), 1);
        assert_eq!(
            draw.complete_family().unwrap().plan().planned_row_count(),
            cols as u64 + 1
        );
        (cfg, draw)
    };

    // Start each arm with only the unary screen resident. With CUDA's
    // optional rank cache, full standalone rank admission is 1,039,336 B.
    // Growing both 1,024-element buffers for the combined query peaks at
    // 1,051,532 B. Even without the 1,952 B cache that exceeds 1 MiB.
    // The pair-only rank reuses both buffers and peaks at 1,039,260 B.
    for budget in [1, 2] {
        let (cfg, control) = make_draw(244, 1_024, budget);
        let full = control.complete_family().unwrap();
        let rank = extremum_rank(GAFIME_METRIC_PEARSON, true);
        assert_eq!(full.ranked_result_capacity(rank).unwrap(), 1);
        let mut maxima = [f32::NEG_INFINITY];
        let result =
            update_ranked_plan_maxima(&control.backend, full, &cfg.metric_ids, &mut maxima);
        if budget == 1 {
            assert!(matches!(
                result,
                Err(PyBoundaryError::Orchestrator(
                    OrchestratorError::Unsupported(
                        "continuous execution device-memory peak exceeds budget.vram_budget_mb"
                    )
                ))
            ));
        } else {
            result.unwrap();
            assert_eq!(maxima, [1.0]);
        }
        drop(control);

        let (cfg, draw) = make_draw(244, 1_024, budget);
        let maxima = generated_draw_maxima(&draw, &cfg, |v| v.as_f32()).unwrap();
        assert_eq!(precision_values_slice(&maxima).as_f32().unwrap(), &[1.0]);
    }

    // Here the unranked complete plan fits (1,048,532 B), and ranking
    // only the pair fits (1,048,536 B). The required standalone full
    // rank forecast (1,048,612 B) exceeds 1 MiB by 36 B.
    let (cfg, draw) = make_draw(236, 1_067, 1);
    assert!(matches!(
        generated_draw_maxima(&draw, &cfg, |v| v.as_f32()),
        Err(PyBoundaryError::Orchestrator(
            OrchestratorError::Unsupported(
                "rank override device footprint exceeds budget.vram_budget_mb"
            )
        ))
    ));
    let higher = &draw.screened.as_ref().unwrap().higher;
    let low =
        execute_ranked_metric_extremum::<f32>(&draw.backend, higher, GAFIME_METRIC_PEARSON, false)
            .unwrap();
    assert_eq!(low, -1.0);
}
