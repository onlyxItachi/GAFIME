//! Structural admission before acquisition. Actual execution still plans
//! and validates the caller's complete feature order and device lifecycle.

use super::*;
use crate::plan::combos::{screening_prefix_plan, unranked_candidate_storage_bytes};

/// Simultaneous storage during screened analysis. The unary table lives
/// through the combined table write. Count descriptors of both retained plans.
pub fn screened_candidate_storage_bytes(
    precision: PrecisionProfile,
    unary_rows: u64,
    higher_descriptor_words: u64,
    combined_rows: u64,
    combined_max_arity: u32,
    metric_count: u32,
    retain_complete: bool,
) -> u64 {
    // One unary word per row, then the same higher-order descriptors.
    // Both owners coexist when the complete family is kept for statistics.
    let retained_complete_descriptor_words = if retain_complete {
        unary_rows.saturating_add(higher_descriptor_words)
    } else {
        0
    };
    unranked_candidate_storage_bytes(unary_rows, 0, 1, metric_count, precision).saturating_add(
        unranked_candidate_storage_bytes(
            combined_rows,
            higher_descriptor_words.saturating_add(retained_complete_descriptor_words),
            combined_max_arity,
            metric_count,
            precision,
        ),
    )
}

/// Check unranked continuous screening before GPU allocation. No executable
/// plan, feature identity, or descriptor-generation token leaves this check.
/// Per-launch admission still applies, including to dynamic retained buffers.
pub fn preflight_screened_continuous_execution(
    config: &EngineConfig,
    rows: u64,
    cols: u32,
) -> OrchestratorResult<()> {
    let backend = continuous_backend_kind(config)?;
    let Some(budget) = device_budget(config, backend) else {
        return Ok(());
    };
    let fixed = continuous_matrix_device_footprint_bytes(backend, config.precision, rows, cols);
    let candidates = config.effective_feature_candidate_count(cols);
    if candidates == 0 {
        return check_footprint(fixed, budget);
    }
    // Both orders are selections without replacement. Shuffling and
    // ranking change which columns fill these slots, never their counts.
    let unary_count = u64::from(candidates).min(config.budget.max_combinations_per_k) as u32;
    let higher_count = unary_count.min(config.budget.top_features_for_higher_k);
    let screened = config.budget.max_comb_size >= 2 && higher_count >= 2;

    let stage = |unary, higher, permutations| -> OrchestratorResult<CompiledPlan> {
        let request =
            continuous_plan_request(config, rows, cols, backend, GafimeRankSpec::default());
        let plan = screening_prefix_plan(request, unary, higher)?;
        let plan = configure_plan(config, backend, plan, permutations)?;
        check_footprint(
            continuous_plan_device_footprint_bytes(rows, cols, &plan, config.precision),
            budget,
        )?;
        ContinuousSchedule::for_plan(&plan)?;
        Ok(plan)
    };
    let unary = stage(unary_count, 0, !screened)?;
    if !screened {
        return Ok(());
    }
    // Screening already ran on this matrix before the observed launch.
    // Metal may overlap the two descriptor generations. Retained CUDA and
    // ROCm buffers can grow geometrically while an old allocation is live.
    let check_next = |next: &CompiledPlan| {
        check_footprint(
            screening_peak(&unary, next, config.precision, fixed),
            budget,
        )
    };
    if config.graph_requested {
        return check_next(&stage(unary_count, higher_count, true)?);
    }
    let higher = stage(0, higher_count, false)?;
    let complete = config.permutation_tests > 0 || config.num_repeats > 1;
    let rows_unary = unary.planned_row_count();
    let rows_combined = rows_unary.saturating_add(higher.planned_row_count());
    let split = screened_candidate_storage_bytes(
        config.precision,
        rows_unary,
        higher.logical_descriptor_words(),
        rows_combined,
        unary.max_arity().max(higher.max_arity()),
        higher.metric_count(),
        complete,
    );
    if split > DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES {
        // The split plan is dropped before use. Only the combined launch
        // replaces the unary buffers on this route.
        return check_next(&stage(unary_count, higher_count, true)?);
    }
    check_next(&higher)?;
    if complete {
        // Retained for the null family, not a third observed GPU launch.
        // Preparation still checks its standalone footprint. Resampled
        // plans and ranked projections enforce their own runtime peaks.
        stage(unary_count, higher_count, true)?;
    }
    Ok(())
}

fn screening_peak(
    unary: &CompiledPlan,
    next: &CompiledPlan,
    precision: PrecisionProfile,
    fixed: u64,
) -> u64 {
    let mut launches = continuous_plan_launch_footprint_shapes(unary, unary.rank(), 1);
    launches.extend(continuous_plan_launch_footprint_shapes(
        next,
        next.rank(),
        2,
    ));
    continuous_launch_sequence_peak_bytes(unary.backend_kind(), precision, fixed, launches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_types::{GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_PEARSON};

    fn gpu(backend_kind: BackendKind) -> EngineConfig {
        let mut cfg = EngineConfig {
            precision: PrecisionProfile::Fp32,
            backend_kind,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            num_repeats: 1,
            permutation_tests: 0,
            ..EngineConfig::default()
        };
        cfg.budget.max_feature_candidate = -1;
        cfg.budget.max_comb_size = 2;
        cfg.budget.max_combinations_per_k = 5_000;
        cfg.budget.top_features_for_higher_k = 45;
        cfg.budget.vram_budget_mb = 1;
        cfg
    }

    fn prefix(cfg: &EngineConfig, rows: u64, cols: u32, u: u32, h: u32) -> CompiledPlan {
        let request =
            continuous_plan_request(cfg, rows, cols, cfg.backend_kind, GafimeRankSpec::default());
        let plan = screening_prefix_plan(request, u, h).unwrap();
        plan.validate().unwrap();
        assert_eq!(plan.materialized_descriptor_words(), 0);
        assert_eq!(plan.retained_descriptor_metadata_words(), 0);
        plan
    }

    #[test]
    fn standalone_fits_but_replacement_peak_crosses_the_budget() {
        for (kind, rows, cols, peak) in [
            (GAFIME_BACKEND_CUDA, 245, 1024, 1_051_544),
            (GAFIME_BACKEND_ROCM, 247, 1024, 1_050_572),
            (GAFIME_BACKEND_METAL, 246, 1047, 1_048_648),
        ] {
            let cfg = gpu(kind);
            let ids: Vec<u32> = (0..cols).rev().collect();
            let unary = prepare_continuous_execution_for_feature_orders(
                &cfg,
                rows,
                cols,
                &ids,
                &[],
                true,
                false,
            )
            .unwrap();
            let higher = prepare_continuous_execution_for_feature_orders(
                &cfg,
                rows,
                cols,
                &[],
                &ids[..45],
                false,
                false,
            )
            .unwrap();
            let actual = continuous_staged_device_footprint_bytes(&[&unary, &higher]);
            assert_eq!(peak, actual);
            let fixed = continuous_matrix_device_footprint_bytes(kind, cfg.precision, rows, cols);
            assert_eq!(
                screening_peak(
                    &prefix(&cfg, rows, cols, cols, 0),
                    &prefix(&cfg, rows, cols, 0, 45),
                    cfg.precision,
                    fixed
                ),
                actual
            );
            assert_eq!(
                preflight_screened_continuous_execution(&cfg, rows, cols),
                Err(OrchestratorError::Unsupported(
                    "continuous plan device footprint exceeds budget.vram_budget_mb"
                ))
            );
            preflight_screened_continuous_execution(&cfg, rows - 1, cols).unwrap();
        }
    }

    #[test]
    fn graph_replacement_includes_the_screening_buffers() {
        for (kind, rows, cols, peak) in [
            (GAFIME_BACKEND_CUDA, 244, 1024, 1_051_532),
            (GAFIME_BACKEND_ROCM, 246, 1024, 1_050_564),
            (GAFIME_BACKEND_METAL, 256, 1010, 1_048_592),
        ] {
            let mut cfg = gpu(kind);
            cfg.graph_requested = true;
            cfg.budget.top_features_for_higher_k = 2;
            let ids = (0..cols).collect::<Vec<_>>();
            // Each plan fits by itself. No backend execution is needed
            // to check the descriptor and retained-buffer transitions.
            let prepare = |higher: &[u32]| {
                prepare_continuous_execution_for_feature_orders(
                    &cfg,
                    rows,
                    cols,
                    &ids,
                    higher,
                    true,
                    !higher.is_empty(),
                )
                .unwrap()
            };
            let unary = prepare(&[]);
            let combined = prepare(&ids[..2]);
            assert_eq!(
                continuous_staged_device_footprint_bytes(&[&unary, &combined]),
                peak
            );
            assert!(peak > 1024 * 1024);
            assert_eq!(
                preflight_screened_continuous_execution(&cfg, rows, cols),
                Err(OrchestratorError::Unsupported(
                    "continuous plan device footprint exceeds budget.vram_budget_mb"
                ))
            );
            preflight_screened_continuous_execution(&cfg, rows - 1, cols).unwrap();
        }
    }

    #[test]
    fn host_fallback_replaces_unary_with_combined_even_without_graphs() {
        // Model millions of rows of results without creating them. With
        // just one pair the standalone plans fit, but both retained buffers
        // have to double in capacity for the combined launch.
        let mut cfg = gpu(GAFIME_BACKEND_CUDA);
        cfg.budget.max_combinations_per_k = u64::MAX;
        cfg.budget.top_features_for_higher_k = 2;
        let rows = 64;
        for cols in [8_500_000, 9_000_000] {
            let n = u64::from(cols);
            let fixed = continuous_matrix_device_footprint_bytes(
                cfg.backend_kind,
                cfg.precision,
                rows,
                cols,
            );
            cfg.budget.vram_budget_mb = (fixed + 8 * n + 16).div_ceil(1024 * 1024);
            let fits_plain = cols == 8_500_000;
            for (permutations, repeats) in [(0, 1), (2, 1), (0, 2)] {
                cfg.permutation_tests = permutations;
                cfg.num_repeats = repeats;
                let retain = repeats > 1 || permutations > 0;
                let split =
                    screened_candidate_storage_bytes(cfg.precision, n, 2, n + 1, 2, 1, retain);
                assert_eq!(split, 60 * n + 40 + if retain { 4 * (n + 2) } else { 0 });
                let result = preflight_screened_continuous_execution(&cfg, rows, cols);
                if fits_plain && !retain {
                    assert_eq!(result, Ok(()));
                } else {
                    assert_eq!(
                        result,
                        Err(OrchestratorError::Unsupported(
                            "continuous plan device footprint exceeds budget.vram_budget_mb"
                        ))
                    );
                }
            }
        }
    }

    #[test]
    fn retained_null_family_is_not_a_third_observed_launch() {
        let mut cfg = gpu(GAFIME_BACKEND_METAL);
        cfg.budget.max_combinations_per_k = 124_750;
        cfg.budget.top_features_for_higher_k = 500;
        cfg.budget.vram_budget_mb = 2;
        cfg.num_repeats = 2;
        let (rows, cols) = (128, 500);
        let ids = (0..cols).collect::<Vec<_>>();
        let prepare = |u: &[u32], h: &[u32], retain| {
            prepare_continuous_execution_for_feature_orders(
                &cfg,
                rows,
                cols,
                u,
                h,
                !u.is_empty(),
                retain,
            )
            .unwrap()
        };
        let u = prepare(&ids, &[], false);
        let h = prepare(&[], &ids, false);
        let c = prepare(&ids, &ids, true);
        let budget = 2 * 1024 * 1024;
        assert!(continuous_staged_device_footprint_bytes(&[&u, &h]) <= budget);
        assert!(continuous_staged_device_footprint_bytes(&[&u, &h, &c]) > budget);
        preflight_screened_continuous_execution(&cfg, rows, cols).unwrap();
    }

    #[test]
    fn layouts_match_real_permuted_orders_without_retaining_ids() {
        for kind in [
            GAFIME_BACKEND_CUDA,
            GAFIME_BACKEND_ROCM,
            GAFIME_BACKEND_METAL,
        ] {
            for precision in [
                PrecisionProfile::Fp32,
                PrecisionProfile::Mixed,
                PrecisionProfile::Fp64,
            ] {
                if kind == GAFIME_BACKEND_METAL && precision != PrecisionProfile::Fp32 {
                    continue;
                }
                let mut cfg = gpu(kind);
                cfg.precision = precision;
                cfg.metric_ids.push(GAFIME_METRIC_MUTUAL_INFO);
                cfg.budget.max_comb_size = 5;
                cfg.budget.vram_budget_mb = 128;
                cfg.budget.max_combinations_per_k = 73;
                cfg.budget.top_features_for_higher_k = 9;
                let (rows, cols) = (111, 96);
                let ids: Vec<_> = (0..cols).rev().take(73).collect();
                let higher: Vec<_> = ids.iter().copied().step_by(7).take(9).collect();
                for (u, h, complete) in [(73, 0, false), (0, 9, false), (73, 9, true)] {
                    let actual = prepare_continuous_execution_for_feature_orders(
                        &cfg,
                        rows,
                        cols,
                        &ids[..u],
                        &higher[..h],
                        u != 0,
                        complete,
                    )
                    .unwrap();
                    let simulated = prefix(&cfg, rows, cols, u as u32, h as u32);
                    let real = actual.plan();
                    assert_eq!(simulated.chunks(), real.chunks());
                    assert_eq!(simulated.planned_row_count(), real.planned_row_count());
                    assert_eq!(
                        simulated.logical_descriptor_words(),
                        real.materialized_descriptor_words() as u64
                    );
                    assert_eq!(
                        continuous_plan_device_footprint_bytes(rows, cols, &simulated, precision),
                        continuous_plan_device_footprint_bytes(rows, cols, real, precision)
                    );
                    // Preflight cannot enable a generated unranked launch.
                    assert!(matches!(
                        prepare_continuous_plan(&cfg, rows, cols, kind, simulated, complete),
                        Err(OrchestratorError::Unsupported(
                            "generated public execution requires an explicit report rank cap"
                        ))
                    ));
                }
                for (graph, p, repeats) in
                    [(false, 0, 1), (true, 0, 1), (false, 3, 1), (false, 0, 2)]
                {
                    cfg.graph_requested = graph;
                    cfg.permutation_tests = p;
                    cfg.num_repeats = repeats;
                    preflight_screened_continuous_execution(&cfg, rows, cols).unwrap();
                }
            }
        }
    }

    #[test]
    fn largest_width_and_screened_storage_fallback_need_no_materialization() {
        let mut cfg = gpu(GAFIME_BACKEND_CUDA);
        cfg.budget.vram_budget_mb = u64::MAX;
        cfg.budget.max_combinations_per_k = 3;
        cfg.planning_seed_words = vec![201, 0, 7];
        preflight_screened_continuous_execution(&cfg, 64, u32::MAX).unwrap();
        cfg.budget.max_combinations_per_k = 13_417_000;
        cfg.budget.top_features_for_higher_k = 5200;
        // The split table exceeds 512 MiB while a complete table fits.
        preflight_screened_continuous_execution(&cfg, 64, 5200).unwrap();
        cfg.budget.max_combinations_per_k = u64::MAX;
        assert_eq!(
            preflight_screened_continuous_execution(&cfg, 64, 5200),
            Err(OrchestratorError::Unsupported(
                "unranked continuous candidate storage exceeds the host-memory budget"
            ))
        );
        cfg.budget.max_combinations_per_k = 0;
        assert_eq!(
            preflight_screened_continuous_execution(&cfg, 64, 8),
            Err(OrchestratorError::InvalidPlan(
                "continuous plan generated no chunks"
            ))
        );
        cfg.budget.max_combinations_per_k = 1;
        cfg.metric_ids = vec![u32::MAX];
        assert_eq!(
            preflight_screened_continuous_execution(&cfg, 64, 8),
            Err(OrchestratorError::InvalidPlan(
                "plan contains an unknown metric"
            ))
        );
    }
}
