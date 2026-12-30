use super::*;
use crate::plan::{combos::CombinationDescriptorSource, shapes};
use gafime_types::{
    GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2, GAFIME_METRIC_SPEARMAN,
};

const METRICS: [u32; 4] = [
    GAFIME_METRIC_R2,
    GAFIME_METRIC_MUTUAL_INFO,
    GAFIME_METRIC_SPEARMAN,
    GAFIME_METRIC_PEARSON,
];

fn rank(metric: u32, descending: bool) -> GafimeRankSpec {
    GafimeRankSpec {
        primary_metric: metric,
        descending: u32::from(descending),
        top_k: 1,
        ..Default::default()
    }
}

fn prepared(
    kind: BackendKind,
    precision: PrecisionProfile,
    streamed: bool,
) -> PreparedContinuousExecution {
    prepared_with_metrics(kind, precision, streamed, &METRICS)
}

fn prepared_with_metrics(
    kind: BackendKind,
    precision: PrecisionProfile,
    streamed: bool,
    metrics: &[u32],
) -> PreparedContinuousExecution {
    let config = EngineConfig {
        backend_kind: kind,
        precision,
        metric_ids: metrics.to_vec(),
        permutation_tests: 7,
        ..Default::default()
    };
    let request = continuous_plan_request(&config, 128, 3, kind, rank(metrics[0], true));
    let materialized = build_continuous_plan(request).unwrap();
    let plan = if streamed {
        // Force two small batches using the same three unary and three pair rows.
        let mut hints = Vec::new();
        for chunk in materialized.chunks() {
            let mut hint = shapes::default_shape_hint(kind, chunk.arity);
            hint.vendor_hint = 4;
            hints.push(hint);
        }
        CompiledPlan::from_combination_parts(
            kind,
            128,
            3,
            2,
            CombinationDescriptorSource::new(&[0, 1, 2], &[0, 1, 2]),
            metrics.to_vec(),
            materialized.chunks().to_vec(),
            hints,
            materialized.rank(),
            GafimePermutationSchedule::default(),
        )
    } else {
        materialized
    };
    prepare_continuous_plan(&config, 128, 3, kind, plan, true).unwrap()
}

#[derive(Default)]
struct Probe {
    kind: BackendKind,
    queries: Vec<u64>,
    last_peak: Option<GafimeLaunchProtocol>,
    launches: Vec<(Vec<u32>, u64)>,
    projected_peak: u64,
    full_peak: u64,
    unknown_projected_peak: bool,
    fail_query: bool,
    fail_at: Option<usize>,
    empty: bool,
}

impl Probe {
    // Synthetic signed scores follow the descriptor sums. Tied R2 and MI
    // exercise candidate-ID ordering across batches. The offset would be
    // lost if the mixed/fp64 route round-tripped through f32.
    unsafe fn winner(
        &mut self,
        typed: &GafimePrecisionLaunchProtocol,
    ) -> OrchestratorResult<Option<(u64, Vec<f64>)>> {
        // SAFETY: the caller forwards a live launch protocol for this call.
        let (base, ids, chunks, words, hints) = unsafe {
            let base = &*typed.base;
            (
                base,
                std::slice::from_raw_parts(base.metric_ids.ptr, base.metric_ids.len as usize),
                std::slice::from_raw_parts(base.chunks, base.chunk_count as usize),
                std::slice::from_raw_parts(base.combo_indices.ptr, base.combo_indices.len as usize),
                std::slice::from_raw_parts(base.shape_hints, base.shape_hint_count as usize),
            )
        };
        assert_eq!(base.rank.top_k, 1);
        if let Some(peak) = self.last_peak {
            // Compare the synchronous views only. Never dereference a saved pointer.
            assert_eq!(peak, *base, "launch changed after memory preflight");
        }
        if base.reserved[0] == 0 {
            assert_eq!(base.flags & GAFIME_LAUNCH_FLAG_GRAPH, 0);
        }
        assert_eq!(base.permutations, GafimePermutationSchedule::default());
        assert_eq!(
            base.flags & GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL != 0,
            base.reserved[0] != 0
        );
        self.launches.push((ids.to_vec(), base.reserved[0]));
        if self.fail_at == Some(self.launches.len()) {
            return Err(OrchestratorError::Unsupported("launch failed"));
        }
        if self.empty {
            return Ok(None);
        }
        let mut sums = Vec::new();
        for chunk in chunks {
            assert_eq!(hints[chunk.shape_hint_index as usize].vendor_hint, 4);
            let offset = chunk.descriptor_offset as usize;
            for combo in words[offset..]
                .chunks_exact(chunk.arity as usize)
                .take(chunk.combo_count as usize)
            {
                sums.push(combo.iter().sum::<u32>());
            }
        }
        let score = |id, sum| match id {
            GAFIME_METRIC_R2 => 0.5,
            GAFIME_METRIC_MUTUAL_INFO => 0.25,
            GAFIME_METRIC_PEARSON => 3.0 - 2.0 * f64::from(sum),
            _ => 2.0 * f64::from(sum) - 3.0 + 4.0 * f64::EPSILON,
        };
        let mut winner = 0;
        for row in 1..sums.len() {
            let next = score(base.rank.primary_metric, sums[row]);
            let best = score(base.rank.primary_metric, sums[winner]);
            let better = if base.rank.descending != 0 {
                next > best
            } else {
                next < best
            };
            if better {
                winner = row;
            }
        }
        let values = ids.iter().map(|&id| score(id, sums[winner])).collect();
        Ok(Some((winner as u64, values)))
    }
}

impl PrecisionComputeBackend for Probe {
    fn backend_kind(&self) -> BackendKind {
        self.kind
    }

    unsafe fn execution_device_memory_peak_bytes_v2(
        &mut self,
        _: &MatrixHandle,
        typed: &GafimePrecisionLaunchProtocol,
    ) -> OrchestratorResult<Option<u64>> {
        // SAFETY: the prepared launch owns its live base protocol.
        let base = unsafe { *typed.base };
        self.last_peak = Some(base);
        let count = base.metric_ids.len;
        self.queries.push(count);
        if self.fail_query {
            return Err(OrchestratorError::Unsupported("peak failed"));
        }
        if self.unknown_projected_peak && count == 1 {
            return Ok(None);
        }
        Ok(Some(if count == 1 {
            self.projected_peak
        } else {
            self.full_peak
        }))
    }

    unsafe fn execute_fp32(
        &mut self,
        _: &MatrixHandle,
        typed: &GafimePrecisionLaunchProtocol,
        result: &mut GafimeResultTable,
    ) -> OrchestratorResult<BackendExecutionStats> {
        // SAFETY: the caller provided live descriptors and writable output storage.
        let winner = unsafe { self.winner(typed) }?;
        result.row_count = u64::from(winner.is_some());
        if let Some((row, scores)) = winner {
            assert_eq!(result.capacity, 1);
            assert!(scores.len() <= result.metric_count as usize);
            // SAFETY: the single row fits the declared output capacity and stride.
            unsafe {
                *result.candidate_ids = row;
                for (i, value) in scores.into_iter().enumerate() {
                    *result.metric_values.add(i) = value as f32;
                }
            }
        }
        Ok(BackendExecutionStats {
            rows_written: result.row_count,
            ..Default::default()
        })
    }

    unsafe fn execute_f64(
        &mut self,
        _: &MatrixHandle,
        typed: &GafimePrecisionLaunchProtocol,
        result: &mut GafimeResultTableF64,
    ) -> OrchestratorResult<BackendExecutionStats> {
        // SAFETY: the caller provided live descriptors and writable output storage.
        let winner = unsafe { self.winner(typed) }?;
        result.row_count = u64::from(winner.is_some());
        if let Some((row, scores)) = winner {
            assert_eq!(result.capacity, 1);
            assert!(scores.len() <= result.metric_count as usize);
            // SAFETY: the single row fits the declared output capacity and stride.
            unsafe {
                *result.candidate_ids = row;
                std::ptr::copy_nonoverlapping(scores.as_ptr(), result.metric_values, scores.len());
            }
        }
        Ok(BackendExecutionStats {
            rows_written: result.row_count,
            ..Default::default()
        })
    }
}

fn query(
    prepared: &PreparedContinuousExecution,
    probe: &mut Probe,
    rank: GafimeRankSpec,
    project: bool,
) -> OrchestratorResult<Option<(u64, f64)>> {
    let matrix = MatrixHandle::host_with_precision(probe.kind, prepared.precision(), 128, 3);
    let original_column = || {
        prepared
            .plan()
            .metric_ids()
            .iter()
            .position(|&m| m == rank.primary_metric)
            .unwrap()
    };
    if prepared.precision() == PrecisionProfile::Fp32 {
        let mut result = OwnedBatchResultTable::new(1, 2, prepared.result_metric_count())?;
        // SAFETY: this owner backs all full-width slots for the synchronous probe.
        let column = unsafe {
            if project {
                prepared.execute_metric_extremum_fp32(rank, probe, &matrix, &mut result.raw)?
            } else {
                prepared.execute_precision_ranked_fp32(rank, probe, &matrix, &mut result.raw)?;
                original_column()
            }
        };
        Ok((result.raw.row_count > 0).then(|| {
            (
                result.candidate_ids[0],
                f64::from(result.metric_values[column]),
            )
        }))
    } else {
        let mut result = OwnedBatchResultTableF64::new(1, 2, prepared.result_metric_count())?;
        // SAFETY: this owner backs all full-width slots for the synchronous probe.
        let column = unsafe {
            if project {
                prepared.execute_metric_extremum_f64(rank, probe, &matrix, &mut result.raw)?
            } else {
                prepared.execute_precision_ranked_f64(rank, probe, &matrix, &mut result.raw)?;
                original_column()
            }
        };
        Ok((result.raw.row_count > 0)
            .then(|| (result.candidate_ids[0], result.metric_values[column])))
    }
}

#[test]
fn extrema_single_metric_keeps_generation_and_one_preflight_per_launch() {
    let ids = [GAFIME_METRIC_SPEARMAN];
    for (kind, profile) in [
        (GAFIME_BACKEND_CUDA, PrecisionProfile::Fp32),
        (GAFIME_BACKEND_ROCM, PrecisionProfile::Mixed),
        (GAFIME_BACKEND_CUDA, PrecisionProfile::Fp64),
        (GAFIME_BACKEND_METAL, PrecisionProfile::Fp32),
    ] {
        for streamed in [false, true] {
            let mut plan = prepared_with_metrics(kind, profile, streamed, &ids);
            let high = rank(ids[0], true);
            let budget =
                continuous_plan_device_footprint_bytes_for_rank(128, 3, plan.plan(), profile, high);
            let mut probe = Probe {
                kind,
                projected_peak: budget,
                ..Default::default()
            };
            plan.device_budget_bytes = Some(budget - 1);
            assert!(query(&plan, &mut probe, high, true).is_err());
            assert!(probe.queries.is_empty() && probe.launches.is_empty());

            plan.device_budget_bytes = Some(budget);
            let generation = if streamed {
                0
            } else {
                plan.descriptor_generation
            };
            let batches = if streamed { 2 } else { 1 };
            for descending in [true, false] {
                let spec = rank(ids[0], descending);
                let actual = query(&plan, &mut probe, spec, true).unwrap();
                assert_eq!(actual, query(&plan, &mut probe, spec, false).unwrap());
                let (winner, score) = actual.unwrap();
                assert_eq!(winner, if descending { 5 } else { 0 });
                assert_eq!(score.is_sign_positive(), descending);
            }
            assert_eq!(
                probe.launches,
                vec![(ids.to_vec(), generation); 4 * batches]
            );
            assert_eq!(probe.queries, vec![1; 4 * batches]);
            probe.queries.clear();
            probe.launches.clear();
            probe.projected_peak = budget + 1;
            assert!(query(&plan, &mut probe, high, true).is_err());
            assert_eq!(probe.queries, [1]);
            assert!(probe.launches.is_empty());
        }
    }
}

#[test]
fn extrema_match_full_rank_and_do_not_rebind_the_prepared_generation() {
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        for streamed in [false, true] {
            let plan = prepared(GAFIME_BACKEND_CUDA, profile, streamed);
            let mut probe = Probe {
                kind: GAFIME_BACKEND_CUDA,
                ..Default::default()
            };
            let batches = if streamed { 2 } else { 1 };
            for metric in METRICS {
                for descending in [true, false] {
                    let rank = rank(metric, descending);
                    let actual = query(&plan, &mut probe, rank, true).unwrap();
                    let token = probe.launches[0].1;
                    if !streamed && matches!(metric, GAFIME_METRIC_PEARSON | GAFIME_METRIC_SPEARMAN)
                    {
                        assert_ne!(token, 0);
                        assert_ne!(token, plan.descriptor_generation);
                    } else {
                        assert_eq!(token, 0);
                    }
                    assert_eq!(probe.launches, vec![(vec![metric], token); batches]);
                    assert_eq!(probe.queries, vec![1; batches]);
                    probe.launches.clear();
                    probe.queries.clear();
                    let reference = query(&plan, &mut probe, rank, false).unwrap();
                    let generation = if streamed {
                        0
                    } else {
                        plan.descriptor_generation
                    };
                    assert_eq!(
                        probe.launches,
                        vec![(METRICS.to_vec(), generation); batches]
                    );
                    assert_eq!(probe.queries, vec![4; batches]);
                    probe.launches.clear();
                    probe.queries.clear();
                    assert_eq!(actual, reference);
                    let epsilon = if profile == PrecisionProfile::Fp32 {
                        0.0
                    } else {
                        4.0 * f64::EPSILON
                    };
                    let expected = match metric {
                        GAFIME_METRIC_R2 => (0, 0.5),
                        GAFIME_METRIC_MUTUAL_INFO => (0, 0.25),
                        GAFIME_METRIC_PEARSON if descending => (0, 3.0),
                        GAFIME_METRIC_PEARSON => (5, -3.0),
                        _ if descending => (5, 3.0 + epsilon),
                        _ => (0, -3.0 + epsilon),
                    };
                    assert_eq!(actual, Some(expected));
                }
            }
            assert_eq!(plan.plan().permutations().permutation_count, 7);
            assert_eq!(plan.plan().metric_ids(), METRICS);
            if streamed {
                assert_eq!(plan.plan().materialized_descriptor_words(), 0);
            }
        }
    }
}

#[test]
fn signed_projections_borrow_the_prepared_axis_and_identify_each_plan_and_metric() {
    let ids = [
        GAFIME_METRIC_R2,
        GAFIME_METRIC_SPEARMAN,
        GAFIME_METRIC_MUTUAL_INFO,
        GAFIME_METRIC_PEARSON,
        GAFIME_METRIC_SPEARMAN,
    ];
    let mut generations = std::collections::BTreeSet::new();
    for kind in [GAFIME_BACKEND_CUDA, GAFIME_BACKEND_ROCM] {
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let mut probe = Probe {
                kind,
                ..Default::default()
            };
            let config = EngineConfig {
                backend_kind: kind,
                precision: profile,
                metric_ids: ids.to_vec(),
                permutation_tests: 7,
                ..Default::default()
            };
            // Reordering the same columns changes the words without changing the shape.
            for order in [[0, 1, 2], [2, 0, 1]] {
                let plan = prepare_continuous_execution_for_feature_orders(
                    &config, 128, 3, &order, &order, true, true,
                )
                .unwrap();
                assert_eq!(&plan.plan.combo_indices()[..3], &order);
                let original = plan.launch_protocol();
                assert_ne!(original.reserved[0], 0);
                assert!(generations.insert(original.reserved[0]));
                assert!(plan.pearson_generation.get().is_none());
                assert!(plan.spearman_generation.get().is_none());
                for column in [3, 1] {
                    let metric = ids[column];
                    let phases = [rank(metric, true), rank(metric, false)];
                    let mut expected = original;
                    expected.metric_ids = GafimeSliceU32 {
                        ptr: &plan.plan.metric_ids()[column],
                        len: 1,
                    };
                    expected.permutations = GafimePermutationSchedule::default();
                    expected.flags &= !GAFIME_LAUNCH_FLAG_GRAPH;
                    let mut winners = Vec::new();
                    for spec in phases {
                        winners.push(query(&plan, &mut probe, spec, true).unwrap());
                        let token = probe.launches.last().unwrap().1;
                        if spec.descending != 0 {
                            assert_ne!(token, 0);
                            assert!(generations.insert(token));
                            expected.reserved[0] = token;
                        }
                        expected.rank = spec;
                        assert_eq!(probe.last_peak, Some(expected));
                    }
                    assert_ne!(winners[0], winners[1]);
                    for (spec, actual) in phases.into_iter().zip(winners) {
                        assert_eq!(query(&plan, &mut probe, spec, false), Ok(actual));
                        let mut full = original;
                        full.rank = spec;
                        full.permutations = GafimePermutationSchedule::default();
                        assert_eq!(probe.last_peak, Some(full));
                    }
                }
                assert_eq!(plan.launch_protocol(), original);
            }
        }
    }
}

#[test]
fn opposite_rank_rechecks_budget_and_propagates_failures_before_retry() {
    for (kind, profile) in [
        (GAFIME_BACKEND_CUDA, PrecisionProfile::Fp32),
        (GAFIME_BACKEND_ROCM, PrecisionProfile::Mixed),
    ] {
        let mut plan = prepared(kind, profile, false);
        let high = rank(GAFIME_METRIC_PEARSON, true);
        let low = rank(GAFIME_METRIC_PEARSON, false);
        let budget =
            continuous_plan_device_footprint_bytes_for_rank(128, 3, plan.plan(), profile, high);
        plan.device_budget_bytes = Some(budget);
        let mut probe = Probe {
            kind,
            projected_peak: budget,
            ..Default::default()
        };
        assert_eq!(query(&plan, &mut probe, high, true), Ok(Some((0, 3.0))));
        let token = probe.launches[0].1;
        assert_ne!(token, 0);
        probe.projected_peak += 1;
        assert!(matches!(
            query(&plan, &mut probe, low, true),
            Err(OrchestratorError::Unsupported(_))
        ));
        assert_eq!(probe.last_peak.unwrap().reserved[0], token);
        probe.projected_peak = budget;
        probe.fail_query = true;
        assert_eq!(
            query(&plan, &mut probe, low, true),
            Err(OrchestratorError::Unsupported("peak failed"))
        );
        assert_eq!(probe.launches.len(), 1);
        probe.fail_query = false;
        probe.fail_at = Some(2);
        assert_eq!(
            query(&plan, &mut probe, low, true),
            Err(OrchestratorError::Unsupported("launch failed"))
        );
        assert_eq!(query(&plan, &mut probe, low, true), Ok(Some((5, -3.0))));
        assert_eq!(probe.queries, [1; 5]);
        assert_eq!(
            probe.launches,
            vec![(vec![GAFIME_METRIC_PEARSON], token); 3]
        );
    }
}

#[test]
fn exhausted_generations_leave_full_and_projected_descriptors_uncached() {
    let counter = AtomicU64::new(u64::MAX - 1);
    assert_eq!(take_generation(&counter), u64::MAX - 1);
    assert_eq!(take_generation(&counter), u64::MAX);
    let kind = GAFIME_BACKEND_ROCM;
    let mut plan = prepared(kind, PrecisionProfile::Fp64, false);
    plan.descriptor_generation = take_generation(&counter);
    plan.pearson_generation
        .set(take_generation(&counter))
        .unwrap();
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    let full = plan.launch_protocol();
    assert_eq!(full.reserved[0], 0);
    assert_eq!(full.flags & GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL, 0);
    let mut probe = Probe {
        kind,
        ..Default::default()
    };
    let low = rank(GAFIME_METRIC_PEARSON, false);
    assert_eq!(query(&plan, &mut probe, low, true), Ok(Some((5, -3.0))));
    assert_eq!(query(&plan, &mut probe, low, false), Ok(Some((5, -3.0))));
    assert_eq!(probe.queries, [1, 4]);
    assert!(probe.launches.iter().all(|(_, token)| *token == 0));
}

#[test]
fn extrema_require_explicit_one_winner_without_ties() {
    let plan = prepared(GAFIME_BACKEND_ROCM, PrecisionProfile::Fp64, false);
    let mut probe = Probe {
        kind: GAFIME_BACKEND_ROCM,
        ..Default::default()
    };
    let one = rank(GAFIME_METRIC_PEARSON, true);
    for invalid in [
        GafimeRankSpec { top_k: 0, ..one },
        GafimeRankSpec { top_k: 2, ..one },
        GafimeRankSpec {
            include_ties: 1,
            ..one
        },
        GafimeRankSpec {
            primary_metric: u32::MAX,
            ..one
        },
    ] {
        assert!(query(&plan, &mut probe, invalid, true).is_err());
    }
    assert!(probe.queries.is_empty());
    assert!(probe.launches.is_empty());
}

#[test]
fn extrema_reject_incompatible_inputs_before_even_querying_peak() {
    let metal = GAFIME_BACKEND_METAL;
    let cuda = GAFIME_BACKEND_CUDA;
    let fp32 = PrecisionProfile::Fp32;
    let plan = prepared(metal, fp32, false);
    assert!(plan.device_budget_bytes.is_some());
    let rank = rank(GAFIME_METRIC_PEARSON, false);
    let mut probe = Probe {
        kind: metal,
        fail_query: true,
        ..Default::default()
    };
    for (backend, kind, rows, cols, width) in [
        (cuda, cuda, 128, 3, 4),
        (cuda, metal, 128, 3, 4),
        (metal, cuda, 128, 3, 4),
        (metal, metal, 127, 3, 4),
        (metal, metal, 128, 1, 4),
        (metal, metal, 128, 3, 1),
    ] {
        probe.kind = backend;
        let matrix = MatrixHandle::host_with_precision(kind, fp32, rows, cols);
        let mut result = OwnedBatchResultTable::new(1, 2, plan.result_metric_count()).unwrap();
        result.raw.metric_count = width;
        // SAFETY: the synchronous mock has full storage even for the short stride.
        let error = unsafe {
            plan.execute_metric_extremum_fp32(rank, &mut probe, &matrix, &mut result.raw)
        };
        assert!(matches!(error, Err(OrchestratorError::InvalidPlan(_))));
    }

    probe.kind = cuda;
    let precision = PrecisionProfile::Mixed;
    let plan = prepared(cuda, precision, false);
    let matrix = MatrixHandle::host_with_precision(cuda, precision, 128, 3);
    let mut result = OwnedBatchResultTableF64::new(1, 2, plan.result_metric_count()).unwrap();
    result.raw.capacity = 0;
    // SAFETY: all buffers are live, even though the header declares no capacity.
    let error =
        unsafe { plan.execute_metric_extremum_f64(rank, &mut probe, &matrix, &mut result.raw) };
    assert!(matches!(error, Err(OrchestratorError::InvalidPlan(_))));
    let mut generated = prepared(cuda, precision, true);
    generated.plan = generated.plan.with_flags(GAFIME_LAUNCH_FLAG_GRAPH);
    assert!(matches!(
        query(&generated, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported(_))
    ));
    assert!(probe.queries.is_empty());
    assert!(probe.launches.is_empty());
}

#[test]
fn metal_graph_flag_remains_unsupported_before_any_projection() {
    let kind = GAFIME_BACKEND_METAL;
    let rank = rank(GAFIME_METRIC_PEARSON, false);
    let mut probe = Probe {
        kind,
        ..Default::default()
    };
    for ids in [&METRICS[..], &[GAFIME_METRIC_PEARSON]] {
        let mut plan = prepared_with_metrics(kind, PrecisionProfile::Fp32, false, ids);
        plan.plan = plan.plan.with_flags(GAFIME_LAUNCH_FLAG_GRAPH);
        assert!(matches!(
            query(&plan, &mut probe, rank, true),
            Err(OrchestratorError::Unsupported(_))
        ));
    }
    assert!(probe.queries.is_empty());
    assert!(probe.launches.is_empty());
}

#[test]
fn materialized_observation_keeps_its_graph_when_maxima_run_eagerly() {
    let kind = GAFIME_BACKEND_ROCM;
    let rank = rank(GAFIME_METRIC_PEARSON, false);
    let mut probe = Probe {
        kind,
        ..Default::default()
    };
    for ids in [&METRICS[..], &[GAFIME_METRIC_PEARSON]] {
        let mut plan = prepared_with_metrics(kind, PrecisionProfile::Mixed, false, ids);
        plan.plan = plan.plan.with_flags(GAFIME_LAUNCH_FLAG_GRAPH);
        assert_eq!(query(&plan, &mut probe, rank, true), Ok(Some((5, -3.0))));
        let generation = probe.launches[0].1;
        assert_ne!(generation, 0);
        assert_eq!(generation == plan.descriptor_generation, ids.len() == 1);
        if ids.len() > 1 {
            assert_eq!(probe.last_peak.unwrap().flags & GAFIME_LAUNCH_FLAG_GRAPH, 0);
        }
        assert_eq!(probe.launches, [(vec![GAFIME_METRIC_PEARSON], generation)]);
        assert_ne!(plan.plan.flags() & GAFIME_LAUNCH_FLAG_GRAPH, 0);
        probe.launches.clear();
    }
}

#[test]
fn extrema_preserve_empty_rows_and_propagate_a_late_batch_failure() {
    for streamed in [false, true] {
        let plan = prepared(GAFIME_BACKEND_ROCM, PrecisionProfile::Mixed, streamed);
        let mut probe = Probe {
            kind: GAFIME_BACKEND_ROCM,
            empty: true,
            ..Default::default()
        };
        let rank = rank(GAFIME_METRIC_SPEARMAN, false);
        assert_eq!(query(&plan, &mut probe, rank, true), Ok(None));
        probe.empty = false;
        probe.launches.clear();
        probe.fail_at = Some(if streamed { 2 } else { 1 });
        assert_eq!(
            query(&plan, &mut probe, rank, true),
            Err(OrchestratorError::Unsupported("launch failed"))
        );
    }
}

#[test]
fn extrema_check_original_static_budget_and_projected_runtime_growth() {
    let mut plan = prepared(GAFIME_BACKEND_CUDA, PrecisionProfile::Fp32, false);
    let mut probe = Probe {
        kind: GAFIME_BACKEND_CUDA,
        projected_peak: u64::MAX,
        ..Default::default()
    };
    let rank = rank(GAFIME_METRIC_PEARSON, true);
    let full = continuous_plan_device_footprint_bytes_for_rank(
        128,
        3,
        plan.plan(),
        plan.precision(),
        rank,
    );
    plan.device_budget_bytes = Some(full - 1);
    assert!(matches!(
        query(&plan, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported(_))
    ));
    assert!(probe.queries.is_empty());
    plan.device_budget_bytes = Some(full);
    assert!(matches!(
        query(&plan, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported(_))
    ));
    assert_eq!(probe.queries, [1]);
    assert!(probe.launches.is_empty());
}

#[test]
fn extrema_metal_overlap_checks_the_original_route_and_propagates_peak_errors() {
    let plan = prepared(GAFIME_BACKEND_METAL, PrecisionProfile::Fp32, false);
    let mut probe = Probe {
        kind: GAFIME_BACKEND_METAL,
        projected_peak: u64::MAX,
        ..Default::default()
    };
    let rank = rank(GAFIME_METRIC_PEARSON, false);
    assert_eq!(query(&plan, &mut probe, rank, true), Ok(Some((5, -3.0))));
    assert_eq!(probe.queries, [1, 4]);
    assert_eq!(
        probe.launches,
        [(METRICS.to_vec(), plan.descriptor_generation)]
    );
    probe.launches.clear();
    probe.full_peak = u64::MAX;
    assert!(matches!(
        query(&plan, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported(_))
    ));
    probe.full_peak = 0;
    probe.fail_query = true;
    assert_eq!(
        query(&plan, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported("peak failed"))
    );
    assert!(probe.launches.is_empty());
    probe.fail_query = false;
    probe.projected_peak = 0;
    assert_eq!(query(&plan, &mut probe, rank, true), Ok(Some((5, -3.0))));
    assert_eq!(probe.launches, [(vec![GAFIME_METRIC_PEARSON], 0)]);
}

#[test]
fn extrema_unknown_transient_peak_uses_the_budgeted_immutable_route() {
    let plan = prepared(GAFIME_BACKEND_METAL, PrecisionProfile::Fp32, false);
    let mut probe = Probe {
        kind: GAFIME_BACKEND_METAL,
        unknown_projected_peak: true,
        ..Default::default()
    };
    let rank = rank(GAFIME_METRIC_PEARSON, false);
    assert_eq!(query(&plan, &mut probe, rank, true), Ok(Some((5, -3.0))));
    assert_eq!(probe.queries, [1, 4]);
    assert_eq!(
        probe.launches,
        [(METRICS.to_vec(), plan.descriptor_generation)]
    );
    probe.launches.clear();
    probe.full_peak = u64::MAX;
    assert!(matches!(
        query(&plan, &mut probe, rank, true),
        Err(OrchestratorError::Unsupported(_))
    ));
    assert!(probe.launches.is_empty());
}

#[test]
fn extrema_reject_inconsistent_or_multiple_winners_before_reading_scores() {
    let prepared = prepared(GAFIME_BACKEND_CUDA, PrecisionProfile::Mixed, false);
    let rank = rank(GAFIME_METRIC_PEARSON, true);
    for (rows, rows_written) in [(0, 1), (1, 0), (2, 2), (u64::MAX, u64::MAX)] {
        let stats = BackendExecutionStats {
            rows_written,
            ..Default::default()
        };
        assert_eq!(
            extremum_column(prepared.plan.metric_ids(), rank, stats, rows),
            Err(OrchestratorError::InvalidPlan(
                "backend returned an invalid metric extremum count"
            ))
        );
    }
}
