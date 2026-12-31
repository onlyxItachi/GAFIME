// Compare actual device top-one results before they become unsigned maxT
// strengths. A public p-value alone can hide a wrong winner or signed score.
use super::*;
use gafime_orchestrator::{
    prepare_continuous_execution_for_feature_orders, PreparedContinuousExecution,
};

#[derive(Debug, PartialEq)]
struct Winner {
    id: u64,
    combo: Vec<u32>,
    bits: u64,
}

// Return the leading row and the raw bits of every requested score. The
// one-column projection only defines the first score in its output stride.
fn first_row(
    backend: &mut GpuBackend,
    matrix: &OwnedGpuMatrix,
    prepared: &PreparedContinuousExecution,
    rank: GafimeRankSpec,
    project: bool,
) -> (Winner, Vec<u64>) {
    let column = prepared
        .plan()
        .metric_ids()
        .iter()
        .position(|&id| id == rank.primary_metric)
        .unwrap();
    let capacity = u64::from(rank.top_k);
    let mut table = TestResultTable::new(
        capacity,
        prepared.result_max_arity(),
        prepared.result_metric_count(),
    );
    let handle = matrix.handle();
    let width = if project {
        1
    } else {
        prepared.result_metric_count() as usize
    };
    let (rows, score, bits) = if prepared.precision() == PrecisionProfile::Fp32 {
        table.metric_values.fill(f32::NAN);
        // SAFETY: the full-width table owns all buffers for this synchronous query.
        let selected = unsafe {
            if project {
                prepared
                    .execute_metric_extremum_fp32(rank, backend, handle, table.raw_mut())
                    .unwrap()
            } else {
                prepared
                    .execute_precision_ranked_fp32(rank, backend, handle, table.raw_mut())
                    .unwrap();
                column
            }
        };
        assert_eq!(selected, if project { 0 } else { column });
        (
            table.raw.row_count,
            f64::from(table.metric_values[selected]),
            table.metric_values[..width]
                .iter()
                .map(|x| u64::from(x.to_bits()))
                .collect(),
        )
    } else {
        let mut scores = vec![f64::NAN; table.metric_values.len()];
        let mut result = GafimeResultTableF64 {
            capacity,
            max_arity: table.raw.max_arity,
            metric_count: table.raw.metric_count,
            metric_values: scores.as_mut_ptr(),
            combo_indices: table.combo_indices.as_mut_ptr(),
            candidate_ids: table.candidate_ids.as_mut_ptr(),
            ranks: table.ranks.as_mut_ptr(),
            families: table.families.as_mut_ptr(),
            row_flags: table.row_flags.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: scores owns the full f64 stride. The other live, independent
        // buffers come from the same-capacity table and are only written via result.
        let selected = unsafe {
            if project {
                prepared
                    .execute_metric_extremum_f64(rank, backend, handle, &mut result)
                    .unwrap()
            } else {
                prepared
                    .execute_precision_ranked_f64(rank, backend, handle, &mut result)
                    .unwrap();
                column
            }
        };
        assert_eq!(selected, if project { 0 } else { column });
        (
            result.row_count,
            scores[selected],
            scores[..width].iter().map(|x| x.to_bits()).collect(),
        )
    };
    assert_eq!(rows, capacity);
    assert!(score.is_finite() && score != 0.0);
    (
        Winner {
            id: table.candidate_ids[0],
            combo: table.combo_indices[..prepared.result_max_arity() as usize].to_vec(),
            bits: score.to_bits(),
        },
        bits,
    )
}

fn assert_extrema(backend: &mut GpuBackend, precision: PrecisionProfile) {
    assert_eq!(
        backend.graph_capability().unwrap().supports_device_ranking,
        1
    );
    let mut config = EngineConfig {
        backend_kind: backend.backend_kind(),
        precision,
        metric_ids: vec![
            GAFIME_METRIC_R2,
            GAFIME_METRIC_MUTUAL_INFO,
            GAFIME_METRIC_SPEARMAN,
            GAFIME_METRIC_PEARSON,
        ],
        mi_bins: 96,
        mi_approximate: true,
        permutation_tests: 5,
        ..Default::default()
    };
    config.budget.max_comb_size = 5;
    config.budget.max_combinations_per_k = 64;
    config.budget.vram_budget_mb = 64;
    let cols = [0, 1, 2, 3, 4, 5];
    let prepare = |unary: bool, high: &[u32]| {
        prepare_continuous_execution_for_feature_orders(&config, 512, 6, &cols, high, unary, true)
            .unwrap()
    };
    let all = prepare(true, &cols);
    let higher = prepare(false, &cols);
    let unary = prepare(true, &[]);
    assert_eq!((all.result_capacity(), higher.result_capacity()), (62, 56));

    // All columns have exact zero means. The first 64 finite rows overflow
    // only in products including both 0 and 1. The remaining 448 rows have
    // seven balanced copies of six bits. Two arity-five products equal ±y.
    let huge = 2.0_f64.powi(if precision == PrecisionProfile::Fp64 {
        520
    } else {
        70
    });
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..512 {
        let sign = |bit| if i & bit == 0 { -1.0 } else { 1.0 };
        let a = sign(1);
        if i < 64 {
            x.extend([huge * a, huge * a, a, a, a, -a]);
            y.push(1.5 * a);
        } else {
            let b = sign(2);
            let c = sign(4) * if i & 32 == 0 { 1.0 } else { 2.0 };
            let d = sign(8);
            let e = sign(16);
            x.extend([a, b, c, d, e, -e]);
            y.push(a * b * c * d * e);
        }
    }
    let matrix = backend.alloc_matrix_for_profile(precision, 512, 6).unwrap();
    let narrow = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<_>>();
    if precision == PrecisionProfile::Fp64 {
        matrix.upload_f64_v2(&x, &y).unwrap();
    } else {
        matrix.upload_f32_v2(&narrow(&x), &narrow(&y)).unwrap();
    }

    let mut original = Vec::new();
    for phase in 0..3 {
        if phase != 0 {
            y.iter_mut().for_each(|v| *v = -*v);
            if precision == PrecisionProfile::Fp64 {
                matrix.update_target_f64_v2(&y).unwrap();
            } else {
                matrix.update_target_f32_v2(&narrow(&y)).unwrap();
            }
        }
        let mut winners = Vec::new();
        for &metric in config.metric_ids.iter().rev() {
            let signed = matches!(metric, GAFIME_METRIC_PEARSON | GAFIME_METRIC_SPEARMAN);
            for descending in [true, false] {
                if !signed && !descending {
                    continue;
                }
                let rank = GafimeRankSpec {
                    top_k: 1,
                    primary_metric: metric,
                    descending: u32::from(descending),
                    ..Default::default()
                };
                let positive = descending != (phase == 1);
                if metric == GAFIME_METRIC_SPEARMAN {
                    // Only column five is negatively associated before target negation.
                    let (warm, _) = first_row(backend, &matrix, &unary, rank, true);
                    if positive {
                        assert!(warm.id < 5);
                    } else {
                        assert_eq!(warm.id, 5);
                    }
                }
                let (full, scores) = first_row(backend, &matrix, &all, rank, false);
                if matches!(
                    backend.backend_kind(),
                    GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM
                ) {
                    // Check the direct single-winner copy against the separate
                    // multi-winner gather, including all non-primary columns.
                    let three = GafimeRankSpec { top_k: 3, ..rank };
                    let (first, gathered) = first_row(backend, &matrix, &all, three, false);
                    assert_eq!(full, first, "{precision:?} phase={phase} rank={rank:?}");
                    assert_eq!(
                        scores, gathered,
                        "{precision:?} phase={phase} rank={rank:?}"
                    );
                }
                let (selected, _) = first_row(backend, &matrix, &all, rank, true);
                assert_eq!(selected, full, "{precision:?} phase={phase} rank={rank:?}");
                if signed {
                    assert_eq!(selected.combo, [0, 1, 2, 3, if positive { 4 } else { 5 }]);
                    assert_eq!(f64::from_bits(selected.bits).is_sign_positive(), descending);
                    if descending
                        && matches!(
                            backend.backend_kind(),
                            GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM
                        )
                    {
                        // Issue the opposite projection before any intervening
                        // descriptor upload, then restore the full-width query.
                        let low = GafimeRankSpec {
                            descending: 0,
                            ..rank
                        };
                        let (adjacent, _) = first_row(backend, &matrix, &all, low, true);
                        let (reference, _) = first_row(backend, &matrix, &all, low, false);
                        assert_eq!(
                            adjacent, reference,
                            "{precision:?} phase={phase} rank={low:?}"
                        );
                    }
                }
                if metric == GAFIME_METRIC_SPEARMAN {
                    // Removing the unary chunk makes the target cache ineligible.
                    let (mut uncached, _) = first_row(backend, &matrix, &higher, rank, true);
                    uncached.id += 6;
                    assert_eq!(selected, uncached);
                }
                winners.push(selected);
            }
        }
        if phase == 0 {
            original = winners;
        } else if phase == 2 {
            assert_eq!(winners, original);
        }
    }
}

// ABI 1.0 uses a different feature layout and result descriptor. A one-row
// return must be bit-identical to the same row of the multi-row gather.
fn assert_legacy_extremum(backend: &mut GpuBackend) {
    let matrix = backend.alloc_matrix(4, 2).unwrap();
    matrix
        .upload(
            &[1.0, 2.0, 2.0, 1.0, 3.0, 0.0, 4.0, -1.0],
            &[1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
    for winner in [1, 0] {
        if winner == 0 {
            // Exactly orthogonal to both columns. Break the tie by row.
            matrix.update_target(&[-1.0, 1.0, 1.0, -1.0]).unwrap();
        }
        let mut expected = None;
        for top_k in [2, 1] {
            let plan = CompiledPlan::single_chunk(
                backend.backend_kind(),
                4,
                2,
                GAFIME_FAMILY_CONTINUOUS,
                1,
                vec![0, 1],
                vec![GAFIME_METRIC_R2, GAFIME_METRIC_PEARSON],
            )
            .with_rank(GafimeRankSpec {
                top_k,
                primary_metric: GAFIME_METRIC_PEARSON,
                descending: 0,
                ..Default::default()
            });
            let mut result = TestResultTable::new(u64::from(top_k), 1, 2);
            let stats = execute_plan!(backend, matrix.handle(), &plan, result.raw_mut()).unwrap();
            assert_eq!(stats.rows_written, u64::from(top_k));
            assert_eq!(result.candidate_ids()[0], u64::from(winner));
            assert_eq!(result.combo_indices()[0], winner);
            let scores = result.metric_values();
            if winner == 0 {
                assert_eq!(scores[1], 0.0);
            } else {
                assert!(scores[1] < -0.999);
            }
            let bits = [scores[0].to_bits(), scores[1].to_bits()];
            assert_eq!(*expected.get_or_insert(bits), bits);
        }
    }
}

// k = COLS forces one grid-stride list. On the same resident matrix
// smaller k uses several lists, exercising both directions of scratch reuse.
fn assert_topk_block_transitions(backend: &mut GpuBackend) {
    const COLS: u32 = 513;
    let matrix = backend.alloc_matrix(4, COLS).unwrap();
    let target = [-1.0, 1.0, -1.0, 1.0];
    let features: Vec<_> = target
        .iter()
        .flat_map(|&y| (0..COLS).map(move |col| if col % 2 == 0 { y } else { -y }))
        .collect();
    matrix.upload(&features, &target).unwrap();
    for (top_k, descending) in [(3, 1), (COLS, 0), (COLS - 1, 1), (COLS, 1), (1, 0)] {
        let plan = CompiledPlan::single_chunk(
            backend.backend_kind(),
            4,
            COLS,
            GAFIME_FAMILY_CONTINUOUS,
            1,
            (0..COLS).rev().collect(),
            vec![GAFIME_METRIC_R2, GAFIME_METRIC_PEARSON],
        )
        .with_rank(GafimeRankSpec {
            top_k,
            primary_metric: GAFIME_METRIC_PEARSON,
            descending,
            ..Default::default()
        });
        let mut result = TestResultTable::new(u64::from(top_k), 1, 2);
        execute_plan!(backend, matrix.handle(), &plan, result.raw_mut()).unwrap();
        assert_eq!(result.raw.row_count, u64::from(top_k));
        // Odd source columns have Pearson -1, even +1. R2 ties throughout.
        // Ties use row order, which here is the reverse of feature order.
        let mut rows: Vec<_> = (0..COLS).collect();
        rows.sort_by_key(|&row| (COLS - 1 - row) % 2 == descending);
        for (rank, &row) in rows.iter().take(top_k as usize).enumerate() {
            assert_eq!(result.ranks()[rank], rank as u32);
            assert_eq!(result.candidate_ids()[rank], u64::from(row));
            assert_eq!(result.combo_indices()[rank], COLS - 1 - row);
            assert!(result.metric_values()[2 * rank] > 0.999);
            let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
            assert!(sign * result.metric_values()[2 * rank + 1] > 0.999);
        }
    }
}

fn check_payload(backend: Option<GpuBackend>, variable: &str) {
    let Some(mut backend) = backend else {
        eprintln!("SKIP device extrema because {variable} is unset");
        return;
    };
    assert_extrema(&mut backend, PrecisionProfile::Fp32);
    if backend.backend_kind() != GAFIME_BACKEND_METAL {
        assert_legacy_extremum(&mut backend);
        assert_topk_block_transitions(&mut backend);
        assert_extrema(&mut backend, PrecisionProfile::Mixed);
        assert_extrema(&mut backend, PrecisionProfile::Fp64);
    }
}

#[test]
fn cuda_device_extrema_match_full_rank_when_available() {
    let _guard = cuda_test_lock();
    check_payload(cuda_backend_for_specialization_test(), CUDA_LIBRARY_ENV);
}

#[test]
fn rocm_device_extrema_match_full_rank_when_available() {
    check_payload(rocm_backend_for_specialization_test(), ROCM_LIBRARY_ENV);
}

#[test]
fn metal_device_extrema_match_full_rank_when_available() {
    let _guard = metal_test_lock();
    check_payload(metal_backend_for_test(), METAL_LIBRARY_ENV);
}

#[test]
#[ignore = "requires GAFIME_DRAW_BACKEND with the explicit CUDA or ROCm ABI 1.1 payload"]
fn signed_winner_tracks_partition_and_target_at_fixed_generation() {
    use gafime_orchestrator::PrecisionComputeBackend;

    let device = env::var("GAFIME_DRAW_BACKEND").unwrap();
    let _guard = (device == "cuda").then(cuda_test_lock);
    let mut backend = match device.as_str() {
        "cuda" => cuda_backend_for_specialization_test().expect(CUDA_LIBRARY_ENV),
        "rocm" => rocm_backend_for_specialization_test().expect(ROCM_LIBRARY_ENV),
        _ => panic!("expected cuda or rocm"),
    };
    assert!(backend.supports_descriptor_generation());
    assert_eq!(
        backend.graph_capability().unwrap().supports_device_ranking,
        1
    );
    let kind = ComputeBackend::backend_kind(&backend);

    // Sixteen copies of every sign triple. Centering leaves the columns
    // unchanged. Average ranks are 32.5 and 96.5, so both metrics have
    // the same exact oracle, including ties broken by smaller row ID.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..128 {
        let sign = |bit| if i & bit == 0 { -1.0_f64 } else { 1.0 };
        let (a, b, c) = (sign(1), sign(2), sign(4));
        x.extend([b * c, -a, c, b, a * b]);
        y.push(a);
    }
    let neg: Vec<_> = y.iter().map(|a| -*a).collect();
    let narrow = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<_>>();

    for metric in [GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN] {
        for pad in [false, true] {
            // P = [bc, -a, ac], Q = [bc, -ac, a]. The optional common
            // suffix [0,1,2] = -ab also keeps both max arities equal.
            let plan = |unary: u64, arity: u32| {
                let mut words = vec![0, 1, 2, 3, 4];
                let chunk = |local_chunk_id, arity, combo_row_offset, descriptor_offset, count| {
                    GafimeArityChunk {
                        local_chunk_id,
                        arity,
                        family: GAFIME_FAMILY_CONTINUOUS,
                        combo_row_offset,
                        descriptor_offset,
                        combo_count: count,
                        descriptor_count: count,
                        ..Default::default()
                    }
                };
                let mut chunks = vec![
                    chunk(0, 1, 0, 0, unary),
                    chunk(1, arity, unary, unary, 3 - unary),
                ];
                if pad {
                    words.extend([0, 1, 2]);
                    chunks.push(chunk(2, 3, 3, 5, 1));
                }
                let plan = CompiledPlan::from_parts(
                    kind,
                    128,
                    5,
                    if pad { 3 } else { arity },
                    words,
                    vec![metric],
                    chunks,
                    vec![GafimeShapeHint {
                        vendor_hint: 96,
                        ..Default::default()
                    }],
                    GafimeRankSpec {
                        top_k: 1,
                        primary_metric: metric,
                        ..Default::default()
                    },
                    GafimePermutationSchedule::default(),
                )
                .with_flags(GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL);
                plan.validate().unwrap();
                plan
            };
            let p = plan(2, 3);
            let q = plan(1, 2);
            assert_eq!(p.combo_indices(), q.combo_indices());
            assert_eq!(p.metric_ids(), q.metric_ids());
            assert_eq!(p.chunks().len(), q.chunks().len());
            for precision in [
                PrecisionProfile::Fp32,
                PrecisionProfile::Mixed,
                PrecisionProfile::Fp64,
            ] {
                let matrix = backend.alloc_matrix_for_profile(precision, 128, 5).unwrap();
                if precision == PrecisionProfile::Fp64 {
                    matrix.upload_f64_v2(&x, &y).unwrap();
                } else {
                    matrix.upload_f32_v2(&narrow(&x), &narrow(&y)).unwrap();
                }

                let mut winner = |layout: &CompiledPlan, descending: bool| {
                    // Same words, addresses, generation, row count, chunk
                    // count and output dimensions on this fresh matrix.
                    let mut base = *p.protocol();
                    base.chunks = layout.protocol().chunks;
                    base.max_arity = layout.protocol().max_arity;
                    base.rank.descending = u32::from(descending);
                    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 62;
                    let typed = GafimePrecisionLaunchProtocol {
                        profile: precision as u32,
                        base: &base,
                        ..Default::default()
                    };
                    let mut table = TestResultTable::new(1, 3, 1);
                    table.ranks[0] = u32::MAX;
                    table.candidate_ids[0] = u64::MAX;
                    table.row_flags[0] = u32::MAX;
                    let handle = matrix.handle();
                    let (rows, score) = if precision == PrecisionProfile::Fp32 {
                        table.metric_values[0] = f32::NAN;
                        // SAFETY: both validated plans have the same words and chunk count.
                        // Plans, launch headers and unique 1x3/1x1 outputs live through return.
                        unsafe { backend.execute_fp32(handle, &typed, table.raw_mut()) }.unwrap();
                        (table.raw.row_count, f64::from(table.metric_values[0]))
                    } else {
                        let mut score = f64::NAN;
                        let mut out = GafimeResultTableF64 {
                            capacity: 1,
                            max_arity: 3,
                            metric_count: 1,
                            metric_values: &mut score,
                            combo_indices: table.combo_indices.as_mut_ptr(),
                            candidate_ids: table.candidate_ids.as_mut_ptr(),
                            ranks: table.ranks.as_mut_ptr(),
                            families: table.families.as_mut_ptr(),
                            row_flags: table.row_flags.as_mut_ptr(),
                            ..Default::default()
                        };
                        // SAFETY: same live inputs. The score is one independent f64,
                        // and the other unique output buffers have the same dimensions.
                        unsafe { backend.execute_f64(handle, &typed, &mut out) }.unwrap();
                        (out.row_count, score)
                    };
                    assert_eq!((rows, table.ranks[0], table.row_flags[0]), (1, 0, 0));
                    assert_eq!(table.families[0], GAFIME_FAMILY_CONTINUOUS);
                    let combo: [u32; 3] = table.combo_indices.try_into().unwrap();
                    (table.candidate_ids[0], combo, score)
                };

                let empty = u32::MAX;
                let zero = (0, [0, empty, empty], 0.0);
                let lower = (1, [1, empty, empty], -1.0);
                let upper = (2, [3, 4, empty], 1.0);
                eprintln!("{device} {precision:?} metric={metric} pad={pad}");
                // Same-partition controls, then cross without intervening ABI calls.
                assert_eq!(winner(&p, true), zero);
                assert_eq!(winner(&p, false), lower);
                assert_eq!(winner(&q, true), upper);
                assert_eq!(winner(&q, false), zero);
                assert_eq!(winner(&p, true), zero);
                assert_eq!(winner(&q, false), zero); // stale P would select row 1
                assert_eq!(winner(&q, true), upper);
                assert_eq!(winner(&p, false), lower); // stale Q would select row 0

                // Only the target changes. Stale Q would still give row 0.
                assert_eq!(winner(&q, true), upper);
                if precision == PrecisionProfile::Fp64 {
                    matrix.update_target_f64_v2(&neg).unwrap();
                } else {
                    matrix.update_target_f32_v2(&narrow(&neg)).unwrap();
                }
                assert_eq!(winner(&q, false), (2, [3, 4, empty], -1.0));
            }
        }
    }
}
