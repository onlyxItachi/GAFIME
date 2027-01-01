use super::*;

mod projection;
mod zero;

#[test]
fn pairs_use_only_residual_budget_and_keep_directions_distinct() {
    for cold in [false, true] {
        for (width, batch, columns) in [(1, 32, 6), (4, 2, 4), (5, 3, 7), (8, 25, 6), (9, 32, 3)] {
            let pairs = columns * (columns - 1);
            let slots = columns + usize::from(cold) + pairs;
            let meta = size_of::<UnaryOrders<'_>>()
                + size_of::<usize>()
                + slots * size_of::<OnceLock<ColumnOrder>>();
            let last = (MAX_TARGET_ORDER_BYTES - meta) / ((slots + batch) * width);
            for n in [last, last + 1] {
                let budget = DrawOrderBudget::for_shape(n, width, batch);
                let plan = budget.sharing_plan(columns, 1, cold).unwrap();
                assert_eq!(plan.typed_prefix, columns);
                assert_eq!(plan.source, cold);
                assert_eq!(plan.leases, batch);
                let admitted = budget.pair_capacity(&plan, columns, 0).unwrap();
                assert_eq!(admitted, if n == last { pairs } else { pairs - 1 });
                let bytes = size_of::<OnceLock<ColumnOrder>>() + budget.max_order_bytes;
                let charge = size_of::<UnaryOrders<'_>>()
                    + size_of::<usize>()
                    + (plan.slots() + admitted) * bytes
                    + batch * budget.max_order_bytes;
                assert!(charge <= MAX_TARGET_ORDER_BYTES);
                assert!(admitted == pairs || charge + bytes > MAX_TARGET_ORDER_BYTES);
                let mut short = plan;
                short.leases -= 1;
                assert_eq!(budget.pair_capacity(&short, columns, 0), None);
                short.leases += 1;
                short.typed_prefix -= 1;
                assert_eq!(budget.pair_capacity(&short, columns, 0), None);
            }
        }
    }
    let budget = DrawOrderBudget::for_shape(2, 1, 2);
    for (n, cold, count) in [
        (1, false, None),
        (64, false, Some(64 * 63)),
        (64, true, Some(MAX_ORDER_SLOTS - 65)),
        (65, false, Some(MAX_ORDER_SLOTS - 65)),
        (MAX_ORDER_SLOTS - 1, false, Some(1)),
        (MAX_ORDER_SLOTS - 1, true, None),
        (MAX_ORDER_SLOTS, false, None),
        (usize::MAX, false, None),
    ] {
        let plan = budget.sharing_plan(n, 1, cold).unwrap();
        assert_eq!(budget.pair_capacity(&plan, n, 0), count);
    }
}

fn fixture(profile: PrecisionProfile, offset: usize) -> CpuPrecisionMatrix {
    let huge = if profile == PrecisionProfile::Fp64 {
        1.0e200
    } else {
        1.0e30
    };
    let features = (0..257)
        .flat_map(|i| {
            [
                ((i * 17 + offset) % 13) as f64 - 4.,
                ((i * 19 + offset) % 11) as f64,
                if i == 0 {
                    -0.
                } else {
                    ((i * 5 + offset) % 7) as f64
                },
                if i < 2 { [huge, -huge][i] } else { 2. },
                if i < 2 {
                    [-huge, huge][i]
                } else {
                    (i % 4) as f64
                },
            ]
        })
        .collect();
    CpuPrecisionMatrix::from_row_major_f64(
        profile,
        257,
        5,
        features,
        (0..257).map(|i| (i * 79 % 23) as f64).collect(),
    )
    .unwrap()
}

// Derive each draw from the matrix generation used to publish the orders.
// Even a test that currently sorts directly must permit replay with this seed.
fn shuffled_target(matrix: &CpuPrecisionMatrix, seed: u64) -> CpuPrecisionValues {
    fn shuffled<T: Copy>(source: &[T], seed: u64) -> Vec<T> {
        let mut values = source.to_vec();
        crate::permutation::for_each_swap(values.len(), seed, |i, j| values.swap(i, j));
        values
    }
    match matrix.target() {
        CpuPrecisionSlice::F32(v) => CpuPrecisionValues::F32(shuffled(v, seed)),
        CpuPrecisionSlice::F64(v) => CpuPrecisionValues::F64(shuffled(v, seed)),
    }
}

fn view(target: &CpuPrecisionValues) -> CpuPrecisionSlice<'_> {
    match target {
        CpuPrecisionValues::F32(y) => CpuPrecisionSlice::F32(y),
        CpuPrecisionValues::F64(y) => CpuPrecisionSlice::F64(y),
    }
}

fn compare(draw: &PermutationTarget<'_>, matrix: &CpuPrecisionMatrix, combo: &[u32]) {
    compare_product(draw, matrix, combo);
}

// Return whether the descriptor needed raw interaction scratch. The oracle
// always materializes and filters independently of either order cache.
fn compare_product(
    draw: &PermutationTarget<'_>,
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
) -> bool {
    let mut scratch = PrecisionScoreScratch::new(draw.profile);
    let mut actual_narrow = Vec::new();
    let mut actual_wide = Vec::new();
    let got = bits(
        draw.score_descriptor(
            matrix,
            combo,
            &mut actual_narrow,
            &mut actual_wide,
            &mut scratch,
        )
        .unwrap(),
    );
    let mut narrow = Vec::new();
    let mut wide = Vec::new();
    let signal = match draw.profile {
        PrecisionProfile::Fp64 => {
            build_interaction_f64(matrix, combo, &mut wide).unwrap();
            CpuPrecisionSlice::F64(&wide)
        }
        _ => {
            build_interaction_f32(matrix, combo, &mut narrow).unwrap();
            CpuPrecisionSlice::F32(&narrow)
        }
    };
    let expected = score_precision_signal_metrics_into(
        draw.profile,
        signal,
        draw.values,
        draw.metrics,
        draw.bins,
        draw.approximate,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        got,
        bits(expected),
        "{:?} {combo:?} {:?}",
        draw.profile,
        draw.metrics
    );
    !actual_narrow.is_empty() || !actual_wide.is_empty()
}

#[test]
fn published_product_can_borrow_the_paired_rows_even_when_raw_values_are_needed() {
    let profile = PrecisionProfile::Mixed;
    let m = fixture(profile, 0);
    let metrics = &[Pearson, Spearman, MutualInfo, R2, Spearman, MutualInfo];
    let mut budget = DrawOrderBudget::new(profile, 257, metrics, false, 8);
    let orders = budget
        .prepare_orders(&m, Vec::new(), PairOrders::Physical)
        .unwrap();
    let shuffled = shuffled_target(&m, 0);
    let target = view(&shuffled);
    let draw = PermutationTarget::new(
        profile,
        target,
        metrics,
        16,
        false,
        DrawOrder {
            unary: Some(&orders),
            ..DrawOrder::local(&budget)
        },
    );
    let owner = Some(TargetOwner::Draw(&draw, Some(SignalOrder::Pair(0, 1))));
    let CpuPrecisionSlice::F32(y) = target else {
        unreachable!()
    };
    let mut x = Vec::new();
    build_interaction_f32(&m, &[0, 1], &mut x).unwrap();
    // The first real descriptor still needs raw values and finite filtering.
    assert!(!complete_draw_pair(owner, y.len()));
    assert!(compare_product(&draw, &m, &[0, 1]));
    assert!(complete_draw_pair(owner, y.len()));
    assert!(!complete_draw_pair(owner, y.len() - 1));
    for key in [SignalOrder::Pair(1, 0), SignalOrder::Unary(0)] {
        assert!(!complete_draw_pair(
            Some(TargetOwner::Draw(&draw, Some(key))),
            y.len()
        ));
    }
    assert!(compare_product(&draw, &m, &[0, 1]));
    let stats = adaptive_scores::<f32, f64>(
        &x,
        y,
        16,
        None,
        |_, _| panic!("copied complete pairs"),
        true,
        owner,
    );
    let rank = standalone_spearman::<f32, f64>(
        &x,
        y,
        |_| panic!("rescanned complete pairs"),
        |_, _| panic!("filtered complete pairs"),
        owner,
        None,
    );
    assert_eq!(rank.to_bits(), spearman_mixed(&x, y).to_bits());
    assert_eq!(rank.to_bits(), stats.spearman.unwrap().to_bits());
    assert_eq!(stats.mi.to_bits(), mutual_info_mixed(&x, y, 16).to_bits());
}

#[test]
fn only_complete_pair_order_metrics_can_skip_the_raw_product() {
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let m = fixture(profile, 0);
        let other = fixture(profile, 1);
        for (metrics, fixed, replay) in [
            (&[Spearman][..], false, true),
            (&[Spearman, Spearman], true, true),
            (&[MutualInfo], false, true),
            (&[MutualInfo, Spearman, MutualInfo, Spearman], false, true),
            (&[Spearman, R2], false, false),
            (&[MutualInfo, Pearson], false, false),
            (
                &[Spearman, MutualInfo, Pearson, R2, MutualInfo],
                false,
                false,
            ),
            (&[Spearman, MutualInfo], true, false),
        ] {
            let mut budget = DrawOrderBudget::new(profile, 257, metrics, fixed, 8);
            let orders =
                UnaryOrders::for_permutations(&mut budget, &m, Vec::new(), PairOrders::Physical)
                    .unwrap();
            for seed in [0, 9, 23] {
                let shuffled = shuffled_target(&m, seed);
                let draw = PermutationTarget::new(
                    profile,
                    view(&shuffled),
                    metrics,
                    16,
                    fixed,
                    DrawOrder {
                        unary: Some(&orders),
                        seed,
                        ..DrawOrder::local(&budget)
                    },
                );
                for pair in [&[0, 1][..], &[1, 0]] {
                    assert_eq!(compare_product(&draw, &m, pair), seed == 0 || !replay);
                    assert_eq!(compare_product(&draw, &m, pair), !replay);
                    assert!(compare_product(&draw, &other, pair));
                }
                for raw in [&[3, 4][..], &[1, 1], &[0, 1, 2]] {
                    assert!(compare_product(&draw, &m, raw));
                }
                let wrong = if profile == PrecisionProfile::Fp64 {
                    PrecisionProfile::Mixed
                } else {
                    PrecisionProfile::Fp64
                };
                assert!(draw
                    .score_descriptor(
                        &m,
                        &[0, 1],
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut PrecisionScoreScratch::new(wrong)
                    )
                    .is_err());
            }
        }
    }
}

#[test]
fn constant_pair_keeps_rank_semantics_and_an_exhausted_lease_keeps_the_raw_route() {
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            257,
            2,
            (0..257).flat_map(|i| [3., (i % 11) as f64]).collect(),
            (0..257).map(|i| (i % 7) as f64).collect(),
        )
        .unwrap();
        let metrics = &[Spearman, MutualInfo];
        let mut budget = DrawOrderBudget::new(profile, 257, metrics, false, 8);
        let orders =
            UnaryOrders::for_permutations(&mut budget, &m, Vec::new(), PairOrders::Physical)
                .unwrap();
        // A constant product exits MI before ordering. Standalone rank
        // scoring can still publish the full axis, with just one X bin.
        let shuffled = shuffled_target(&m, 0);
        for available in [1, 0, 1] {
            budget.available = Some(AtomicUsize::new(available));
            let draw = PermutationTarget::new(
                profile,
                view(&shuffled),
                metrics,
                16,
                false,
                DrawOrder {
                    unary: Some(&orders),
                    ..DrawOrder::local(&budget)
                },
            );
            let cold = orders.initialized_pairs(&budget) == 0;
            assert_eq!(compare_product(&draw, &m, &[0, 1]), cold || available == 0);
            assert_eq!(compare_product(&draw, &m, &[0, 1]), available == 0);
            assert_eq!(orders.initialized_pairs(&budget), 1);
            drop(draw);
            assert_eq!(budget.available_slots(), Some(available));
        }
    }
}

#[test]
fn only_complete_generated_pairs_bind_and_never_consume_unary_or_source_slots() {
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let m = fixture(profile, 0);
        let other = fixture(profile, 4);
        for (metrics, fixed) in [
            (&[Spearman][..], false),
            (&[MutualInfo], false),
            (&[Pearson, MutualInfo, Spearman, R2], false),
            (&[Spearman, MutualInfo], true),
        ] {
            let mut budget = DrawOrderBudget::new(profile, 257, metrics, fixed, 8);
            let orders = budget
                .prepare_orders(&m, Vec::new(), PairOrders::Physical)
                .unwrap();
            assert_eq!(budget.pair_slots, 20);
            let source = metrics.contains(&Spearman) && (fixed || !metrics.contains(&MutualInfo));
            let start = 5 + usize::from(source);
            assert_eq!(orders.slots.len(), start + 20);
            for i in 0..5 {
                for j in 0..5 {
                    let index = orders.signal_slot(SignalOrder::Pair(i, j), &budget);
                    if i == j {
                        assert!(index.is_none());
                        continue;
                    }
                    let (slot, compact) = index.unwrap();
                    assert!(!compact);
                    let n = (0..5).filter(|&key| key != i && key < j).count();
                    assert!(std::ptr::eq(slot, &orders.slots[start + 4 * i + n]));
                }
            }
            for seed in 0..3 {
                let shuffled = shuffled_target(&m, seed);
                let draw = PermutationTarget::new(
                    profile,
                    view(&shuffled),
                    metrics,
                    16,
                    fixed,
                    DrawOrder {
                        unary: Some(&orders),
                        seed,
                        ..DrawOrder::local(&budget)
                    },
                );
                let mut scratch = PrecisionScoreScratch::new(profile);
                let opaque = m.column(2);
                let unbound = bits(draw.score_combo(&m, &[0, 1], opaque, &mut scratch).unwrap());
                assert_eq!(unbound, bits(draw.score(opaque, &mut scratch).unwrap()));
                compare(&draw, &other, &[0, 1]);
                compare(&draw, &m, &[3, 4]); // finite factors with two overflowing products
                compare(&draw, &m, &[1, 1]);
                compare(&draw, &m, &[0, 1, 2]);
                for invalid in [&[][..], &[0, 5], &[u32::MAX, 1]] {
                    assert!(draw
                        .score_descriptor(
                            &m,
                            invalid,
                            &mut Vec::new(),
                            &mut Vec::new(),
                            &mut scratch
                        )
                        .is_err());
                }
                if seed == 0 {
                    assert!(orders.slots[start..]
                        .iter()
                        .all(|cell| cell.get().is_none()));
                }
                for combo in [[0, 1], [2, 1], [1, 0], [0, 1]] {
                    compare(&draw, &m, &combo);
                }
                assert!(orders.slots[..5].iter().all(|cell| cell.get().is_none()));
                assert_eq!(
                    orders.slots[start..]
                        .iter()
                        .filter(|cell| cell.get().is_some())
                        .count(),
                    3
                );
                if source {
                    assert!(orders.slots[5].get().is_some());
                }
            }
        }
    }
}

#[test]
fn a_partial_directed_table_cannot_alias_its_source_or_reverse_pair() {
    let n = 137;
    let y: Vec<f64> = (0..n).map(|i| (i % 9) as f64).collect();
    let x = (0..n)
        .flat_map(|i| (0..64).map(move |c| ((i * 59 + c * 3) % 113) as f64))
        .collect();
    let m = CpuPrecisionMatrix::from_row_major_f64(PrecisionProfile::Mixed, n, 64, x, y).unwrap();
    let mut budget =
        DrawOrderBudget::new(PrecisionProfile::Mixed, n as usize, &[Spearman], false, 2);
    let orders = budget
        .prepare_orders(&m, Vec::new(), PairOrders::Physical)
        .unwrap();
    assert_eq!(budget.pair_slots, 4031);
    assert_eq!(orders.slots.len(), MAX_ORDER_SLOTS);
    assert!(orders
        .signal_slot(SignalOrder::Pair(63, 62), &budget)
        .is_none());
    let mut y = m.target_f32().unwrap().to_vec();
    crate::permutation::for_each_swap(y.len(), 31, |i, j| y.swap(i, j));
    let draw = PermutationTarget::new(
        m.profile(),
        CpuPrecisionSlice::F32(&y),
        &[Spearman],
        16,
        false,
        DrawOrder {
            unary: Some(&orders),
            seed: 31,
            ..DrawOrder::local(&budget)
        },
    );
    for combo in [[63, 62], [62, 63], [63, 61], [0, 1], [63, 62]] {
        compare(&draw, &m, &combo);
    }
    assert!(orders.slots[64].get().is_some());
    assert!(orders.slots[65].get().is_some());
    assert!(orders.slots[MAX_ORDER_SLOTS - 1].get().is_some());
    assert_eq!(orders.initialized_prefix(&budget), 1);
    assert_eq!(orders.initialized_pairs(&budget), 3);
}
