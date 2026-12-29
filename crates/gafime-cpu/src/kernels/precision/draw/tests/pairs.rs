use super::*;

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
                assert_eq!(
                    budget.pair_capacity(&plan, columns),
                    (n == last).then_some(pairs)
                );
                let mut short = plan;
                short.leases -= 1;
                assert_eq!(budget.pair_capacity(&short, columns), None);
                short.leases += 1;
                short.typed_prefix -= 1;
                assert_eq!(budget.pair_capacity(&short, columns), None);
            }
        }
    }
    let budget = DrawOrderBudget::for_shape(2, 1, 2);
    for (n, cold, ok) in [
        (1, false, false),
        (64, false, true),
        (64, true, false),
        (65, false, false),
        (usize::MAX, false, false),
    ] {
        let plan = budget.sharing_plan(n, 1, cold).unwrap();
        assert_eq!(budget.pair_capacity(&plan, n).is_some(), ok);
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

fn compare(draw: &PermutationTarget<'_>, matrix: &CpuPrecisionMatrix, combo: &[u32]) {
    let mut scratch = PrecisionScoreScratch::new(draw.profile);
    let got = bits(
        draw.score_descriptor(
            matrix,
            combo,
            &mut Vec::new(),
            &mut Vec::new(),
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
            let orders = budget.prepare_orders(&m, Vec::new(), true).unwrap();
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
                let mut y: Vec<_> = (0..257).map(|i| (i * 79 % 23) as f64).collect();
                crate::permutation::for_each_swap(y.len(), seed, |a, b| y.swap(a, b));
                let narrow: Vec<_> = y.iter().map(|&v| v as f32).collect();
                let target = if profile == PrecisionProfile::Fp64 {
                    CpuPrecisionSlice::F64(&y)
                } else {
                    CpuPrecisionSlice::F32(&narrow)
                };
                let draw = PermutationTarget::new(
                    profile,
                    target,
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
