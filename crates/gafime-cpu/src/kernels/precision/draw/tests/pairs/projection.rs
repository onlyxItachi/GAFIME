use super::*;

#[test]
fn last_projected_key_exactly_detects_an_increase_in_useful_slots() {
    // Enumerate the physical directed table independently. For every
    // restriction and every cutoff the admitted useful keys form a prefix.
    for columns in 2..=8 {
        for mask in 1..1usize << columns {
            let ids: Vec<u32> = (0..columns as u32)
                .filter(|&x| mask & (1 << x) != 0)
                .collect();
            let mut all = Vec::new();
            for a in 0..columns as u32 {
                for b in 0..columns as u32 {
                    if a != b {
                        all.push((a, b));
                    }
                }
            }
            let active = |(a, b): &&(u32, u32)| ids.contains(a) && ids.contains(b);
            let keys: Vec<_> = all.iter().filter(active).collect();
            for physical in 0..=all.len() {
                let old: Vec<_> = all[..physical].iter().filter(active).collect();
                for proposed in 0..=keys.len() {
                    let gain = extends_prefix(&ids, columns, physical, proposed);
                    assert_eq!(gain, proposed > old.len());
                    if gain {
                        assert!(keys[..proposed].starts_with(&old));
                    }
                }
            }
        }
    }
}

#[test]
fn projected_pairs_pay_for_all_reserved_ids_and_preserve_ties() {
    let columns = 128;
    let mut high = vec![125, 87, 68, 47, 42, 38];
    let mut low = vec![0, 1, 2, 3, 4, 5];
    let budget = DrawOrderBudget::new(
        PrecisionProfile::Mixed,
        1025,
        &[Spearman, MutualInfo],
        false,
        25,
    );
    let dense = budget.sharing_plan(columns, 2, false).unwrap();
    assert!(budget
        .indexed_plan(&dense, &mut low, 2, false, Some(columns))
        .is_none());
    assert!(budget
        .indexed_plan(&dense, &mut high, 2, false, None)
        .is_none());
    let (p, index) = budget
        .indexed_plan(&dense, &mut high, 2, false, Some(columns))
        .unwrap();
    assert_eq!(budget.pair_capacity(&p, high.len(), index), Some(30));
    assert_eq!(high, [38, 42, 47, 68, 87, 125]);

    // Exact capacity edges, including a partially filled ID vector.
    for (batch, width, cold) in [(25, 9, false), (2, 8, true), (32, 1, false)] {
        for keep in [1, 2, 29, 30] {
            let mut ids = Vec::with_capacity(57);
            ids.extend_from_slice(&high);
            let index = size_of::<Vec<u32>>() + ids.capacity() * size_of::<u32>();
            let slots = high.len() + usize::from(cold) + keep;
            let overhead = size_of::<UnaryOrders<'_>>()
                + size_of::<usize>()
                + index
                + slots * size_of::<OnceLock<ColumnOrder>>();
            let end = (MAX_TARGET_ORDER_BYTES - overhead) / (width * (slots + batch));
            for (n, count) in [(end, Some(keep)), (end + 1, (keep > 1).then_some(keep - 1))] {
                let budget = DrawOrderBudget::for_shape(n, width, batch);
                let p = budget
                    .sharing_plan_with_index(ids.len(), 2, cold, index)
                    .unwrap();
                assert_eq!(p.source, cold);
                assert_eq!(budget.pair_capacity(&p, high.len(), index), count);
            }
        }
    }
}

#[test]
fn screened_slots_keep_physical_identity_and_do_not_change_fixed_plans() {
    let cols = 128;
    let rows = 1025;
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let mut x: Vec<f64> = (0..rows * cols)
            .map(|i| ((i ^ (i / cols * 11)) % 103) as f64 - 44.0)
            .collect();
        let huge = if profile == PrecisionProfile::Fp64 {
            1e200
        } else {
            1e30
        };
        x[87] = huge;
        x[125] = huge;
        let m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            rows as u64,
            cols as u32,
            x,
            (0..rows).map(|r| (r * 37 % 43) as f64).collect(),
        )
        .unwrap();
        for metrics in [
            &[Spearman][..],
            &[MutualInfo],
            &[MutualInfo, Spearman],
            &[Pearson, Spearman, MutualInfo],
        ] {
            let make = || DrawOrderBudget::new(profile, rows, metrics, false, 25);
            let mut budget = make();
            let mut ids = budget.candidate_columns(&m, 6, PairOrders::Screened);
            assert!(ids.capacity() >= 6);
            ids.extend([125, 87, 38, 47, 42, 68]);
            let mut fixed = make();
            assert_eq!(
                fixed
                    .candidate_columns(&m, 6, PairOrders::Physical)
                    .capacity(),
                0
            );
            let dense = fixed
                .prepare_orders(&m, ids.clone(), PairOrders::Physical)
                .unwrap();
            assert!(fixed.held_ids().is_empty());
            assert!(dense
                .signal_slot(SignalOrder::Pair(47, 42), &fixed)
                .is_none());
            let table = budget
                .prepare_orders(&m, ids, PairOrders::Screened)
                .unwrap();
            assert_eq!(budget.pair_slots, 30);
            assert_eq!(budget.typed_prefix, 6);
            assert_eq!(budget.available_slots(), None);
            let get = |a, b| {
                table
                    .signal_slot(SignalOrder::Pair(a, b), &budget)
                    .map(|(slot, compact)| {
                        assert!(!compact);
                        slot
                    })
            };
            assert!(!std::ptr::eq(get(47, 42).unwrap(), get(42, 47).unwrap()));
            for (a, b) in [(0, 1), (38, 38), (48, 42), (47, 41), (128, 87)] {
                assert!(get(a, b).is_none());
            }
            for seed in [201, 7] {
                let shuffled = shuffled_target(&m, seed);
                let draw = PermutationTarget::new(
                    profile,
                    view(&shuffled),
                    metrics,
                    96,
                    false,
                    DrawOrder {
                        seed,
                        budget: &budget,
                        unary: Some(&table),
                        resident: None,
                    },
                );
                for (a, b) in [(47, 42), (42, 47), (38, 68)] {
                    let key = get(a, b).unwrap();
                    let raw = key.get().is_none() || metrics.contains(&Pearson);
                    assert_eq!(compare_product(&draw, &m, &[a as u32, b as u32]), raw);
                    assert!(key.get().is_some());
                }
                // An overflow in a centered product defeats publication.
                assert!(compare_product(&draw, &m, &[87, 125]));
                assert!(get(87, 125).unwrap().get().is_none());
                assert!(compare_product(&draw, &m, &[0, 1]));
                assert_eq!(table.initialized_pairs(&budget), 3);
            }
        }
    }
}
