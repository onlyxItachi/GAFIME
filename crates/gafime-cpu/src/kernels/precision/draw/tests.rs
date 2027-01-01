use super::*;
use MetricKernel::{MutualInfo, Pearson, Spearman, R2};

mod empty;
mod pairs;

// Independent O(n²) definition on tiny complete populations. Count strict
// predecessors and equal elements directly, with no production sort, tie
// walk, rank conversion, adaptive bin mapper or template selection.
fn reference(y: &[f64], bins: usize) -> (Vec<f64>, Vec<u8>, usize) {
    let twice: Vec<_> = y
        .iter()
        .map(|v| 2 * y.iter().filter(|w| *w < v).count() + y.iter().filter(|w| *w == v).count() - 1)
        .collect();
    let mut distinct = twice.clone();
    distinct.sort_unstable();
    distinct.dedup();
    let raw: Vec<_> = twice
        .iter()
        .map(|&r| {
            if distinct.len() <= bins {
                r
            } else {
                r * bins / (2 * y.len())
            }
        })
        .collect();
    let mut occupied = raw.clone();
    occupied.sort_unstable();
    occupied.dedup();
    let labels = raw
        .iter()
        .map(|v| occupied.iter().filter(|w| *w < v).count() as u8)
        .collect();
    (
        twice.into_iter().map(|r| r as f64 / 2.0).collect(),
        labels,
        occupied.len(),
    )
}

fn bits(values: CpuPrecisionSlice<'_>) -> Vec<u64> {
    match values {
        CpuPrecisionSlice::F32(v) => v.iter().map(|x| u64::from(x.to_bits())).collect(),
        CpuPrecisionSlice::F64(v) => v.iter().map(|x| x.to_bits()).collect(),
    }
}

impl PermutationTarget<'_> {
    fn cached(&self) -> Option<&AdaptiveTarget> {
        self.axis.get()?.as_ref().map(|order| &order.target)
    }
}

fn check_against_uncached(draw: &PermutationTarget<'_>, signal: CpuPrecisionSlice<'_>) {
    let mut scratch = PrecisionScoreScratch::new(draw.profile);
    let actual = bits(draw.score(signal, &mut scratch).unwrap());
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
        actual,
        bits(expected),
        "{:?} {:?}",
        draw.profile,
        draw.metrics
    );
}

#[test]
fn draw_order_matches_counted_ranks_and_labels() {
    // At 128 rows the requested template of four becomes available. Test
    // both exact low-cardinality and compacted midpoint quantile labels.
    for n in [127, 128, 129] {
        for cardinality in [2, 4, 11] {
            let mut y: Vec<_> = (0..n).map(|i| ((i * 37) % cardinality) as f64).collect();
            y[0] = -0.0;
            if cardinality == 11 {
                y[1] = f64::from_bits(1.0f64.to_bits() + 1);
                y[5..107].fill(3.0);
            }
            let x: Vec<_> = (0..n).map(|i| ((i * 7) % 13) as f64).collect();
            let budget =
                DrawOrderBudget::new(PrecisionProfile::Fp64, n, &[MutualInfo, Spearman], false, 1);
            let draw = PermutationTarget::new(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(&y),
                &[MutualInfo, Spearman],
                4,
                false,
                DrawOrder::local(&budget),
            );
            check_against_uncached(&draw, CpuPrecisionSlice::F64(&x));
            let Some(AdaptiveTarget::F64(axis)) = draw.cached() else {
                panic!("missing joint axis")
            };
            let bins = if n < 128 { 2 } else { 4 };
            let (ranks, labels, occupied) = reference(&y, bins);
            assert_eq!(axis.template, bins as u32);
            assert_eq!(axis.ranks, ranks);
            assert_eq!(axis.labels, labels);
            assert_eq!(axis.occupied, occupied);
        }
    }
}

#[test]
fn draw_orders_keep_profile_bits_and_paired_populations() {
    let y: Vec<_> = (0..128).map(|i| ((i * 29) % 71) as f64).collect();
    let x: Vec<_> = (0..128).map(|i| ((i * 11) % 37) as f64).collect();
    let mut missing = x.clone();
    missing[1] = f64::NAN;
    let mut overflow = x.clone();
    overflow[73] = f64::INFINITY;
    let mut bad_y = y.clone();
    bad_y[3] = f64::NEG_INFINITY;
    let constant = vec![-0.0; x.len()];
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let narrow = |v: &[f64]| v.iter().map(|&v| v as f32).collect::<Vec<_>>();
        // For a constant target, adaptive MI exits before sorting.
        // A following Spearman still needs the complete single tie run.
        for (values, finite, varying) in [
            (&y, true, true),
            (&bad_y, false, false),
            (&constant, true, false),
        ] {
            let y32 = narrow(values);
            let target = if profile == PrecisionProfile::Fp64 {
                CpuPrecisionSlice::F64(values)
            } else {
                CpuPrecisionSlice::F32(&y32)
            };
            for (metrics, fixed) in [
                (&[Spearman][..], false),
                (&[MutualInfo][..], false),
                (&[MutualInfo][..], true),
                (&[Pearson, R2][..], false),
                (&[Spearman, MutualInfo, Pearson, R2][..], false),
                (&[MutualInfo, Spearman, MutualInfo][..], true),
                (&[MutualInfo, Spearman, Spearman][..], false),
            ] {
                let budget = DrawOrderBudget::new(profile, target.len(), metrics, fixed, 32);
                let draw = PermutationTarget::new(
                    profile,
                    target,
                    metrics,
                    4,
                    fixed,
                    DrawOrder::local(&budget),
                );
                let check = |signal: &[f64]| {
                    if profile == PrecisionProfile::Fp64 {
                        check_against_uncached(&draw, CpuPrecisionSlice::F64(signal));
                    } else {
                        check_against_uncached(&draw, CpuPrecisionSlice::F32(&narrow(signal)));
                    }
                };
                // A partial draw cannot publish an order. Complete population
                // at n=128 can. A later missing pair crosses back to two bins.
                check(&missing);
                assert!(draw.cached().is_none());
                check(&constant);
                check(&x);
                let ranks = metrics.contains(&Spearman);
                let labels = !fixed && metrics.contains(&MutualInfo);
                let first = draw.cached();
                assert_eq!(first.is_some(), finite && (ranks || (labels && varying)));
                match (first, profile) {
                    (Some(AdaptiveTarget::F32(a)), PrecisionProfile::Fp32) => {
                        assert_eq!(a.ranks.len(), if ranks { x.len() } else { 0 });
                        assert_eq!(a.labels.len(), if labels { x.len() } else { 0 });
                    }
                    (
                        Some(AdaptiveTarget::F64(a)),
                        PrecisionProfile::Mixed | PrecisionProfile::Fp64,
                    ) => {
                        assert_eq!(a.ranks.len(), if ranks { x.len() } else { 0 });
                        assert_eq!(a.labels.len(), if labels { x.len() } else { 0 });
                    }
                    (None, _) => (),
                    _ => panic!("wrong rank width"),
                }
                check(&missing);
                check(&overflow);
                check(&y);
                check(&constant);
            }
        }
    }
}

#[test]
fn omitted_middle_pair_changes_spearman_even_with_warm_target_order() {
    let y = [0.0, 1.0, 2.0, 3.0];
    let x = [0.0, f64::NAN, 1.0, 2.0];
    let budget = DrawOrderBudget::new(PrecisionProfile::Fp64, y.len(), &[Spearman], false, 1);
    let draw = PermutationTarget::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&y),
        &[Spearman],
        2,
        false,
        DrawOrder::local(&budget),
    );
    let mut scratch = PrecisionScoreScratch::new(PrecisionProfile::Fp64);
    draw.score(CpuPrecisionSlice::F64(&y), &mut scratch)
        .unwrap();
    assert!(draw.cached().is_some());
    let actual = draw
        .score(CpuPrecisionSlice::F64(&x), &mut scratch)
        .unwrap()
        .as_f64()
        .unwrap()[0];
    // Correct paired ranks are both [0,1,2]. Projected y ranks [0,2,3]
    // would give sqrt(27/28) and change a maxT tie into a miss.
    assert!((actual - 1.0).abs() < 1e-14);
    assert!(pearson_f64(&[0.0, 1.0, 2.0], &[0.0, 2.0, 3.0]) < 0.99);
}

#[test]
fn draw_budget_bounds_the_whole_batch_and_leaves_scores_unchanged() {
    for batch in [1, 7, 25, 32] {
        for width in [1, 4, 5, 8, 9] {
            let limit = MAX_TARGET_ORDER_BYTES / batch / width;
            let ordinary = DrawOrderBudget::for_shape(limit, width, batch);
            assert_eq!(ordinary.max_order_bytes, limit * width);
            assert!(ordinary.available.is_none());
            let larger = DrawOrderBudget::for_shape(limit + 1, width, batch);
            if batch == 1 {
                assert_eq!(larger.max_order_bytes, 0);
            } else {
                let cap = larger.available.unwrap().into_inner();
                let bytes = (limit + 1) * width;
                assert!(cap < batch && cap * bytes <= MAX_TARGET_ORDER_BYTES);
                assert!((cap + 1) * bytes > MAX_TARGET_ORDER_BYTES);
            }
            assert_eq!(
                DrawOrderBudget::for_shape(usize::MAX, width, batch).max_order_bytes,
                0
            );
        }
    }
    for (n, w, b) in [
        (0, 1, 1),
        (1, 1, 1),
        (10, 0, 1),
        (10, 1, 0),
        (2, usize::MAX, 32),
    ] {
        assert_eq!(DrawOrderBudget::for_shape(n, w, b).max_order_bytes, 0);
    }
    let y = [4.0, 3.0, -0.0, 0.0];
    let disabled = DrawOrderBudget::for_shape(MAX_TARGET_ORDER_BYTES / 9 + 1, 9, 25);
    let draw = PermutationTarget::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&y),
        &[Spearman, MutualInfo],
        2,
        false,
        DrawOrder::local(&disabled),
    );
    check_against_uncached(&draw, CpuPrecisionSlice::F64(&y));
    assert!(draw.cached().is_none());
}

#[test]
fn unary_capacity_charges_slot_metadata_after_the_entire_target_window() {
    let capacity = |n, width, draws| {
        DrawOrderBudget::for_shape(n, width, draws)
            .sharing_plan(usize::MAX, usize::MAX, false)
            .map_or(0, |p| p.columns)
    };
    assert_eq!(capacity(2, 1, 2), MAX_ORDER_SLOTS);
    for (n, width, draws) in [
        (1, 9, 25),
        (128, 0, 25),
        (128, 9, 0),
        (128, 9, 1),
        (74_565, 9, 25),
        (74_566, 9, 25),
        (usize::MAX, 9, 2),
        (3, 1, usize::MAX),
    ] {
        assert_eq!(capacity(n, width, draws), 0);
    }
    assert_eq!(capacity(65_537, 9, 25), 3);
    let header = size_of::<UnaryOrders<'_>>();
    let slot = size_of::<OnceLock<ColumnOrder>>();
    for width in [1, 4, 5, 8, 9] {
        for draws in [2, 25, 32] {
            // Last row count that can retain even one column.
            let n = (MAX_TARGET_ORDER_BYTES - header - slot) / (width * (draws + 1));
            assert_eq!(capacity(n, width, draws), 1);
            assert_eq!(capacity(n + 1, width, draws), 0);
            assert!(DrawOrderBudget::for_shape(n + 1, width, draws)
                .available
                .is_none());
        }
    }
}

impl DrawOrderBudget {
    pub(crate) fn held_ids(&self) -> &[u32] {
        &self.planned_columns
    }
}

impl UnaryOrders<'_> {
    pub(crate) fn initialized_prefix(&self, budget: &DrawOrderBudget) -> usize {
        self.slots[..self.slots.len() - budget.pair_slots]
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }

    pub(crate) fn initialized_pairs(&self, budget: &DrawOrderBudget) -> usize {
        self.slots
            .iter()
            .rev()
            .take(budget.pair_slots)
            .filter(|slot| slot.get().is_some())
            .count()
    }

    pub(crate) fn initialized(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }
}

#[test]
fn complete_permutation_facts_outlive_neither_generation_nor_population() {
    use crate::significance::precision_permutation_target;
    let rows = 259;
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let features: Vec<_> = (0..rows)
            .flat_map(|i| {
                [
                    (i % 23) as f64,
                    if i == 9 {
                        f64::INFINITY
                    } else {
                        (i % 9) as f64
                    },
                    if i == 0 { -0. } else { 0. },
                ]
            })
            .collect();
        let target: Vec<_> = (0..rows)
            .map(|i| match i % 13 {
                0 => 0.,
                1 => -0.,
                v => v as f64 / 16.,
            })
            .collect();
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            rows as u64,
            3,
            features,
            target.clone(),
        )
        .unwrap();
        let replace = |m: &mut CpuPrecisionMatrix, y: Vec<f64>| {
            match profile {
                PrecisionProfile::Fp64 => m.replace_target_f64(y),
                _ => m.replace_target_f32(y.into_iter().map(|v| v as f32).collect()),
            }
            .unwrap();
        };
        let mut missing = target.clone();
        missing[0] = f64::NAN;
        let shifted: Vec<_> = target.iter().map(|v| -7. + 10. * v).collect();
        for (version, y) in [target.clone(), missing, shifted, target]
            .into_iter()
            .enumerate()
        {
            replace(&mut matrix, y);
            for (metrics, fixed) in [
                (&[MutualInfo][..], true),
                (&[Spearman, MutualInfo][..], false),
                (&[MutualInfo, Spearman][..], true),
                (&[Spearman][..], false),
            ] {
                let mut budget = DrawOrderBudget::new(profile, rows, metrics, fixed, 1);
                let witness = UnaryOrders::for_permutations(
                    &mut budget,
                    &matrix,
                    Vec::new(),
                    PairOrders::None,
                );
                assert_eq!(witness.is_none(), version == 1);
                if let Some(facts) = &witness {
                    assert!(facts.slots.is_empty());
                    assert!(facts.identifies(&matrix, 0, matrix.column(0)));
                    assert!(!facts.identifies(&matrix, 1, matrix.column(1)));
                    assert!(!facts.identifies(&matrix, 2, matrix.column(0)));
                    assert!(!facts.identifies(&matrix, 3, matrix.column(0)));
                }
                let shuffled =
                    precision_permutation_target(profile, matrix.target(), 201, 3).unwrap();
                let values = match &shuffled {
                    CpuPrecisionValues::F32(v) => CpuPrecisionSlice::F32(v),
                    CpuPrecisionValues::F64(v) => CpuPrecisionSlice::F64(v),
                };
                let draw = PermutationTarget::new(
                    profile,
                    values,
                    metrics,
                    16,
                    fixed,
                    DrawOrder {
                        unary: witness.as_ref(),
                        ..DrawOrder::local(&budget)
                    },
                );
                for col in [0, 1, 2] {
                    let mut actual = PrecisionScoreScratch::new(profile);
                    let mut plain = PrecisionScoreScratch::new(profile);
                    let x = matrix.column(col);
                    let got = bits(
                        draw.score_combo(&matrix, &[col as u32], x, &mut actual)
                            .unwrap(),
                    );
                    let want = bits(
                        score_precision_signal_metrics_into(
                            profile, x, values, metrics, 16, fixed, &mut plain,
                        )
                        .unwrap(),
                    );
                    assert_eq!(got, want);
                    if fixed {
                        assert_eq!(actual.fixed_mi.joint, plain.fixed_mi.joint);
                        assert_eq!(actual.fixed_mi.hist_x, plain.fixed_mi.hist_x);
                        assert_eq!(actual.fixed_mi.hist_y, plain.fixed_mi.hist_y);
                        let bytes = |s: &FixedMiScratch| {
                            (s.finite_f32_x.capacity() + s.finite_f32_y.capacity()) * 4
                                + (s.finite_f64_x.capacity() + s.finite_f64_y.capacity()) * 8
                        };
                        assert!(bytes(&plain.fixed_mi) > 0);
                        assert_eq!(bytes(&actual.fixed_mi) == 0, version != 1 && col != 1);
                    }
                }
            }
        }
    }
}

#[test]
fn unary_orders_use_a_physical_prefix_even_when_the_uncached_column_wins() {
    // Reach the real metadata limit with four rows. Visit the first
    // excluded column before the last admitted one in both draws.
    let profile = PrecisionProfile::Mixed;
    let metrics = [Spearman, MutualInfo];
    let cols = MAX_ORDER_SLOTS + 1;
    let last = MAX_ORDER_SLOTS - 1;
    let first = [-2., -1., -0., 0.];
    let second = [-2., -0., -1., 0.];
    let mut features = vec![0.; 4 * cols];
    for (i, row) in features.chunks_exact_mut(cols).enumerate() {
        row[last] = first[i];
        row[last + 1] = second[i];
    }
    let matrix =
        CpuPrecisionMatrix::from_row_major_f32(profile, 4, cols as u32, features, first.to_vec())
            .unwrap();
    let mut budget = DrawOrderBudget::new(profile, 4, &metrics, false, 2);
    let orders = budget.unary_orders(&matrix).unwrap();
    assert_eq!(orders.slots.len(), MAX_ORDER_SLOTS);
    let mut scratch = PrecisionScoreScratch::new(profile);
    let mut seen_cacheable = false;
    for (target, winner) in [(&first, last), (&second, last + 1)] {
        let draw = PermutationTarget::new(
            profile,
            CpuPrecisionSlice::F32(target),
            &metrics,
            2,
            false,
            DrawOrder {
                unary: Some(&orders),
                ..DrawOrder::local(&budget)
            },
        );
        for col in [last + 1, last] {
            let scores = draw
                .score_combo(&matrix, &[col as u32], matrix.column(col), &mut scratch)
                .unwrap()
                .as_f64()
                .unwrap();
            // Swapping the middle ranks 1 and 2.5 changes their centered
            // dot product from 4.5 to 2.25. The balanced labels 0011 and
            // 0101 give one count in each joint cell when mismatched.
            if col == winner {
                assert_eq!(scores[0], 1.);
                assert!((scores[1] - (std::f64::consts::LN_2 - 0.125)).abs() < 1e-14);
            } else {
                assert_eq!(scores, &[0.5, 0.]);
            }
            seen_cacheable |= col == last;
            assert_eq!(orders.initialized(), usize::from(seen_cacheable));
        }
    }
    assert!(orders.slots[last].get().is_some());
}

#[test]
fn cold_rank_source_is_last_and_keeps_the_whole_two_draw_window() {
    // Charge full-size orders while keeping the actual matrix tiny.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let profile = PrecisionProfile::Mixed;
    let matrix =
        CpuPrecisionMatrix::from_row_major_f64(profile, 4, 6, vec![0.; 24], vec![4., 3., -0., 0.])
            .unwrap();
    let header = size_of::<UnaryOrders<'_>>();
    let metadata = size_of::<OnceLock<ColumnOrder>>();
    let payload = MAX_TARGET_ORDER_BYTES - header - 7 * metadata;
    let last_full = payload / (9 * size_of::<f64>());
    let last_source = payload / (3 * size_of::<f64>() + 6 * size_of::<u32>());
    for (rows, count) in [
        (last_full, 7),
        (last_full + 1, 7),
        (last_source, 7),
        (last_source + 1, 6),
        (350_115, 6),
    ] {
        let mut budget = DrawOrderBudget::new(profile, rows, &[Spearman], false, 2);
        let orders = pool.install(|| budget.unary_orders(&matrix).unwrap());
        assert_eq!(orders.slots.len(), count);
        assert!(!orders.identifies(&matrix, 6, matrix.column(0)));
        assert!(budget.available_slots().is_none());
        let compact = 6 - budget.typed_prefix;
        let typed = count + 2 - compact;
        assert!(
            header + count * metadata + (8 * typed + 4 * compact) * rows <= MAX_TARGET_ORDER_BYTES
        );
        if rows == last_full {
            assert_eq!(compact, 0);
        } else if rows == last_full + 1 {
            assert_eq!(compact, 1);
        } else if rows == last_source {
            assert_eq!(compact, 6);
        }
        let mut shuffled = matrix.target_f32().unwrap().to_vec();
        crate::permutation::for_each_swap(shuffled.len(), 5, |i, j| shuffled.swap(i, j));
        let draw = PermutationTarget::new(
            profile,
            CpuPrecisionSlice::F32(&shuffled),
            &[Spearman],
            4,
            false,
            DrawOrder {
                budget: &budget,
                unary: Some(&orders),
                resident: None,
                seed: 5,
            },
        );
        check_against_uncached(&draw, CpuPrecisionSlice::F32(&[1., 2., 4., 3.]));
        assert!(draw.cached().is_some());
        assert_eq!(budget.replays(), usize::from(count == 7));
    }
}

#[test]
fn cold_rank_source_and_live_draws_fit_at_the_metadata_boundary() {
    // Six physical columns, one shared source, and the actual row count.
    // The source fits above a two-worker reserve. Its header alone can
    // make the difference between three and four live target orders.
    let profile = PrecisionProfile::Mixed;
    let rows = 190_644;
    let matrix = CpuPrecisionMatrix::from_row_major_f32(
        profile,
        rows as u64,
        6,
        vec![0.; rows * 6],
        (0..rows).map(|i| (i / 2) as f32).collect(),
    )
    .unwrap();
    let header = size_of::<UnaryOrders<'_>>();
    let slot = size_of::<OnceLock<ColumnOrder>>();
    let bytes = rows * size_of::<f64>();
    let limit = (MAX_TARGET_ORDER_BYTES - header - 7 * slot) / bytes - 7;
    let mut budget = DrawOrderBudget::new(profile, rows, &[Spearman], false, 25);
    // Increasing the worker reserve can force a spill without losing
    // the source. An all-typed table would have to give up that source.
    let pressured = budget.sharing_plan(6, limit + 1, true).unwrap();
    assert_eq!(pressured.slots(), 7);
    assert!(pressured.typed_prefix < 6);
    assert_eq!(pressured.leases, limit + 1);
    let full = DrawOrderBudget::for_shape(rows, 8, 25)
        .sharing_plan(6, limit + 1, true)
        .unwrap();
    assert!(!full.source);
    assert_eq!(
        full.columns,
        (MAX_TARGET_ORDER_BYTES - header - (limit + 1) * bytes) / (bytes + slot)
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let orders = pool.install(|| budget.unary_orders(&matrix).unwrap());
    assert_eq!(orders.slots.len(), 7);
    assert_eq!(budget.typed_prefix, 6);
    assert_eq!(budget.available_slots(), Some(limit));
    if (header, slot) == (24, 80) {
        assert_eq!(limit, 3);
    }
    let shuffled = crate::significance::permutation_target(matrix.target_f32().unwrap(), 7, 0);
    let make_draw = || {
        PermutationTarget::new(
            profile,
            CpuPrecisionSlice::F32(&shuffled),
            &[Spearman],
            96,
            false,
            DrawOrder {
                budget: &budget,
                unary: Some(&orders),
                resident: None,
                seed: 0x6dcd_50c7_f3ed_c106, // base 7, permutation 0
            },
        )
    };
    let held: Vec<_> = (0..limit).map(|_| make_draw()).collect();
    for draw in &held {
        let ranks = &draw.axis::<_, f64>(&shuffled).unwrap().ranks;
        assert_eq!(ranks.len(), rows);
        // Each input value occurs twice. The zero-based midrank of v
        // is exactly 2*v + 1/2, independent of any sorting algorithm.
        assert!(ranks
            .iter()
            .zip(&shuffled)
            .all(|(&r, &v)| r == 2.0 * f64::from(v) + 0.5));
    }
    assert_eq!(orders.initialized(), 1);
    assert!(orders.slots[6].get().is_some());
    assert_eq!(budget.available_slots(), Some(0));
    let denied = make_draw();
    assert!(denied.axis::<_, f64>(&shuffled).is_none());
    drop(held);
    assert_eq!(budget.available_slots(), Some(limit));
    assert!(denied.axis::<_, f64>(&shuffled).is_none());
    assert_eq!(budget.replays(), limit);
    assert!(make_draw().axis::<_, f64>(&shuffled).is_some());
    assert_eq!(budget.replays(), limit + 1);
    assert!(matrix.adaptive_target().get().is_none());
}

#[test]
fn index_compares_useful_coverage_before_dropping_a_source_or_typed_slots() {
    // Pick a row count where dropping the last column barely saves the
    // dense cold source. The ID allocation would consume those savings.
    let n = 4_093;
    let payload = MAX_TARGET_ORDER_BYTES
        - size_of::<UnaryOrders<'_>>()
        - (n + 1) * size_of::<OnceLock<ColumnOrder>>();
    let rows = payload / (n * 4 + 3 * 8);
    let budget = DrawOrderBudget::new(PrecisionProfile::Mixed, rows, &[Spearman], false, 32);
    let dense = budget.sharing_plan(n, 2, true).unwrap();
    assert_eq!(dense.columns, n);
    assert!(dense.source);
    let mut ids: Vec<_> = (0..n as u32 - 1).collect();
    assert!(budget
        .indexed_plan(&dense, &mut ids, 2, true, None)
        .is_none());

    // A high-ID family can benefit from a partial table. No slot for the
    // optional source may be mistaken for the last requested column.
    let budget = DrawOrderBudget::new(PrecisionProfile::Mixed, 256_000, &[Spearman], false, 32);
    let dense = budget.sharing_plan(26, 2, true).unwrap();
    let mut ids: Vec<_> = (13..26).rev().collect();
    let (plan, bytes) = budget
        .indexed_plan(&dense, &mut ids, 2, true, None)
        .unwrap();
    assert_eq!(dense.requested(&ids).0, 0);
    assert_eq!(plan.columns, 12);
    assert!(!plan.source);
    assert_eq!(ids[plan.slots()], 25);
    assert_eq!(
        bytes,
        size_of::<Vec<u32>>() + ids.capacity() * size_of::<u32>()
    );
    let mut prefix: Vec<_> = (0..13).collect();
    assert!(budget
        .indexed_plan(&dense, &mut prefix, 2, true, None)
        .is_none());
    let mut oversized = Vec::with_capacity(MAX_ORDER_SLOTS + 1);
    oversized.push(25);
    assert!(budget
        .indexed_plan(&dense, &mut oversized, 2, true, None)
        .is_none());
}

#[test]
fn sparse_slots_follow_physical_ids_and_separate_source_from_columns() {
    // Four typed entries and two compact entries, with a source slot
    // at position 6. Physical feature 6 is outside this request.
    let rows = 256_000;
    let profile = PrecisionProfile::Mixed;
    let matrix = CpuPrecisionMatrix::from_row_major_f32(
        profile,
        rows as u64,
        12,
        (0..rows)
            .flat_map(|i| (0..12).map(move |j| (i / (j + 1)) as f32))
            .collect(),
        (0..rows).rev().map(|i| i as f32).collect(),
    )
    .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let mut budget = DrawOrderBudget::new(profile, rows, &[Spearman], false, 32);
    let ids = vec![11, 7, 1, 9, 4, 5, 11];
    let orders = pool.install(|| {
        budget
            .prepare_orders(&matrix, ids, PairOrders::None)
            .unwrap()
    });
    assert_eq!(budget.planned_columns, [1, 4, 5, 7, 9, 11]);
    assert_eq!(orders.slots.len(), 7);
    assert_eq!(budget.typed_prefix, 4);
    assert_eq!(budget.available_slots(), Some(2));
    let charge = size_of::<UnaryOrders<'_>>()
        + 7 * size_of::<OnceLock<ColumnOrder>>()
        + size_of::<Vec<u32>>()
        + budget.planned_columns.capacity() * 4
        + ((4 + 1 + 2) * 8 + 2 * 4) * rows;
    assert!(charge <= MAX_TARGET_ORDER_BYTES);
    let shuffled = crate::significance::permutation_target(matrix.target_f32().unwrap(), 7, 0);
    let values = CpuPrecisionSlice::F32(&shuffled);
    let draw = PermutationTarget::new(
        profile,
        values,
        &[Spearman],
        4,
        false,
        DrawOrder {
            unary: Some(&orders),
            seed: 0x6dcd_50c7_f3ed_c106,
            ..DrawOrder::local(&budget)
        },
    );
    let mut scratch = PrecisionScoreScratch::new(profile);
    for i in [6, 11, 7, 0, 9, 11] {
        let x = matrix.column(i);
        let got = bits(
            draw.score_combo(&matrix, &[i as u32], x, &mut scratch)
                .unwrap(),
        );
        let expected = score_precision_signal_metrics_into(
            profile,
            x,
            values,
            &[Spearman],
            4,
            false,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(got, bits(expected));
    }
    assert_eq!(orders.initialized(), 4);
    assert!(matches!(
        orders.slots[3].get(),
        Some(ColumnOrder::Native(_))
    ));
    assert!(matches!(orders.slots[4].get(), Some(ColumnOrder::Twice(_))));
    assert!(matches!(orders.slots[5].get(), Some(ColumnOrder::Twice(_))));
    assert!(matches!(
        orders.slots[6].get(),
        Some(ColumnOrder::Native(_))
    ));
    assert_eq!(budget.replays(), 1);
}

#[test]
fn first_spill_keeps_a_typed_source_and_the_full_worker_reserve() {
    // On the 24/80-byte layout 233,009 rows would overrun the budget by
    // 16 bytes if the optional target were priced as a compact column.
    let profile = PrecisionProfile::Mixed;
    let headers = size_of::<UnaryOrders<'_>>() + 7 * size_of::<OnceLock<ColumnOrder>>();
    let rows = (MAX_TARGET_ORDER_BYTES - headers) / (9 * 8) + 1;
    let features = (0..rows)
        .flat_map(|i| {
            [
                i as f32,
                if i == 1 { f32::NAN } else { 0. },
                0.,
                0.,
                0.,
                (i / 2) as f32,
            ]
        })
        .collect();
    let matrix = CpuPrecisionMatrix::from_row_major_f32(
        profile,
        rows as u64,
        6,
        features,
        (0..rows).rev().map(|i| i as f32).collect(),
    )
    .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let mut budget = DrawOrderBudget::new(profile, rows, &[Spearman], false, 25);
    // Without a cold source all columns would fit at full width.
    assert_eq!(budget.sharing_plan(6, 2, false).unwrap().typed_prefix, 6);
    let orders = pool.install(|| budget.unary_orders(&matrix).unwrap());
    assert_eq!(orders.slots.len(), 7);
    assert_eq!(budget.typed_prefix, 5);
    assert_eq!(budget.available_slots(), Some(2));
    assert!(headers + 9 * rows * 8 > MAX_TARGET_ORDER_BYTES);
    assert!(headers + (8 * 8 + 4) * rows <= MAX_TARGET_ORDER_BYTES);

    let shuffled = crate::significance::permutation_target(matrix.target_f32().unwrap(), 7, 0);
    let values = CpuPrecisionSlice::F32(&shuffled);
    let draw = PermutationTarget::new(
        profile,
        values,
        &[Spearman],
        4,
        false,
        DrawOrder {
            unary: Some(&orders),
            seed: 0x6dcd_50c7_f3ed_c106, // base 7, permutation 0
            ..DrawOrder::local(&budget)
        },
    );
    let mut scratch = PrecisionScoreScratch::new(profile);
    let got = bits(
        draw.score_combo(&matrix, &[5], matrix.column(5), &mut scratch)
            .unwrap(),
    );
    let plain = score_precision_signal_metrics_into(
        profile,
        matrix.column(5),
        values,
        &[Spearman],
        4,
        false,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(got, bits(plain));
    draw.score_combo(&matrix, &[0], matrix.column(0), &mut scratch)
        .unwrap();
    assert!(matches!(
        orders.slots[0].get(),
        Some(ColumnOrder::Native(AdaptiveTarget::F64(_)))
    ));
    assert!(orders.slots[1].get().is_none());
    let Some(ColumnOrder::Twice(x)) = orders.slots[5].get() else {
        panic!("expected a compact final column");
    };
    assert_eq!(x.ranks.len(), rows);
    for (i, &twice) in x.ranks.iter().enumerate() {
        let begin = i / 2 * 2;
        assert_eq!(twice as usize, begin + (begin + 1).min(rows - 1));
    }
    let Some(ColumnOrder::Native(AdaptiveTarget::F64(y))) = orders.slots[6].get() else {
        panic!("expected a typed source");
    };
    assert!(y
        .ranks
        .iter()
        .copied()
        .eq((0..rows).rev().map(|i| i as f64)));
    assert_eq!(budget.replays(), 1);
    assert_eq!(budget.available_slots(), Some(1));
    assert!(matrix.adaptive_target().get().is_none());
}

#[test]
fn compact_foil_keeps_the_long_population_reduction_through_the_scorer() {
    // The foil follows draw zero of core_rank_selection.py. Draw one
    // exposes grouping differences hidden by the nearly perfect first
    // match, and exercises reuse against a second shuffled target.
    // Comparing against the same machine's ordinary scorer matters. A
    // particular vector width or the scalar hit is not a universal oracle.
    let profile = PrecisionProfile::Mixed;
    let rows = 524_291;
    let target: Vec<_> = (0..rows).map(|i| (i / 2) as f32).collect();
    let shuffled = crate::significance::permutation_target(&target, 7, 0);
    let second = crate::significance::permutation_target(&target, 7, 1);
    let mut foil = shuffled.clone();
    assert_eq!((foil[13_731], foil[109_852]), (0.0, 64.0));
    foil.swap(13_731, 109_852);
    let features = foil
        .into_iter()
        .enumerate()
        .flat_map(|(i, x)| [i as f32, x])
        .collect();
    let matrix =
        CpuPrecisionMatrix::from_row_major_f32(profile, rows as u64, 2, features, target).unwrap();
    let mut budget = DrawOrderBudget::new(profile, rows, &[Spearman], false, 20);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let orders = pool.install(|| budget.unary_orders(&matrix).unwrap());
    assert_eq!(orders.slots.len(), 2);
    assert_eq!(budget.typed_prefix, 1);
    let mut scratch = PrecisionScoreScratch::new(profile);
    for (target, seed) in [
        (&shuffled, 0x6dcd_50c7_f3ed_c106),
        (&second, 0x9eb0_bbe0_db35_90af),
    ] {
        let values = CpuPrecisionSlice::F32(target);
        let draw = PermutationTarget::new(
            profile,
            values,
            &[Spearman],
            4,
            false,
            DrawOrder {
                unary: Some(&orders),
                seed,
                ..DrawOrder::local(&budget)
            },
        );
        let column = matrix.column(1);
        let expected = bits(
            score_precision_signal_metrics_into(
                profile,
                column,
                values,
                &[Spearman],
                4,
                false,
                &mut scratch,
            )
            .unwrap(),
        );
        for _ in 0..2 {
            let got = draw
                .score_combo(&matrix, &[1], column, &mut scratch)
                .unwrap();
            assert_eq!(bits(got), expected);
        }
        assert_eq!(budget.available_slots(), Some(1));
    }
    assert_eq!(budget.available_slots(), Some(2));
    // The comparison loads only the foil, leaving the first slot cold.
    assert!(orders.slots[0].get().is_none());
    let Some(ColumnOrder::Twice(x)) = orders.slots[1].get() else {
        panic!("long foil did not exercise the compact order");
    };
    assert_eq!(x.ranks.len(), rows);
}

#[test]
fn unary_orders_bind_only_unmodified_complete_columns() {
    check_unary_columns(false);
}

#[test]
fn compact_columns_preserve_ties_labels_and_paired_population() {
    check_unary_columns(true);
}

fn check_unary_columns(spill: bool) {
    let x: Vec<_> = (0..129)
        .map(|i| match i % 11 {
            0 => -0.0,
            1 => 0.0,
            // One additional tie in mixed precision, distinct in fp64.
            3 if spill => f64::from_bits(2.0f64.to_bits() + 1),
            v => f64::from(v),
        })
        .collect();
    let features: Vec<_> = x
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| [v, if i == 7 || i == 62 { f64::NAN } else { v }, 1.0])
        .collect();
    let y: Vec<_> = (0..129).map(|i| f64::from((i * 43 + i / 9) % 17)).collect();
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let matrix =
            CpuPrecisionMatrix::from_row_major_f64(profile, 129, 3, features.clone(), y.clone())
                .unwrap();
        let stored = match profile {
            PrecisionProfile::Fp64 => x.clone(),
            _ => x.iter().map(|&v| f64::from(v as f32)).collect(),
        };
        let (ranks, labels, occupied) = reference(&stored, 4);
        // Model regenerated columns with unchanged dimensions and target.
        let other = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            129,
            3,
            features.rchunks_exact(3).flatten().copied().collect(),
            y.clone(),
        )
        .unwrap();
        for (metrics, fixed) in [
            (&[Spearman, MutualInfo][..], false),
            (&[MutualInfo][..], false),
            (&[Spearman][..], false),
            (&[MutualInfo, Spearman][..], true),
        ] {
            let mut budget = DrawOrderBudget::new(profile, 129, metrics, fixed, 2);
            let orders = budget.unary_orders(&matrix).unwrap();
            assert_eq!(budget.typed_prefix, 3);
            if spill {
                if profile == PrecisionProfile::Fp32 || !metrics.contains(&Spearman) {
                    assert_eq!(budget.compact_savings, 0);
                    continue;
                }
                // Force the compact representation for the tiny quadratic
                // oracle. A separate test reaches the real quota boundary.
                assert_eq!(budget.compact_savings, 4 * 129);
                budget.typed_prefix = 0;
            }
            let seed_slot = usize::from(
                metrics.contains(&Spearman) && (fixed || !metrics.contains(&MutualInfo)),
            );
            assert_eq!(orders.slots.len(), 3 + seed_slot);
            for index in 0..2 {
                let seed = 7 + index;
                let mut shuffled = y.clone();
                crate::permutation::for_each_swap(129, seed, |i, j| shuffled.swap(i, j));
                let narrow: Vec<_> = shuffled.iter().map(|&v| v as f32).collect();
                let target = match profile {
                    PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&shuffled),
                    _ => CpuPrecisionSlice::F32(&narrow),
                };
                let draw = PermutationTarget::new(
                    profile,
                    target,
                    metrics,
                    96,
                    fixed,
                    DrawOrder {
                        unary: Some(&orders),
                        seed,
                        ..DrawOrder::local(&budget)
                    },
                );
                let compare =
                    |m: &CpuPrecisionMatrix, combo: &[u32], signal: CpuPrecisionSlice<'_>| {
                        let mut scratch = PrecisionScoreScratch::new(profile);
                        let got = bits(draw.score_combo(m, combo, signal, &mut scratch).unwrap());
                        let plain = score_precision_signal_metrics_into(
                            profile,
                            signal,
                            target,
                            metrics,
                            96,
                            fixed,
                            &mut scratch,
                        )
                        .unwrap();
                        assert_eq!(got, bits(plain));
                    };
                compare(&matrix, &[1], matrix.column(1)); // 127 pairs
                if index == 0 {
                    assert_eq!(orders.initialized(), 0);
                }
                compare(&other, &[0], other.column(0));
                compare(&matrix, &[0], other.column(0));
                compare(&matrix, &[0, 1], matrix.column(0));
                if index == 0 {
                    assert!(orders.slots[..3].iter().all(|s| s.get().is_none()));
                    assert_eq!(orders.initialized(), seed_slot);
                }
                compare(&matrix, &[0], matrix.column(0));
                compare(&matrix, &[2], matrix.column(2)); // constant
                assert!(orders.slots[1].get().is_none());
            }
            assert_eq!(budget.replays(), 2 * seed_slot);
            assert!(matrix.adaptive_target().get().is_none());
            let verify = |r: Vec<f64>, b: &[u8], count| {
                if metrics.contains(&Spearman) {
                    assert_eq!(r, ranks);
                } else {
                    assert!(r.is_empty());
                }
                if !fixed && metrics.contains(&MutualInfo) {
                    assert_eq!(b, labels.as_slice());
                    assert_eq!(count, occupied);
                } else {
                    assert!(b.is_empty());
                }
            };
            match orders.slots[0].get().unwrap() {
                ColumnOrder::Native(AdaptiveTarget::F32(axis)) if !spill => verify(
                    axis.ranks.iter().copied().map(f64::from).collect(),
                    &axis.labels,
                    axis.occupied,
                ),
                ColumnOrder::Native(AdaptiveTarget::F64(axis)) if !spill => {
                    verify(axis.ranks.clone(), &axis.labels, axis.occupied)
                }
                ColumnOrder::Twice(axis) if spill => verify(
                    axis.ranks.iter().map(|&v| f64::from(v) * 0.5).collect(),
                    &axis.labels,
                    axis.occupied,
                ),
                _ => panic!("unexpected column representation"),
            }
        }
    }
}

#[test]
fn cold_rank_source_tracks_typed_target_replacement_and_stays_unshuffled() {
    let initial = [
        0.,
        -0.,
        1.,
        f64::from_bits(1.0f64.to_bits() + 1),
        -1.,
        3.,
        1.,
        2.,
    ];
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            8,
            1,
            (0..8).map(f64::from).collect(),
            initial.to_vec(),
        )
        .unwrap();
        let mut changed = initial;
        changed.reverse();
        let mut missing = initial;
        missing[2] = f64::NAN;
        for mut y in [initial, missing, changed, initial] {
            if profile == PrecisionProfile::Fp64 {
                matrix.replace_target_f64(y.to_vec()).unwrap();
            } else {
                let narrow = y.map(|v| v as f32);
                matrix.replace_target_f32(narrow.to_vec()).unwrap();
                y = narrow.map(f64::from);
            }
            let check = |axis: &AdaptiveTarget, values: &[f64]| {
                let ranks = reference(values, 2).0;
                match (profile, axis) {
                    (PrecisionProfile::Fp32, AdaptiveTarget::F32(a)) => {
                        assert!(a.labels.is_empty());
                        assert_eq!(a.ranks, ranks.iter().map(|&r| r as f32).collect::<Vec<_>>());
                    }
                    (PrecisionProfile::Mixed | PrecisionProfile::Fp64, AdaptiveTarget::F64(a)) => {
                        assert!(a.labels.is_empty());
                        assert_eq!(a.ranks, ranks);
                    }
                    _ => panic!("unexpected rank precision"),
                }
            };
            let mut budget = DrawOrderBudget::new(profile, 8, &[Spearman], false, 25);
            let orders =
                UnaryOrders::for_permutations(&mut budget, &matrix, Vec::new(), PairOrders::None);
            if y[2].is_nan() {
                assert!(orders.is_none());
                continue;
            }
            let orders = orders.unwrap();
            let source = &orders.slots[1];
            assert!(source.get().is_none());
            for seed in [0, u64::MAX] {
                let mut shuffled = y;
                crate::permutation::for_each_swap(8, seed, |i, j| shuffled.swap(i, j));
                let narrow = shuffled.map(|v| v as f32);
                let values = match profile {
                    PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&shuffled),
                    _ => CpuPrecisionSlice::F32(&narrow),
                };
                let draw = PermutationTarget::new(
                    profile,
                    values,
                    &[Spearman],
                    4,
                    false,
                    DrawOrder {
                        unary: Some(&orders),
                        seed,
                        ..DrawOrder::local(&budget)
                    },
                );
                check_against_uncached(&draw, matrix.column(0));
                check(draw.cached().unwrap(), &shuffled);
                let ColumnOrder::Native(axis) = source.get().unwrap() else {
                    panic!("cold source must retain typed ranks");
                };
                check(axis, &y);
            }
            assert_eq!(budget.replays(), 2);
            assert!(matrix.adaptive_target().get().is_none());
        }
        score_precision_continuous_combo(&matrix, &[0], &[Spearman, MutualInfo], 4, false).unwrap();
        assert!(matrix.adaptive_target().get().is_some());
        let mut budget = DrawOrderBudget::new(profile, 8, &[Spearman], false, 25);
        assert_eq!(budget.unary_orders(&matrix).unwrap().slots.len(), 1);
    }
}

#[test]
fn draw_slots_cross_the_old_cliff_without_materializing_large_orders() {
    let metrics = &[Spearman, MutualInfo];
    for profile in [PrecisionProfile::Mixed, PrecisionProfile::Fp64] {
        let low = DrawOrderBudget::new(profile, 74_565, metrics, false, 25);
        assert!(low.available.is_none());
        assert_eq!(low.max_order_bytes, 74_565 * 9);
        let high = DrawOrderBudget::new(profile, 74_566, metrics, false, 25);
        assert_eq!(high.available.unwrap().into_inner(), 24);
        for (schedule, fixed, width) in [
            (&[Spearman][..], true, 8),
            (&[MutualInfo][..], false, 1),
            (&metrics[..], true, 8),
            (&metrics[..], false, 9),
            (&[MutualInfo][..], true, 0),
            (&[Pearson, R2][..], false, 0),
        ] {
            let budget = DrawOrderBudget::new(profile, 74_566, schedule, fixed, 25);
            assert_eq!(budget.max_order_bytes, 74_566 * width);
        }
    }
    let narrow = DrawOrderBudget::new(PrecisionProfile::Fp32, 74_566, metrics, false, 25);
    assert!(narrow.available.is_none());
    assert_eq!(narrow.max_order_bytes, 74_566 * 5);
}

fn tiny_draw(budget: &DrawOrderBudget) -> PermutationTarget<'_> {
    PermutationTarget::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&[4.0, 3.0, -0.0, 0.0]),
        &[Spearman, MutualInfo],
        2,
        false,
        DrawOrder::local(budget),
    )
}

const COMPLETE: CpuPrecisionSlice<'static> = CpuPrecisionSlice::F64(&[1.0, 3.0, 2.0, 4.0]);

#[test]
fn draw_slots_follow_live_orders_across_nested_rayon_work() {
    // Charge the same bytes as a full-size order for a tiny fixture. One
    // worker can have several suspended draws, even within a single request.
    let budget = DrawOrderBudget::for_shape(MAX_TARGET_ORDER_BYTES / 9, 9, 25);
    let free = budget.available.as_ref().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let outer = tiny_draw(&budget);
        check_against_uncached(&outer, CpuPrecisionSlice::F64(&[1.0, f64::NAN, 2.0, 4.0]));
        assert_eq!(free.load(AtomicOrdering::Relaxed), 1);
        check_against_uncached(&outer, COMPLETE);
        assert!(outer.cached().is_some());
        assert_eq!(free.load(AtomicOrdering::Relaxed), 0);
        // A compatible resident source still needs a lease for its copy.
        let mut values = [4.0, 3.0, -0.0, 0.0];
        let resident = AdaptiveTarget::F64(ordered_axis(&values, 2, true));
        crate::permutation::for_each_swap(4, 7, |i, j| values.swap(i, j));
        let warm = || {
            PermutationTarget::new(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(&values),
                &[Spearman, MutualInfo],
                2,
                false,
                DrawOrder {
                    budget: &budget,
                    resident: Some(&resident),
                    unary: None,
                    seed: 7,
                },
            )
        };
        let nested = || {
            let inner = warm();
            check_against_uncached(&inner, COMPLETE);
            assert!(inner.cached().is_none());
            inner
        };
        let (denied, _) = rayon::join(nested, nested);
        drop(outer);
        assert_eq!(free.load(AtomicOrdering::Relaxed), 1);
        // The first denied access is final for that draw. A new draw can
        // immediately use the returned slot, independent of scheduling.
        check_against_uncached(&denied, COMPLETE);
        assert!(denied.cached().is_none());
        assert_eq!(budget.replays(), 0);
        let next = warm();
        check_against_uncached(&next, COMPLETE);
        assert!(next.cached().is_some());
        assert_eq!(budget.replays(), 1);
    });
    assert_eq!(free.load(AtomicOrdering::Relaxed), 1);
}

#[test]
fn draw_slots_are_request_local_and_returned_on_unwind() {
    use rayon::prelude::*;
    let budget = DrawOrderBudget::for_shape(MAX_TARGET_ORDER_BYTES / 3, 1, 32);
    let other = DrawOrderBudget::for_shape(MAX_TARGET_ORDER_BYTES / 3, 1, 32);
    let free = budget.available.as_ref().unwrap();
    let held: Vec<_> = (0..32usize)
        .into_par_iter()
        .map(|_| {
            let draw = tiny_draw(&budget);
            check_against_uncached(&draw, COMPLETE);
            draw
        })
        .collect();
    assert_eq!(held.iter().filter(|d| d.cached().is_some()).count(), 3);
    assert_eq!(free.load(AtomicOrdering::Relaxed), 0);
    let separate = tiny_draw(&other);
    check_against_uncached(&separate, COMPLETE);
    assert!(separate.cached().is_some());
    drop(held);
    assert_eq!(free.load(AtomicOrdering::Relaxed), 3);
    let result = std::panic::catch_unwind(|| {
        let draw = tiny_draw(&budget);
        check_against_uncached(&draw, COMPLETE);
        assert_eq!(free.load(AtomicOrdering::Relaxed), 2);
        panic!("discard current permutation");
    });
    let panic = result.unwrap_err();
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"discard current permutation")
    );
    assert_eq!(free.load(AtomicOrdering::Relaxed), 3);
}

#[test]
fn shuffling_a_resident_axis_preserves_ties_and_adaptive_labels() {
    let n = 129;
    let mut y = (0..n).map(|i| ((37 * i) % 11) as f64).collect::<Vec<_>>();
    y[0] = -0.0;
    y[3..35].fill(2.);
    y[95] = f64::from_bits(1.0f64.to_bits() + 1);
    let x = (0..n).map(|i| ((i * 3) % 7) as f64).collect::<Vec<_>>();
    let mut partial = x.clone();
    partial[1] = f64::NAN;
    partial[91] = f64::INFINITY;
    let resident = AdaptiveTarget::F64(ordered_axis(&y, 4, true));
    for seed in [0, 1, 201, u64::MAX] {
        let mut shuffled = y.clone();
        crate::permutation::for_each_swap(n, seed, |i, j| shuffled.swap(i, j));
        let (ranks, labels, occupied) = reference(&shuffled, 4);
        for (metrics, fixed) in [
            (&[Spearman, MutualInfo][..], false),
            (&[MutualInfo][..], false),
            (&[MutualInfo, Spearman][..], true),
            (&[Spearman][..], false),
        ] {
            let budget = DrawOrderBudget::new(PrecisionProfile::Fp64, n, metrics, fixed, 25);
            let order = DrawOrder {
                budget: &budget,
                resident: Some(&resident),
                unary: None,
                seed,
            };
            let draw = PermutationTarget::new(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(&shuffled),
                metrics,
                4,
                fixed,
                order,
            );
            let replay = order
                .replay::<f64>(n, draw.template, draw.with_ranks)
                .unwrap();
            if draw.with_ranks {
                assert_eq!(replay.ranks, ranks);
            } else {
                assert!(replay.ranks.is_empty());
            }
            if draw.template.is_some() {
                assert_eq!(replay.labels, labels);
                assert_eq!(replay.occupied, occupied);
            } else {
                assert!(replay.labels.is_empty());
            }
            assert!(order
                .replay::<f64>(n - 1, draw.template, draw.with_ranks)
                .is_none());
            assert!(order
                .replay::<f32>(n, draw.template, draw.with_ranks)
                .is_none());
            assert!(order.replay::<f64>(n, Some(2), false).is_none());
            check_against_uncached(&draw, CpuPrecisionSlice::F64(&partial));
            assert!(draw.cached().is_none());
            assert_eq!(budget.replays(), 0);
            check_against_uncached(&draw, CpuPrecisionSlice::F64(&x));
            assert!(draw.cached().is_some());
            assert_eq!(budget.replays(), 1);
            check_against_uncached(&draw, CpuPrecisionSlice::F64(&partial));
            if draw.template.is_some() {
                // Two missing rows crossed 128 above. Now keep every row
                // but request a different template for the same target.
                let other = PermutationTarget::new(
                    PrecisionProfile::Fp64,
                    draw.values,
                    metrics,
                    2,
                    fixed,
                    order,
                );
                check_against_uncached(&other, CpuPrecisionSlice::F64(&x));
                assert!(other.cached().is_some());
            }
            assert_eq!(budget.replays(), 1);
        }
    }
}

#[test]
fn replay_keeps_narrow_input_ties_with_the_requested_rank_precision() {
    let metrics = &[Spearman, MutualInfo];
    for n in [127, 128, 129] {
        let mut y: Vec<_> = (0..n).map(|i| (i % 11) as f32).collect();
        y[0] = -0.0;
        y[1] = f32::from_bits(1.0f32.to_bits() + 1);
        y[5..90].fill(3.);
        let x: Vec<_> = (0..n).map(|i| ((17 * i) % 29) as f32).collect();
        let bins = if n < 128 { 2 } else { 4 };
        let seed = 201;
        let mut shuffled = y.clone();
        crate::permutation::for_each_swap(n, seed, |i, j| shuffled.swap(i, j));
        let expected: Vec<_> = shuffled.iter().copied().map(f64::from).collect();
        let (ranks, labels, occupied) = reference(&expected, bins);
        for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
            let resident = if profile == PrecisionProfile::Fp32 {
                AdaptiveTarget::F32(ordered_axis(&y, bins as u32, true))
            } else {
                AdaptiveTarget::F64(ordered_axis(&y, bins as u32, true))
            };
            let budget = DrawOrderBudget::new(profile, n, metrics, false, 1);
            let draw = PermutationTarget::new(
                profile,
                CpuPrecisionSlice::F32(&shuffled),
                metrics,
                4,
                false,
                DrawOrder {
                    budget: &budget,
                    resident: Some(&resident),
                    unary: None,
                    seed,
                },
            );
            check_against_uncached(&draw, CpuPrecisionSlice::F32(&x));
            assert_eq!(budget.replays(), 1);
            let (actual, ids, used) = match draw.cached().unwrap() {
                AdaptiveTarget::F32(a) => (CpuPrecisionSlice::F32(&a.ranks), &a.labels, a.occupied),
                AdaptiveTarget::F64(a) => (CpuPrecisionSlice::F64(&a.ranks), &a.labels, a.occupied),
            };
            let expected_ranks = ranks.iter().map(|&v| v as f32).collect::<Vec<_>>();
            let expected = if profile == PrecisionProfile::Fp32 {
                CpuPrecisionSlice::F32(&expected_ranks)
            } else {
                CpuPrecisionSlice::F64(&ranks)
            };
            assert_eq!(bits(actual), bits(expected));
            assert_eq!(*ids, labels);
            assert_eq!(used, occupied);
        }
    }
}

#[test]
fn rankless_order_falls_back_without_being_upgraded() {
    let y = [1., -1., 1., 2.];
    let x = [0., -2., 3., 4.];
    let resident = AdaptiveTarget::F32(ordered_axis(&y, 2, false));
    let metrics = &[MutualInfo, Spearman];
    let budget = DrawOrderBudget::new(PrecisionProfile::Fp32, 4, metrics, false, 2);
    let order = DrawOrder {
        budget: &budget,
        resident: Some(&resident),
        unary: None,
        seed: 8,
    };
    assert!(order.replay::<f32>(4, Some(2), true).is_none());
    let mut shuffled = y;
    crate::permutation::for_each_swap(4, 8, |i, j| shuffled.swap(i, j));
    let draw = PermutationTarget::new(
        PrecisionProfile::Fp32,
        CpuPrecisionSlice::F32(&shuffled),
        metrics,
        2,
        false,
        order,
    );
    check_against_uncached(&draw, CpuPrecisionSlice::F32(&x));
    assert_eq!(budget.replays(), 0);
    assert!(f32::borrow_axis(&resident).unwrap().ranks.is_empty());
    assert_eq!(
        f32::borrow_axis(draw.cached().unwrap())
            .unwrap()
            .ranks
            .len(),
        4
    );
}

#[test]
fn standalone_rank_draw_respects_an_existing_labels_only_order() {
    let profile = PrecisionProfile::Mixed;
    let matrix = CpuPrecisionMatrix::from_row_major_f32(
        profile,
        6,
        1,
        vec![1., 2., 4., 3., 8., 7.],
        vec![2., 3., -0., 0., 7., -3.],
    )
    .unwrap();
    score_precision_continuous_combo(&matrix, &[0], &[MutualInfo], 4, false).unwrap();
    let resident = matrix.adaptive_target().get().unwrap();
    let labels = f64::borrow_axis(resident).unwrap().labels.clone();
    assert_eq!(labels.len(), 6);
    let mut budget = DrawOrderBudget::new(profile, 6, &[Spearman], false, 25);
    let orders = budget.unary_orders(&matrix).unwrap();
    assert_eq!(orders.slots.len(), 1);
    let mut shuffled = matrix.target_f32().unwrap().to_vec();
    crate::permutation::for_each_swap(6, 29, |i, j| shuffled.swap(i, j));
    let draw = PermutationTarget::new(
        profile,
        CpuPrecisionSlice::F32(&shuffled),
        &[Spearman],
        4,
        false,
        DrawOrder {
            budget: &budget,
            unary: Some(&orders),
            resident: Some(resident),
            seed: 29,
        },
    );
    check_against_uncached(&draw, matrix.column(0));
    assert_eq!(budget.replays(), 0);
    let local = f64::borrow_axis(draw.cached().unwrap()).unwrap();
    assert!(local.labels.is_empty());
    assert_eq!(local.ranks.len(), 6);
    let original = f64::borrow_axis(matrix.adaptive_target().get().unwrap()).unwrap();
    assert!(original.ranks.is_empty());
    assert_eq!(original.labels, labels);
}

#[test]
fn sharing_retains_full_windows_or_charges_for_every_lease_and_slot() {
    for width in [1, 4, 5, 8, 9] {
        for workers in [1, 2, 4, 16, usize::MAX] {
            for draws in [1, 2, 7, 25, 32] {
                for rows in [
                    2,
                    1025,
                    58255,
                    65537,
                    74565,
                    74566,
                    131079,
                    1_864_135,
                    usize::MAX,
                ] {
                    let budget = DrawOrderBudget::for_shape(rows, width, draws);
                    for cols in [1, 6, 1025, usize::MAX] {
                        let Some(plan) = budget.sharing_plan(cols, workers, false) else {
                            continue;
                        };
                        let (count, limit) = (plan.columns, plan.leases);
                        let row_bytes = rows * width;
                        let charged = size_of::<UnaryOrders<'_>>()
                            + count * (size_of::<OnceLock<ColumnOrder>>() + row_bytes)
                            + limit * row_bytes;
                        assert!(charged <= MAX_TARGET_ORDER_BYTES);
                        assert!((1..=cols.min(MAX_ORDER_SLOTS)).contains(&count));
                        assert!((workers.max(1).min(draws)..=draws).contains(&limit));
                    }
                }
            }
        }
    }
    let plan = |n, workers| {
        DrawOrderBudget::for_shape(n, 9, 25)
            .sharing_plan(6, workers, false)
            .map(|p| (p.columns, p.leases))
    };
    assert_eq!(plan(74566, 2), Some((6, 18)));
    assert_eq!(plan(74566, 16), Some((6, 18)));
    assert_eq!(plan(74566, 25), None);
    assert_eq!(plan(65537, 16), Some((6, 22)));
    assert_eq!(plan(65537, 25), Some((3, 25)));
    // Ten orders leave only 496 bytes. The table layout determines whether
    // that fits six columns and four target leases on this toolchain.
    let metadata = size_of::<UnaryOrders<'_>>() + 6 * size_of::<OnceLock<ColumnOrder>>();
    let leases = (MAX_TARGET_ORDER_BYTES - metadata) / (9 * 186_408) - 6;
    assert_eq!(plan(186_408, 2), Some((6, leases)));
    assert_eq!(plan(350115, 2), Some((3, 2)));
    assert_eq!(plan(131079, 2), Some((6, 8)));
}

// Independently enumerate every layout for six physical columns. Count
// headers even when a column is never visited. Lexicographic order selects
// coverage, typed target source, typed prefix and finally lease count.
fn exhaustive_plan(
    rows: usize,
    rank_bytes: usize,
    labels: bool,
    permit_source: bool,
    workers: usize,
) -> Option<(usize, bool, usize, usize)> {
    let header = size_of::<UnaryOrders<'_>>();
    let slot = size_of::<OnceLock<ColumnOrder>>();
    let full = rows * (rank_bytes + usize::from(labels));
    let compact = rows * (4 + usize::from(labels));
    let mut best = None;
    for cols in 1..=6 {
        for source in [false, true] {
            if source && (!permit_source || cols != 6) {
                continue;
            }
            for typed in 0..=cols {
                if rank_bytes != 8 && typed != cols {
                    continue;
                }
                let table = header
                    + slot * (cols + usize::from(source))
                    + full * (typed + usize::from(source))
                    + compact * (cols - typed);
                let leases = (MAX_TARGET_ORDER_BYTES.saturating_sub(table) / full).min(25);
                if leases >= workers.clamp(1, 25) {
                    best = best.max(Some((cols, source, typed, leases)));
                }
            }
        }
    }
    best
}

#[test]
fn spill_plan_matches_exhaustive_layouts() {
    for (profile, width) in [
        (PrecisionProfile::Fp32, 4),
        (PrecisionProfile::Mixed, 8),
        (PrecisionProfile::Fp64, 8),
    ] {
        for (metrics, fixed, rank_bytes, labels) in [
            (&[Spearman][..], false, width, false),
            (&[MutualInfo][..], false, 0, true),
            (&[Spearman, MutualInfo][..], false, width, true),
            (&[Spearman, MutualInfo][..], true, width, false),
        ] {
            for n in [
                2,
                74_566,
                190_644,
                233_008,
                233_009,
                300_079,
                300_080,
                349_513,
                349_514,
                350_115,
                1 << 21,
            ] {
                let budget = DrawOrderBudget::new(profile, n, metrics, fixed, 25);
                for workers in [0usize, 2, 4, usize::MAX] {
                    for cold in [false, true] {
                        let eligible = rank_bytes != 0 && !labels && cold;
                        let best = exhaustive_plan(n, rank_bytes, labels, eligible, workers);
                        let got = budget
                            .sharing_plan(6, workers, eligible)
                            .map(|p| (p.columns, p.source, p.typed_prefix, p.leases));
                        assert_eq!(
                            got, best,
                            "{profile:?} {metrics:?} {fixed} {n} {workers} {cold}"
                        );
                    }
                }
            }
        }
    }
    let budget = DrawOrderBudget::new(PrecisionProfile::Fp64, 2, &[Spearman], false, 25);
    for cols in [MAX_ORDER_SLOTS - 1, MAX_ORDER_SLOTS, usize::MAX] {
        let plan = budget.sharing_plan(cols, 2, true).unwrap();
        assert_eq!(plan.slots(), MAX_ORDER_SLOTS);
        assert_eq!(plan.source, cols < MAX_ORDER_SLOTS);
    }
}
