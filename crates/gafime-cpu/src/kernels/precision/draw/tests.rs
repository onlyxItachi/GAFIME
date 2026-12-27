use super::*;
use MetricKernel::{MutualInfo, Pearson, Spearman, R2};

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
            let draw = PermutationTarget::new(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(&y),
                &[MutualInfo, Spearman],
                4,
                false,
                1,
            );
            check_against_uncached(&draw, CpuPrecisionSlice::F64(&x));
            let Some(AdaptiveTarget::F64(axis)) = draw.axis.get() else {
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
        for (values, finite) in [(&y, true), (&bad_y, false)] {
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
                let draw = PermutationTarget::new(profile, target, metrics, 4, fixed, 32);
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
                assert!(draw.axis.get().is_none());
                check(&constant);
                check(&x);
                let ranks = metrics.contains(&Spearman);
                let labels = !fixed && metrics.contains(&MutualInfo);
                let first = draw.axis.get();
                assert_eq!(first.is_some(), finite && (ranks || labels));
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
    let draw = PermutationTarget::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&y),
        &[Spearman],
        2,
        false,
        1,
    );
    let mut scratch = PrecisionScoreScratch::new(PrecisionProfile::Fp64);
    draw.score(CpuPrecisionSlice::F64(&y), &mut scratch)
        .unwrap();
    assert!(draw.axis.get().is_some());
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
    for slots in [1, 7, 32] {
        for width in [1, 4, 5, 8, 9] {
            let limit = MAX_TARGET_ORDER_BYTES / slots / width;
            assert!(fits_draw_order(limit, width, slots));
            assert!(!fits_draw_order(limit + 1, width, slots));
            assert!(!fits_draw_order(usize::MAX, width, slots));
        }
    }
    assert!(!fits_draw_order(10, 0, 1));
    assert!(!fits_draw_order(10, 1, 0));
    // Force a tiny per-draw allowance without allocating a large fixture.
    let y = [4.0, 3.0, -0.0, 0.0];
    let draw = PermutationTarget::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&y),
        &[Spearman, MutualInfo],
        2,
        false,
        MAX_TARGET_ORDER_BYTES,
    );
    check_against_uncached(&draw, CpuPrecisionSlice::F64(&y));
    assert!(draw.axis.get().is_none());
}
