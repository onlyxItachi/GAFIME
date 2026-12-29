use super::*;

// The ordinary builder and opaque signal path are deliberately used here.
// Neither may use a descriptor-based proof about empty populations.
fn reference_product(
    m: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
    fixed: bool,
) -> Vec<u64> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let signal = if m.profile() == PrecisionProfile::Fp64 {
        build_interaction_f64(m, combo, &mut y).unwrap();
        assert!(y.iter().all(|v| !v.is_finite()));
        CpuPrecisionSlice::F64(&y)
    } else {
        build_interaction_f32(m, combo, &mut x).unwrap();
        assert!(x.iter().all(|v| !v.is_finite()));
        CpuPrecisionSlice::F32(&x)
    };
    bits(
        score_precision_signal_metrics_into(
            m.profile(),
            signal,
            m.target(),
            metrics,
            16,
            fixed,
            &mut PrecisionScoreScratch::new(m.profile()),
        )
        .unwrap(),
    )
}

#[test]
fn nonfinite_mean_eliminates_only_score_work_for_empty_products() {
    let metrics = &[MutualInfo, Spearman, Pearson, R2, MutualInfo, Pearson];
    for p in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let x: Vec<_> = (0..257)
            .flat_map(|i| {
                let v = (i % 13) as f64;
                let max = if p == PrecisionProfile::Fp64 {
                    f64::MAX
                } else {
                    f32::MAX.into()
                };
                [
                    if i == 0 { f64::NAN } else { v },
                    if i == 1 { f64::INFINITY } else { v },
                    if i == 2 { f64::NEG_INFINITY } else { v },
                    max,
                    v,
                    0.,
                    (i % 17) as f64,
                ]
            })
            .collect();
        let y = (0..257)
            .map(|i| if i == 153 { f64::NAN } else { (i % 13) as f64 })
            .collect();
        let m = CpuPrecisionMatrix::from_row_major_f64(p, 257, 7, x, y).unwrap();
        // fp32 sum overflows at the second finite input. Mixed sums widen.
        assert_eq!(no_finite_product(&m, &[3, 4]), p != PrecisionProfile::Mixed);
        for combo in [&[0][..], &[4, 5], &[4, 6], &[0, 4, 7], &[]] {
            assert!(!no_finite_product(&m, combo));
        }
        for fixed in [false, true] {
            let mut s = PrecisionScoreScratch::new(p);
            let budget = DrawOrderBudget::new(p, 257, metrics, fixed, 8);
            let draw = PermutationTarget::new(
                p,
                m.target(),
                metrics,
                16,
                fixed,
                DrawOrder::local(&budget),
            );
            let mut narrow = vec![99.0];
            let mut wide = vec![99.0];
            for combo in [
                &[0, 4][..],
                &[4, 1],
                &[2, 5, 0],
                &[4, 4, 2],
                &[5, 0],
                &[3, 6],
            ] {
                if combo == [3, 6] && p == PrecisionProfile::Mixed {
                    continue;
                }
                assert!(no_finite_product(&m, combo));
                let expected = reference_product(&m, combo, metrics, fixed);
                assert_eq!(expected, vec![0; metrics.len()]);
                let unary =
                    score_precision_continuous_combo_into(&m, &[0], metrics, 16, fixed, &mut s)
                        .unwrap();
                assert_ne!(bits(unary)[2], 0);
                let scored =
                    score_precision_continuous_combo_into(&m, combo, metrics, 16, fixed, &mut s)
                        .unwrap();
                assert_eq!(bits(scored), expected);
                assert!(s.interaction_f32.is_empty() && s.interaction_f64.is_empty());
                let replay = draw
                    .score_descriptor(&m, combo, &mut narrow, &mut wide, &mut s)
                    .unwrap();
                assert_eq!(bits(replay), expected);
                assert_eq!(narrow, [99.0]);
                assert_eq!(wide, [99.0]);
                assert!(draw.cached().is_none());
            }
            assert!(draw
                .score_descriptor(&m, &[0, 4, 7], &mut narrow, &mut wide, &mut s)
                .is_err());
            assert!(score_precision_continuous_combo_into(
                &m,
                &[0, 4, 7],
                metrics,
                16,
                fixed,
                &mut s
            )
            .is_err());
            let wrong = if p == PrecisionProfile::Fp64 {
                PrecisionProfile::Fp32
            } else {
                PrecisionProfile::Fp64
            };
            let mut mismatch = PrecisionScoreScratch::new(wrong);
            assert!(draw
                .score_descriptor(&m, &[0, 4], &mut narrow, &mut wide, &mut mismatch)
                .is_err());
            assert!(score_precision_continuous_combo_into(
                &m,
                &[0, 4],
                metrics,
                16,
                fixed,
                &mut mismatch
            )
            .is_err());
        }
    }
}
