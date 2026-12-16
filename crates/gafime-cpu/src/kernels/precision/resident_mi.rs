//! Compare the resident shortcut against the unchanged arbitrary-signal path.
use super::*;
use std::{hint::black_box, time::Instant};

const PROFILES: [PrecisionProfile; 3] = [
    PrecisionProfile::Fp32,
    PrecisionProfile::Mixed,
    PrecisionProfile::Fp64,
];

fn fixture(profile: PrecisionProfile, rows: usize) -> CpuPrecisionMatrix {
    let x = (0..rows)
        .flat_map(|i| {
            [
                (i * 71 % 101) as f64 / 11.0,
                (i * 19 % 503) as f64 / 17.0 - 1.0,
                if i % 2 == 0 { -0.0 } else { 0.0 },
                if i == 1 {
                    f64::INFINITY
                } else {
                    (i % 5) as f64
                },
            ]
        })
        .collect();
    let y = (0..rows).map(|i| (i * 17 % 127) as f64 / 13.0).collect();
    CpuPrecisionMatrix::from_row_major_f64(profile, rows as u64, 4, x, y).unwrap()
}

fn score(
    matrix: &CpuPrecisionMatrix,
    column: usize,
    bins: u32,
    resident: bool,
    scratch: &mut PrecisionScoreScratch,
) -> u64 {
    let metrics = &[MetricKernel::MutualInfo];
    let scores = if resident {
        score_precision_continuous_combo_into(
            matrix,
            &[column as u32],
            metrics,
            bins,
            true,
            scratch,
        )
    } else {
        score_precision_signal_metrics_into(
            matrix.profile(),
            matrix.column(column),
            matrix.target(),
            metrics,
            bins,
            true,
            scratch,
        )
    }
    .unwrap();
    match scores {
        CpuPrecisionSlice::F32(values) => u64::from(values[0].to_bits()),
        CpuPrecisionSlice::F64(values) => values[0].to_bits(),
    }
}

fn compare(matrix: &CpuPrecisionMatrix) {
    let mut cached = PrecisionScoreScratch::new(matrix.profile());
    let mut direct = PrecisionScoreScratch::new(matrix.profile());
    for column in [0, 3, 2, 1] {
        for bins in [2, 32, 96] {
            let bits = score(matrix, column, bins, true, &mut cached);
            assert_eq!(bits, score(matrix, column, bins, false, &mut direct));
            if column == 2 {
                assert_eq!(bits, 0);
            }
            assert_eq!(cached.fixed_mi.hist_x, direct.fixed_mi.hist_x);
            assert_eq!(cached.fixed_mi.hist_y, direct.fixed_mi.hist_y);
            assert_eq!(cached.fixed_mi.joint, direct.fixed_mi.joint);
        }
    }
}

#[test]
fn adaptive_mi_borrows_only_complete_finite_pairs() {
    for profile in PROFILES {
        let mut matrix = fixture(profile, 257);
        for invalid_target in [false, true] {
            if invalid_target {
                let mut target: Vec<_> = (0..257).map(|i| (i % 5) as f64).collect();
                target[11] = f64::NAN;
                matrix.replace_target_f64(target).unwrap();
            }
            for column in 0..4 {
                let mut scratch = PrecisionScoreScratch::new(profile);
                for bins in [2, 96] {
                    let got = score_precision_continuous_combo_into(
                        &matrix,
                        &[column as u32],
                        &[MetricKernel::MutualInfo],
                        bins,
                        false,
                        &mut scratch,
                    )
                    .unwrap();
                    let expected = score_precision_signal(
                        profile,
                        matrix.column(column),
                        matrix.target(),
                        MetricKernel::MutualInfo,
                        bins,
                        false,
                    )
                    .unwrap();
                    match (got, expected) {
                        (CpuPrecisionSlice::F32(x), CpuPrecisionScalar::F32(y)) => {
                            assert_eq!(x[0].to_bits(), y.to_bits())
                        }
                        (CpuPrecisionSlice::F64(x), CpuPrecisionScalar::F64(y)) => {
                            assert_eq!(x[0].to_bits(), y.to_bits())
                        }
                        _ => panic!("adaptive MI changed result precision"),
                    }
                }
            }
        }
    }
}

#[test]
fn resident_mi_preserves_counts_through_invalid_and_replaced_targets() {
    for profile in PROFILES {
        for rows in [16_384, 16_385, 65_539] {
            let mut matrix = fixture(profile, rows);
            let cold = matrix.clone();
            compare(&matrix);
            assert_eq!(matrix, cold);
            assert!(matrix.replace_target_f64(vec![1.0]).is_err());
            compare(&matrix);
            let mut target: Vec<_> = (0..rows).map(|i| (i % 101) as f64 * 711.25 - 8e5).collect();
            // Removing this row removes a unique extremum from the finite-pair population.
            target[1] = 1e9;
            matrix.replace_target_f64(target.clone()).unwrap();
            compare(&matrix);
            target[0] = f64::NAN;
            matrix.replace_target_f64(target).unwrap();
            compare(&matrix);
            matrix.replace_target_f64(vec![5.; rows]).unwrap();
            compare(&matrix);
        }
    }
}

#[test]
fn concurrent_first_use_matches_independent_known_counts() {
    for profile in PROFILES {
        let rows = 32_772;
        let input: Vec<_> = (0..rows).map(|i| (i % 2) as f64).collect();
        let target = (0..rows)
            .map(|i| ((i % 2) ^ (usize::from(i % 4 == 1))) as f64)
            .collect();
        let matrix =
            CpuPrecisionMatrix::from_row_major_f64(profile, rows as u64, 1, input, target).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut scratch = PrecisionScoreScratch::new(profile);
                    score(&matrix, 0, 2, true, &mut scratch);
                    assert_eq!(scratch.fixed_mi.joint, [16_386, 0, 8_193, 8_193]);
                });
            }
        });
    }
}

// Compare with independent, owner-free single-metric calls. This also
// exercises the ordinary materialization for any centered interaction.
fn check_ordered(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
    bins: u32,
) -> Vec<u64> {
    let values = materialize_precision_combo(matrix, combo).unwrap();
    let signal = match &values {
        CpuPrecisionValues::F32(x) => CpuPrecisionSlice::F32(x),
        CpuPrecisionValues::F64(x) => CpuPrecisionSlice::F64(x),
    };
    let actual = score_precision_continuous_combo(matrix, combo, metrics, bins, false).unwrap();
    let bits: Vec<_> = match actual {
        CpuPrecisionValues::F32(v) => v.iter().map(|s| u64::from(s.to_bits())).collect(),
        CpuPrecisionValues::F64(v) => v.iter().map(|s| s.to_bits()).collect(),
    };
    let expected: Vec<_> = metrics
        .iter()
        .map(|&metric| {
            match score_precision_signal(
                matrix.profile(),
                signal,
                matrix.target(),
                metric,
                bins,
                false,
            )
            .unwrap()
            {
                CpuPrecisionScalar::F32(s) => u64::from(s.to_bits()),
                CpuPrecisionScalar::F64(s) => s.to_bits(),
            }
        })
        .collect();
    assert_eq!(bits, expected, "{combo:?}, {metrics:?}, bins={bins}");
    bits
}

#[test]
fn target_order_is_typed_cold_on_clone_and_scoped_to_an_accepted_target() {
    use MetricKernel::{MutualInfo, Spearman};
    for profile in PROFILES {
        let mut matrix = fixture(profile, 513);
        let metrics = &[Spearman, MutualInfo, Spearman];
        let first = check_ordered(&matrix, &[0], metrics, 96);
        let warm = matrix.adaptive_target().get().unwrap();
        match (profile, warm) {
            (PrecisionProfile::Fp32, AdaptiveTarget::F32(axis)) => {
                assert_eq!(axis.ranks.len(), 513)
            }
            (PrecisionProfile::Mixed | PrecisionProfile::Fp64, AdaptiveTarget::F64(axis)) => {
                assert_eq!(axis.ranks.len(), 513)
            }
            _ => panic!("wrong rank precision"),
        }
        let cold = matrix.clone();
        assert_eq!(matrix, cold);
        assert!(cold.adaptive_target().get().is_none());
        assert!(matrix.replace_target_f64(vec![0.0]).is_err());
        if profile == PrecisionProfile::Fp64 {
            assert!(matrix.replace_target_f32(vec![1.0; 513]).is_err());
            assert!(matrix
                .replace_target_f64_checked(vec![f64::NAN; 513], true)
                .is_err());
        } else {
            assert!(matrix
                .replace_target_f64_checked(vec![1.0; 513], true)
                .is_err());
            assert!(matrix
                .replace_target_f32_checked(vec![f32::NAN; 513], true)
                .is_err());
        }
        assert!(matrix.adaptive_target().get().is_some());
        assert_eq!(first, check_ordered(&matrix, &[0], metrics, 8));
        let replacement = (0..513).map(|i| (i * 71 % 101) as f64 / 11.0).collect();
        matrix.replace_target_f64(replacement).unwrap();
        assert!(matrix.adaptive_target().get().is_none());
        assert_ne!(first, check_ordered(&matrix, &[0], metrics, 96));
        let original = (0..513).map(|i| (i * 17 % 127) as f64 / 13.0).collect();
        matrix.replace_target_f64(original).unwrap();
        assert!(matrix.adaptive_target().get().is_none());
        assert_eq!(first, check_ordered(&matrix, &[0], metrics, 96));
    }
}

#[test]
fn target_order_checks_selected_template_and_rank_availability() {
    use MetricKernel::{MutualInfo, Spearman};
    let matrix = fixture(PrecisionProfile::Fp64, 512);
    check_ordered(&matrix, &[0], &[MutualInfo], u32::MAX);
    assert!(matrix.adaptive_target().get().is_some());
    let target = matrix.target_f64().unwrap();
    let cached = |bins, joint| resident_target_order::<_, f64>(&matrix, target, bins, joint);
    let order = cached(8, false).unwrap();
    assert_eq!(order.ranks.capacity(), 0);
    assert_eq!(order.labels.len(), 512);
    assert!(cached(4, false).is_none());
    assert!(cached(8, true).is_none());
    check_ordered(&matrix, &[1], &[MutualInfo], 4);
    check_ordered(&matrix, &[0, 1], &[MutualInfo, Spearman], 8);
    assert!(std::ptr::eq(order, cached(8, false).unwrap()));
    assert_eq!(order.ranks.capacity(), 0);
}

#[test]
fn target_order_requires_complete_pairs_including_after_interaction_overflow() {
    use MetricKernel::{MutualInfo, Spearman};
    let metrics = &[MutualInfo, Spearman];
    for profile in PROFILES {
        // A missing row here leaves the selected template unchanged.
        let mut matrix = fixture(profile, 513);
        check_ordered(&matrix, &[3], metrics, 96);
        check_ordered(&matrix, &[2], metrics, 96);
        check_ordered(&matrix, &[0], &[Spearman], 96);
        score_precision_continuous_combo(&matrix, &[0], metrics, 96, true).unwrap();
        assert!(matrix.adaptive_target().get().is_none());
        check_ordered(&matrix, &[0, 1], metrics, 96);
        assert!(matrix.adaptive_target().get().is_some());
        check_ordered(&matrix, &[3], metrics, 96);
        let mut target: Vec<_> = (0..513).map(|i| (i % 7) as f64).collect();
        target[3] = f64::NAN;
        matrix.replace_target_f64(target).unwrap();
        check_ordered(&matrix, &[0], metrics, 96);
        assert!(matrix.adaptive_target().get().is_none());

        let huge = if profile == PrecisionProfile::Fp64 {
            1e200
        } else {
            1e21
        };
        let mut x = vec![huge, huge, -huge, -huge];
        x.extend((0..511).flat_map(|i| [(i % 17) as f64, (i % 7) as f64]));
        let target = (0..513).map(|i| (i % 5) as f64).collect();
        let overflow = CpuPrecisionMatrix::from_row_major_f64(profile, 513, 2, x, target).unwrap();
        check_ordered(&overflow, &[0, 1], metrics, 4);
        assert!(overflow.adaptive_target().get().is_none());
        check_ordered(&overflow, &[0], metrics, 4);
        assert!(overflow.adaptive_target().get().is_some());
        check_ordered(&overflow, &[0, 1], metrics, 4);
    }
}

#[test]
fn competing_first_readers_share_only_a_compatible_target_order() {
    use MetricKernel::{MutualInfo, Spearman};
    for profile in PROFILES {
        let matrix = fixture(profile, 2048);
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let matrix = &matrix;
            let barrier = &barrier;
            for (col, bins, joint) in [(0, 4, true), (1, 8, false), (1, 4, true), (0, 8, true)] {
                scope.spawn(move || {
                    let metrics: &[_] = if joint {
                        &[Spearman, MutualInfo]
                    } else {
                        &[MutualInfo]
                    };
                    barrier.wait();
                    check_ordered(matrix, &[col], metrics, bins);
                });
            }
        });
        assert!(matrix.adaptive_target().get().is_some());
    }
}

#[test]
fn retention_limit_uses_the_requested_rank_width_without_overflow() {
    let cap = MAX_TARGET_ORDER_BYTES;
    assert!(fits_target_order::<f64>(cap, false));
    assert!(!fits_target_order::<f64>(cap + 1, false));
    assert!(fits_target_order::<f32>(cap / 5, true));
    assert!(!fits_target_order::<f32>(cap / 5 + 1, true));
    assert!(fits_target_order::<f64>(cap / 9, true));
    assert!(!fits_target_order::<f64>(cap / 9 + 1, true));
    assert!(!fits_target_order::<f64>(usize::MAX, true));
}

#[test]
#[ignore = "paired resident scoring measurement"]
fn resident_mi_probe() {
    println!("profile,rows,trial,first,calls,scan_ns,reuse_ns");
    for profile in PROFILES {
        for rows in [16_385, 131_077, 1_048_583] {
            let matrix = fixture(profile, rows);
            let mut a = PrecisionScoreScratch::new(profile);
            let mut b = PrecisionScoreScratch::new(profile);
            let calls = (524288 / rows).max(1);
            for col in [0, 1] {
                assert_eq!(
                    score(&matrix, col, 96, true, &mut a),
                    score(&matrix, col, 96, false, &mut b)
                );
            }
            for trial in 0..20 {
                let mut ns = [0; 2];
                for which in [trial % 2, 1 - trial % 2] {
                    let scratch = if which == 1 { &mut a } else { &mut b };
                    let start = Instant::now();
                    for iter in 0..calls {
                        black_box(score(black_box(&matrix), iter % 2, 96, which == 1, scratch));
                    }
                    ns[which] = start.elapsed().as_nanos();
                }
                println!(
                    "{profile:?},{rows},{trial},{},{calls},{},{}",
                    trial % 2,
                    ns[0],
                    ns[1]
                );
            }
        }
    }
}
