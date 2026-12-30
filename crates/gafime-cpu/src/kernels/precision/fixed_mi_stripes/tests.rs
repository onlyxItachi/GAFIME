use std::{hint::black_box, time::Instant};

use gafime_orchestrator::plan::combos::select_adaptive_mi_bins_for_backend;
use gafime_types::{PrecisionProfile, GAFIME_BACKEND_CPU};

use super::{dense_unary_f32, for_rows, STRIPE_ROWS};
use crate::kernels::precision::{
    corrected_mi_f32, corrected_mi_f32_with_marginals, corrected_mi_f64,
    corrected_mi_f64_with_marginals, fill_fixed_histogram_f32, fill_fixed_histogram_f64,
    mi_marginals, score_precision_continuous_combo_into, streamed_mi_oracle::reference_f32,
    CpuPrecisionMatrix, CpuPrecisionSlice, FixedMiScratch, MetricKernel, PrecisionScoreScratch,
};

fn assert_counts(actual: &FixedMiScratch, expected: &FixedMiScratch) {
    assert_eq!(actual.hist_x, expected.hist_x);
    assert_eq!(actual.hist_y, expected.hist_y);
    assert_eq!(actual.joint, expected.joint);
    assert_eq!(
        corrected_mi_f32_with_marginals(&actual.joint, &actual.hist_x, &actual.hist_y, true)
            .to_bits(),
        corrected_mi_f32_with_marginals(&expected.joint, &expected.hist_x, &expected.hist_y, true)
            .to_bits(),
    );
    assert_eq!(
        corrected_mi_f64_with_marginals(&actual.joint, &actual.hist_x, &actual.hist_y, true)
            .to_bits(),
        corrected_mi_f64_with_marginals(&expected.joint, &expected.hist_x, &expected.hist_y, true)
            .to_bits(),
    );
}

#[test]
fn fixed_mi_stripes_use_global_bounds_and_ignore_unpaired_extrema() {
    let rows = 3 * STRIPE_ROWS + 19;
    let x = (0..rows).map(|row| (row % 73) as f32 * 0.25);
    let y = (0..rows).map(|row| ((row * 11 % 41) as f32 - 20.0) * 0.5);
    let (mut x, mut y): (Vec<_>, Vec<_>) = x.zip(y).unzip();
    for boundary in (STRIPE_ROWS..rows).step_by(STRIPE_ROWS) {
        x[boundary - 1] = 0.0;
        x[boundary] = -0.0;
        y[boundary - 1] = -0.0;
        y[boundary] = 0.0;
        x[boundary + 1] = f32::MAX;
        y[boundary + 1] = f32::INFINITY;
        x[boundary + 2] = f32::NAN;
        y[boundary + 2] = f32::MIN;
    }
    let (x64, y64): (Vec<_>, Vec<_>) = x
        .iter()
        .copied()
        .zip(y.iter().copied())
        .map(|(a, b)| (f64::from(a), f64::from(b)))
        .unzip();
    let mut compact = FixedMiScratch::default();
    let mut striped = FixedMiScratch::default();
    for bins in [2, 12, 96] {
        assert!(fill_fixed_histogram_f32(
            &x,
            &y,
            bins,
            &mut compact,
            None,
            None
        ));
        assert!(fill_fixed_histogram_f32(
            &x,
            &y,
            bins,
            &mut striped,
            for_rows(rows),
            None,
        ));
        assert_counts(&striped, &compact);
        assert_eq!(striped.hist_x.iter().sum::<u32>(), rows as u32 - 6);

        assert!(fill_fixed_histogram_f64(
            &x64,
            &y64,
            bins,
            &mut compact,
            None,
            None
        ));
        assert!(fill_fixed_histogram_f64(
            &x64,
            &y64,
            bins,
            &mut striped,
            for_rows(rows),
            None,
        ));
        assert_counts(&striped, &compact);
        assert_eq!(striped.hist_x.iter().sum::<u32>(), rows as u32 - 6);
    }
    assert_eq!(striped.finite_f32_x.capacity(), 0);
    assert_eq!(striped.finite_f32_y.capacity(), 0);
    assert_eq!(striped.finite_f64_x.capacity(), 0);
    assert_eq!(striped.finite_f64_y.capacity(), 0);
}

#[test]
fn fixed_mi_stripes_accept_finite_borrowed_input_and_skip_invalid_domains() {
    let rows = 2 * STRIPE_ROWS + 37;
    let x: Vec<_> = (0..rows).map(|row| (row % 257) as f32 / 256.0).collect();
    let y: Vec<_> = x.iter().map(|a| (-a).exp()).collect();
    let mut compact = FixedMiScratch::default();
    let mut striped = FixedMiScratch::default();
    assert_eq!(for_rows(STRIPE_ROWS), None);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(for_rows(u32::MAX as usize + 1), None);
    assert!(!fill_fixed_histogram_f32(
        &x,
        &y[1..],
        64,
        &mut striped,
        for_rows(rows),
        None
    ));
    assert!(!fill_fixed_histogram_f32(
        &x,
        &vec![-0.0; rows],
        64,
        &mut striped,
        for_rows(rows),
        None
    ));
    assert!(!fill_fixed_histogram_f32(
        &x,
        &vec![f32::NAN; rows],
        64,
        &mut striped,
        for_rows(rows),
        None
    ));
    assert!(fill_fixed_histogram_f32(
        &x,
        &y,
        64,
        &mut compact,
        None,
        None
    ));
    assert!(fill_fixed_histogram_f32(
        &x,
        &y,
        64,
        &mut striped,
        for_rows(rows),
        None
    ));
    assert_counts(&striped, &compact);
    assert_eq!(striped.finite_f32_x.capacity(), 0);
    assert_eq!(striped.finite_f32_y.capacity(), 0);
}

fn expect_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[test]
fn dense_unary_requires_avx2_and_known_narrow_stripes_at_template_density() {
    let avx2 = expect_avx2();
    assert_eq!(crate::simd::fixed_bins_use_avx2(96), avx2);
    assert!(!crate::simd::fixed_bins_use_avx2(u32::MAX));
    assert!(!dense_unary_f32(STRIPE_ROWS, 2, true));
    assert_eq!(dense_unary_f32(STRIPE_ROWS + 1, 2, true), avx2);
    assert!(!dense_unary_f32(73_727, 96, true));
    assert_eq!(dense_unary_f32(73_728, 96, true), avx2);
    assert!(!dense_unary_f32(131_079, 96, false));
    assert_eq!(dense_unary_f32(u32::MAX as usize, 96, true), avx2);
    #[cfg(target_pointer_width = "64")]
    assert!(!dense_unary_f32(u32::MAX as usize + 1, 96, true));
}

#[test]
fn dense_unary_recovers_both_axes_at_the_last_narrow_total() {
    let mut x = [u32::MAX; 2];
    let mut y = [u32::MAX; 2];
    let m = u32::MAX;
    super::recover_marginals(&[m - 6, 1, 2, 3], &mut x, &mut y);
    assert_eq!(x, [m - 5, 5]);
    assert_eq!(y, [m - 4, 4]);
    assert_eq!(x.iter().sum::<u32>(), m);
    super::recover_marginals(&[0, m, 0, 0], &mut x, &mut y);
    assert_eq!(x, [m, 0]);
    assert_eq!(y, [0, m]);
}

// Compare the resident path against independent scalar binning with u64
// counts and different tile boundaries. Keep the profile's exact finalizer.
fn check_unary(
    matrix: &CpuPrecisionMatrix,
    scratch: &mut PrecisionScoreScratch,
    bins: usize,
    dense: bool,
) -> u64 {
    let x = matrix.column_f32(0).unwrap();
    let y = matrix.target_f32().unwrap();
    let known = matrix.finite_unary_ranges_f32(0).is_some();
    assert_eq!(super::dense_shape(x.len(), bins, known), dense);
    assert_eq!(
        dense_unary_f32(x.len(), bins, known),
        dense && expect_avx2()
    );
    let joint = reference_f32(x, y, bins, 7919).unwrap();
    let (rows, cols, total) = mi_marginals(&joint, bins, bins);
    let score = score_precision_continuous_combo_into(
        matrix,
        &[0],
        &[MetricKernel::MutualInfo],
        bins as u32,
        true,
        scratch,
    )
    .unwrap();
    let word = match score {
        CpuPrecisionSlice::F32(values) => {
            let bits = values[0].to_bits();
            assert_eq!(bits, corrected_mi_f32(&joint, bins, bins, true).to_bits());
            u64::from(bits)
        }
        CpuPrecisionSlice::F64(values) => {
            let bits = values[0].to_bits();
            assert_eq!(bits, corrected_mi_f64(&joint, bins, bins, true).to_bits());
            bits
        }
    };
    let actual = &scratch.fixed_mi;
    for (got, want) in [
        (&actual.joint, joint),
        (&actual.hist_x, rows),
        (&actual.hist_y, cols),
    ] {
        assert!(got.iter().copied().map(u64::from).eq(want));
    }
    assert_eq!(u64::from(actual.hist_x.iter().sum::<u32>()), total);
    word
}

#[test]
fn dense_unary_preserves_cells_and_scores_across_edges_and_reuse() {
    for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
        let mut scratch = PrecisionScoreScratch::new(profile);
        for (n, bins, dense) in [
            (73_728, 96, true),
            (STRIPE_ROWS, 8, false),
            (STRIPE_ROWS + 1, 8, true),
            (73_727, 96, false),
            (73_729, 96, true),
            (131_079, 96, true),
        ] {
            // The central value lands exactly on bin 1 at eight bins in
            // f32 and just below it if the mapping is promoted to f64.
            let levels = [
                0x44e8_3674,
                0x4500_0abd,
                0x4500_0abe,
                0x4500_0abf,
                0x4553_975a,
            ];
            let x = (0..n).map(|i| f32::from_bits(levels[i % 5])).collect();
            let mut y: Vec<_> = (0..n)
                .map(|i| (i % 5) as f32 + (i % 7) as f32 / 8.0)
                .collect();
            let mut matrix =
                CpuPrecisionMatrix::from_row_major_f32(profile, n as u64, 1, x, y.clone()).unwrap();
            let before = check_unary(&matrix, &mut scratch, bins, dense);
            assert_ne!(before, 0);
            if n == 73_729 {
                let original = y[STRIPE_ROWS];
                y[STRIPE_ROWS] = f32::NAN;
                matrix.replace_target_f32(y.clone()).unwrap();
                check_unary(&matrix, &mut scratch, bins, false);
                y[STRIPE_ROWS] = original;
                matrix.replace_target_f32(y).unwrap();
                assert_eq!(check_unary(&matrix, &mut scratch, bins, true), before);
            }
        }
    }
}

#[test]
fn dense_unary_retains_pairs_when_finite_coordinates_overflow() {
    let n = 73_728usize;
    for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
        let mut scratch = PrecisionScoreScratch::new(profile);
        let x = (0..n).map(|i| [-0.0, 1.0, 0.0, 1.0][i % 4]).collect();
        let y = (0..n)
            .map(|i| (1 + i % 2) as f32 * f32::MIN_POSITIVE)
            .collect();
        let mut matrix =
            CpuPrecisionMatrix::from_row_major_f32(profile, n as u64, 1, x, y).unwrap();
        // Infinite scale gives NaN at the minimum and +infinity at the maximum.
        let word = check_unary(&matrix, &mut scratch, 96, true);
        let expected = if profile == PrecisionProfile::Fp32 {
            let h = 2.0f32.ln();
            u64::from(((h - 0.5 / n as f32) / h).to_bits())
        } else {
            let h = 2.0f64.ln();
            ((h - 0.5 / n as f64) / h).to_bits()
        };
        assert_eq!(word, expected);
        // An infinite span instead gives a zero scale. Both coordinates
        // map to bin zero, so the reused histogram must lose its old tail.
        let y = (0..n).map(|i| [f32::MIN, f32::MAX][i % 2]).collect();
        matrix.replace_target_f32(y).unwrap();
        assert_eq!(check_unary(&matrix, &mut scratch, 96, true), 0);
        assert_eq!(scratch.fixed_mi.hist_y[0], n as u32);
    }
}

fn profile_pair<T: Copy>(
    label: &str,
    make_values: impl Fn(usize, &str) -> (Vec<T>, Vec<T>),
    fill: impl Fn(&[T], &[T], usize, &mut FixedMiScratch, Option<usize>) -> bool,
    finalize: impl Fn(&FixedMiScratch) -> u64,
    scratch_bytes: impl Fn(&FixedMiScratch) -> usize,
) {
    for rows in [STRIPE_ROWS + 1, 32_771, 131_077, 2_000_003] {
        let bins =
            select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CPU, rows as u64, 96) as usize;
        for pattern in ["finite", "sparse", "dense"] {
            let (x, y) = make_values(rows, pattern);
            let mut scratches = [FixedMiScratch::default(), FixedMiScratch::default()];
            let choices = [None, for_rows(rows)];
            let run = |which, scratch: &mut FixedMiScratch| {
                assert!(fill(
                    black_box(&x),
                    black_box(&y),
                    bins,
                    scratch,
                    choices[which]
                ));
                black_box(finalize(scratch))
            };
            let left = run(0, &mut scratches[0]);
            let right = run(1, &mut scratches[1]);
            assert_eq!(left, right);
            assert_counts(&scratches[0], &scratches[1]);
            for _ in 0..6 {
                run(0, &mut scratches[0]);
                run(1, &mut scratches[1]);
            }
            let calls = (524_288 / rows).max(1);
            for trial in 0..30 {
                let mut sample = [0u128; 2];
                for which in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    for _ in 0..calls {
                        run(which, &mut scratches[which]);
                    }
                    sample[which] = start.elapsed().as_nanos();
                }
                println!(
                    "leaf\t{label}\t{rows}\t{bins}\t{pattern}\t{trial}\t{calls}\t{}\t{}\t{}\t{}",
                    sample[0],
                    sample[1],
                    scratch_bytes(&scratches[0]),
                    scratch_bytes(&scratches[1]),
                );
            }
        }
    }
}

fn make_fixture<T>(rows: usize, pattern: &str, cast: impl Fn(f64) -> T) -> (Vec<T>, Vec<T>) {
    (0..rows)
        .map(|row| {
            let x = ((row * 17 % 7919) as f64 - 3051.0) / 127.0;
            let y = ((row * 127 % 8191) as f64 - 1841.0) / 121.0;
            if (pattern == "sparse" && row % 31_427 == 7) || (pattern == "dense" && row % 7 == 2) {
                (cast(f64::NAN), cast(y))
            } else {
                (cast(x), cast(y))
            }
        })
        .unzip()
}

#[test]
#[ignore = "paired whole leaf scoring and scratch diagnostic"]
fn fixed_mi_stripes_leaf_probe() {
    println!("kind\tprofile\trows\tbins\tpattern\ttrial\tcalls\tcompact_ns\tstripe_ns\tcompact_pairs_bytes\tstripe_pairs_bytes");
    profile_pair(
        "fp32",
        |rows, pattern| make_fixture(rows, pattern, |a| a as f32),
        |x, y, bins, scratch, stripe| fill_fixed_histogram_f32(x, y, bins, scratch, stripe, None),
        |scratch| {
            u64::from(
                corrected_mi_f32_with_marginals(
                    &scratch.joint,
                    &scratch.hist_x,
                    &scratch.hist_y,
                    true,
                )
                .to_bits(),
            )
        },
        |scratch| (scratch.finite_f32_x.capacity() + scratch.finite_f32_y.capacity()) * 4,
    );
    let finalize_f64 = |scratch: &FixedMiScratch| {
        corrected_mi_f64_with_marginals(&scratch.joint, &scratch.hist_x, &scratch.hist_y, true)
            .to_bits()
    };
    profile_pair(
        "mixed",
        |rows, pattern| make_fixture(rows, pattern, |a| a as f32),
        |x, y, bins, scratch, stripe| fill_fixed_histogram_f32(x, y, bins, scratch, stripe, None),
        finalize_f64,
        |scratch| (scratch.finite_f32_x.capacity() + scratch.finite_f32_y.capacity()) * 4,
    );
    profile_pair(
        "fp64",
        |rows, pattern| make_fixture(rows, pattern, std::convert::identity),
        |x, y, bins, scratch, stripe| fill_fixed_histogram_f64(x, y, bins, scratch, stripe, None),
        finalize_f64,
        |scratch| (scratch.finite_f64_x.capacity() + scratch.finite_f64_y.capacity()) * 8,
    );
}
