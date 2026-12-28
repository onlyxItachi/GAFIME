use std::{hint::black_box, time::Instant};

use gafime_orchestrator::plan::combos::select_adaptive_mi_bins_for_backend;
use gafime_types::GAFIME_BACKEND_CPU;

use super::{for_rows, STRIPE_ROWS};
use crate::kernels::precision::{
    corrected_mi_f32_with_marginals, corrected_mi_f64_with_marginals, fill_fixed_histogram_f32,
    fill_fixed_histogram_f64, FixedMiScratch,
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
fn fixed_mi_joint_only_uses_global_walk_size_without_changing_the_shape() {
    assert!(!super::use_joint_only_f32(511, 2));
    assert!(super::use_joint_only_f32(512, 8));
    assert!(!super::use_joint_only_f32(8_193, 96));
    let rows = 2 * STRIPE_ROWS + 9;
    let mut x: Vec<_> = (0..rows).map(|i| (i % 7) as f32).collect();
    let y: Vec<_> = (0..rows).map(|i| (i % 11) as f32).collect();
    let mut scratch = FixedMiScratch::default();
    // Cross the 8 * 64² retained-pair boundary without changing the
    // walk size. The striped estimator still sees only paired rows.
    for (length, excluded, joint_only) in
        [(rows, 9, true), (rows, 10, true), (rows - 10, 10, false)]
    {
        x[STRIPE_ROWS - 3..STRIPE_ROWS - 3 + excluded].fill(f32::NAN);
        let (x, y) = (&x[..length], &y[..length]);
        let bounds = super::bounds_f32(x, y, None).unwrap();
        assert_eq!(
            super::count_f32(x, y, 64, &mut scratch, STRIPE_ROWS, &bounds),
            joint_only,
        );
        let retained = (length - excluded) as u32;
        assert_eq!(scratch.joint.len(), 64 * 64);
        assert_eq!(scratch.joint.iter().sum::<u32>(), retained);
        let direct = if joint_only { 0 } else { retained };
        assert_eq!(scratch.hist_x.iter().sum::<u32>(), direct);
        assert_eq!(scratch.hist_y.iter().sum::<u32>(), direct);
    }
}

#[test]
fn fixed_mi_recovery_fits_the_last_narrow_population() {
    let mut x = [u32::MAX; 2];
    let mut y = [0; 2];
    super::recover_fixed_marginals(&[u32::MAX - 7, 3, 4, 0], &mut x, &mut y);
    assert_eq!(x, [u32::MAX - 4, 4]);
    assert_eq!(y, [u32::MAX - 3, 3]);
    assert_eq!(x.iter().sum::<u32>(), u32::MAX);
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
