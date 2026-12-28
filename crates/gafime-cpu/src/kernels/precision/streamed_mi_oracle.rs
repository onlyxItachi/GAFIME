//! A two-pass fixed-MI reference for streamed row tiles. The production
//! estimator and its scheduling are independent of this test module.

use super::*;

fn finite_bounds<T: Copy + PartialOrd>(
    x: &[T],
    y: &[T],
    is_finite: impl Fn(T) -> bool,
) -> Option<[(T, T); 2]> {
    assert_eq!(x.len(), y.len());
    let mut pairs = x
        .iter()
        .copied()
        .zip(y.iter().copied())
        .filter(|&(left, right)| is_finite(left) && is_finite(right));
    let (first_x, first_y) = pairs.next()?;
    let bounds = pairs.fold(
        [(first_x, first_x), (first_y, first_y)],
        |bounds, (a, b)| {
            let [(min_x, max_x), (min_y, max_y)] = bounds;
            [
                (
                    if a < min_x { a } else { min_x },
                    if a > max_x { a } else { max_x },
                ),
                (
                    if b < min_y { b } else { min_y },
                    if b > max_y { b } else { max_y },
                ),
            ]
        },
    );
    let [(min_x, max_x), (min_y, max_y)] = bounds;
    (min_x < max_x && min_y < max_y).then_some(bounds)
}

fn merge_counts(global: &mut [u64], partial: &[u32]) -> Result<(), &'static str> {
    assert_eq!(global.len(), partial.len());
    for (total, &count) in global.iter_mut().zip(partial) {
        *total = total
            .checked_add(u64::from(count))
            .ok_or("global histogram count overflow")?;
    }
    Ok(())
}

fn streamed_counts<T: Copy>(
    x: &[T],
    y: &[T],
    bins: usize,
    tile_rows: usize,
    joint_index: impl Fn(T, T) -> Option<usize>,
) -> Vec<u64> {
    assert_eq!(x.len(), y.len());
    assert!(tile_rows > 0 && u32::try_from(tile_rows).is_ok());
    assert!(u32::try_from(bins).is_ok_and(|bins| MI_TEMPLATE_BIN_LEVELS.contains(&bins)));
    let mut global = vec![0u64; bins * bins];
    let mut partial = vec![0u32; bins * bins];
    for (tile_x, tile_y) in x.chunks(tile_rows).zip(y.chunks(tile_rows)) {
        partial.fill(0);
        for (&a, &b) in tile_x.iter().zip(tile_y) {
            if let Some(index) = joint_index(a, b) {
                partial[index] += 1;
            }
        }
        merge_counts(&mut global, &partial).expect("reference global counts fit u64");
    }
    global
}

fn reference_f32(x: &[f32], y: &[f32], bins: usize, tile_rows: usize) -> Option<Vec<u64>> {
    let [(min_x, max_x), (min_y, max_y)] = finite_bounds(x, y, f32::is_finite)?;
    let inv_x = bins as f32 / (max_x - min_x);
    let inv_y = bins as f32 / (max_y - min_y);
    let max_bin = bins as u32 - 1;
    Some(streamed_counts(x, y, bins, tile_rows, |a, b| {
        (a.is_finite() && b.is_finite()).then(|| {
            let i = (((a - min_x) * inv_x) as u32).min(max_bin) as usize;
            let j = (((b - min_y) * inv_y) as u32).min(max_bin) as usize;
            i * bins + j
        })
    }))
}

fn reference_f64(x: &[f64], y: &[f64], bins: usize, tile_rows: usize) -> Option<Vec<u64>> {
    let [(min_x, max_x), (min_y, max_y)] = finite_bounds(x, y, f64::is_finite)?;
    let inv_x = bins as f64 / (max_x - min_x);
    let inv_y = bins as f64 / (max_y - min_y);
    let max_bin = bins as u32 - 1;
    Some(streamed_counts(x, y, bins, tile_rows, |a, b| {
        (a.is_finite() && b.is_finite()).then(|| {
            let i = (((a - min_x) * inv_x) as u32).min(max_bin) as usize;
            let j = (((b - min_y) * inv_y) as u32).min(max_bin) as usize;
            i * bins + j
        })
    }))
}

fn monolithic_f32(x: &[f32], y: &[f32], bins: usize) -> Vec<u32> {
    let (x, y) = finite_pairs_f32(x, y);
    let (min_x, max_x) = min_max_f32(&x);
    let (min_y, max_y) = min_max_f32(&y);
    let inv_x = bins as f32 / (max_x - min_x);
    let inv_y = bins as f32 / (max_y - min_y);
    fixed_joint_f32(&x, &y, min_x, inv_x, min_y, inv_y, bins)
}

fn monolithic_f64(x: &[f64], y: &[f64], bins: usize) -> Vec<u32> {
    let (x, y) = finite_pairs_f64(x, y);
    let (min_x, max_x) = min_max_f64(&x);
    let (min_y, max_y) = min_max_f64(&y);
    let inv_x = bins as f64 / (max_x - min_x);
    let inv_y = bins as f64 / (max_y - min_y);
    let mut joint = vec![0; bins * bins];
    for (a, b) in x.into_iter().zip(y) {
        let i = fixed_bin_f64((a - min_x) * inv_x, bins) as usize;
        let j = fixed_bin_f64((b - min_y) * inv_y, bins) as usize;
        joint[i * bins + j] += 1;
    }
    joint
}

fn oracle_counts_in_production_width(counts: Vec<u64>) -> Vec<u32> {
    counts
        .into_iter()
        .map(|count| u32::try_from(count).expect("fixture counts fit the current estimator"))
        .collect()
}

fn verify_f32(x: &[f32], y: &[f32]) {
    for &bins in MI_TEMPLATE_BIN_LEVELS {
        let bins = bins as usize;
        let expected = monolithic_f32(x, y, bins);
        let fp32 = mutual_info_fixed_f32(x, y, bins as u32).to_bits();
        let mixed = mutual_info_fixed_mixed(x, y, bins as u32).to_bits();
        for tile_rows in [1, 7, 16, 31, 256] {
            let counts = oracle_counts_in_production_width(
                reference_f32(x, y, bins, tile_rows).expect("nonconstant fixture"),
            );
            assert_eq!(
                counts, expected,
                "fp32/mixed bins={bins} tile_rows={tile_rows}"
            );
            assert_eq!(corrected_mi_f32(&counts, bins, bins, true).to_bits(), fp32);
            assert_eq!(corrected_mi_f64(&counts, bins, bins, true).to_bits(), mixed);
        }
    }
}

fn verify_f64(x: &[f64], y: &[f64]) {
    for &bins in MI_TEMPLATE_BIN_LEVELS {
        let bins = bins as usize;
        let expected = monolithic_f64(x, y, bins);
        let fp64 = mutual_info_fixed_f64(x, y, bins as u32).to_bits();
        for tile_rows in [1, 7, 16, 31, 256] {
            let counts = oracle_counts_in_production_width(
                reference_f64(x, y, bins, tile_rows).expect("nonconstant fixture"),
            );
            assert_eq!(counts, expected, "fp64 bins={bins} tile_rows={tile_rows}");
            assert_eq!(corrected_mi_f64(&counts, bins, bins, true).to_bits(), fp64);
        }
    }
}

#[test]
fn streamed_fixed_mi_composes_global_counts_across_profiles() {
    let rows = 145;
    let mut x = (0..rows)
        .map(|row| ((row * 13) % 73) as f32 / 64.0 - 0.5)
        .collect::<Vec<_>>();
    let mut y = (0..rows)
        .map(|row| ((row * 31) % 71) as f32 / 64.0 - 0.5)
        .collect::<Vec<_>>();
    x[11] = f32::NAN;
    x[32] = f32::INFINITY;
    y[144] = f32::NEG_INFINITY;
    // An otherwise finite extreme in an invalid pair must not set a bound.
    y[11] = f32::MAX;
    verify_f32(&x, &y);
    let x64 = x.iter().copied().map(f64::from).collect::<Vec<_>>();
    let y64 = y.iter().copied().map(f64::from).collect::<Vec<_>>();
    verify_f64(&x64, &y64);
}

#[test]
fn fixed_mi_f32_joint_and_direct_counts_match_the_streamed_oracle() {
    let mut scratch = FixedMiScratch::default();
    let mut check = |x: &[f32], y: &[f32], bins: usize| {
        let joint = reference_f32(x, y, bins, 4_093).unwrap();
        let (rows, cols, total) = mi_marginals(&joint, bins, bins);
        let fp32 = mutual_info_fixed_f32_with_scratch(x, y, bins as u32, &mut scratch, None);
        assert_eq!(
            fp32.to_bits(),
            corrected_mi_f32(&joint, bins, bins, true).to_bits()
        );
        let mixed = mutual_info_fixed_mixed_with_scratch(x, y, bins as u32, &mut scratch, None);
        assert_eq!(
            mixed.to_bits(),
            corrected_mi_f64(&joint, bins, bins, true).to_bits()
        );
        assert_eq!(scratch.joint, oracle_counts_in_production_width(joint));
        assert_eq!(scratch.hist_x, oracle_counts_in_production_width(rows));
        assert_eq!(scratch.hist_y, oracle_counts_in_production_width(cols));
        assert_eq!(u64::from(scratch.hist_x.iter().sum::<u32>()), total);
    };

    let n = 73_747;
    let mut x: Vec<_> = (0..n).map(|i| (i % 257) as f32).collect();
    let mut y: Vec<_> = x.iter().map(|a| (a / 7.0).floor()).collect();
    // Keep invalid SIMD lanes, a stripe boundary and the scalar tail out
    // of both ranges. Reuse dirty scratch across different table sizes.
    for i in [7, 16_383, 16_384, 16_385, n - 2] {
        x[i] = f32::MAX;
        y[i] = f32::NEG_INFINITY;
        x[i + 1] = f32::NAN;
        y[i + 1] = f32::MIN;
    }
    check(&x, &y, 96);
    check(&x[..16_384], &y[..16_384], 32);
    check(&x[..16_385], &y[..16_385], 32);
    check(&x[..1_025], &y[..1_025], 96);
    for i in 0..n {
        x[i] = if i % 127 == 0 {
            (i % 2) as f32
        } else {
            f32::NAN
        };
        y[i] = (i % 2) as f32;
    }
    check(&x, &y, 96);
}

#[test]
fn streamed_fixed_mi_preserves_precision_specific_boundary_rounding() {
    let x = [
        f32::from_bits(0x44e8_3674),
        f32::from_bits(0x4500_0abe),
        f32::from_bits(0x4553_975a),
        f32::from_bits(0x4500_0abd),
        f32::from_bits(0x4500_0abf),
    ];
    let y = [-1.0, -0.75, -0.5, 0.0, 1.0];
    let x64 = x.map(f64::from);
    let y64 = y.map(f64::from);
    verify_f32(&x, &y);
    verify_f64(&x64, &y64);

    let f32_counts = reference_f32(&x, &y, 8, 2).unwrap();
    let f64_counts = reference_f64(&x64, &y64, 8, 2).unwrap();
    assert_ne!(f32_counts, f64_counts);
}

#[test]
fn streamed_fixed_mi_matches_extreme_and_degenerate_lanes() {
    let x = [-f32::MAX, -0.0, 0.0, 1.0, f32::MAX];
    let y = [f32::from_bits(1), f32::from_bits(2), 0.0, -0.0, 0.0];
    verify_f32(&x, &y);
    let x64 = [-f64::MAX, -0.0, 0.0, 1.0, f64::MAX];
    let y64 = [f64::from_bits(1), f64::from_bits(2), 0.0, -0.0, 0.0];
    verify_f64(&x64, &y64);

    for x in [[0.0, 0.0, f32::NAN], [f32::NAN; 3]] {
        let y = [1.0, 2.0, 3.0];
        let x64 = x.map(f64::from);
        let y64 = y.map(f64::from);
        assert!(reference_f32(&x, &y, 4, 2).is_none());
        assert!(reference_f64(&x64, &y64, 4, 2).is_none());
        assert_eq!(mutual_info_fixed_f32(&x, &y, 4).to_bits(), 0);
        assert_eq!(mutual_info_fixed_mixed(&x, &y, 4).to_bits(), 0);
        assert_eq!(mutual_info_fixed_f64(&x64, &y64, 4).to_bits(), 0);
    }
}

#[test]
fn streamed_fixed_mi_checks_global_count_addition() {
    let mut global = [u64::from(u32::MAX), u64::MAX - 1];
    merge_counts(&mut global, &[2, 1]).unwrap();
    assert_eq!(global, [u64::from(u32::MAX) + 2, u64::MAX]);
    assert!(merge_counts(&mut global, &[0, 1]).is_err());
    assert_eq!(global[1], u64::MAX);
}

#[test]
#[ignore = "standalone profiling workload for the streamed reference"]
fn streamed_fixed_mi_reference_probe() {
    let rows = 262_147;
    let bins = 96;
    let tile_rows = 4_096;
    let x = (0..rows)
        .map(|row| ((row * 243) % 16_381) as f64 / 8_192.0)
        .collect::<Vec<_>>();
    let y = (0..rows)
        .map(|row| ((row * 479 + 11) % 16_381) as f64 / 8_192.0)
        .collect::<Vec<_>>();
    let counts = reference_f64(&x, &y, bins, tile_rows).expect("nonconstant fixture");
    assert_eq!(counts.iter().sum::<u64>(), rows as u64);
    assert_eq!(
        oracle_counts_in_production_width(counts),
        monolithic_f64(&x, &y, bins)
    );
    let accumulator_bytes = bins * bins * (size_of::<u32>() + size_of::<u64>());
    println!("profile=fp64 rows={rows} bins={bins} tile_rows={tile_rows} accumulator_bytes={accumulator_bytes}");
}
