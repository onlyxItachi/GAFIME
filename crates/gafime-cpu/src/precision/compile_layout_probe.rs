//! Measure resident assembly and target updates apart from acquisition and scoring.

use std::{hint::black_box, time::Instant};

use super::{
    transpose_f64,
    wide_layout::{column_groups, Layout},
    CpuPrecisionMatrix, CpuPrecisionSlice, CpuPrecisionValues, OrchestratorError,
    OrchestratorResult, PrecisionProfile,
};

type MatrixBuilder<T> =
    fn(PrecisionProfile, u64, u32, Vec<T>, Vec<T>) -> OrchestratorResult<CpuPrecisionMatrix>;

#[test]
#[ignore = "paired release builds only, retain trial zero separately"]
fn core_owned_column_probe() {
    fn ptr(data: CpuPrecisionSlice<'_>) -> *const u8 {
        match data {
            CpuPrecisionSlice::F32(v) => v.as_ptr().cast(),
            CpuPrecisionSlice::F64(v) => v.as_ptr().cast(),
        }
    }

    fn run<T: Copy>(
        profile: PrecisionProfile,
        cast: fn(f64) -> T,
        build: MatrixBuilder<T>,
        replace: fn(&mut CpuPrecisionMatrix, Vec<T>) -> OrchestratorResult<()>,
    ) {
        for rows in [1_025usize, 8_191, 131_079] {
            for (cols, spare) in [(1, 0), (1, rows), (3, 0)] {
                let values = (0..rows * cols)
                    .map(|i| cast((i * 103 % 257) as f64 / 128.0 - 1.0))
                    .collect::<Vec<_>>();
                for trial in 0..9 {
                    let mut x = Vec::with_capacity(values.len() + spare);
                    x.extend_from_slice(&values);
                    let y = values[..rows].to_vec();
                    let next = y.iter().rev().copied().collect::<Vec<_>>();
                    let xp = x.as_ptr().cast::<u8>();
                    let yp = y.as_ptr().cast::<u8>();
                    let np = next.as_ptr().cast::<u8>();
                    let (lane, height, width, x, y) =
                        black_box((profile, rows as u64, cols as u32, x, y));
                    let start = Instant::now();
                    let mut matrix = black_box(build(lane, height, width, x, y).unwrap());
                    let setup = start.elapsed().as_nanos();
                    let adopted = ptr(matrix.column(0)) == xp;
                    assert_eq!(ptr(matrix.target()), yp);
                    let start = Instant::now();
                    replace(&mut matrix, black_box(next)).unwrap();
                    black_box(&matrix);
                    let update = start.elapsed().as_nanos();
                    assert_eq!(ptr(matrix.target()), np);
                    println!(
                        "owned\t{profile:?}\t{rows}\t{cols}\t{spare}\t{trial}\t{adopted}\t{setup}\t{update}"
                    );
                }
            }
        }
    }

    println!("kind\tprofile\trows\tcols\tspare\ttrial\tadopted\tsetup_ns\tupdate_ns");
    for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
        run(
            profile,
            |v| v as f32,
            CpuPrecisionMatrix::from_row_major_f32,
            CpuPrecisionMatrix::replace_target_f32,
        );
    }
    run(
        PrecisionProfile::Fp64,
        |v| v,
        CpuPrecisionMatrix::from_row_major_f64,
        CpuPrecisionMatrix::replace_target_f64,
    );
}

// Compare only matched finite updates for performance. Nonfinite cases
// diagnose early exits and rejection atomicity. Trial zero is separate.
// The clock includes the checked call's own disposal of the displaced or
// rejected Vec. It excludes preparation, copying, assertions and reporting.
#[test]
#[ignore = "paired release builds only, retain trial zero separately"]
fn core_checked_target_probe() {
    fn run<T: Copy, B: Eq>(
        profile: PrecisionProfile,
        cast: fn(f64) -> T,
        bits: fn(T) -> B,
        pack: fn(Vec<T>) -> CpuPrecisionValues,
        target: fn(&CpuPrecisionMatrix) -> Option<&[T]>,
        replace: fn(&mut CpuPrecisionMatrix, Vec<T>, bool) -> OrchestratorResult<()>,
    ) {
        let same_bits =
            |a: &[T], b: &[T]| a.iter().copied().map(bits).eq(b.iter().copied().map(bits));
        let rejection = OrchestratorError::InvalidPlan("recipe scoring requires a finite target");
        for rows in [1usize, 7, 255, 256, 257, 1_025, 8_191, 131_079, 524_291] {
            // Match the owned-column probe's one-column data. Construct the
            // resident layout directly to bypass both transpose and adoption.
            let original = (0..rows)
                .map(|i| cast((i * 103 % 257) as f64 / 128.0 - 1.0))
                .collect::<Vec<_>>();
            let valid = original.iter().rev().copied().collect::<Vec<_>>();
            let seed = CpuPrecisionMatrix::from_projected_columns(
                profile,
                rows as u64,
                1,
                pack(original.clone()),
                pack(original),
            )
            .unwrap();
            assert!(!seed.target_has_nonfinite());
            for (case, index, value) in [
                ("finite", None, 0.0),
                ("head_nan", Some(0), f64::NAN),
                ("before256_posinf", Some(255), f64::INFINITY),
                ("at256_nan", Some(256), f64::NAN),
                ("at8192_posinf", Some(8_192), f64::INFINITY),
                ("tail_neginf", Some(rows - 1), f64::NEG_INFINITY),
            ] {
                let mut incoming = valid.clone();
                if let Some(i) = index {
                    if i >= rows {
                        continue;
                    }
                    incoming[i] = cast(value);
                }
                let bad_row = index.map_or(-1, |i| i as isize);
                for trial in 0..9 {
                    let first = trial % 2 == 1;
                    for (position, strict) in [first, !first].into_iter().enumerate() {
                        let mut matrix = seed.clone();
                        let old = target(&matrix).unwrap().as_ptr();
                        let next = incoming.clone();
                        let new = next.as_ptr();
                        let (resident, next, require_finite) =
                            black_box((&mut matrix, next, strict));
                        let start = Instant::now();
                        let result = replace(resident, next, require_finite);
                        black_box(&matrix);
                        let update_ns = start.elapsed().as_nanos();

                        let accepted = result.is_ok();
                        let actual = target(&matrix).unwrap();
                        let flagged = matrix.target_has_nonfinite();
                        if strict && index.is_some() {
                            assert_eq!(result.unwrap_err(), rejection);
                            assert_eq!(actual.as_ptr(), old);
                            assert!(same_bits(actual, target(&seed).unwrap()));
                            assert!(!flagged);
                        } else {
                            result.unwrap();
                            assert_eq!(actual.as_ptr(), new);
                            assert!(same_bits(actual, &incoming));
                            assert_eq!(flagged, index.is_some());
                        }
                        println!(
                            "target\t{profile:?}\t{rows}\t{case}\t{bad_row}\t{trial}\t{position}\t{strict}\t{accepted}\t{flagged}\t{update_ns}"
                        );
                    }
                }
            }

            // Also prove rejection preserves a previously set flag, and
            // a subsequent valid update clears it. Keep this out of the TSV.
            let mut matrix = seed;
            let mut marked = valid.clone();
            marked[0] = cast(f64::NAN);
            replace(&mut matrix, marked.clone(), false).unwrap();
            assert!(matrix.target_has_nonfinite());
            let old = target(&matrix).unwrap().as_ptr();
            let mut bad = valid.clone();
            bad[rows - 1] = cast(f64::INFINITY);
            assert_eq!(replace(&mut matrix, bad, true).unwrap_err(), rejection);
            assert!(matrix.target_has_nonfinite());
            assert_eq!(target(&matrix).unwrap().as_ptr(), old);
            assert!(same_bits(target(&matrix).unwrap(), &marked));
            replace(&mut matrix, valid, true).unwrap();
            assert!(!matrix.target_has_nonfinite());
        }
    }

    println!("\nkind\tprofile\trows\tcase\tbad_row\ttrial\tposition\trequire_finite\taccepted\ttarget_has_nonfinite\tupdate_ns");
    for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
        run(
            profile,
            |x| x as f32,
            f32::to_bits,
            CpuPrecisionValues::F32,
            CpuPrecisionMatrix::target_f32,
            CpuPrecisionMatrix::replace_target_f32_checked,
        );
    }
    run(
        PrecisionProfile::Fp64,
        |x| x,
        f64::to_bits,
        CpuPrecisionValues::F64,
        CpuPrecisionMatrix::target_f64,
        CpuPrecisionMatrix::replace_target_f64_checked,
    );
}

fn assert_layout(actual: &Layout, expected: &Layout) {
    assert!(actual
        .columns
        .iter()
        .map(|v| v.to_bits())
        .eq(expected.columns.iter().map(|v| v.to_bits())));
    for (a, b) in [
        (&actual.means, &expected.means),
        (&actual.centered_abs_max, &expected.centered_abs_max),
    ] {
        assert_eq!(a.len(), b.len());
        for (&value, &reference) in a.iter().zip(b) {
            assert!(value.to_bits() == reference.to_bits() || value.is_nan() && reference.is_nan());
        }
    }
    assert_eq!(actual.has_nonfinite, expected.has_nonfinite);
    assert!(actual
        .finite_ranges
        .iter()
        .map(|range| range.map(f64::to_bits))
        .eq(expected
            .finite_ranges
            .iter()
            .map(|range| range.map(f64::to_bits))));
}

#[test]
fn compile_layout_groups_preserve_row_order_and_bounds() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let rows = 131;
    let cols = 19;
    let mut input = (0..rows * cols)
        .map(|index| (index * 31 % 257) as f64 - 128.0)
        .collect::<Vec<_>>();
    input[..7].copy_from_slice(&[
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        -f64::MAX,
        -0.0,
        0.0,
        f64::MIN_POSITIVE,
    ]);
    input[127 * cols + 17] = f64::NEG_INFINITY;
    let expected = transpose_f64(rows, cols, &input);
    for group_cols in [1, 4, 7, 16, 32] {
        let actual = pool.install(|| column_groups(rows, cols, &input, group_cols));
        assert_layout(&actual, &expected);
    }
}

#[test]
fn wide_resident_layout_preserves_column_facts_and_target_replacement() {
    let rows = 32_769;
    let cols = 129;
    let mut input = (0..rows * cols)
        .map(|index| (index * 31 % 257) as f64 - 128.0)
        .collect::<Vec<_>>();
    for row in input.chunks_exact_mut(cols) {
        row[0] = f64::NAN;
        row[128] = -0.0;
    }
    input[1] = f64::INFINITY;
    input[2] = f64::NEG_INFINITY;
    input[cols + 128] = 0.0;
    let baseline = transpose_f64(rows, cols, &input);
    let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
        PrecisionProfile::Fp64,
        rows as u64,
        cols as u32,
        input,
        vec![1.0; rows],
    )
    .unwrap();
    let facts: Vec<_> = (0..cols)
        .map(|col| matrix.column_facts(col).unwrap())
        .collect();
    for (col, actual) in facts.iter().enumerate() {
        let [low, high] = baseline.finite_ranges[col];
        let expected = (low <= high).then_some([low.to_bits(), high.to_bits()]);
        assert_eq!(
            actual.finite_range.map(|pair| pair.map(f64::to_bits)),
            expected
        );
        assert_eq!(actual.has_nonfinite, baseline.has_nonfinite[col]);
        assert!(matrix
            .column_f64(col)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .eq(baseline.columns[col * rows..(col + 1) * rows]
                .iter()
                .map(|v| v.to_bits())));
    }
    matrix.replace_target_f64(vec![-1.0; rows]).unwrap();
    for (col, expected) in facts.into_iter().enumerate() {
        assert_eq!(matrix.column_facts(col), Some(expected));
    }
}

#[test]
#[ignore = "local paired timing of the actual FP64 transpose and statistics stage"]
fn core_compile_layout_probe() {
    let threads = std::env::var("GAFIME_COMPILE_PROBE_THREADS")
        .unwrap_or_else(|_| "1".to_owned())
        .parse::<usize>()
        .expect("set GAFIME_COMPILE_PROBE_THREADS to a physical worker count");
    assert!([1, 2, 4, 8, 12].contains(&threads));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    println!("kind\trows\tcols\tthreads\tgroup_cols\ttrial\tfirst\tbaseline_ns\tgroup_ns");
    for (rows, cols) in [
        (4_096, 8),
        (32_768, 128),
        (65_536, 32),
        (65_536, 128),
        (16_384, 512),
    ] {
        let values = (0..rows * cols)
            .map(|index| (index * 131 % 33_717) as f64 / 72.0 - 160.0)
            .collect::<Vec<_>>();
        let run = |group| {
            if group == 0 {
                transpose_f64(rows, cols, black_box(&values))
            } else {
                pool.install(|| column_groups(rows, cols, black_box(&values), group))
            }
        };
        let expected = run(0);
        for group in [4, 8, 16, 32] {
            let actual = run(group);
            assert_layout(&actual, &expected);
            drop(actual);
            for _ in 0..2 {
                black_box(run(0));
                black_box(run(group));
            }
            for trial in 0..8 {
                let first = trial % 2;
                let mut elapsed = [0u128; 2];
                for variant in [first, 1 - first] {
                    let started = Instant::now();
                    let output = black_box(run([0, group][variant]));
                    elapsed[variant] = started.elapsed().as_nanos();
                    drop(output);
                }
                println!(
                    "layout\t{rows}\t{cols}\t{threads}\t{group}\t{trial}\t{first}\t{}\t{}",
                    elapsed[0], elapsed[1]
                );
            }
        }
    }
}
