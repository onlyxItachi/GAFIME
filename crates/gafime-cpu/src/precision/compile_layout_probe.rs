//! Compare the actual Core f64 layout stage with independent column groups.

use std::{hint::black_box, time::Instant};

use rayon::prelude::*;

use super::transpose_f64;

type Layout = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>);

#[derive(Clone)]
struct Stats {
    sum: f64,
    minimum: f64,
    maximum: f64,
    nonfinite: bool,
}

fn column_groups(rows: usize, cols: usize, input: &[f64], group_cols: usize) -> Layout {
    let mut columns = vec![0.0; rows * cols];
    let mut summaries = vec![
        Stats {
            sum: 0.0,
            minimum: f64::INFINITY,
            maximum: f64::NEG_INFINITY,
            nonfinite: false,
        };
        cols
    ];
    columns
        .par_chunks_mut(rows * group_cols)
        .zip(summaries.par_chunks_mut(group_cols))
        .enumerate()
        .for_each(|(group, (dest, summary))| {
            let start = group * group_cols;
            let end = start + summary.len();
            for (row, source) in input.chunks_exact(cols).enumerate() {
                for (col, (&value, stats)) in
                    source[start..end].iter().zip(&mut *summary).enumerate()
                {
                    dest[col * rows + row] = value;
                    stats.sum += value;
                    if value.is_finite() {
                        stats.minimum = stats.minimum.min(value);
                        stats.maximum = stats.maximum.max(value);
                    } else {
                        stats.nonfinite = true;
                    }
                }
            }
        });
    let mut means = Vec::with_capacity(cols);
    let mut centered_abs_max = Vec::with_capacity(cols);
    let mut has_nonfinite = Vec::with_capacity(cols);
    for stats in summaries {
        let mean = stats.sum / rows as f64;
        means.push(mean);
        has_nonfinite.push(stats.nonfinite);
        centered_abs_max.push(if stats.nonfinite {
            f64::INFINITY
        } else {
            (stats.minimum - mean)
                .abs()
                .max((stats.maximum - mean).abs())
        });
    }
    (columns, means, centered_abs_max, has_nonfinite)
}

fn assert_layout(actual: &Layout, expected: &Layout) {
    assert!(actual
        .0
        .iter()
        .map(|v| v.to_bits())
        .eq(expected.0.iter().map(|v| v.to_bits())));
    for (a, b) in [(&actual.1, &expected.1), (&actual.2, &expected.2)] {
        assert_eq!(a.len(), b.len());
        for (&value, &reference) in a.iter().zip(b) {
            assert!(value.to_bits() == reference.to_bits() || value.is_nan() && reference.is_nan());
        }
    }
    assert_eq!(actual.3, expected.3);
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
