//! Column-major resident layout for wide FP64 inputs.

use rayon::prelude::*;

use super::TransposedColumns;

const GROUP_COLS: usize = 8;
// The paired layout probe found regressions on small and tall, narrow matrices.
// Short and very wide inputs are outside the measured shapes as well.
const MIN_WIDE_ROWS: usize = 16_384;
const MIN_WIDE_COLS: usize = 128;
const MIN_WIDE_VALUES: usize = 4 * 1_024 * 1_024;

pub(super) fn transpose_wide(rows: usize, cols: usize, input: &[f64]) -> Option<Layout> {
    if rows < MIN_WIDE_ROWS || cols < MIN_WIDE_COLS || input.len() < MIN_WIDE_VALUES {
        return None;
    }
    Some(column_groups(rows, cols, input, GROUP_COLS))
}

pub(super) type Layout = TransposedColumns<f64>;

#[derive(Clone)]
struct Stats {
    sum: f64,
    minimum: f64,
    maximum: f64,
    nonfinite: bool,
}

pub(super) fn column_groups(rows: usize, cols: usize, input: &[f64], group_cols: usize) -> Layout {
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
    let mut finite_ranges = Vec::with_capacity(cols);
    for stats in summaries {
        let mean = stats.sum / rows as f64;
        means.push(mean);
        has_nonfinite.push(stats.nonfinite);
        finite_ranges.push([stats.minimum, stats.maximum]);
        centered_abs_max.push(if stats.nonfinite {
            f64::INFINITY
        } else {
            (stats.minimum - mean)
                .abs()
                .max((stats.maximum - mean).abs())
        });
    }
    TransposedColumns {
        columns,
        means,
        centered_abs_max,
        has_nonfinite,
        finite_ranges,
    }
}
