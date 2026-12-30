//! Reuse equivalence classes, never the original midranks, when sampling
//! with replacement. Each draw has its own finite population and tie sizes.

use super::{
    bootstrap_rows, bootstrap_seed, prepare_bootstrap_buffer, prepare_bootstrap_samples,
    BootstrapSignals, MetricKernel, OrchestratorError, OrchestratorResult, SignificanceParams,
    GAFIME_BACKEND_CPU,
};
use crate::kernels::precision::Midrank;
use rayon::prelude::*;

// Bound the worst-width row payload, including a full charge for the
// shared target. Two u32 label maps, two u32 count/order buffers and two
// rank vectors. The target sort scratch dies before the worker loop.
// Interaction and per-repeat buffers are the same as in the ordinary path.
const BYTES_PER_ROW: usize = 4 * size_of::<u32>() + 2 * size_of::<f64>();
const MAX_ROWS: usize = (16 * 1024 * 1024) / BYTES_PER_ROW;
const MISSING: u32 = u32::MAX;
const _: () = assert!(2 * MAX_ROWS < u32::MAX as usize);

pub(super) fn eligible(
    params: &SignificanceParams,
    metrics: &[MetricKernel],
    rows: usize,
    candidate_ids: &[u64],
) -> bool {
    cfg!(target_pointer_width = "64")
        && params.backend_kind == GAFIME_BACKEND_CPU
        && params.num_repeats >= 3
        && metrics == [MetricKernel::Spearman]
        && !candidate_ids.is_empty()
        && (64..=MAX_ROWS).contains(&rows)
}

#[derive(Default)]
struct Labels {
    by_row: Vec<u32>,
    groups: usize,
}

impl Labels {
    fn build<T: PartialOrd + Copy>(
        &mut self,
        values: &[T],
        finite: impl Fn(T) -> bool,
        order: &mut Vec<u32>,
    ) -> OrchestratorResult<()> {
        if values.len() > MAX_ROWS {
            return Err(OrchestratorError::InvalidPlan(
                "bootstrap order exceeds row budget",
            ));
        }
        prepare_bootstrap_buffer(order, values.len())?;
        prepare_bootstrap_buffer(&mut self.by_row, values.len())?;
        self.by_row.resize(values.len(), MISSING);
        for (i, &v) in values.iter().enumerate() {
            if finite(v) {
                order.push(i as u32);
            }
        }
        order.sort_unstable_by(|&a, &b| {
            values[a as usize]
                .partial_cmp(&values[b as usize])
                .expect("finite bootstrap values")
        });
        self.groups = 0;
        for tie in order.chunk_by(|&a, &b| values[a as usize] == values[b as usize]) {
            for &i in tie {
                self.by_row[i as usize] = self.groups as u32;
            }
            self.groups += 1;
        }
        Ok(())
    }
}

// Replaying the same local state preserves paired row order without
// retaining a sampled index vector. An invalid pair still consumes a draw.
#[inline]
fn paired(x: &Labels, y: &Labels, seed: u64, mut visit: impl FnMut(usize, usize)) {
    for i in bootstrap_rows(x.by_row.len(), seed) {
        let a = x.by_row[i];
        let b = y.by_row[i];
        if a != MISSING && b != MISSING {
            visit(a as usize, b as usize);
        }
    }
}

#[derive(Default)]
struct Axis<R> {
    counts: Vec<u32>,
    ranks: Vec<R>,
}

impl<R: Midrank> Axis<R> {
    fn reset(&mut self, labels: &Labels) -> OrchestratorResult<()> {
        prepare_bootstrap_buffer(&mut self.counts, labels.groups)?;
        self.counts.resize(labels.groups, 0);
        prepare_bootstrap_buffer(&mut self.ranks, labels.by_row.len())
    }

    fn prefix(&mut self) {
        let mut begin = 0;
        for cell in &mut self.counts {
            let count = *cell;
            if count != 0 {
                // Positions begin through begin + count - 1. Products,
                // sums and final prefix are bounded by 2 * MAX_ROWS.
                *cell = 2 * begin + count - 1;
                begin += count;
            }
        }
    }

    #[inline]
    fn emit(&mut self, id: usize) {
        self.ranks
            .push(R::from_twice_rank(u64::from(self.counts[id])));
    }
}

#[derive(Default)]
struct Draw<R> {
    x: Labels,
    left: Axis<R>,
    right: Axis<R>,
}

impl<R: Midrank> Draw<R> {
    fn prepare<T: Copy + PartialOrd>(
        &mut self,
        signal: &[T],
        target: &Labels,
        finite: impl Fn(T) -> bool,
    ) -> OrchestratorResult<()> {
        if signal.len() != target.by_row.len() {
            return Err(OrchestratorError::InvalidPlan(
                "bootstrap signal length does not match target",
            ));
        }
        self.x.build(signal, finite, &mut self.left.counts)?;
        Ok(())
    }

    fn score(&mut self, y: &Labels, seed: u64) -> OrchestratorResult<R> {
        let Self { x, left, right } = self;
        left.reset(x)?;
        right.reset(y)?;
        paired(x, y, seed, |a, b| {
            left.counts[a] += 1;
            right.counts[b] += 1;
        });
        left.prefix();
        right.prefix();
        paired(x, y, seed, |a, b| {
            left.emit(a);
            right.emit(b);
        });
        Ok(if left.ranks.is_empty() {
            R::default()
        } else {
            R::rank_correlation(&left.ranks, &right.ranks)
        })
    }
}

type Summary<R> = (Vec<R>, Vec<R>);

pub(super) fn ordered<T, R, S>(
    signals: &S,
    target: &[T],
    params: &SignificanceParams,
    candidate_ids: &[u64],
    finite: impl Fn(T) -> bool + Sync,
    summarize: fn(&[Vec<R>]) -> Summary<R>,
) -> OrchestratorResult<Vec<Summary<R>>>
where
    T: Copy + PartialOrd + Send,
    R: Midrank + Send,
    S: BootstrapSignals<T> + ?Sized,
{
    let mut y = Labels::default();
    y.build(target, &finite, &mut Vec::new())?;
    let repeats = params.num_repeats as usize;
    candidate_ids
        .par_iter()
        .enumerate()
        .map_init(
            || (Vec::new(), Vec::new(), Draw::<R>::default()),
            |(interaction, samples, draw), (candidate, &id)| {
                prepare_bootstrap_samples(samples, 1, repeats)?;
                let signal = signals.signal(candidate, interaction)?;
                draw.prepare(signal, &y, &finite)?;
                for repeat in 0..repeats {
                    let seed = bootstrap_seed(params.random_seed, id, repeat);
                    samples[0].push(draw.score(&y, seed)?);
                }
                Ok(summarize(samples))
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::precision::{spearman_f32, spearman_f64, spearman_mixed};
    use crate::significance::bootstrap_indices;

    #[test]
    fn a_repeated_row_changes_both_tie_masses() {
        let mut y = Labels::default();
        y.build(&[0.0, 2.0, 1.0, 3.0], f64::is_finite, &mut vec![])
            .unwrap();
        let mut draw = Draw::<f64>::default();
        draw.prepare(&[0.0, 1.0, 2.0, 3.0], &y, f64::is_finite)
            .unwrap();
        assert_eq!(bootstrap_indices(4, 357), [0, 0, 1, 2]);
        let result = draw.score(&y, 357).unwrap();
        assert_eq!(draw.left.ranks, [0.5, 0.5, 2.0, 3.0]);
        assert_eq!(draw.right.ranks, [0.5, 0.5, 3.0, 2.0]);
        assert!((result - 7.0 / 9.0).abs() < 1e-14);
        // Gathering original ranks would give 7/11.
        assert!(draw.prepare(&[1.0; 3], &y, f64::is_finite).is_err());
    }

    #[test]
    fn paired_multiplicities_rebuild_each_draw_in_storage_order() {
        let y = [
            1.0,
            -0.0,
            0.0,
            -1.5,
            f32::INFINITY,
            -1.0,
            4.0,
            f32::NAN,
            3.0,
        ];
        let mut labels = Labels::default();
        labels.build(&y, f32::is_finite, &mut vec![]).unwrap();
        let mut small = Draw::<f32>::default();
        let mut wide = Draw::<f64>::default();
        for x in [
            [
                -0.0,
                1.0,
                0.0,
                f32::NAN,
                1.0,
                -2.0,
                f32::NEG_INFINITY,
                1.5,
                1.0,
            ],
            [f32::NAN; 9],
            [f32::MAX; 9],
            [
                f32::INFINITY,
                1.0,
                f32::INFINITY,
                f32::INFINITY,
                2.0,
                f32::INFINITY,
                f32::INFINITY,
                0.0,
                f32::INFINITY,
            ],
            [4.0, 1.0, 2.0, 3.0, 0.0, 5.0, 1.0, 2.0, 1.0],
        ] {
            small.prepare(&x, &labels, f32::is_finite).unwrap();
            wide.prepare(&x, &labels, f32::is_finite).unwrap();
            for seed in (0..64).chain([u64::MAX]) {
                let pairs = bootstrap_indices(y.len(), seed);
                let a: Vec<_> = pairs.iter().map(|&i| x[i]).collect();
                let b: Vec<_> = pairs.iter().map(|&i| y[i]).collect();
                assert_eq!(
                    small.score(&labels, seed).unwrap().to_bits(),
                    spearman_f32(&a, &b).to_bits()
                );
                assert_eq!(
                    wide.score(&labels, seed).unwrap().to_bits(),
                    spearman_mixed(&a, &b).to_bits()
                );
                assert_eq!(
                    small.left.ranks.len(),
                    a.iter()
                        .zip(&b)
                        .filter(|(u, v)| u.is_finite() && v.is_finite())
                        .count()
                );
            }
        }
    }

    #[test]
    fn fp64_keeps_close_values_and_the_midrank_reducer_boundary() {
        for n in [300_079, 300_080] {
            let x: Vec<_> = (0..n)
                .map(|i| 1.0 + (i % 17) as f64 * f64::EPSILON)
                .collect();
            let y: Vec<_> = (0..n).map(|i| ((i * 5 + i / 3) % 37) as f64).collect();
            let mut labels = Labels::default();
            labels.build(&y, f64::is_finite, &mut vec![]).unwrap();
            let mut draw = Draw::<f64>::default();
            draw.prepare(&x, &labels, f64::is_finite).unwrap();
            assert_eq!(draw.x.groups, 17);
            let rows = bootstrap_indices(n, 201);
            let a: Vec<_> = rows.iter().map(|&i| x[i]).collect();
            let b: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            assert_eq!(
                draw.score(&labels, 201).unwrap().to_bits(),
                spearman_f64(&a, &b).to_bits()
            );
        }
    }

    #[test]
    fn bootstrap_order_scope_does_not_expand_with_other_metrics_or_devices() {
        let mut params = SignificanceParams {
            permutation_tests: 0,
            num_repeats: 3,
            random_seed: 201,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let one = [MetricKernel::Spearman];
        let ids = [u64::MAX];
        for n in [64, MAX_ROWS] {
            assert_eq!(
                eligible(&params, &one, n, &ids),
                cfg!(target_pointer_width = "64")
            );
        }
        for n in [0, 1, 63, MAX_ROWS + 1, usize::MAX] {
            assert!(!eligible(&params, &one, n, &ids));
        }
        assert!(!eligible(&params, &one, 64, &[]));
        assert!(!eligible(
            &params,
            &[one[0], MetricKernel::MutualInfo],
            64,
            &ids
        ));
        assert!(!eligible(&params, &[one[0], one[0]], 64, &ids));
        params.num_repeats = 2;
        assert!(!eligible(&params, &one, 64, &ids));
        params.num_repeats = 3;
        params.backend_kind = gafime_types::GAFIME_BACKEND_CUDA;
        assert!(!eligible(&params, &one, 64, &ids));
    }
}
