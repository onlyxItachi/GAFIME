//! Reuse equivalence classes, never the original midranks, when sampling
//! with replacement. Each draw has its own finite population and tie sizes.

use super::{
    bootstrap_rows, bootstrap_seed, prepare_bootstrap_buffer, prepare_bootstrap_samples,
    BootstrapSignals, MetricKernel, OrchestratorError, OrchestratorResult, SignificanceParams,
    GAFIME_BACKEND_CPU,
};
use crate::kernels::precision::Midrank;
use rayon::prelude::*;
use std::sync::OnceLock;

// Worst-width payload per live scratch: two u32 label maps (including
// masked Y), two u32 count/order buffers and two rank vectors. A shared
// target map costs at most another 2 MiB once per invocation. Interaction
// and repeat buffers are the same as in the ordinary path.
const BYTES_PER_ROW: usize = 4 * size_of::<u32>() + 2 * size_of::<f64>();
const MAX_ROWS: usize = (16 * 1024 * 1024) / BYTES_PER_ROW;
const MISSING: u32 = u32::MAX;
const _: () = assert!(2 * MAX_ROWS < u32::MAX as usize && MAX_ROWS <= 1 << 21);

type SharedTarget = OnceLock<OrchestratorResult<Labels>>;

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
    /// Order holds exactly the paired finite row indices, in any order.
    fn build<T: PartialOrd>(&mut self, values: &[T], order: &mut [u32]) -> OrchestratorResult<()> {
        prepare_bootstrap_buffer(&mut self.by_row, values.len())?;
        self.by_row.resize(values.len(), MISSING);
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

// The two rank vectors double as draw-order buffers. While counting,
// each slot carries an integer group ID in its low bits. A fixed normal
// exponent keeps these bit patterns away from subnormals and NaNs. There
// is no numeric conversion or arithmetic on an ID. finish() replaces
// every slot with its actual midrank before the reducer can see it.
const _: () = assert!(MAX_ROWS <= 1 << (f32::MANTISSA_DIGITS - 1));

pub(super) trait RankSlot: Midrank {
    fn store_group(group: u32) -> Self;
    fn load_group(self) -> usize;
}

impl RankSlot for f32 {
    fn store_group(group: u32) -> Self {
        Self::from_bits(1.0_f32.to_bits() | group)
    }

    fn load_group(self) -> usize {
        (self.to_bits() ^ 1.0_f32.to_bits()) as usize
    }
}

impl RankSlot for f64 {
    fn store_group(group: u32) -> Self {
        Self::from_bits(1.0_f64.to_bits() | u64::from(group))
    }

    fn load_group(self) -> usize {
        (self.to_bits() ^ 1.0_f64.to_bits()) as usize
    }
}

#[derive(Default)]
struct Axis<R> {
    counts: Vec<u32>,
    ranks: Vec<R>,
}

impl<R: RankSlot> Axis<R> {
    fn reset(&mut self, labels: &Labels) -> OrchestratorResult<()> {
        prepare_bootstrap_buffer(&mut self.counts, labels.groups)?;
        self.counts.resize(labels.groups, 0);
        Ok(())
    }

    #[inline]
    fn sample(&mut self, group: u32, rows: usize) -> OrchestratorResult<()> {
        if self.ranks.len() == self.ranks.capacity() {
            // A sparse population may be sampled many times. Double
            // fallibly on demand without requesting more than rows.
            let used = self.ranks.len();
            let more = used.max(1).min(rows - used);
            self.ranks.try_reserve_exact(more).map_err(|_| {
                OrchestratorError::InvalidPlan("bootstrap scratch capacity is invalid")
            })?;
        }
        self.counts[group as usize] += 1;
        self.ranks.push(R::store_group(group));
        Ok(())
    }

    fn finish(&mut self) {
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
        debug_assert_eq!(begin as usize, self.ranks.len());
        for slot in &mut self.ranks {
            let group = slot.load_group();
            *slot = R::from_twice_rank(u64::from(self.counts[group]));
        }
    }
}

#[derive(Default)]
struct Draw<R> {
    x: Labels,
    left: Axis<R>,
    right: Axis<R>,
    complete: bool,
}

impl<R: RankSlot> Draw<R> {
    fn prepare<'a, T: Copy + PartialOrd>(
        &mut self,
        signal: &[T],
        target: &[T],
        finite: impl Fn(T) -> bool,
        shared: &'a SharedTarget,
        masked: &'a mut Labels,
    ) -> OrchestratorResult<Option<&'a Labels>> {
        if signal.len() != target.len() {
            return Err(OrchestratorError::InvalidPlan(
                "bootstrap signal length does not match target",
            ));
        }
        if signal.len() > MAX_ROWS {
            return Err(OrchestratorError::InvalidPlan(
                "bootstrap order exceeds row budget",
            ));
        }
        let rows = &mut self.left.counts;
        prepare_bootstrap_buffer(rows, signal.len())?;
        let mut all_target_rows = true;
        for (i, (&x, &y)) in signal.iter().zip(target).enumerate() {
            if finite(y) {
                if finite(x) {
                    rows.push(i as u32);
                } else {
                    all_target_rows = false;
                }
            }
        }
        // No draw can introduce variation on a constant paired axis.
        // The same rank bounds as precision::zero_score_schedule apply
        // to either axis, including signed zeros and every multiplicity.
        let Some(&first) = rows.first() else {
            return Ok(None);
        };
        let constant = |axis: &[T]| {
            rows.iter()
                .all(|&i| axis[i as usize] == axis[first as usize])
        };
        if constant(signal) || constant(target) {
            return Ok(None);
        }
        // The expected survivor count equals the number of finite pairs.
        // Reserve up to twice that, capped at the full draw length. This
        // is only a capacity hint, never a limit on multiplicity.
        let hint = (2 * rows.len()).min(signal.len());
        prepare_bootstrap_buffer(&mut self.left.ranks, hint)?;
        prepare_bootstrap_buffer(&mut self.right.ranks, hint)?;
        self.complete = rows.len() == signal.len();
        self.x.build(signal, rows)?;
        // Reuse X's permutation of exactly the surviving source indices.
        // Only share Y when every finite target row participated.
        if all_target_rows {
            let result = shared.get_or_init(|| {
                let mut y = Labels::default();
                y.build(target, rows)?;
                Ok(y)
            });
            result.as_ref().map(Some).map_err(Clone::clone)
        } else {
            masked.build(target, rows)?;
            Ok(Some(masked))
        }
    }

    fn score(&mut self, y: &Labels, seed: u64) -> OrchestratorResult<R> {
        let Self {
            x,
            left,
            right,
            complete,
        } = self;
        left.reset(x)?;
        right.reset(y)?;
        let n = x.by_row.len();
        let draws = bootstrap_rows(n, seed);
        if *complete && left.ranks.len() == n && right.ranks.len() == n {
            // Every source row has two finite labels. The prior draw
            // initialized both ranges, so overwrite them in draw order.
            // Length alone cannot establish completeness on masked inputs.
            for ((a, b), i) in left.ranks.iter_mut().zip(&mut right.ranks).zip(draws) {
                let gx = x.by_row[i];
                let gy = y.by_row[i];
                left.counts[gx as usize] += 1;
                right.counts[gy as usize] += 1;
                *a = R::store_group(gx);
                *b = R::store_group(gy);
            }
        } else {
            left.ranks.clear();
            right.ranks.clear();
            for i in draws {
                // An invalid pair still consumes a draw. X's labels were
                // constructed on precisely the paired finite rows.
                let a = x.by_row[i];
                if a != MISSING {
                    let b = y.by_row[i];
                    debug_assert_ne!(b, MISSING);
                    left.sample(a, n)?;
                    right.sample(b, n)?;
                }
            }
        }
        if left.ranks.len() <= 1 {
            left.ranks.clear();
            right.ranks.clear();
            return Ok(R::default());
        }
        left.finish();
        right.finish();
        Ok(R::rank_correlation(&left.ranks, &right.ranks))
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
    T: Copy + PartialOrd + Send + Sync,
    R: RankSlot + Send,
    S: BootstrapSignals<T> + ?Sized,
{
    let shared = SharedTarget::new();
    let repeats = params.num_repeats as usize;
    candidate_ids
        .par_iter()
        .enumerate()
        .map_init(
            || {
                (
                    Vec::new(),
                    Vec::new(),
                    Draw::<R>::default(),
                    Labels::default(),
                )
            },
            |(interaction, samples, draw, masked), (candidate, &id)| {
                prepare_bootstrap_samples(samples, 1, repeats)?;
                let signal = signals.signal(candidate, interaction)?;
                if let Some(y) = draw.prepare(signal, target, &finite, &shared, masked)? {
                    for repeat in 0..repeats {
                        let seed = bootstrap_seed(params.random_seed, id, repeat);
                        samples[0].push(draw.score(y, seed)?);
                    }
                } else {
                    samples[0].resize(repeats, R::default());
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
    fn every_admitted_group_survives_both_scratch_encodings() {
        for group in 0..MAX_ROWS as u32 {
            let small = f32::store_group(group);
            let wide = f64::store_group(group);
            assert!(small.is_normal() && wide.is_normal());
            assert_eq!(small.load_group(), group as usize);
            assert_eq!(wide.load_group(), group as usize);
        }
    }

    #[test]
    fn high_groups_and_repeated_sparse_growth_reweight_in_place() {
        let mut small = Axis::<f32>::default();
        let mut wide = Axis::<f64>::default();
        small.counts.resize(MAX_ROWS, 0);
        wide.counts.resize(MAX_ROWS, 0);
        for group in [MAX_ROWS as u32 - 1, 0, MAX_ROWS as u32 - 1, 65_536, 65_535] {
            small.sample(group, MAX_ROWS).unwrap();
            wide.sample(group, MAX_ROWS).unwrap();
        }
        small.finish();
        wide.finish();
        assert_eq!(small.ranks, [3.5, 0.0, 3.5, 2.0, 1.0]);
        assert_eq!(wide.ranks, [3.5, 0.0, 3.5, 2.0, 1.0]);
    }

    #[test]
    fn a_repeated_row_changes_both_tie_masses() {
        let shared = SharedTarget::new();
        let mut masked = Labels::default();
        let mut draw = Draw::<f64>::default();
        let target = [0.0, 2.0, 1.0, 3.0];
        let y = draw
            .prepare(
                &[0.0, 1.0, 2.0, 3.0],
                &target,
                f64::is_finite,
                &shared,
                &mut masked,
            )
            .unwrap()
            .unwrap();
        assert_eq!(bootstrap_indices(4, 357), [0, 0, 1, 2]);
        let result = draw.score(y, 357).unwrap();
        assert_eq!(draw.left.ranks, [0.5, 0.5, 2.0, 3.0]);
        assert_eq!(draw.right.ranks, [0.5, 0.5, 3.0, 2.0]);
        assert!((result - 7.0 / 9.0).abs() < 1e-14);
        // Gathering original ranks would give 7/11.
        assert!(draw
            .prepare(&[1.0; 3], &target, f64::is_finite, &shared, &mut masked)
            .is_err());
    }

    #[test]
    fn full_length_sparse_draw_does_not_authorize_overwrite() {
        let mut draw = Draw::<f64>::default();
        let mut masked = Labels::default();
        let shared = SharedTarget::new();
        let y = [0.0, 2.0, 1.0, 3.0];
        // Consecutive complete, masked and complete preparations share
        // scratch. Draw 357 happens to miss the only invalid source.
        for x3 in [3.0, f64::NAN, 4.0] {
            let labels = draw
                .prepare(
                    &[0.0, 2.0, 1.0, x3],
                    &y,
                    f64::is_finite,
                    &shared,
                    &mut masked,
                )
                .unwrap()
                .unwrap();
            assert_eq!(draw.complete, x3.is_finite());
            draw.score(labels, 357).unwrap();
            assert_eq!((draw.left.ranks.len(), draw.right.ranks.len()), (4, 4));
            assert_eq!(bootstrap_indices(4, 0), [3, 0, 3, 0]);
            draw.score(labels, 0).unwrap();
            let expected = if draw.complete {
                &[2.5, 0.5, 2.5, 0.5][..]
            } else {
                &[0.5, 0.5][..]
            };
            assert_eq!(draw.left.ranks, expected);
            assert_eq!(draw.right.ranks, expected);
        }
    }

    #[test]
    fn complete_repeats_and_uneven_scratch_match_push_path() {
        let x: Vec<_> = (0..8191).map(|i| ((i * 7) % 19) as f32).collect();
        let y: Vec<_> = (0..8191).map(|i| ((i * 3) % 127) as f32).collect();
        let shared = SharedTarget::new();
        let mut masked = Labels::default();
        for shorten_left in [false, true] {
            let mut draw = Draw::<f64>::default();
            let labels = draw
                .prepare(&x, &y, f32::is_finite, &shared, &mut masked)
                .unwrap()
                .unwrap();
            assert!(draw.complete);
            for seed in [0, 357, 11, 201, 405, u64::MAX] {
                if seed == 11 {
                    if shorten_left {
                        draw.left.ranks.pop();
                    } else {
                        draw.right.ranks.pop();
                    }
                }
                let score = draw.score(labels, seed).unwrap();
                let left = draw.left.ranks.clone();
                let right = draw.right.ranks.clone();
                assert_eq!((left.len(), right.len()), (x.len(), x.len()));
                draw.complete = false;
                let expected = draw.score(labels, seed).unwrap();
                draw.complete = true;
                assert_eq!(score.to_bits(), expected.to_bits());
                assert_eq!(left, draw.left.ranks);
                assert_eq!(right, draw.right.ranks);
            }
        }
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
        let shared = SharedTarget::new();
        let mut a_mask = Labels::default();
        let mut b_mask = Labels::default();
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
            let first = small
                .prepare(&x, &y, f32::is_finite, &shared, &mut a_mask)
                .unwrap();
            let second = wide
                .prepare(&x, &y, f32::is_finite, &shared, &mut b_mask)
                .unwrap();
            for seed in (0..64).chain([u64::MAX]) {
                let pairs = bootstrap_indices(y.len(), seed);
                let a: Vec<_> = pairs.iter().map(|&i| x[i]).collect();
                let b: Vec<_> = pairs.iter().map(|&i| y[i]).collect();
                assert_eq!(
                    first
                        .map_or(0.0, |labels| small.score(labels, seed).unwrap())
                        .to_bits(),
                    spearman_f32(&a, &b).to_bits()
                );
                assert_eq!(
                    second
                        .map_or(0.0, |labels| wide.score(labels, seed).unwrap())
                        .to_bits(),
                    spearman_mixed(&a, &b).to_bits()
                );
                if first.is_some() {
                    let kept = a
                        .iter()
                        .zip(&b)
                        .filter(|(u, v)| u.is_finite() && v.is_finite())
                        .count();
                    assert_eq!(small.left.ranks.len(), if kept <= 1 { 0 } else { kept });
                }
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
            let shared = SharedTarget::new();
            let mut masked = Labels::default();
            let mut draw = Draw::<f64>::default();
            let labels = draw
                .prepare(&x, &y, f64::is_finite, &shared, &mut masked)
                .unwrap()
                .unwrap();
            assert_eq!(draw.x.groups, 17);
            let rows = bootstrap_indices(n, 201);
            let a: Vec<_> = rows.iter().map(|&i| x[i]).collect();
            let b: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            assert_eq!(
                draw.score(labels, 201).unwrap().to_bits(),
                spearman_f64(&a, &b).to_bits()
            );
        }
    }

    #[test]
    fn only_sort_paired_rows_and_never_publish_a_subset() {
        let mut draw = Draw::<f64>::default();
        let mut masked = Labels::default();
        let shared = SharedTarget::new();
        let y: Vec<_> = (0..1024)
            .map(|i| if i % 2 == 0 { i as f32 } else { f32::NAN })
            .collect();
        let mut x: Vec<_> = (0..1024)
            .map(|i| if i % 2 == 1 { i as f32 } else { f32::INFINITY })
            .collect();
        for _ in 0..2 {
            assert!(draw
                .prepare(&x, &y, f32::is_finite, &shared, &mut masked)
                .unwrap()
                .is_none());
            x[10] = -0.0;
            x[72] = 0.0;
        }
        assert!(shared.get().is_none());
        assert!(masked.by_row.is_empty() && draw.x.by_row.is_empty());
        x[72] = 1.0;
        let labels = draw
            .prepare(&x, &y, f32::is_finite, &shared, &mut masked)
            .unwrap()
            .unwrap();
        assert_eq!((draw.x.groups, labels.groups), (2, 2));
        assert!(shared.get().is_none());
        assert_eq!(labels.by_row[8], MISSING);
        x.fill(1.0);
        x[10] = 2.0;
        let labels = draw
            .prepare(&x, &y, f32::is_finite, &shared, &mut masked)
            .unwrap()
            .unwrap();
        assert_eq!(labels.groups, 512);
        assert!(std::ptr::eq(
            labels,
            shared.get().unwrap().as_ref().unwrap()
        ));
        x[8] = f32::NAN;
        let labels = draw
            .prepare(&x, &y, f32::is_finite, &shared, &mut masked)
            .unwrap()
            .unwrap();
        assert_eq!(labels.groups, 511);
        assert_eq!(labels.by_row[8], MISSING);
        assert_eq!(shared.get().unwrap().as_ref().unwrap().by_row[8], 4);
    }

    #[test]
    fn a_draw_with_no_survivors_clears_prior_ranks() {
        let shared = SharedTarget::new();
        let mut masked = Labels::default();
        let mut draw = Draw::<f64>::default();
        let x = [f32::NAN, 2.0, 1.0, f32::INFINITY];
        assert!(draw
            .prepare(
                &x,
                &[3.0, -0.0, 0.0, 4.0],
                f32::is_finite,
                &shared,
                &mut masked
            )
            .unwrap()
            .is_none());
        let y = draw
            .prepare(
                &x,
                &[3.0, -1.0, 2.0, 4.0],
                f32::is_finite,
                &shared,
                &mut masked,
            )
            .unwrap()
            .unwrap();
        assert_eq!(bootstrap_indices(4, 0), [3, 0, 3, 0]);
        assert_eq!(bootstrap_indices(4, 7), [3, 0, 2, 3]);
        for (seed, expected, len) in [(357, -1.0_f64, 2), (0, 0.0, 0), (357, -1.0, 2), (7, 0.0, 0)]
        {
            assert_eq!(draw.score(y, seed).unwrap().to_bits(), expected.to_bits());
            assert_eq!((draw.left.ranks.len(), draw.right.ranks.len()), (len, len));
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
