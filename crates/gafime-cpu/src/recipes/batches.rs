//! Pull-based, synchronous observation of compiled Core recipe scores.
//! A pull drives work. No work is submitted between calls or after drop.
use super::*;

/// One owned, contiguous range of results, ordered by recipe declaration.
/// A rejection is a result for that declaration, never a missing position.
#[derive(Debug)]
pub struct RecipeBatch {
    pub first: usize,
    pub total: usize,
    pub profile: PrecisionProfile,
    pub results: Vec<CandidateResult>,
}

/// One exclusive analysis of the compiled matrix's current target. The
/// borrow prevents mutation and replacement until this cursor is dropped.
pub struct RecipeBatches<'a> {
    compiled: &'a mut CompiledRecipes,
    next: usize,
    limit: usize,
}

impl CompiledRecipes {
    /// Pull at most `limit` scores at a time. Each pull stops at the next
    /// scratch-group boundary, even if fewer than `limit` scores are ready.
    /// Dropping this iterator cancels the unstarted suffix. Calling again
    /// starts at declaration zero. Use [Self::analyze] for parallel groups.
    pub fn batches(&mut self, limit: usize) -> OrchestratorResult<RecipeBatches<'_>> {
        if !(1..=MAX_CANDIDATES).contains(&limit) {
            return Err(OrchestratorError::InvalidPlan("invalid recipe batch limit"));
        }
        Ok(RecipeBatches {
            compiled: self,
            next: 0,
            limit,
        })
    }

    /// Score a single contiguous prefix starting at a declaration index.
    /// For callers that cannot keep a mutable borrow between pulls. Callers
    /// spanning target updates must check target identity before each pull.
    pub fn batch_at(&mut self, first: usize, limit: usize) -> OrchestratorResult<RecipeBatch> {
        if first >= self.recipes.len() {
            return Err(OrchestratorError::InvalidPlan(
                "invalid recipe batch position",
            ));
        }
        let mut cursor = self.batches(limit)?;
        cursor.next = first;
        cursor
            .next()
            .ok_or(OrchestratorError::InvalidPlan("missing recipe batch"))?
    }
}

impl Iterator for RecipeBatches<'_> {
    type Item = OrchestratorResult<RecipeBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.next;
        let CompiledRecipes {
            matrix,
            recipes,
            metrics,
            mi_bins,
            scratch,
        } = &mut *self.compiled;
        let total = recipes.len();
        if first == total {
            return None;
        }
        // Fail closed on an executor error. Per-candidate domain rejections
        // remain in the successful output and do not terminate the stream.
        self.next = total;
        let requested = &recipes[first..first + self.limit.min(total - first)];
        let result = match scratch {
            ScoreScratch::F32(s) => s.pull(matrix, first, requested, metrics, *mi_bins),
            ScoreScratch::F64(s) => s.pull(matrix, first, requested, metrics, *mi_bins),
        };
        Some(result.map(|results| {
            self.next = first + results.len();
            RecipeBatch {
                first,
                total,
                profile: matrix.profile(),
                results,
            }
        }))
    }
}

impl std::iter::FusedIterator for RecipeBatches<'_> {}

impl<T: RecipeValue> TypedScoreScratch<T> {
    fn pull(
        &mut self,
        matrix: &CpuPrecisionMatrix,
        first: usize,
        requested: &[Recipe],
        metrics: &[MetricKernel],
        mi_bins: u32,
    ) -> OrchestratorResult<Vec<CandidateResult>> {
        // Signal storage is reserved only for groups that need it.
        // Retain the original assignment, including a partial final group.
        let group = match first / self.chunk_size {
            0 => &mut self.first,
            n => self
                .additional
                .get_mut(n - 1)
                .ok_or(OrchestratorError::InvalidPlan(
                    "recipe score group count changed",
                ))?,
        };
        let count = requested
            .len()
            .min(self.chunk_size - first % self.chunk_size);
        // Share only across this pull. A later batch_at may see a new target.
        let scorer = ObservedScorer::new(matrix, metrics, false, count > 1);
        group.score(&scorer, &requested[..count], mi_bins, self.shared.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn fixture(
        profile: PrecisionProfile,
        rows: usize,
        count: usize,
        groups: usize,
    ) -> CompiledRecipes {
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            rows as u64,
            1,
            (0..rows).map(|i| (i % 41) as f64 - 2.).collect(),
            (0..rows).map(|i| (i % 19) as f64).collect(),
        )
        .unwrap();
        let recipes = (0..count)
            .map(|i| Recipe {
                terms: vec![Term {
                    column: 0,
                    center: i % 7 == 6,
                    transform: match i % 7 {
                        0 | 1 => Transform::Identity,
                        2 => Transform::Log,
                        3 | 4 => Transform::Tanh,
                        _ => Transform::Square,
                    },
                }],
                combiners: vec![],
                output: Transform::Identity,
            })
            .collect();
        CompiledRecipes::new_with_parallel_groups(
            matrix,
            recipes,
            vec![MetricKernel::Pearson, MetricKernel::R2],
            16,
            groups,
        )
        .unwrap()
    }

    #[test]
    fn pulls_match_analysis_across_groups_rejections_replacement_and_drop() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                for profile in [
                    PrecisionProfile::Fp32,
                    PrecisionProfile::Mixed,
                    PrecisionProfile::Fp64,
                ] {
                    let mut compiled = fixture(profile, 517, 7, 4);
                    let reference = compiled.analyze().unwrap();
                    assert_eq!(reference[2], Err(0));
                    assert!(compiled.batch_at(usize::MAX, 1).is_err());
                    assert!(compiled.batch_at(0, 0).is_err());
                    assert!(compiled.batches(0).is_err());
                    assert!(compiled.batches(usize::MAX).is_err());
                    for limit in [1, 2, 3, 7, MAX_CANDIDATES] {
                        let mut stream = compiled.batches(limit).unwrap();
                        let mut results = Vec::new();
                        for batch in stream.by_ref() {
                            let batch = batch.unwrap();
                            assert_eq!(
                                (batch.first, batch.total, batch.profile),
                                (results.len(), 7, profile)
                            );
                            assert!((1..=limit).contains(&batch.results.len()));
                            results.extend(batch.results);
                        }
                        assert!(stream.next().is_none());
                        assert_eq!(results, reference);
                    }
                    let retained = compiled.batches(1).unwrap().next().unwrap().unwrap();
                    assert_eq!(retained.results, reference[..1]);
                    assert_eq!(compiled.analyze().unwrap(), reference);
                    let replacement: Vec<_> = (0..517).map(|i| -((i % 41) as f64)).collect();
                    if profile == PrecisionProfile::Fp64 {
                        compiled.replace_target_f64(replacement).unwrap();
                    } else {
                        compiled
                            .replace_target_f32(replacement.into_iter().map(|v| v as f32).collect())
                            .unwrap();
                    }
                    let fresh = compiled.analyze().unwrap();
                    assert_ne!(fresh[0], reference[0]);
                    assert_eq!(retained.results, reference[..1]);
                    let replay: Vec<_> = compiled
                        .batches(3)
                        .unwrap()
                        .flat_map(|b| b.unwrap().results)
                        .collect();
                    assert_eq!(replay, fresh);
                }
            });
    }

    #[test]
    fn unpulled_suffix_does_no_work_and_internal_error_is_terminal() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                let mut compiled = fixture(PrecisionProfile::Fp64, 517, 7, 4);
                let before = compiled.batches(2).unwrap().next().unwrap().unwrap();
                assert_eq!(before.results.len(), 2);
                let ScoreScratch::F64(s) = &mut compiled.scratch else {
                    unreachable!()
                };
                assert!(s.additional.iter().all(|g| g.signal.is_empty()));
                // Test-only simulation of an inconsistent executor state.
                s.additional.clear();
                let mut iter = compiled.batches(3).unwrap();
                assert_eq!(iter.next().unwrap().unwrap().results, before.results);
                assert!(iter.next().unwrap().is_err());
                assert!(iter.next().is_none());
            });
    }

    #[test]
    #[ignore = "bounded recipe pull overhead probe"]
    fn recipe_batch_probe() {
        let mut compiled = fixture(PrecisionProfile::Mixed, 8192, 128, 1);
        let reference = compiled.analyze().unwrap();
        println!("trial,limit,first_us,wall_us,accepted");
        for trial in 0..12 {
            for index in 0..4 {
                let limit = [0, 1, 16, 64][(trial + index) % 4];
                let start = Instant::now();
                let mut first = None;
                let mut accepted = 0;
                let mut check = |offset: usize, values: &[CandidateResult]| {
                    let _ = first.get_or_insert_with(|| start.elapsed().as_micros());
                    assert_eq!(values, &reference[offset..offset + values.len()]);
                    accepted += black_box(values).iter().filter(|r| r.is_ok()).count();
                };
                if limit == 0 {
                    check(0, &compiled.analyze().unwrap());
                } else {
                    for batch in compiled.batches(limit).unwrap() {
                        let batch = batch.unwrap();
                        check(batch.first, &batch.results);
                    }
                }
                let us = start.elapsed().as_micros();
                println!("{trial},{limit},{},{us},{accepted}", first.unwrap());
            }
        }
    }
}
