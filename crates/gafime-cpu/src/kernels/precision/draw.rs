//! Worker-local scoring against one immutable shuffled target.
use std::{
    cell::OnceCell,
    sync::atomic::{AtomicUsize, Ordering as AtomicOrdering},
};

use super::*;

/// One request has one target length, precision and metric schedule. A
/// 32-draw window can contain more live orders than Rayon workers if an
/// outer task yields to a nested one. Bound the live vector payload across
/// that window independently of the pool size.
pub(crate) struct DrawOrderBudget {
    max_order_bytes: usize,
    available: Option<AtomicUsize>,
    // Count successful replay in the scorer, independently of helper calls.
    #[cfg(test)]
    replays: AtomicUsize,
}

impl DrawOrderBudget {
    pub(crate) fn new(
        profile: PrecisionProfile,
        rows: usize,
        metrics: &[MetricKernel],
        approximate: bool,
        batch: usize,
    ) -> Self {
        let ranks = metrics.contains(&MetricKernel::Spearman);
        let labels = !approximate && metrics.contains(&MetricKernel::MutualInfo);
        Self::for_shape(rows, row_bytes(profile, ranks, labels), batch)
    }

    fn for_shape(rows: usize, width: usize, batch: usize) -> Self {
        let bytes = rows.saturating_mul(width);
        if rows <= 1 || batch == 0 || bytes == 0 || bytes > MAX_TARGET_ORDER_BYTES {
            return Self {
                max_order_bytes: 0,
                available: None,
                #[cfg(test)]
                replays: AtomicUsize::new(0),
            };
        }
        // At most one order per permutation and one window in flight.
        // Keep the ordinary whole-batch case free of atomic operations.
        let capacity = MAX_TARGET_ORDER_BYTES / bytes;
        Self {
            max_order_bytes: bytes,
            available: (capacity < batch).then(|| AtomicUsize::new(capacity)),
            #[cfg(test)]
            replays: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn replays(&self) -> usize {
        self.replays.load(AtomicOrdering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn available_slots(&self) -> Option<usize> {
        self.available
            .as_ref()
            .map(|free| free.load(AtomicOrdering::Relaxed))
    }
}

fn row_bytes(profile: PrecisionProfile, ranks: bool, labels: bool) -> usize {
    let rank_bytes = match profile {
        PrecisionProfile::Fp32 => size_of::<f32>(),
        PrecisionProfile::Mixed | PrecisionProfile::Fp64 => size_of::<f64>(),
    };
    usize::from(labels) + if ranks { rank_bytes } else { 0 }
}

struct Lease<'a>(&'a AtomicUsize);

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, AtomicOrdering::Release);
    }
}

struct RetainedOrder<'a> {
    // Rust drops fields in declaration order. Free the vectors before
    // returning the slot, including on an early error or unwind.
    target: AdaptiveTarget,
    _lease: Option<Lease<'a>>,
}

/// The input order, when available, describes the full target before
/// this permutation. The seed is the one used to shuffle its values.
#[derive(Clone, Copy)]
pub(crate) struct DrawOrder<'a> {
    pub(crate) budget: &'a DrawOrderBudget,
    pub(crate) resident: Option<&'a AdaptiveTarget>,
    pub(crate) seed: u64,
}

impl<'a> DrawOrder<'a> {
    #[cfg(test)]
    pub(crate) fn local(budget: &'a DrawOrderBudget) -> Self {
        Self {
            budget,
            resident: None,
            seed: 0,
        }
    }

    fn replay<R: Reduction>(
        &self,
        rows: usize,
        template: Option<u32>,
        ranks: bool,
    ) -> Option<AdaptiveAxis<R>> {
        let source = R::borrow_axis(self.resident?)?;
        if ranks && source.ranks.len() != rows {
            return None;
        }
        if let Some(bins) = template {
            if bins != source.template || source.labels.len() != rows {
                return None;
            }
        }
        // A permutation preserves tie groups, midranks, adaptive quantile
        // boundaries and occupancies. Move only the requested vectors, with
        // the same swaps as the values. No vector of row indices is needed.
        let mut order = AdaptiveAxis {
            template: template.unwrap_or_default(),
            labels: if template.is_some() {
                source.labels.clone()
            } else {
                Vec::new()
            },
            occupied: if template.is_some() {
                source.occupied
            } else {
                0
            },
            ranks: if ranks {
                source.ranks.clone()
            } else {
                Vec::new()
            },
        };
        crate::permutation::for_each_swap(rows, self.seed, |i, j| {
            if ranks {
                order.ranks.swap(i, j);
            }
            if template.is_some() {
                order.labels.swap(i, j);
            }
        });
        Some(order)
    }
}

/// The values and metric schedule are bound together. Scoring takes only a
/// signal, so even an equally sized second draw needs a new owner. The inner
/// family is serial and the order dies before returning the maxima.
pub(crate) struct PermutationTarget<'a> {
    profile: PrecisionProfile,
    values: CpuPrecisionSlice<'a>,
    metrics: &'a [MetricKernel],
    bins: u32,
    approximate: bool,
    template: Option<u32>,
    with_ranks: bool,
    reuse: bool,
    order: DrawOrder<'a>,
    axis: OnceCell<Option<RetainedOrder<'a>>>,
}

impl<'a> PermutationTarget<'a> {
    pub(crate) fn new(
        profile: PrecisionProfile,
        values: CpuPrecisionSlice<'a>,
        metrics: &'a [MetricKernel],
        bins: u32,
        approximate: bool,
        order: DrawOrder<'a>,
    ) -> Self {
        let with_ranks = metrics.contains(&MetricKernel::Spearman);
        let with_labels = !approximate && metrics.contains(&MetricKernel::MutualInfo);
        let width = row_bytes(profile, with_ranks, with_labels);
        Self {
            profile,
            values,
            metrics,
            bins,
            approximate,
            template: with_labels.then(|| select_adaptive_mi_bins(values.len(), bins)),
            with_ranks,
            reuse: values.len() > 1
                && width != 0
                && values.len() <= order.budget.max_order_bytes / width,
            order,
            axis: OnceCell::new(),
        }
    }

    pub(crate) fn score<'s>(
        &self,
        signal: CpuPrecisionSlice<'_>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        let mi = MiInput {
            bins: self.bins,
            approximate: self.approximate,
            owner: self.reuse.then_some(TargetOwner::Draw(self)),
            unary_column: None,
        };
        score_signal_metrics_into(self.profile, signal, self.values, self.metrics, mi, scratch)
    }

    // Called only after paired finite filtering or the complete Spearman
    // check. Filtering preserves order and can only remove rows. A shorter
    // population can change both ranks and the adaptive MI template.
    pub(super) fn axis<T: PartialOrd, R: Reduction>(
        &self,
        paired_target: &[T],
    ) -> Option<&AdaptiveAxis<R>> {
        if paired_target.len() != self.values.len() || !self.reuse {
            return None;
        }
        let order = self.axis.get_or_init(|| {
            // Only the first complete candidate attempts to take a slot.
            // An exhausted budget selects ordinary scoring for this draw.
            let lease = match self.order.budget.available.as_ref() {
                Some(free) => {
                    let mut count = free.load(AtomicOrdering::Relaxed);
                    loop {
                        // A retry requires an intervening count change. Each
                        // draw in this finite batch can acquire and release
                        // at most once. Never spin waiting for a return.
                        match free.compare_exchange(
                            count,
                            count.checked_sub(1)?,
                            AtomicOrdering::Acquire,
                            AtomicOrdering::Relaxed,
                        ) {
                            Ok(_) => break,
                            Err(current) => count = current,
                        }
                    }
                    Some(Lease(free))
                }
                None => None,
            };
            let axis = if let Some(replayed) =
                self.order
                    .replay(paired_target.len(), self.template, self.with_ranks)
            {
                #[cfg(test)]
                self.order
                    .budget
                    .replays
                    .fetch_add(1, AtomicOrdering::Relaxed);
                replayed
            } else if let Some(template) = self.template {
                // Even when the first signal is constant and MI exits early,
                // prepare the joint order if Spearman requested it.
                ordered_axis(paired_target, template, self.with_ranks)
            } else {
                AdaptiveAxis {
                    template: 0,
                    labels: Vec::new(),
                    occupied: 0,
                    ranks: rank_axis(paired_target, &mut Vec::new()),
                }
            };
            Some(RetainedOrder {
                target: R::store_axis(axis),
                _lease: lease,
            })
        });
        R::borrow_axis(&order.as_ref()?.target)
    }
}

#[cfg(test)]
mod tests;
