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
    batch: usize,
    standalone_ranks: Option<PrecisionProfile>,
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
        let mut budget = Self::for_shape(rows, row_bytes(profile, ranks, labels), batch);
        budget.standalone_ranks = (ranks && !labels).then_some(profile);
        budget
    }

    fn for_shape(rows: usize, width: usize, batch: usize) -> Self {
        let bytes = rows.saturating_mul(width);
        if rows <= 1 || batch == 0 || bytes == 0 || bytes > MAX_TARGET_ORDER_BYTES {
            return Self {
                max_order_bytes: 0,
                available: None,
                batch: 0,
                standalone_ranks: None,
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
            batch,
            standalone_ranks: None,
            #[cfg(test)]
            replays: AtomicUsize::new(0),
        }
    }

    // Keep room for one target order per configured worker, up to the
    // full window. This is a planning preference, never a concurrency
    // bound. Nested work can overlap more orders, so leases enforce the
    // resulting count even in pools with very few workers.
    fn sharing_plan(&self, columns: usize, workers: usize) -> Option<(usize, usize)> {
        if self.batch < 2 || columns == 0 {
            return None;
        }
        let target = self.max_order_bytes;
        let reserve = self.batch.min(workers.max(1));
        let header = size_of::<UnaryOrders<'_>>();
        let per_column = target + size_of::<OnceLock<AdaptiveTarget>>();
        let free = MAX_TARGET_ORDER_BYTES.checked_sub(header)?;
        let space = free.checked_sub(reserve.checked_mul(target)?)?;
        let count = (space / per_column).min(columns).min(MAX_UNARY_SLOTS);
        if count == 0 {
            return None;
        }
        Some((
            count,
            ((free - count * per_column) / target).min(self.batch),
        ))
    }

    pub(crate) fn unary_orders<'a>(
        &mut self,
        matrix: &'a CpuPrecisionMatrix,
    ) -> Option<UnaryOrders<'a>> {
        if matrix.target_has_nonfinite() || self.batch < 2 {
            return None;
        }
        // The optional source ranks cost exactly one more column slot.
        // Keep every physical column and the worker reserve ahead of it.
        // This can reduce the number of leases above that reserve.
        // A labels-only resident order still owns the observed cache.
        // Do not add a second source for that generation.
        let cold = self.standalone_ranks == Some(matrix.profile())
            && matrix.adaptive_target().get().is_none();
        let columns = matrix.cols() as usize;
        let requested = columns.saturating_add(usize::from(cold));
        let workers = rayon::current_num_threads();
        let (mut count, mut limit) = self.sharing_plan(requested, workers)?;
        let mut slots = Vec::new();
        if slots.try_reserve_exact(count).is_err() {
            if count <= columns {
                return None;
            }
            // A failed optional allocation must not cost the column table.
            (count, limit) = self.sharing_plan(columns, workers)?;
            slots.try_reserve_exact(count).ok()?;
        }
        slots.resize_with(count, OnceLock::new);
        // Commit the changed reservation only after allocation succeeds.
        // For ordinary small plans limit == batch and there is no CAS.
        self.available = (limit < self.batch).then(|| AtomicUsize::new(limit));
        self.batch = 0; // only one shared table for this request
        Some(UnaryOrders {
            matrix,
            slots: slots.into_boxed_slice(),
        })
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

// Direct indexing avoids a per-draw map build and makes admission independent
// of the order workers reach different columns. Limit metadata for tiny rows.
const MAX_UNARY_SLOTS: usize = 4096;

pub(crate) struct UnaryOrders<'a> {
    matrix: &'a CpuPrecisionMatrix,
    slots: Box<[OnceLock<AdaptiveTarget>]>,
}

impl<'a> UnaryOrders<'a> {
    /// A complete resident target stays complete and has identical extrema
    /// under permutation. These facts require no order allocation or lease.
    pub(crate) fn for_permutations(
        budget: &mut DrawOrderBudget,
        matrix: &'a CpuPrecisionMatrix,
    ) -> Option<Self> {
        if matrix.target_has_nonfinite() {
            return None;
        }
        Some(budget.unary_orders(matrix).unwrap_or_else(|| Self {
            matrix,
            slots: Box::default(),
        }))
    }

    fn identifies(
        &self,
        matrix: &CpuPrecisionMatrix,
        col: usize,
        signal: CpuPrecisionSlice<'_>,
    ) -> bool {
        if !std::ptr::eq(self.matrix, matrix) || matrix.column_has_nonfinite(col) {
            return false;
        }
        // Only the original unary slice can populate this slot. A fitted
        // signal, copied column or interaction has no such identity.
        match (matrix.column(col), signal) {
            (CpuPrecisionSlice::F32(x), CpuPrecisionSlice::F32(y)) => std::ptr::eq(x, y),
            (CpuPrecisionSlice::F64(x), CpuPrecisionSlice::F64(y)) => std::ptr::eq(x, y),
            _ => false,
        }
    }

    // Standalone Spearman leaves the matrix's adaptive cache cold. Only
    // a leased, complete draw can initialize the optional final slot.
    // It dies with this request, even if the matrix is compiled and reused.
    fn rank_source(&self, rows: usize) -> Option<&AdaptiveTarget> {
        if self.matrix.rows() != rows as u64 {
            return None;
        }
        let slot = self.slots.get(self.matrix.cols() as usize)?;
        Some(slot.get_or_init(|| match self.matrix.target() {
            CpuPrecisionSlice::F32(y) if self.matrix.profile() == PrecisionProfile::Fp32 => {
                AdaptiveTarget::F32(ranks_only(y))
            }
            CpuPrecisionSlice::F32(y) => AdaptiveTarget::F64(ranks_only(y)),
            CpuPrecisionSlice::F64(y) => AdaptiveTarget::F64(ranks_only(y)),
        }))
    }
}

fn ranks_only<T: PartialOrd, R: Reduction>(values: &[T]) -> AdaptiveAxis<R> {
    AdaptiveAxis {
        template: 0,
        labels: Vec::new(),
        occupied: 0,
        ranks: rank_axis(values, &mut Vec::new()),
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
    pub(crate) unary: Option<&'a UnaryOrders<'a>>,
    pub(crate) seed: u64,
}

impl<'a> DrawOrder<'a> {
    #[cfg(test)]
    pub(crate) fn local(budget: &'a DrawOrderBudget) -> Self {
        Self {
            budget,
            resident: None,
            unary: None,
            seed: 0,
        }
    }

    fn replay<R: Reduction>(
        &self,
        rows: usize,
        template: Option<u32>,
        ranks: bool,
    ) -> Option<AdaptiveAxis<R>> {
        let source = match self.resident {
            Some(axis) => axis,
            None if ranks && template.is_none() => self.unary?.rank_source(rows)?,
            None => return None,
        };
        let source = R::borrow_axis(source)?;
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

/// Each draw binds one immutable shuffled target and metric schedule. Its
/// private target order dies before returning the maxima. A verified unary
/// signal can borrow its own column order across draws in this request.
pub(crate) struct PermutationTarget<'a> {
    profile: PrecisionProfile,
    values: CpuPrecisionSlice<'a>,
    metrics: &'a [MetricKernel],
    bins: u32,
    approximate: bool,
    template: Option<u32>,
    with_ranks: bool,
    uses_unary_facts: bool,
    reuse: bool,
    order: DrawOrder<'a>,
    axis: OnceCell<Option<RetainedOrder<'a>>>,
}

impl<'a> PermutationTarget<'a> {
    /// If `order.unary` is present, `values` must be a full permutation of
    /// that exact matrix generation's target. Replay requires the matching
    /// swap seed in `order.seed`. A copied, filtered, resampled or generated
    /// target cannot establish this just by matching its length.
    /// The finish_precision_* callers establish it before the first swap.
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
            uses_unary_facts: with_ranks || metrics.contains(&MetricKernel::MutualInfo),
            reuse: values.len() > 1
                && width != 0
                && values.len() <= order.budget.max_order_bytes / width,
            order,
            axis: OnceCell::new(),
        }
    }

    pub(crate) fn score_combo<'s>(
        &self,
        matrix: &CpuPrecisionMatrix,
        combo: &[u32],
        signal: CpuPrecisionSlice<'_>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        let column = match (self.order.unary, combo) {
            (Some(orders), &[col])
                if self.uses_unary_facts
                    && self.profile == matrix.profile()
                    && self.values.len() as u64 == matrix.rows()
                    && orders.identifies(matrix, col as usize, signal) =>
            {
                Some(col as usize)
            }
            _ => None,
        };
        self.score_with_column(signal, column, scratch)
    }

    #[cfg(test)]
    pub(crate) fn score<'s>(
        &self,
        signal: CpuPrecisionSlice<'_>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        self.score_with_column(signal, None, scratch)
    }

    fn score_with_column<'s>(
        &self,
        signal: CpuPrecisionSlice<'_>,
        unary_column: Option<usize>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        let slot = unary_column.and_then(|c| self.order.unary?.slots.get(c));
        let mi = MiInput {
            bins: self.bins,
            approximate: self.approximate,
            owner: (self.reuse || unary_column.is_some()).then_some(TargetOwner::Draw(self, slot)),
            unary_column,
        };
        score_signal_metrics_into(self.profile, signal, self.values, self.metrics, mi, scratch)
    }

    pub(super) fn source(&self) -> Option<&CpuPrecisionMatrix> {
        Some(self.order.unary?.matrix)
    }

    fn sorted_axis<T: PartialOrd, R: Reduction>(&self, values: &[T]) -> AdaptiveAxis<R> {
        if let Some(template) = self.template {
            ordered_axis(values, template, self.with_ranks)
        } else {
            ranks_only(values)
        }
    }

    // The kernel has already filtered the pairs in row order. Only a full
    // population can use the column order across different target shuffles.
    // OnceLock runs one serial sort per slot with no calls into Rayon.
    pub(super) fn unary_axis<'s, T: PartialOrd, R: Reduction>(
        &self,
        slot: &'s OnceLock<AdaptiveTarget>,
        paired_signal: &[T],
    ) -> Option<&'s AdaptiveAxis<R>> {
        if paired_signal.len() != self.values.len() || !self.reuse {
            return None;
        }
        R::borrow_axis(slot.get_or_init(|| R::store_axis(self.sorted_axis(paired_signal))))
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
            } else {
                self.sorted_axis(paired_target)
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
