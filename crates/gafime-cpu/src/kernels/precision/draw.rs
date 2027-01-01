//! Worker-local scoring against one immutable shuffled target.
use std::{
    cell::OnceCell,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        OnceLock,
    },
};

use super::*;

/// One request has one target length, precision and metric schedule. A
/// 32-draw window can contain more live orders than Rayon workers if an
/// outer task yields to a nested one. Bound the live vector payload across
/// that window independently of the pool size.
pub(crate) struct DrawOrderBudget {
    max_order_bytes: usize,
    compact_savings: usize,
    typed_prefix: usize,
    // Empty means slot i represents physical column i. Only the indexing
    // changes for a sparse family. Signal identity always uses physical IDs.
    planned_columns: Vec<u32>,
    // Tail of the shared slot table, never part of the unary prefix.
    pair_slots: usize,
    available: Option<AtomicUsize>,
    batch: usize,
    standalone_ranks: Option<PrecisionProfile>,
    // Count successful replay in the scorer, independently of helper calls.
    #[cfg(test)]
    replays: AtomicUsize,
}

/// A fixed null plan may draw pairs from columns outside its unary family.
/// Only adaptive re-screening chooses both operands from the indexed pool.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PairOrders {
    #[default]
    None,
    Physical,
    Screened,
}

fn directed_slot(a: usize, b: usize, columns: usize) -> Option<usize> {
    a.checked_mul(columns - 1)?
        .checked_add(b - usize::from(b > a))
}

// Restricted to sorted active IDs, the physical lexicographic prefix
// remains a prefix. The last proposed key must lie beyond it. Merely
// fitting all active unaries could still cost a useful pair slot.
fn extends_prefix(ids: &[u32], columns: usize, physical: usize, proposed: usize) -> bool {
    if proposed == 0 {
        return false;
    }
    let last = proposed - 1;
    let a = last / (ids.len() - 1);
    let b = last % (ids.len() - 1);
    let x = ids[a] as usize;
    let y = ids[b + usize::from(b >= a)] as usize;
    // On a narrow host an overflowing physical key is outside any prefix.
    directed_slot(x, y, columns).is_none_or(|key| key >= physical)
}

#[derive(Clone, Copy)]
struct SharingPlan {
    columns: usize,
    source: bool,
    typed_prefix: usize,
    leases: usize,
}

impl SharingPlan {
    fn priority(&self) -> (usize, bool, usize, usize) {
        (self.columns, self.source, self.typed_prefix, self.leases)
    }

    fn slots(&self) -> usize {
        self.columns + usize::from(self.source)
    }

    // Compare only slots the family can populate. Physical-prefix coverage
    // can be zero even when the dense table occupies the complete budget.
    fn requested(&self, ids: &[u32]) -> (usize, bool, usize, usize) {
        let before = |end| ids.partition_point(|&id| (id as usize) < end);
        (
            before(self.columns),
            self.source,
            before(self.typed_prefix),
            self.leases,
        )
    }

    fn merits_index(&self, columns: usize, cold: bool, batch: usize) -> bool {
        self.typed_prefix < columns || (cold && !self.source) || self.leases < batch
    }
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
        if ranks && profile != PrecisionProfile::Fp32 && budget.batch != 0 {
            // A full target must fit first. Thus rows <= 2^21 and every
            // zero-based doubled midrank is <= 2 * (rows - 1), within u32.
            budget.compact_savings = rows * (size_of::<f64>() - size_of::<u32>());
        }
        budget
    }

    fn for_shape(rows: usize, width: usize, batch: usize) -> Self {
        let bytes = rows.saturating_mul(width);
        if rows <= 1 || batch == 0 || bytes == 0 || bytes > MAX_TARGET_ORDER_BYTES {
            return Self {
                max_order_bytes: 0,
                compact_savings: 0,
                typed_prefix: 0,
                planned_columns: Vec::new(),
                pair_slots: 0,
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
            compact_savings: 0,
            typed_prefix: 0,
            planned_columns: Vec::new(),
            pair_slots: 0,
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
    fn sharing_plan(&self, columns: usize, workers: usize, cold: bool) -> Option<SharingPlan> {
        self.sharing_plan_with_index(columns, workers, cold, 0)
    }

    fn sharing_plan_with_index(
        &self,
        columns: usize,
        workers: usize,
        cold: bool,
        index_bytes: usize,
    ) -> Option<SharingPlan> {
        if self.batch < 2 || columns == 0 {
            return None;
        }
        let target = self.max_order_bytes;
        let reserve = self.batch.min(workers.max(1));
        let free = MAX_TARGET_ORDER_BYTES.checked_sub(size_of::<UnaryOrders<'_>>())?;
        let space = free
            .checked_sub(index_bytes)?
            .checked_sub(reserve.checked_mul(target)?)?;
        // Charge every planned slot, even when the column is never
        // scored. Only the rank component of X can be compact.
        let full = target + size_of::<OnceLock<ColumnOrder>>();
        let compact = full - self.compact_savings;
        let count = (space / compact).min(columns).min(MAX_ORDER_SLOTS);
        if count == 0 {
            return None;
        }
        // First maximize column coverage. A cold source always costs a
        // full typed slot, and only follows a complete column table.
        let mut slack = space - count * compact;
        let source = cold && count == columns && count < MAX_ORDER_SLOTS && slack >= full;
        if source {
            slack -= full;
        }
        // Keep as many columns typed as possible before assigning
        // additional leases beyond the worker reserve.
        let typed_prefix = slack
            .checked_div(self.compact_savings)
            .unwrap_or(count)
            .min(count);
        slack -= typed_prefix * self.compact_savings;
        Some(SharingPlan {
            columns: count,
            source,
            typed_prefix,
            leases: (reserve + slack / target).min(self.batch),
        })
    }

    #[cfg(test)]
    pub(crate) fn unary_orders<'a>(
        &mut self,
        matrix: &'a CpuPrecisionMatrix,
    ) -> Option<UnaryOrders<'a>> {
        self.prepare_orders(matrix, Vec::new(), PairOrders::None)
    }

    fn cold_source(&self, matrix: &CpuPrecisionMatrix) -> bool {
        self.standalone_ranks == Some(matrix.profile()) && matrix.adaptive_target().get().is_none()
    }

    pub(crate) fn candidate_columns(
        &self,
        matrix: &CpuPrecisionMatrix,
        count: u64,
        pairs: PairOrders,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        if count > 0
            && count < u64::from(matrix.cols())
            && count <= MAX_ORDER_SLOTS as u64
            && self.batch > 1
            && !matrix.target_has_nonfinite()
        {
            let columns = matrix.cols() as usize;
            let cold = self.cold_source(matrix);
            if self
                .sharing_plan(columns, rayon::current_num_threads(), cold)
                .is_some_and(|p| {
                    p.merits_index(columns, cold, self.batch)
                        || (pairs == PairOrders::Screened
                            && count >= 2
                            && self.pair_capacity(&p, columns, 0).unwrap_or(0)
                                < columns.saturating_mul(columns - 1))
                })
            {
                let _ = ids.try_reserve_exact(count as usize);
            }
        }
        ids
    }

    fn indexed_plan(
        &self,
        dense: &SharingPlan,
        ids: &mut Vec<u32>,
        workers: usize,
        cold: bool,
        screened_width: Option<usize>,
    ) -> Option<(SharingPlan, usize)> {
        if ids.is_empty() || ids.capacity() > MAX_ORDER_SLOTS {
            return None;
        }
        ids.sort_unstable();
        ids.dedup();
        // Charge the full reserved index, even after deduplication and even
        // when only a prefix fits. Only a complete table may own a source.
        let bytes = size_of::<Vec<u32>>() + ids.capacity() * size_of::<u32>();
        let plan = self.sharing_plan_with_index(ids.len(), workers, cold, bytes)?;
        let gain = plan.priority();
        let current = dense.requested(ids);
        if gain > current {
            return Some((plan, bytes));
        }
        if gain == current {
            let columns = screened_width?;
            let proposed = self.pair_capacity(&plan, ids.len(), bytes)?;
            let physical = self.pair_capacity(dense, columns, 0).unwrap_or(0);
            if extends_prefix(ids, columns, physical, proposed) {
                return Some((plan, bytes));
            }
        }
        None
    }

    // Do not trade a column, a source, rank width or a draw lease for
    // pair reuse. With every column typed, a pair costs one full slot.
    // A deterministic prefix of the directed keys can still fit after
    // the complete table no longer does. Never size by the order in
    // which the worker threads reach their first screened pair.
    fn pair_capacity(
        &self,
        plan: &SharingPlan,
        columns: usize,
        index_bytes: usize,
    ) -> Option<usize> {
        if columns < 2 || plan.typed_prefix != columns || plan.leases != self.batch {
            return None;
        }
        let width = size_of::<OnceLock<ColumnOrder>>() + self.max_order_bytes;
        let headers = size_of::<UnaryOrders<'_>>() + size_of::<usize>();
        let left = MAX_TARGET_ORDER_BYTES
            .checked_sub(headers)?
            .checked_sub(index_bytes)?
            .checked_sub(plan.slots().checked_mul(width)?)?
            .checked_sub(plan.leases.checked_mul(self.max_order_bytes)?)?;
        let pairs = columns.checked_mul(columns - 1)?;
        let slots = MAX_ORDER_SLOTS.checked_sub(plan.slots())?;
        let admitted = pairs.min(slots).min(left / width);
        (admitted > 0).then_some(admitted)
    }

    fn prepare_orders<'a>(
        &mut self,
        matrix: &'a CpuPrecisionMatrix,
        mut ids: Vec<u32>,
        pairs: PairOrders,
    ) -> Option<UnaryOrders<'a>> {
        if matrix.target_has_nonfinite() || self.batch < 2 {
            return None;
        }
        // A labels-only resident order still owns the observed cache.
        // Do not add a second source for that generation.
        let cold = self.cold_source(matrix);
        let columns = matrix.cols() as usize;
        let workers = rayon::current_num_threads();
        let dense = self.sharing_plan(columns, workers, cold)?;
        let screened = (pairs == PairOrders::Screened).then_some(columns);
        let indexed = self.indexed_plan(&dense, &mut ids, workers, cold, screened);
        let mut slots = Vec::new();
        let (mut plan, index_bytes) = indexed
            .filter(|(plan, bytes)| {
                if plan.priority() > dense.requested(&ids) {
                    return true;
                }
                // A tie was won solely by extending the pair prefix.
                // Keep the old physical layout if this extension fails.
                let extra = self.pair_capacity(plan, ids.len(), *bytes).unwrap_or(0);
                slots.try_reserve_exact(plan.slots() + extra).is_ok()
            })
            .unwrap_or_else(|| {
                ids = Vec::new();
                (dense, 0)
            });
        let mut extra = match pairs {
            PairOrders::None => 0,
            PairOrders::Physical if index_bytes != 0 => 0,
            _ => {
                let width = if ids.is_empty() { columns } else { ids.len() };
                self.pair_capacity(&plan, width, index_bytes).unwrap_or(0)
            }
        };
        if extra != 0 && slots.try_reserve_exact(plan.slots() + extra).is_err() {
            extra = 0;
        }
        if extra == 0 && slots.try_reserve_exact(plan.slots()).is_err() {
            if !plan.source {
                return None;
            }
            // Reclaim the optional source's space for typed columns or
            // extra leases without losing the column table.
            plan = self.sharing_plan_with_index(plan.columns, workers, false, index_bytes)?;
            slots.try_reserve_exact(plan.slots()).ok()?;
        }
        slots.resize_with(plan.slots() + extra, OnceLock::new);
        self.pair_slots = extra;
        // Commit the changed reservation only after allocation succeeds.
        // For ordinary small plans limit == batch and there is no CAS.
        self.available = (plan.leases < self.batch).then(|| AtomicUsize::new(plan.leases));
        self.typed_prefix = plan.typed_prefix;
        self.planned_columns = ids;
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

// Plan once, independently of worker arrival order. Bound both the optional
// sorted index and the table of memoized orders even for tiny columns.
const MAX_ORDER_SLOTS: usize = 4096;

enum ColumnOrder {
    Native(AdaptiveTarget),
    Twice(AdaptiveAxis<u32>),
}

#[derive(Clone, Copy)]
pub(super) enum SignalOrder {
    Unary(usize),
    Pair(usize, usize),
}

pub(crate) struct UnaryOrders<'a> {
    matrix: &'a CpuPrecisionMatrix,
    slots: Box<[OnceLock<ColumnOrder>]>,
}

impl<'a> UnaryOrders<'a> {
    /// A complete resident target stays complete and has identical extrema
    /// under permutation. These facts require no order allocation or lease.
    pub(crate) fn for_permutations(
        budget: &mut DrawOrderBudget,
        matrix: &'a CpuPrecisionMatrix,
        ids: Vec<u32>,
        pairs: PairOrders,
    ) -> Option<Self> {
        if matrix.target_has_nonfinite() {
            return None;
        }
        Some(
            budget
                .prepare_orders(matrix, ids, pairs)
                .unwrap_or_else(|| Self {
                    matrix,
                    slots: Box::default(),
                }),
        )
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

    fn signal_slot(
        &self,
        key: SignalOrder,
        budget: &DrawOrderBudget,
    ) -> Option<(&OnceLock<ColumnOrder>, bool)> {
        let columns = self.matrix.cols() as usize;
        let start = self.slots.len().checked_sub(budget.pair_slots)?;
        let (prefix, pairs) = self.slots.split_at(start);
        match key {
            SignalOrder::Unary(col) if col < columns => {
                let ids = &budget.planned_columns;
                let index = if ids.is_empty() {
                    col
                } else {
                    ids.binary_search(&(col as u32)).ok()?
                };
                Some((prefix.get(index)?, index >= budget.typed_prefix))
            }
            SignalOrder::Pair(a, b) if a < columns && b < columns && a != b => {
                // Preserve descriptor order. Skip the diagonal, which
                // has no slot and always follows the uncached path.
                let ids = &budget.planned_columns;
                let id = if ids.is_empty() {
                    directed_slot(a, b, columns)?
                } else {
                    let i = ids.binary_search(&(a as u32)).ok()?;
                    let j = ids.binary_search(&(b as u32)).ok()?;
                    directed_slot(i, j, ids.len())?
                };
                Some((pairs.get(id)?, false))
            }
            _ => None,
        }
    }

    // Standalone Spearman leaves the matrix's adaptive cache cold. Only
    // a leased, complete draw can initialize the optional final slot.
    // It dies with this request, even if the matrix is compiled and reused.
    fn rank_source(&self, rows: usize, budget: &DrawOrderBudget) -> Option<&AdaptiveTarget> {
        if self.matrix.rows() != rows as u64 {
            return None;
        }
        let columns = if budget.planned_columns.is_empty() {
            self.matrix.cols() as usize
        } else {
            budget.planned_columns.len()
        };
        let prefix = self.slots.len().checked_sub(budget.pair_slots)?;
        let slot = self.slots[..prefix].get(columns)?;
        match slot.get_or_init(|| {
            ColumnOrder::Native(match self.matrix.target() {
                CpuPrecisionSlice::F32(y) if self.matrix.profile() == PrecisionProfile::Fp32 => {
                    AdaptiveTarget::F32(ranks_only(y, &mut Vec::new()))
                }
                CpuPrecisionSlice::F32(y) => AdaptiveTarget::F64(ranks_only(y, &mut Vec::new())),
                CpuPrecisionSlice::F64(y) => AdaptiveTarget::F64(ranks_only(y, &mut Vec::new())),
            })
        }) {
            ColumnOrder::Native(axis) => Some(axis),
            ColumnOrder::Twice(_) => None,
        }
    }
}

pub(crate) fn build_precision_interaction_f32_into(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    interaction: &mut Vec<f32>,
) -> OrchestratorResult<()> {
    if combo.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance combo is empty",
        ));
    }
    interaction.clear();
    interaction.resize(matrix.rows() as usize, 1.0f32);
    for &feature in combo {
        let column = matrix
            .column_f32(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "f32 precision significance combo exceeds resident columns",
            ))?;
        let mean =
            matrix
                .column_mean_f32(feature as usize)
                .ok_or(OrchestratorError::InvalidPlan(
                    "f32 precision significance combo has no resident mean",
                ))?;
        for (product, &value) in interaction.iter_mut().zip(column) {
            *product *= value - mean;
        }
    }
    Ok(())
}

pub(crate) fn build_precision_interaction_f64_into(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    interaction: &mut Vec<f64>,
) -> OrchestratorResult<()> {
    if combo.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance combo is empty",
        ));
    }
    interaction.clear();
    interaction.resize(matrix.rows() as usize, 1.0f64);
    for &feature in combo {
        let column = matrix
            .column_f64(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "fp64 precision significance combo exceeds resident columns",
            ))?;
        let mean =
            matrix
                .column_mean_f64(feature as usize)
                .ok_or(OrchestratorError::InvalidPlan(
                    "fp64 precision significance combo has no resident mean",
                ))?;
        for (product, &value) in interaction.iter_mut().zip(column) {
            *product *= value - mean;
        }
    }
    Ok(())
}

fn row_bytes(profile: PrecisionProfile, ranks: bool, labels: bool) -> usize {
    usize::from(labels) + if ranks { rank_bytes(profile) } else { 0 }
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
            None if ranks && template.is_none() => self.unary?.rank_source(rows, self.budget)?,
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
    pair_order_only: bool,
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
            pair_order_only: order.budget.pair_slots != 0
                && metrics.iter().all(|m| match m {
                    MetricKernel::Spearman => true,
                    MetricKernel::MutualInfo => !approximate,
                    MetricKernel::Pearson | MetricKernel::R2 => false,
                }),
            reuse: values.len() > 1
                && width != 0
                && values.len() <= order.budget.max_order_bytes / width,
            order,
            axis: OnceCell::new(),
        }
    }

    /// Only this entry point can build and bind a generated pair signal.
    /// Neither an arbitrary borrowed signal nor an externally assigned
    /// pair ID proves its arithmetic.
    pub(crate) fn score_descriptor<'s>(
        &self,
        matrix: &CpuPrecisionMatrix,
        combo: &[u32],
        narrow: &mut Vec<f32>,
        wide: &mut Vec<f64>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        if let &[col] = combo {
            let col = col as usize;
            let signal = match self.profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                    let message = if self.profile == PrecisionProfile::Fp32 {
                        "fp32 significance combo exceeds resident columns"
                    } else {
                        "mixed significance combo exceeds resident columns"
                    };
                    CpuPrecisionSlice::F32(
                        matrix
                            .column_f32(col)
                            .ok_or(OrchestratorError::InvalidPlan(message))?,
                    )
                }
                PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(matrix.column_f64(col).ok_or(
                    OrchestratorError::InvalidPlan(
                        "fp64 significance combo exceeds resident columns",
                    ),
                )?),
            };
            return self.score_combo(matrix, combo, signal, scratch);
        }
        let key = match (self.order.unary, combo) {
            (Some(orders), &[a, b])
                if self.order.budget.pair_slots != 0
                    && self.reuse
                    && self.values.len() as u64 == matrix.rows()
                    && self.profile == matrix.profile()
                    && std::ptr::eq(orders.matrix, matrix) =>
            {
                Some(SignalOrder::Pair(a as usize, b as usize))
            }
            _ => None,
        };
        if let Some(axis) = key
            .filter(|_| self.pair_order_only)
            .and_then(|key| self.published_pair(key, self.values.len()))
        {
            scratch.ensure_profile(self.profile)?;
            match (self.profile, self.values) {
                (PrecisionProfile::Fp32, CpuPrecisionSlice::F32(y))
                    if self.replay_pair(axis, y, &mut scratch.scores_f32).is_some() =>
                {
                    return Ok(CpuPrecisionSlice::F32(&scratch.scores_f32));
                }
                (PrecisionProfile::Mixed, CpuPrecisionSlice::F32(y))
                    if self.replay_pair(axis, y, &mut scratch.scores_f64).is_some() =>
                {
                    return Ok(CpuPrecisionSlice::F64(&scratch.scores_f64));
                }
                (PrecisionProfile::Fp64, CpuPrecisionSlice::F64(y))
                    if self.replay_pair(axis, y, &mut scratch.scores_f64).is_some() =>
                {
                    return Ok(CpuPrecisionSlice::F64(&scratch.scores_f64));
                }
                _ => {}
            }
        }
        if product_shortcut(matrix, combo, self.metrics).is_some_and(|proof| {
            // Keep the existing physical Spearman slot behavior. The
            // projected extension must not turn a proven zero into a
            // full product and rank reduction merely to populate a slot.
            proof == ProductShortcut::Empty
                || !self.with_ranks
                || !self.order.budget.planned_columns.is_empty()
                || key
                    .and_then(|key| self.order.unary?.signal_slot(key, self.order.budget))
                    .is_none()
        }) && self.profile == matrix.profile()
            && self.values.len() as u64 == matrix.rows()
            && std::mem::discriminant(&self.values) == std::mem::discriminant(&matrix.target())
        {
            return score_empty_pairs(
                self.profile,
                self.metrics,
                self.bins,
                self.approximate,
                scratch,
            );
        }
        let product = match self.profile {
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                build_precision_interaction_f32_into(matrix, combo, narrow)?;
                CpuPrecisionSlice::F32(narrow)
            }
            PrecisionProfile::Fp64 => {
                build_precision_interaction_f64_into(matrix, combo, wide)?;
                CpuPrecisionSlice::F64(wide)
            }
        };
        self.score_with_order(product, key, scratch)
    }

    // A published directed slot certifies that this matrix's exact product
    // was built and survived full finite-pair filtering. The bound target
    // is finite under every permutation. An empty (even initializing) slot
    // proves nothing. Never wait for publication just to avoid this work.
    pub(super) fn published_pair(&self, key: SignalOrder, rows: usize) -> Option<&AdaptiveTarget> {
        if !matches!(key, SignalOrder::Pair(..)) || rows != self.values.len() || !self.reuse {
            return None;
        }
        let (slot, _) = self.order.unary?.signal_slot(key, self.order.budget)?;
        let ColumnOrder::Native(axis) = slot.get()? else {
            return None;
        };
        Some(axis)
    }

    fn replay_pair<T: PartialOrd, R: Reduction>(
        &self,
        order: &AdaptiveTarget,
        target: &[T],
        out: &mut Vec<R>,
    ) -> Option<()> {
        let x = R::borrow_axis(order)?;
        let n = target.len();
        if self.with_ranks && x.ranks.len() != n
            || self
                .template
                .is_some_and(|b| x.template != b || x.labels.len() != n)
        {
            return None;
        }
        let y = self.axis::<_, R>(target)?;
        let rank = self
            .with_ranks
            .then(|| R::rank_correlation(&x.ranks, &y.ranks));
        let mi = self
            .template
            .map(|_| ordered_mi::<R>(&x.labels, &y.labels, x.occupied, y.occupied));
        out.clear();
        for metric in self.metrics {
            out.push(match metric {
                MetricKernel::Spearman => rank?,
                MetricKernel::MutualInfo => mi?,
                MetricKernel::Pearson | MetricKernel::R2 => return None,
            });
        }
        Some(())
    }

    fn score_combo<'s>(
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
        self.score_with_order(signal, column.map(SignalOrder::Unary), scratch)
    }

    #[cfg(test)]
    pub(crate) fn score<'s>(
        &self,
        signal: CpuPrecisionSlice<'_>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        self.score_with_order(signal, None, scratch)
    }

    fn score_with_order<'s>(
        &self,
        signal: CpuPrecisionSlice<'_>,
        key: Option<SignalOrder>,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        // Generated products never inherit a unary's finite or MI facts.
        let unary_column = match key {
            Some(SignalOrder::Unary(col)) => Some(col),
            _ => None,
        };
        let mi = MiInput {
            bins: self.bins,
            approximate: self.approximate,
            owner: (self.reuse || unary_column.is_some()).then_some(TargetOwner::Draw(self, key)),
            unary_column,
        };
        score_signal_metrics_into(self.profile, signal, self.values, self.metrics, mi, scratch)
    }

    pub(super) fn source(&self) -> Option<&CpuPrecisionMatrix> {
        Some(self.order.unary?.matrix)
    }

    fn sorted_axis<T: PartialOrd, R: RankValue>(&self, values: &[T]) -> AdaptiveAxis<R> {
        if let Some(template) = self.template {
            ordered_axis(values, template, self.with_ranks)
        } else {
            ranks_only(values, &mut Vec::new())
        }
    }

    // The kernel has filtered the pairs in row order or proved the filter
    // would be the identity. Only a full population can share one order.
    // OnceLock runs one serial sort per slot with no calls into Rayon.
    pub(super) fn signal_axis<T: PartialOrd, R: Reduction>(
        &self,
        key: SignalOrder,
        paired_signal: &[T],
    ) -> Option<ColumnParts<'_, R>> {
        if paired_signal.len() != self.values.len() || !self.reuse {
            return None;
        }
        let orders = self.order.unary?;
        let (slot, compact) = orders.signal_slot(key, self.order.budget)?;
        let len = paired_signal.len();
        if compact {
            let bytes = self.order.budget.max_order_bytes - self.order.budget.compact_savings;
            let stride = size_of::<u32>() + usize::from(self.template.is_some());
            if !self.with_ranks || self.order.budget.compact_savings == 0 || len > bytes / stride {
                return None;
            }
        }
        let compatible = |bins, labels, ranks| {
            self.template.is_none_or(|b| b == bins && labels == len)
                && (!self.with_ranks || ranks == len)
        };
        match slot.get_or_init(|| {
            if compact {
                ColumnOrder::Twice(self.sorted_axis(paired_signal))
            } else {
                ColumnOrder::Native(R::store_axis(self.sorted_axis(paired_signal)))
            }
        }) {
            ColumnOrder::Native(order) => {
                let axis = R::borrow_axis(order)?;
                compatible(axis.template, axis.labels.len(), axis.ranks.len()).then_some((
                    Cow::Borrowed(&axis.labels),
                    axis.occupied,
                    ColumnRanks::Native(Cow::Borrowed(&axis.ranks)),
                ))
            }
            ColumnOrder::Twice(axis) => {
                if !compatible(axis.template, axis.labels.len(), axis.ranks.len()) {
                    return None;
                }
                Some((
                    Cow::Borrowed(&axis.labels),
                    axis.occupied,
                    ColumnRanks::Twice(&axis.ranks),
                ))
            }
        }
    }

    // Called only after paired finite filtering, the complete Spearman
    // check or proof from a complete directed order. A shorter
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
