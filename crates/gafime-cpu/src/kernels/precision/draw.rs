//! Worker-local scoring against one immutable shuffled target.
use std::cell::OnceCell;

use super::*;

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
    axis: OnceCell<AdaptiveTarget>,
}

// Split one vector budget across the largest simultaneous batch of this
// request. The ordinary per-candidate scratch is independent of this cap.
fn fits_draw_order(rows: usize, bytes_per_row: usize, slots: usize) -> bool {
    rows > 1
        && bytes_per_row != 0
        && slots != 0
        && rows <= MAX_TARGET_ORDER_BYTES / slots / bytes_per_row
}

impl<'a> PermutationTarget<'a> {
    pub(crate) fn new(
        profile: PrecisionProfile,
        values: CpuPrecisionSlice<'a>,
        metrics: &'a [MetricKernel],
        bins: u32,
        approximate: bool,
        slots: usize,
    ) -> Self {
        let with_ranks = metrics.contains(&MetricKernel::Spearman);
        let with_labels = !approximate && metrics.contains(&MetricKernel::MutualInfo);
        let rank_bytes = match profile {
            PrecisionProfile::Fp32 => size_of::<f32>(),
            PrecisionProfile::Mixed | PrecisionProfile::Fp64 => size_of::<f64>(),
        };
        let bytes_per_row = usize::from(with_labels) + if with_ranks { rank_bytes } else { 0 };
        Self {
            profile,
            values,
            metrics,
            bins,
            approximate,
            template: with_labels.then(|| select_adaptive_mi_bins(values.len(), bins)),
            with_ranks,
            reuse: fits_draw_order(values.len(), bytes_per_row, slots),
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
        let target = self.axis.get_or_init(|| {
            let axis = if let Some(template) = self.template {
                // Even when the first signal is constant and MI exits early,
                // prepare the joint order if Spearman requested it.
                ordered_axis(paired_target, template, self.with_ranks)
            } else {
                // Spearman alone, including alongside fixed-width MI.
                AdaptiveAxis {
                    template: 0,
                    labels: Vec::new(),
                    occupied: 0,
                    ranks: rank_axis(paired_target, &mut Vec::new()),
                }
            };
            R::store_axis(axis)
        });
        R::borrow_axis(target)
    }
}

#[cfg(test)]
mod tests;
