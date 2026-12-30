//! A temporal draw already owns its permuted target and freshly selected
//! descriptors. Only lane extrema survive this draw, never winning row IDs.
//! Taking the largest finite absolute correlation equals taking the larger
//! magnitude of the ranked high and low. Other metrics need only a high.
//! Both reductions retain negative infinity for an entirely invalid lane.

use gafime_cpu::kernels::precision::{
    score_precision_continuous_combo_into, PrecisionScoreScratch,
};
use gafime_types::GAFIME_LAUNCH_FLAG_MI_APPROX;
use rayon::prelude::*;

use super::{
    update_row_maxima, CpuPrecisionMatrix, CpuPrecisionSlice, HostSignificanceScalar, MetricKernel,
    OrchestratorError, PreparedContinuousExecution, GAFIME_BACKEND_CPU,
};

pub(super) fn reduce<T: HostSignificanceScalar + Send + Sync>(
    matrix: &CpuPrecisionMatrix,
    prepared: &PreparedContinuousExecution,
    metric_ids: &[u32],
    maxima: &mut [T],
    scores: impl for<'a> Fn(CpuPrecisionSlice<'a>) -> Option<&'a [T]> + Sync,
) -> Result<(), OrchestratorError> {
    let plan = prepared.plan();
    let protocol = plan.protocol();
    if plan.backend_kind() != GAFIME_BACKEND_CPU
        || matrix.profile() != prepared.precision()
        || matrix.rows() != protocol.n_samples
        || matrix.cols() != protocol.n_features
        || metric_ids != plan.metric_ids()
        || metric_ids.is_empty()
        || maxima.len() != metric_ids.len()
    {
        return Err(OrchestratorError::InvalidPlan(
            "temporal draw disagrees with the prepared Core plan",
        ));
    }
    let metrics = metric_ids
        .iter()
        .copied()
        .map(MetricKernel::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let approximate = plan.flags() & GAFIME_LAUNCH_FLAG_MI_APPROX != 0;
    // Preparation validated every arity, span, feature ID and MI template.
    // Borrow the existing descriptors and keep only scratch and a score-width
    // maximum per parallel fold, without a family-sized score or sort buffer.
    let descriptors = plan.combo_indices();
    for chunk in plan.chunks() {
        let arity = chunk.arity as usize;
        let start = chunk.descriptor_offset as usize;
        let combos = &descriptors[start..start + chunk.combo_count as usize * arity];
        // SAFETY: the immutable prepared plan owns the shape-hint array and
        // validated this index. Copy only its scalar before entering Rayon.
        let bins =
            unsafe { (*protocol.shape_hints.add(chunk.shape_hint_index as usize)).vendor_hint };
        let partial = combos
            .par_chunks_exact(arity)
            .try_fold(
                || {
                    (
                        PrecisionScoreScratch::new(matrix.profile()),
                        vec![T::NEG_INFINITY; metrics.len()],
                    )
                },
                |(mut scratch, mut best), combo| -> Result<_, OrchestratorError> {
                    let row = score_precision_continuous_combo_into(
                        matrix,
                        combo,
                        &metrics,
                        bins,
                        approximate,
                        &mut scratch,
                    )?;
                    let values = scores(row).filter(|v| v.len() == metrics.len()).ok_or(
                        OrchestratorError::InvalidPlan(
                            "temporal draw score lane or width mismatch",
                        ),
                    )?;
                    update_row_maxima(values, metric_ids, &mut best);
                    Ok((scratch, best))
                },
            )
            .map(|fold| fold.map(|(_, best)| best))
            .try_reduce_with(|mut left, right| {
                // Extremeness is idempotent, including the all-invalid -inf.
                update_row_maxima(&right, metric_ids, &mut left);
                Ok(left)
            })
            .ok_or(OrchestratorError::InvalidPlan("empty temporal draw chunk"))??;
        update_row_maxima(&partial, metric_ids, maxima);
    }
    Ok(())
}
