//! Development-only scoring of an already screened GPU family.
//! The complete and higher plans come from the same draw. A different
//! target or shortlist must pass through the ordinary state builder.
use super::*;

pub(super) fn try_update<T: HostSignificanceScalar>(
    state: &ContinuousRunState,
    complete: &PreparedContinuousExecution,
    metric_ids: &[u32],
    maxima: &mut [T],
) -> Result<bool, PyBoundaryError> {
    let Some(screened) = reusable_generated_screen(state, complete, metric_ids) else {
        return Ok(false);
    };
    // Retain the full ranked capacity checks. Native peak queries apply to
    // the launches we actually issue. The smaller launch may fit when an
    // incumbent combined launch would require additional allocation.
    for &metric in metric_ids {
        complete.ranked_result_capacity(extremum_rank(metric, true))?;
    }
    update_screened_maxima(&state.backend, screened, metric_ids, maxima)?;
    Ok(true)
}

pub(super) fn reusable_generated_screen<'a>(
    state: &'a ContinuousRunState,
    complete: &PreparedContinuousExecution,
    metric_ids: &[u32],
) -> Option<&'a ScreenedContinuousExecution> {
    let screened = state.screened.as_ref()?;
    let higher = screened.higher.plan();
    let full = complete.plan();
    let unary = &screened.unary_table;
    let eligible = matches!(
        &state.backend,
        CompiledContinuousBackend::Cuda { .. } | CompiledContinuousBackend::Rocm { .. }
    ) && [full, higher].iter().all(|p| {
        p.rank().top_k == 0 && !p.uses_generated_descriptors() && p.metric_ids() == metric_ids
    }) && higher.planned_row_count() != 0
        && unary.metric_count() == metric_ids.len()
        && (unary.row_count() as u64).checked_add(higher.planned_row_count())
            == Some(full.planned_row_count());
    eligible.then_some(screened)
}
