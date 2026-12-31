//! Profile-specialized Core continuous kernels.
//!
//! Dispatch happens once at the public entrypoint.  The hot loops below are
//! split by profile, so the fp32 lane contains no hidden f64 accumulator or
//! result conversion, while mixed deliberately widens only statistical work
//! after its f32 interaction vector has been materialized.

use core::cmp::Ordering;
use std::{borrow::Cow, sync::OnceLock};

use gafime_orchestrator::{
    plan::combos::{
        sanitize_mi_bins_for_backend, MI_SAMPLES_PER_JOINT_BIN, MI_TEMPLATE_BIN_LEVELS,
    },
    OrchestratorError, OrchestratorResult,
};
use gafime_types::{PrecisionProfile, GAFIME_BACKEND_CPU};

use super::MetricKernel;
use crate::diagnostics::{prefix_product_bound_f32, prefix_product_bound_f64};
use crate::precision::{
    AdaptiveAxis, AdaptiveTarget, CpuPrecisionMatrix, CpuPrecisionScalar, CpuPrecisionSlice,
    CpuPrecisionValues,
};

#[cfg(test)]
mod adaptive_order_tests;
#[cfg(test)]
mod adaptive_pairs;
mod draw;
pub(crate) use draw::{
    build_precision_interaction_f32_into, build_precision_interaction_f64_into, DrawOrder,
    DrawOrderBudget, PairOrders, PermutationTarget, UnaryOrders,
};
#[cfg(test)]
mod fixed_mi_preparation_probe;
mod fixed_mi_stripes;
#[cfg(test)]
mod mi_count_tests;
#[cfg(test)]
mod resident_mi;
#[cfg(test)]
mod spearman_tests;
#[cfg(test)]
mod streamed_mi_oracle;
#[cfg(test)]
mod unary_zero;

/// Reusable profile-typed materialization and result buffers for a worker.
///
/// A caller creates it for one profile and retains it through a candidate
/// batch.  This avoids allocation in the hot candidate loop and documents that
/// a task cannot switch precision mid-artifact.
#[derive(Debug)]
pub struct PrecisionScoreScratch {
    profile: PrecisionProfile,
    interaction_f32: Vec<f32>,
    interaction_f64: Vec<f64>,
    scores_f32: Vec<f32>,
    scores_f64: Vec<f64>,
    fixed_mi: FixedMiScratch,
}

#[derive(Debug, Default)]
struct FixedMiScratch {
    finite_f32_x: Vec<f32>,
    finite_f32_y: Vec<f32>,
    finite_f64_x: Vec<f64>,
    finite_f64_y: Vec<f64>,
    hist_x: Vec<u32>,
    hist_y: Vec<u32>,
    joint: Vec<u32>,
}

impl PrecisionScoreScratch {
    pub fn new(profile: PrecisionProfile) -> Self {
        Self {
            profile,
            interaction_f32: Vec::new(),
            interaction_f64: Vec::new(),
            scores_f32: Vec::new(),
            scores_f64: Vec::new(),
            fixed_mi: FixedMiScratch::default(),
        }
    }

    pub fn profile(&self) -> PrecisionProfile {
        self.profile
    }

    fn ensure_profile(&self, profile: PrecisionProfile) -> OrchestratorResult<()> {
        if self.profile != profile {
            return Err(OrchestratorError::InvalidPlan(
                "CPU precision scratch profile does not match its matrix profile",
            ));
        }
        Ok(())
    }
}

/// Score one continuous candidate in its profile's public result dtype.
pub fn score_precision_continuous_combo(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
) -> OrchestratorResult<CpuPrecisionValues> {
    let mut scratch = PrecisionScoreScratch::new(matrix.profile());
    match score_precision_continuous_combo_into(
        matrix,
        combo,
        metrics,
        mi_bins,
        mi_approximate,
        &mut scratch,
    )? {
        CpuPrecisionSlice::F32(values) => Ok(CpuPrecisionValues::F32(values.to_vec())),
        CpuPrecisionSlice::F64(values) => Ok(CpuPrecisionValues::F64(values.to_vec())),
    }
}

/// Materialize a unary or interaction signal in the profile's pointwise dtype.
/// Significance uses this once per shortlisted candidate and then only reruns
/// profile-specialized statistical reductions for each resample/permutation.
pub fn materialize_precision_combo(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
) -> OrchestratorResult<CpuPrecisionValues> {
    if combo.is_empty() {
        return Err(OrchestratorError::InvalidPlan("continuous combo is empty"));
    }
    if combo.iter().any(|&feature| feature >= matrix.cols()) {
        return Err(OrchestratorError::InvalidPlan(
            "continuous combo feature is out of bounds",
        ));
    }
    match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            if combo.len() == 1 {
                return matrix
                    .column_f32(combo[0] as usize)
                    .map(|values| CpuPrecisionValues::F32(values.to_vec()))
                    .ok_or(OrchestratorError::InvalidPlan(
                        "f32 precision matrix has non-f32 resident columns",
                    ));
            }
            let mut interaction = Vec::new();
            build_interaction_f32(matrix, combo, &mut interaction)?;
            Ok(CpuPrecisionValues::F32(interaction))
        }
        PrecisionProfile::Fp64 => {
            if combo.len() == 1 {
                return matrix
                    .column_f64(combo[0] as usize)
                    .map(|values| CpuPrecisionValues::F64(values.to_vec()))
                    .ok_or(OrchestratorError::InvalidPlan(
                        "fp64 precision matrix has non-f64 resident columns",
                    ));
            }
            let mut interaction = Vec::new();
            build_interaction_f64(matrix, combo, &mut interaction)?;
            Ok(CpuPrecisionValues::F64(interaction))
        }
    }
}

/// Shared by the ranked or unranked workers of one observed execution.
/// A rank-only order must not claim the matrix's adaptive MI slot. Bind
/// it to the matrix borrow so it cannot survive a target replacement.
pub(crate) struct ObservedScorer<'a> {
    matrix: &'a CpuPrecisionMatrix,
    metrics: &'a [MetricKernel],
    mi_approximate: bool,
    ranks: Option<OnceLock<AdaptiveTarget>>,
}

impl<'a> ObservedScorer<'a> {
    pub(crate) fn new(
        matrix: &'a CpuPrecisionMatrix,
        metrics: &'a [MetricKernel],
        mi_approximate: bool,
        multiple_candidates: bool,
    ) -> Self {
        let share = multiple_candidates
            && metrics.contains(&MetricKernel::Spearman)
            && (mi_approximate || !metrics.contains(&MetricKernel::MutualInfo))
            && fits_observed_ranks(matrix.profile(), matrix.rows());
        Self {
            matrix,
            metrics,
            mi_approximate,
            ranks: share.then(OnceLock::new),
        }
    }

    pub(crate) fn matrix(&self) -> &CpuPrecisionMatrix {
        self.matrix
    }

    /// Bind even a transformed signal to this execution's resident target.
    /// The separate arbitrary-slice API cannot see this order.
    pub(crate) fn score_signal<'x, 's>(
        &self,
        signal: impl Into<crate::recipes::ScoringSignal<'x>>,
        mi_bins: u32,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        let (signal, finite_signal) = signal.into().into_parts();
        let mi = MiInput {
            bins: mi_bins,
            approximate: self.mi_approximate,
            owner: Some(TargetOwner::Resident {
                matrix: self.matrix,
                ranks: self.ranks.as_ref(),
                finite_signal,
            }),
            unary_column: None,
        };
        score_signal_metrics_into(
            self.profile(),
            signal,
            self.matrix.target(),
            self.metrics,
            mi,
            scratch,
        )
    }

    pub(crate) fn metric_count(&self) -> OrchestratorResult<usize> {
        if self.metrics.is_empty() {
            return Err(OrchestratorError::InvalidPlan(
                "precision execution requires at least one metric",
            ));
        }
        Ok(self.metrics.len())
    }

    pub(crate) fn profile(&self) -> PrecisionProfile {
        self.matrix.profile()
    }

    pub(crate) fn score<'s>(
        &self,
        combo: &[u32],
        mi_bins: u32,
        scratch: &'s mut PrecisionScoreScratch,
    ) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
        score_combo_into(
            self.matrix,
            combo,
            self.metrics,
            mi_bins,
            self.mi_approximate,
            self.ranks.as_ref(),
            scratch,
        )
    }
}

/// Score one continuous candidate using caller-owned, profile-fixed scratch.
///
/// The returned slice borrows `scratch`, allowing an executor to write it into
/// a same-typed result table without an intermediate f32/f64 conversion.
pub fn score_precision_continuous_combo_into<'a>(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    scratch: &'a mut PrecisionScoreScratch,
) -> OrchestratorResult<CpuPrecisionSlice<'a>> {
    score_combo_into(
        matrix,
        combo,
        metrics,
        mi_bins,
        mi_approximate,
        None,
        scratch,
    )
}

fn score_combo_into<'a>(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    ranks: Option<&OnceLock<AdaptiveTarget>>,
    scratch: &'a mut PrecisionScoreScratch,
) -> OrchestratorResult<CpuPrecisionSlice<'a>> {
    if combo.is_empty() {
        return Err(OrchestratorError::InvalidPlan("continuous combo is empty"));
    }
    if combo.iter().any(|&feature| feature >= matrix.cols()) {
        return Err(OrchestratorError::InvalidPlan(
            "continuous combo feature is out of bounds",
        ));
    }
    scratch.ensure_profile(matrix.profile())?;

    // A normal bound also rules out both product shortcuts. Use this one
    // metadata pass in their place on dense adaptive requests. A zero
    // bound can be caused by underflow, so leave that decision unchanged.
    let finite_signal = combo.len() > 1
        && !mi_approximate
        && metrics.contains(&MetricKernel::MutualInfo)
        && !matrix.target_has_nonfinite()
        && normal_product_bound(matrix, combo);
    let skip = match combo {
        &[col] => skip_zero_unary(matrix, col as usize, metrics),
        _ => !finite_signal && product_shortcut(matrix, combo, metrics).is_some(),
    };
    if skip {
        return score_empty_pairs(matrix.profile(), metrics, mi_bins, mi_approximate, scratch);
    }
    let mi = MiInput {
        bins: mi_bins,
        approximate: mi_approximate,
        owner: Some(TargetOwner::Resident {
            matrix,
            ranks,
            finite_signal,
        }),
        unary_column: (combo.len() == 1).then_some(combo[0] as usize),
    };
    // Profile selection occurs once per candidate.  The individual calls only
    // contain the one permitted numeric type in their arithmetic loops.
    match matrix.profile() {
        PrecisionProfile::Fp32 => {
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "fp32 CPU matrix has non-f32 resident target",
            ))?;
            let PrecisionScoreScratch {
                interaction_f32,
                scores_f32,
                fixed_mi,
                ..
            } = scratch;
            let signal = if combo.len() == 1 {
                matrix
                    .column_f32(combo[0] as usize)
                    .ok_or(OrchestratorError::InvalidPlan(
                        "fp32 CPU matrix has non-f32 resident columns",
                    ))?
            } else {
                build_interaction_f32(matrix, combo, interaction_f32)?;
                interaction_f32
            };
            score_f32(signal, target, metrics, mi, scores_f32, fixed_mi);
            Ok(CpuPrecisionSlice::F32(scores_f32))
        }
        PrecisionProfile::Mixed => {
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "mixed CPU matrix has non-f32 resident target",
            ))?;
            let PrecisionScoreScratch {
                interaction_f32,
                scores_f64,
                fixed_mi,
                ..
            } = scratch;
            let signal = if combo.len() == 1 {
                matrix
                    .column_f32(combo[0] as usize)
                    .ok_or(OrchestratorError::InvalidPlan(
                        "mixed CPU matrix has non-f32 resident columns",
                    ))?
            } else {
                build_interaction_f32(matrix, combo, interaction_f32)?;
                interaction_f32
            };
            score_mixed(signal, target, metrics, mi, scores_f64, fixed_mi);
            Ok(CpuPrecisionSlice::F64(scores_f64))
        }
        PrecisionProfile::Fp64 => {
            let target = matrix.target_f64().ok_or(OrchestratorError::InvalidPlan(
                "fp64 CPU matrix has non-f64 resident target",
            ))?;
            let PrecisionScoreScratch {
                interaction_f64,
                scores_f64,
                fixed_mi,
                ..
            } = scratch;
            let signal = if combo.len() == 1 {
                matrix
                    .column_f64(combo[0] as usize)
                    .ok_or(OrchestratorError::InvalidPlan(
                        "fp64 CPU matrix has non-f64 resident columns",
                    ))?
            } else {
                build_interaction_f64(matrix, combo, interaction_f64)?;
                interaction_f64
            };
            score_f64(signal, target, metrics, mi, scores_f64, fixed_mi);
            Ok(CpuPrecisionSlice::F64(scores_f64))
        }
    }
}

/// Score a pre-materialized signal with the profile's statistical and public
/// result domain.  Significance, time-series, and decision-path callers use
/// this instead of routing through legacy f32 metric helpers.
pub fn score_precision_signal(
    profile: PrecisionProfile,
    signal: CpuPrecisionSlice<'_>,
    target: CpuPrecisionSlice<'_>,
    metric: MetricKernel,
    mi_bins: u32,
    mi_approximate: bool,
) -> OrchestratorResult<CpuPrecisionScalar> {
    let mut scratch = PrecisionScoreScratch::new(profile);
    match score_precision_signal_metrics_into(
        profile,
        signal,
        target,
        &[metric],
        mi_bins,
        mi_approximate,
        &mut scratch,
    )? {
        CpuPrecisionSlice::F32(values) => Ok(CpuPrecisionScalar::F32(values[0])),
        CpuPrecisionSlice::F64(values) => Ok(CpuPrecisionScalar::F64(values[0])),
    }
}

/// Score a pre-materialized signal for several metrics with worker-owned
/// scratch. This is the allocation-bounded counterpart used by parallel
/// significance phases; Pearson and R2 also share one covariance evaluation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_precision_signal_metrics_into<'a>(
    profile: PrecisionProfile,
    signal: CpuPrecisionSlice<'_>,
    target: CpuPrecisionSlice<'_>,
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    scratch: &'a mut PrecisionScoreScratch,
) -> OrchestratorResult<CpuPrecisionSlice<'a>> {
    let mi = MiInput {
        bins: mi_bins,
        approximate: mi_approximate,
        owner: None,
        unary_column: None,
    };
    score_signal_metrics_into(profile, signal, target, metrics, mi, scratch)
}

fn score_signal_metrics_into<'a>(
    profile: PrecisionProfile,
    signal: CpuPrecisionSlice<'_>,
    target: CpuPrecisionSlice<'_>,
    metrics: &[MetricKernel],
    mi: MiInput<'_, '_>,
    scratch: &'a mut PrecisionScoreScratch,
) -> OrchestratorResult<CpuPrecisionSlice<'a>> {
    scratch.ensure_profile(profile)?;
    let PrecisionScoreScratch {
        scores_f32,
        scores_f64,
        fixed_mi,
        ..
    } = scratch;
    match (profile, signal, target) {
        (PrecisionProfile::Fp32, CpuPrecisionSlice::F32(x), CpuPrecisionSlice::F32(y)) => {
            score_f32(x, y, metrics, mi, scores_f32, fixed_mi);
            Ok(CpuPrecisionSlice::F32(scores_f32))
        }
        (PrecisionProfile::Mixed, CpuPrecisionSlice::F32(x), CpuPrecisionSlice::F32(y)) => {
            score_mixed(x, y, metrics, mi, scores_f64, fixed_mi);
            Ok(CpuPrecisionSlice::F64(scores_f64))
        }
        (PrecisionProfile::Fp64, CpuPrecisionSlice::F64(x), CpuPrecisionSlice::F64(y)) => {
            score_f64(x, y, metrics, mi, scores_f64, fixed_mi);
            Ok(CpuPrecisionSlice::F64(scores_f64))
        }
        _ => Err(OrchestratorError::InvalidPlan(
            "CPU precision signal dtype does not match the requested profile",
        )),
    }
}

// Observed unaries read X without centering. Filtering against any target
// can remove finite X values but cannot introduce a second value. A single
// finite value proves a constant axis without identifying the paired rows.
fn skip_zero_unary(matrix: &CpuPrecisionMatrix, col: usize, metrics: &[MetricKernel]) -> bool {
    let Some(facts) = matrix.column_facts(col) else {
        return false;
    };
    let Some([lo, hi]) = facts.finite_range else {
        return true; // No finite X, even before pairing.
    };
    if lo != hi || !zero_unary_schedule(matrix.profile(), matrix.rows(), metrics) {
        return false;
    }
    // Both MI estimators normally request the target range even on a
    // constant complete column. A warm range affects projection reuse.
    // These lookups still reject an incomplete population on either axis.
    if metrics.contains(&MetricKernel::MutualInfo) {
        match matrix.profile() {
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                let _ = matrix.finite_unary_ranges_f32(col);
            }
            PrecisionProfile::Fp64 => {
                let _ = matrix.finite_unary_ranges_f64(col);
            }
        }
    }
    true
}

// A missing source or nonfinite stored mean cannot have a finite centered
// bound. Earlier overflow cannot be repaired by multiplying by a later
// small factor. An inconclusive bound says nothing about actual membership.
fn normal_product_bound(matrix: &CpuPrecisionMatrix, combo: &[u32]) -> bool {
    match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            prefix_product_bound_f32(matrix, combo).is_ok_and(f32::is_normal)
        }
        PrecisionProfile::Fp64 => prefix_product_bound_f64(matrix, combo).is_ok_and(f64::is_normal),
    }
}

// A nonfinite *stored* mean (including finite input sum overflow) makes
// every value-minus-mean nonfinite. No IEEE multiplication can turn that
// into a finite product, even with a zero factor. Validate every index so
// a bad suffix still takes the ordinary error path. Unaries are uncentered.
fn no_finite_product(matrix: &CpuPrecisionMatrix, combo: &[u32]) -> bool {
    if combo.len() < 2 {
        return false;
    }
    let invalid = match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            combo.iter().try_fold(false, |bad, &col| {
                Some(bad | !matrix.column_mean_f32(col as usize)?.is_finite())
            })
        }
        PrecisionProfile::Fp64 => combo.iter().try_fold(false, |bad, &col| {
            Some(bad | !matrix.column_mean_f64(col as usize)?.is_finite())
        }),
    };
    invalid.unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProductShortcut {
    Empty,
    ZeroOnFiniteRows,
}

// A zero proof concerns scores only. Never infer full membership, publish
// an order, materialize zeros or change which rows diagnostics count.
fn product_shortcut(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    metrics: &[MetricKernel],
) -> Option<ProductShortcut> {
    if combo.len() < 2 {
        return None;
    }
    // One metadata scan replaces the ordinary mean scan on dense inputs.
    // Transposed, projected and wide layouts all store max(abs(lo - mean),
    // abs(hi - mean)) in the product lane, including the narrowed mixed
    // mean. Any nonfinite input (even a wholly missing column) stores +inf.
    // A nonfinite stored mean therefore cannot have a normal bound. A
    // finite mean can still overflow on subtraction, so check it separately.
    let special = match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            combo.iter().try_fold(false, |seen, &col| {
                Some(
                    seen | !matrix
                        .column_centered_abs_max_f32(col as usize)?
                        .is_normal(),
                )
            })
        }
        PrecisionProfile::Fp64 => combo.iter().try_fold(false, |seen, &col| {
            Some(
                seen | !matrix
                    .column_centered_abs_max_f64(col as usize)?
                    .is_normal(),
            )
        }),
    }?;
    if !special {
        return None;
    }
    if no_finite_product(matrix, combo) {
        return Some(ProductShortcut::Empty);
    }
    if !zero_score_schedule(matrix.profile(), matrix.rows(), metrics) {
        return None;
    }

    // Subtraction is monotone in the stored input. Zero at both endpoints
    // proves zero everywhere. The difference between distinct finite values
    // is at least one subnormal unit. Never treat a tiny bound as zero.
    // Products remain in descriptor order: after a zero factor a row is
    // either signed zero or nonfinite (even if an earlier prefix overflowed).
    // After filtering against any target, every surviving X compares equal.
    let zero = match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => combo.iter().any(|&col| {
            matrix
                .column_centered_abs_max_f32(col as usize)
                .is_some_and(|v| v.to_bits() == 0)
        }),
        PrecisionProfile::Fp64 => combo.iter().any(|&col| {
            matrix
                .column_centered_abs_max_f64(col as usize)
                .is_some_and(|v| v.to_bits() == 0)
        }),
    };
    zero.then_some(ProductShortcut::ZeroOnFiniteRows)
}

// Leave the existing product and draw admission bound independent of
// observed unaries. Other proofs for those schedules rely on this limit.
fn zero_score_schedule(profile: PrecisionProfile, rows: u64, metrics: &[MetricKernel]) -> bool {
    rows <= 1 << 21 && constant_axis_metrics(profile, metrics)
}

fn zero_unary_schedule(profile: PrecisionProfile, rows: u64, metrics: &[MetricKernel]) -> bool {
    // Every sum of k identical finite f32 values (k <= 2^29) needs
    // at most 24 + 29 bits. Mixed Pearson widens before adding, so
    // grouping is immaterial and division recovers X exactly. Finite
    // f32 Y gives |mean| <= 2^128 and squared deviations sum <= 2^287.
    //
    // Tied X gives constant midranks. The binary64 reducer uses the
    // exact midrank mean or constant-axis fallback. In the fp32 fallback
    // Y ranks lie in [0, 2^29]. Their scalar sum is at most n*2^29 for
    // n <= 2^24 (that upper envelope is exact), and never exceeds 2^53:
    // at that point even +2^29 rounds back to even. Thus mean <= 2^29.
    // The same argument caps the sum of squares (each <= 2^58) at 2^82.
    rows <= 1 << 29 && constant_axis_metrics(profile, metrics)
}

fn constant_axis_metrics(profile: PrecisionProfile, metrics: &[MetricKernel]) -> bool {
    // Both MI estimators exit on constant X. Raw fp32/fp64 Pearson
    // can overflow on the other axis before checking for zero variance.
    metrics.iter().all(|metric| match metric {
        MetricKernel::Spearman | MetricKernel::MutualInfo => true,
        MetricKernel::Pearson | MetricKernel::R2 => profile == PrecisionProfile::Mixed,
    })
}

// Keep the ordinary typed empty-population scorer. Its results also
// match every metric admitted by the constant-on-finite-rows proof.
fn score_empty_pairs<'s>(
    profile: PrecisionProfile,
    metrics: &[MetricKernel],
    bins: u32,
    approximate: bool,
    scratch: &'s mut PrecisionScoreScratch,
) -> OrchestratorResult<CpuPrecisionSlice<'s>> {
    let empty = match profile {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => CpuPrecisionSlice::F32(&[]),
        PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&[]),
    };
    score_precision_signal_metrics_into(profile, empty, empty, metrics, bins, approximate, scratch)
}

fn build_interaction_f32(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    out: &mut Vec<f32>,
) -> OrchestratorResult<()> {
    out.clear();
    out.resize(matrix.rows() as usize, 1.0f32);
    for &feature in combo {
        let column = matrix
            .column_f32(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "f32 interaction requested from non-f32 CPU matrix",
            ))?;
        let mean =
            matrix
                .column_mean_f32(feature as usize)
                .ok_or(OrchestratorError::InvalidPlan(
                    "f32 interaction requested from non-f32 CPU matrix",
                ))?;
        for (product, &value) in out.iter_mut().zip(column) {
            *product *= value - mean;
        }
    }
    Ok(())
}

fn build_interaction_f64(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    out: &mut Vec<f64>,
) -> OrchestratorResult<()> {
    out.clear();
    out.resize(matrix.rows() as usize, 1.0f64);
    for &feature in combo {
        let column = matrix
            .column_f64(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "f64 interaction requested from non-f64 CPU matrix",
            ))?;
        let mean =
            matrix
                .column_mean_f64(feature as usize)
                .ok_or(OrchestratorError::InvalidPlan(
                    "f64 interaction requested from non-f64 CPU matrix",
                ))?;
        for (product, &value) in out.iter_mut().zip(column) {
            *product *= value - mean;
        }
    }
    Ok(())
}

// Only an unmodified resident column can reuse both ranges. Other
// observed signals can prove complete membership without claiming ranges.
// The short scoring borrow is independent of the draw's data and budget.
// Its OnceCell contains a lease and cannot shorten the data lifetime.
#[derive(Clone, Copy)]
enum TargetOwner<'a, 'data> {
    Resident {
        matrix: &'a CpuPrecisionMatrix,
        ranks: Option<&'a OnceLock<AdaptiveTarget>>,
        finite_signal: bool,
    },
    Draw(&'a PermutationTarget<'data>, Option<draw::SignalOrder>),
}

// A value-dependent request still forms the original typed signal. A
// previously published order proves that filtering these same rows would
// be the identity. Never initialize a slot to obtain this proof.
fn complete_draw_pair(owner: Option<TargetOwner<'_, '_>>, rows: usize) -> bool {
    matches!(owner, Some(TargetOwner::Draw(draw, Some(key)))
        if draw.published_pair(key, rows).is_some())
}

fn complete_adaptive_pair(owner: Option<TargetOwner<'_, '_>>, rows: usize) -> bool {
    match owner {
        Some(TargetOwner::Resident {
            matrix,
            finite_signal,
            ..
        }) => finite_signal && rows as u64 == matrix.rows() && !matrix.target_has_nonfinite(),
        _ => complete_draw_pair(owner, rows),
    }
}

#[derive(Clone, Copy)]
struct MiInput<'a, 'data> {
    bins: u32,
    approximate: bool,
    owner: Option<TargetOwner<'a, 'data>>,
    unary_column: Option<usize>,
}

impl<'a> MiInput<'a, '_> {
    fn unary(self) -> Option<(&'a CpuPrecisionMatrix, usize)> {
        match self.owner? {
            TargetOwner::Resident { matrix, .. } => Some((matrix, self.unary_column?)),
            TargetOwner::Draw(draw, _) => Some((draw.source()?, self.unary_column?)),
        }
    }
}

/// One schedule for all profiles. Force each shared calculation at its
/// first requested metric and retain only the scalar results for this row.
fn score_metrics<R: Reduction>(
    metrics: &[MetricKernel],
    approximate: bool,
    out: &mut Vec<R>,
    pearson: impl Fn() -> R,
    spearman: impl Fn() -> R,
    mut fixed_mi: impl FnMut() -> R,
    adaptive: impl Fn(bool) -> AdaptiveScores<R>,
) {
    out.clear();
    out.reserve(metrics.len());
    let share = !approximate
        && metrics.len() > 1
        && metrics.contains(&MetricKernel::Spearman)
        && metrics.contains(&MetricKernel::MutualInfo);
    let mut cached_pearson = None;
    let mut cached_adaptive = None;
    let mut cached_spearman = None;
    let mut ordered_scores = || *cached_adaptive.get_or_insert_with(|| adaptive(share));
    for &metric in metrics {
        let value = match metric {
            MetricKernel::Pearson => *cached_pearson.get_or_insert_with(&pearson),
            MetricKernel::R2 => R::r2(*cached_pearson.get_or_insert_with(&pearson)),
            MetricKernel::Spearman => *cached_spearman.get_or_insert_with(|| {
                if share {
                    ordered_scores().spearman.unwrap_or_else(&spearman)
                } else {
                    spearman()
                }
            }),
            MetricKernel::MutualInfo if approximate => fixed_mi(),
            MetricKernel::MutualInfo => ordered_scores().mi,
        };
        out.push(value);
    }
}

fn score_f32(
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    mi: MiInput<'_, '_>,
    out: &mut Vec<f32>,
    fixed_mi: &mut FixedMiScratch,
) {
    score_metrics(
        metrics,
        mi.approximate,
        out,
        || pearson_f32(signal, target),
        || standalone_spearman(signal, target, f32::is_finite, mi.owner, mi.unary_column),
        || mutual_info_fixed_f32_with_scratch(signal, target, mi.bins, fixed_mi, mi.unary()),
        |share| {
            adaptive_scores(
                signal,
                target,
                mi.bins,
                mi.unary()
                    .and_then(|(matrix, col)| matrix.finite_unary_ranges_f32(col)),
                finite_pairs_f32,
                share,
                mi.owner,
            )
        },
    )
}

fn score_mixed(
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    mi: MiInput<'_, '_>,
    out: &mut Vec<f64>,
    fixed_mi: &mut FixedMiScratch,
) {
    score_metrics(
        metrics,
        mi.approximate,
        out,
        || pearson_mixed(signal, target),
        || standalone_spearman(signal, target, f32::is_finite, mi.owner, mi.unary_column),
        || mutual_info_fixed_mixed_with_scratch(signal, target, mi.bins, fixed_mi, mi.unary()),
        |share| {
            adaptive_scores(
                signal,
                target,
                mi.bins,
                mi.unary()
                    .and_then(|(matrix, col)| matrix.finite_unary_ranges_f32(col)),
                finite_pairs_f32,
                share,
                mi.owner,
            )
        },
    )
}

fn score_f64(
    signal: &[f64],
    target: &[f64],
    metrics: &[MetricKernel],
    mi: MiInput<'_, '_>,
    out: &mut Vec<f64>,
    fixed_mi: &mut FixedMiScratch,
) {
    score_metrics(
        metrics,
        mi.approximate,
        out,
        || pearson_f64(signal, target),
        || standalone_spearman(signal, target, f64::is_finite, mi.owner, mi.unary_column),
        || mutual_info_fixed_f64_with_scratch(signal, target, mi.bins, fixed_mi, mi.unary()),
        |share| {
            adaptive_scores(
                signal,
                target,
                mi.bins,
                mi.unary()
                    .and_then(|(matrix, col)| matrix.finite_unary_ranges_f64(col)),
                finite_pairs_f64,
                share,
                mi.owner,
            )
        },
    )
}

fn finalize_r2_f32(correlation: f32) -> f32 {
    if correlation.is_finite() {
        (correlation * correlation).clamp(0.0, 1.0)
    } else {
        f32::NAN
    }
}

/// Full fp32 Pearson: sums, centering, normalization, and public result all
/// stay binary32. The dedicated SIMD routine is physically separate from the
/// historical stable reduction ladder and never widens an arithmetic lane.
pub fn pearson_f32(x: &[f32], y: &[f32]) -> f32 {
    crate::simd::pearson_corr_f32(x, y)
}

/// Mixed Pearson uses binary32 inputs and interactions, then widens exactly at
/// the reduction boundary and keeps the binary64 result public.
pub fn pearson_mixed(x: &[f32], y: &[f32]) -> f64 {
    let sums = crate::simd::pearson_sums(x, y);
    if sums.n == 0 {
        return 0.0;
    }
    crate::simd::finalize_correlation_f64(sums.sxx, sums.syy, sums.sxy)
}

/// Full fp64 Pearson with no f32 conversion on any numeric input, intermediate,
/// or result path. The Core SIMD dispatch loads and reduces f64 lanes directly.
pub fn pearson_f64(x: &[f64], y: &[f64]) -> f64 {
    crate::simd::pearson_corr_f64(x, y)
}

pub fn spearman_f32(x: &[f32], y: &[f32]) -> f32 {
    standalone_spearman(x, y, f32::is_finite, None, None)
}

pub fn spearman_mixed(x: &[f32], y: &[f32]) -> f64 {
    standalone_spearman(x, y, f32::is_finite, None, None)
}

pub fn spearman_f64(x: &[f64], y: &[f64]) -> f64 {
    standalone_spearman(x, y, f64::is_finite, None, None)
}

// Only callers bound to the matrix's own target may provide a resident owner.
// A fitted signal or interaction still needs its own finite check.
fn standalone_spearman<T: PartialOrd + Copy, R: Reduction>(
    x: &[T],
    y: &[T],
    finite: impl Fn(T) -> bool,
    owner: Option<TargetOwner<'_, '_>>,
    unary_column: Option<usize>,
) -> R {
    if x.len() != y.len() || x.is_empty() {
        return R::default();
    }
    let complete = match owner {
        Some(TargetOwner::Resident { matrix, .. }) => {
            !matrix.target_has_nonfinite()
                && match unary_column {
                    Some(col) => !matrix.column_has_nonfinite(col),
                    None => x.iter().copied().all(&finite),
                }
        }
        // The draw's unary binding requires the same finite column,
        // generation and a permutation of its complete finite target.
        Some(TargetOwner::Draw(..)) if unary_column.is_some() => true,
        _ if complete_draw_pair(owner, x.len()) => true,
        _ => x.iter().copied().all(&finite) && y.iter().copied().all(&finite),
    };
    let filtered;
    let (x, y, cached, share_ranks) = if complete {
        // Ranks are independent of the MI template. Never claim an empty
        // resident cache here. A draw already knows its full metric set.
        let axis = match owner {
            Some(TargetOwner::Resident { matrix, .. }) => {
                matrix.adaptive_target().get().and_then(R::borrow_axis)
            }
            Some(TargetOwner::Draw(draw, _)) => draw.axis(y),
            None => None,
        };
        let ranks = axis
            .map(|axis| axis.ranks.as_slice())
            .filter(|ranks| ranks.len() == y.len());
        (x, y, ranks, true)
    } else {
        filtered = collect_finite_pairs(x, y, finite);
        if filtered.0.is_empty() {
            return R::default();
        }
        (
            filtered.0.as_slice(),
            filtered.1.as_slice(),
            None,
            filtered.2 && filtered.1.len() > 1,
        )
    };
    if let (Some(y_ranks), Some(TargetOwner::Draw(draw, Some(key)))) = (cached, owner) {
        if let Some((_, _, x_ranks)) = draw.signal_axis::<_, R>(key, x) {
            return x_ranks.correlation(y_ranks);
        }
    }
    let mut order = Vec::with_capacity(x.len());
    let x_ranks = rank_axis::<_, R>(x, &mut order);
    // Sort X before joining another worker's initialization. The first
    // eligible worker reuses its index buffer to order Y. The forward
    // filter preserves every finite target value in the same order iff
    // X never rejects a finite Y. Equal lengths of two partial masks do
    // not suffice. The resident adaptive cache remains full-domain only.
    let cached = cached.or_else(|| match owner {
        Some(TargetOwner::Resident {
            ranks: Some(slot), ..
        }) if share_ranks => {
            let axis = slot.get_or_init(|| R::store_axis(ranks_only(y, &mut order)));
            Some(R::borrow_axis(axis)?.ranks.as_slice())
        }
        _ => None,
    });
    let y_ranks: Cow<'_, [R]> = match cached {
        Some(ranks) => Cow::Borrowed(ranks),
        None => Cow::Owned(rank_axis(y, &mut order)),
    };
    R::rank_correlation(&x_ranks, &y_ranks)
}

fn ranks_only<T: PartialOrd, R: RankValue>(
    values: &[T],
    order: &mut Vec<usize>,
) -> AdaptiveAxis<R> {
    AdaptiveAxis {
        template: 0,
        labels: Vec::new(),
        occupied: 0,
        ranks: rank_axis(values, order),
    }
}

fn rank_axis<T: PartialOrd, R: RankValue>(values: &[T], order: &mut Vec<usize>) -> Vec<R> {
    order.clear();
    order.extend(0..values.len());
    sort_finite_indices(values, order);
    let mut ranks = vec![R::default(); values.len()];
    let mut begin = 0usize;
    for block in order.chunk_by(|&a, &b| values[a] == values[b]) {
        let end = begin + block.len();
        let twice = begin as u64 + (end - 1) as u64;
        let rank = R::from_twice_rank(twice);
        for &row in block {
            ranks[row] = rank;
        }
        begin = end;
    }
    ranks
}

pub fn mutual_info_f32(x: &[f32], y: &[f32], max_bins: u32) -> f32 {
    adaptive_scores(x, y, max_bins, None, finite_pairs_f32, false, None).mi
}

pub fn mutual_info_mixed(x: &[f32], y: &[f32], max_bins: u32) -> f64 {
    adaptive_scores(x, y, max_bins, None, finite_pairs_f32, false, None).mi
}

pub fn mutual_info_f64(x: &[f64], y: &[f64], max_bins: u32) -> f64 {
    adaptive_scores(x, y, max_bins, None, finite_pairs_f64, false, None).mi
}

// A position is an integer in half-rank units until a precision route
// requests its numerical value. Compact positions never act as reducers.
pub(crate) trait RankValue: Copy + Default {
    fn from_twice_rank(position: u64) -> Self;
}

impl RankValue for f32 {
    fn from_twice_rank(position: u64) -> Self {
        position as f32 * 0.5
    }
}

impl RankValue for f64 {
    fn from_twice_rank(position: u64) -> Self {
        position as f64 * 0.5
    }
}

impl RankValue for u32 {
    fn from_twice_rank(position: u64) -> Self {
        u32::try_from(position).expect("bounded column order")
    }
}

/// Inputs must be complete zero-based midranks of exactly the same
/// paired population, in the same row order. Bootstrap draws rebuild
/// those ranks after resampling and paired filtering.
pub(crate) trait Midrank: RankValue {
    fn rank_correlation(x: &[Self], y: &[Self]) -> Self;
}

impl Midrank for f32 {
    fn rank_correlation(x: &[Self], y: &[Self]) -> Self {
        pearson_f32(x, y)
    }
}

impl Midrank for f64 {
    fn rank_correlation(x: &[Self], y: &[Self]) -> Self {
        crate::simd::midrank_corr_f64(x, y)
    }
}

/// Statistical work uses f64 for both mixed and fp64 inputs. In
/// particular, mixed converts the exact rank directly to f64 here.
trait Reduction: Midrank {
    fn store_axis(axis: AdaptiveAxis<Self>) -> AdaptiveTarget;
    fn borrow_axis(target: &AdaptiveTarget) -> Option<&AdaptiveAxis<Self>>;
    fn compact_correlation(_x: &[u32], _y: &[Self]) -> Option<Self> {
        None
    }
    fn r2(correlation: Self) -> Self;
    fn adaptive_mi<C: MiCount>(joint: &[C], rows: usize, cols: usize) -> Self;
}

impl Reduction for f32 {
    fn store_axis(axis: AdaptiveAxis<Self>) -> AdaptiveTarget {
        AdaptiveTarget::F32(axis)
    }

    fn borrow_axis(target: &AdaptiveTarget) -> Option<&AdaptiveAxis<Self>> {
        match target {
            AdaptiveTarget::F32(axis) => Some(axis),
            _ => None,
        }
    }

    fn r2(correlation: Self) -> Self {
        finalize_r2_f32(correlation)
    }

    fn adaptive_mi<C: MiCount>(joint: &[C], rows: usize, cols: usize) -> Self {
        corrected_mi_f32(joint, rows, cols, false)
    }
}

impl Reduction for f64 {
    fn store_axis(axis: AdaptiveAxis<Self>) -> AdaptiveTarget {
        AdaptiveTarget::F64(axis)
    }

    fn borrow_axis(target: &AdaptiveTarget) -> Option<&AdaptiveAxis<Self>> {
        match target {
            AdaptiveTarget::F64(axis) => Some(axis),
            _ => None,
        }
    }

    fn compact_correlation(x: &[u32], y: &[Self]) -> Option<Self> {
        crate::simd::compact_midrank_corr_f64(x, y)
    }

    fn r2(correlation: Self) -> Self {
        crate::simd::finalize_r2_f64(correlation)
    }

    fn adaptive_mi<C: MiCount>(joint: &[C], rows: usize, cols: usize) -> Self {
        corrected_mi_f64(joint, rows, cols, false)
    }
}

#[derive(Clone, Copy, Default)]
struct AdaptiveScores<R> {
    mi: R,
    spearman: Option<R>,
}

// Bound the retained vector payload per resident matrix. The same limit
// bounds the temporary observed order or one simultaneous maxT draw batch.
// Larger populations keep the ordinary per-candidate temporaries.
const MAX_TARGET_ORDER_BYTES: usize = 16 * 1024 * 1024;

fn rank_bytes(profile: PrecisionProfile) -> usize {
    match profile {
        PrecisionProfile::Fp32 => size_of::<f32>(),
        PrecisionProfile::Mixed | PrecisionProfile::Fp64 => size_of::<f64>(),
    }
}

fn fits_observed_ranks(profile: PrecisionProfile, rows: u64) -> bool {
    rows > 1 && rows <= (MAX_TARGET_ORDER_BYTES / rank_bytes(profile)) as u64
}

fn fits_target_order<R: Reduction>(rows: usize, with_spearman: bool) -> bool {
    let bytes = size_of::<u8>() + if with_spearman { size_of::<R>() } else { 0 };
    rows <= MAX_TARGET_ORDER_BYTES / bytes
}

fn ordered_axis<T: PartialOrd, R: RankValue>(
    values: &[T],
    template: u32,
    with_spearman: bool,
) -> AdaptiveAxis<R> {
    let ((labels, occupied), ranks) = if with_spearman {
        ranked_bins(values, template)
    } else {
        (adaptive_bin_indices(values, template), Vec::new())
    };
    AdaptiveAxis {
        template,
        labels,
        occupied,
        ranks,
    }
}

fn resident_target_order<'a, T: PartialOrd, R: Reduction>(
    matrix: &'a CpuPrecisionMatrix,
    paired_target: &[T],
    template: u32,
    with_spearman: bool,
) -> Option<&'a AdaptiveAxis<R>> {
    // Pair filtering preserves row order. Even one excluded row can change
    // the target ranks and labels, including for an overflowed interaction.
    if paired_target.len() as u64 != matrix.rows()
        || matrix.target_has_nonfinite()
        || !fits_target_order::<R>(paired_target.len(), with_spearman)
    {
        return None;
    }
    // Publish only the vectors this candidate needs. The initializer is a
    // serial finite-data sort with no callbacks into scoring or Rayon. A
    // panic leaves OnceLock uninitialized, so the next worker can retry.
    let target = matrix
        .adaptive_target()
        .get_or_init(|| R::store_axis(ordered_axis(paired_target, template, with_spearman)));
    let axis = R::borrow_axis(target)?;
    // Never evict a live order or grow a map for other templates. An MI-only
    // first request has no ranks, so a later joint request orders locally.
    (axis.template == template && (!with_spearman || !axis.ranks.is_empty())).then_some(axis)
}

type AxisParts<'a, R> = (Cow<'a, [u8]>, usize, Cow<'a, [R]>);

// Only a retained complete feature can be compact. Target ranks always
// keep their reduction type through the shuffle and the final dot product.
enum ColumnRanks<'a, R: Reduction> {
    Native(Cow<'a, [R]>),
    Twice(&'a [u32]),
}

impl<R: Reduction> ColumnRanks<'_, R> {
    fn correlation(&self, target: &[R]) -> R {
        match self {
            Self::Native(x) => R::rank_correlation(x, target),
            Self::Twice(codes) => R::compact_correlation(codes, target).unwrap_or_else(|| {
                // Outside the exact domain, keep the existing reduction order.
                let x: Vec<_> = codes
                    .iter()
                    .map(|&r| R::from_twice_rank(u64::from(r)))
                    .collect();
                R::rank_correlation(&x, target)
            }),
        }
    }
}

type ColumnParts<'a, R> = (Cow<'a, [u8]>, usize, ColumnRanks<'a, R>);

fn axis_parts<'a, T: PartialOrd, R: Reduction>(
    values: &[T],
    bins: u32,
    with_spearman: bool,
    cached: Option<&'a AdaptiveAxis<R>>,
) -> AxisParts<'a, R> {
    if let Some(axis) = cached.filter(|axis| {
        axis.template == bins
            && axis.labels.len() == values.len()
            && (!with_spearman || axis.ranks.len() == values.len())
    }) {
        (
            Cow::Borrowed(axis.labels.as_slice()),
            axis.occupied,
            Cow::Borrowed(axis.ranks.as_slice()),
        )
    } else {
        let axis = ordered_axis::<_, R>(values, bins, with_spearman);
        (
            Cow::Owned(axis.labels),
            axis.occupied,
            Cow::Owned(axis.ranks),
        )
    }
}

/// Resident ranges certify that the finite-pair population is the whole
/// column and target. They can prove constancy but never define adaptive
/// bin edges. Preserve the existing tie handling and precision-specific
/// correction for both borrowed and filtered data.
fn adaptive_scores<T: PartialOrd + Copy, R: Reduction>(
    x: &[T],
    y: &[T],
    max_bins: u32,
    ranges: Option<[(T, T); 2]>,
    finite_pairs: impl FnOnce(&[T], &[T]) -> (Vec<T>, Vec<T>),
    with_spearman: bool,
    owner: Option<TargetOwner<'_, '_>>,
) -> AdaptiveScores<R> {
    // When MI exits before ordering, leave Spearman to its usual scorer.
    // Even a constant population must keep the profile's rank reduction.
    let filtered;
    let (x, y) = if let Some([(lo_x, hi_x), (lo_y, hi_y)]) = ranges {
        if x.len() <= 1 || lo_x == hi_x || lo_y == hi_y {
            return AdaptiveScores::default();
        }
        (x, y)
    } else {
        let (x, y) = if x.len() == y.len() && complete_adaptive_pair(owner, x.len()) {
            (x, y)
        } else {
            filtered = finite_pairs(x, y);
            (filtered.0.as_slice(), filtered.1.as_slice())
        };
        if x.len() <= 1 || x.iter().all(|&v| v == x[0]) || y.iter().all(|&v| v == y[0]) {
            return AdaptiveScores::default();
        }
        (x, y)
    };
    let bins = select_adaptive_mi_bins(x.len(), max_bins);
    let mut scores = AdaptiveScores::default();
    let cached_x = match owner {
        Some(TargetOwner::Draw(draw, Some(key))) => draw.signal_axis::<_, R>(key, x),
        _ => None,
    };
    let (x_bins, x_count, x_ranks) = cached_x.unwrap_or_else(|| {
        let (labels, occupied, ranks) = axis_parts(x, bins, with_spearman, None);
        (labels, occupied, ColumnRanks::Native(ranks))
    });
    let cached = match owner {
        Some(TargetOwner::Resident { matrix, .. }) => {
            resident_target_order::<_, R>(matrix, y, bins, with_spearman)
        }
        Some(TargetOwner::Draw(draw, _)) => draw.axis::<_, R>(y),
        None => None,
    };
    let (y_bins, y_count, y_ranks) = axis_parts(y, bins, with_spearman, cached);
    if with_spearman {
        scores.spearman = Some(x_ranks.correlation(&y_ranks));
    }
    drop(x_ranks);
    drop(y_ranks);
    scores.mi = ordered_mi(&x_bins, &y_bins, x_count, y_count);
    scores
}

fn ordered_mi<R: Reduction>(x_bins: &[u8], y_bins: &[u8], x_count: usize, y_count: usize) -> R {
    if x_count < 2 || y_count < 2 {
        return R::default();
    }
    // Labels already use the complete paired population. Only their
    // counters need widening, including for two balanced, low-cardinality axes.
    if wide_counts(x_bins.len()) {
        adaptive_from_labels::<u64, R>(x_bins, y_bins, x_count, y_count)
    } else {
        adaptive_from_labels::<u32, R>(x_bins, y_bins, x_count, y_count)
    }
}

fn adaptive_from_labels<C: MiCount, R: Reduction>(
    x: &[u8],
    y: &[u8],
    x_count: usize,
    y_count: usize,
) -> R {
    let mut joint = vec![C::ZERO; x_count * y_count];
    for (&x_bin, &y_bin) in x.iter().zip(y) {
        joint[usize::from(x_bin) * y_count + usize::from(y_bin)] += C::ONE;
    }
    R::adaptive_mi(&joint, x_count, y_count)
}

pub(super) fn wide_counts(rows: usize) -> bool {
    rows > u32::MAX as usize
}

pub fn mutual_info_fixed_f32(x: &[f32], y: &[f32], bins: u32) -> f32 {
    let mut scratch = FixedMiScratch::default();
    mutual_info_fixed_f32_with_scratch(x, y, bins, &mut scratch, None)
}

fn mutual_info_fixed_f32_with_scratch(
    x: &[f32],
    y: &[f32],
    bins: u32,
    scratch: &mut FixedMiScratch,
    unary: Option<(&CpuPrecisionMatrix, usize)>,
) -> f32 {
    let bins = sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, bins) as usize;
    let ranges = unary.and_then(|(matrix, col)| matrix.finite_unary_ranges_f32(col));
    if wide_counts(x.len()) {
        return fixed_mi_stripes::wide_f32(x, y, bins, scratch, ranges, u32::MAX)
            .map_or(0.0, |joint| corrected_mi_f32(&joint, bins, bins, true));
    }
    if !fill_fixed_histogram_f32(
        x,
        y,
        bins,
        scratch,
        fixed_mi_stripes::for_rows(x.len()),
        ranges,
    ) {
        return 0.0;
    }
    if fixed_mi_stripes::dense_unary_f32(x.len(), bins, ranges.is_some()) {
        return corrected_mi_f32_with_marginals_and_total(
            &scratch.joint,
            &scratch.hist_x,
            &scratch.hist_y,
            scratch.hist_x.iter().sum(),
            true,
        );
    }
    corrected_mi_f32_with_marginals(&scratch.joint, &scratch.hist_x, &scratch.hist_y, true)
}

fn fill_fixed_histogram_f32(
    x: &[f32],
    y: &[f32],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: Option<usize>,
    ranges: Option<[(f32, f32); 2]>,
) -> bool {
    // A known complete population also needs no pair copies below the
    // stripe threshold. Use a single stripe over the original slices.
    if let Some(stripe_rows) = stripe_rows.or_else(|| ranges.map(|_| x.len())) {
        return fixed_mi_stripes::fill_f32(x, y, bins, scratch, stripe_rows, ranges);
    }
    let FixedMiScratch {
        finite_f32_x,
        finite_f32_y,
        hist_x,
        hist_y,
        joint,
        ..
    } = scratch;
    let [(min_x, max_x), (min_y, max_y)] = fixed_pair_ranges_f32(x, y, finite_f32_x, finite_f32_y);
    if finite_f32_x.len() <= 1 || max_x <= min_x || max_y <= min_y {
        return false;
    }
    // Mixed uses the same pointwise bounds and bin placement as fp32.
    let inv_x = bins as f32 / (max_x - min_x);
    let inv_y = bins as f32 / (max_y - min_y);
    resize_fixed_histograms(hist_x, hist_y, joint, bins);
    crate::simd::fixed_bin_histogram2d(
        finite_f32_x,
        finite_f32_y,
        min_x,
        inv_x,
        min_y,
        inv_y,
        bins as u32,
        hist_x,
        hist_y,
        joint,
    );
    true
}

pub fn mutual_info_fixed_mixed(x: &[f32], y: &[f32], bins: u32) -> f64 {
    let mut scratch = FixedMiScratch::default();
    mutual_info_fixed_mixed_with_scratch(x, y, bins, &mut scratch, None)
}

fn mutual_info_fixed_mixed_with_scratch(
    x: &[f32],
    y: &[f32],
    bins: u32,
    scratch: &mut FixedMiScratch,
    unary: Option<(&CpuPrecisionMatrix, usize)>,
) -> f64 {
    let bins = sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, bins) as usize;
    let ranges = unary.and_then(|(matrix, col)| matrix.finite_unary_ranges_f32(col));
    if wide_counts(x.len()) {
        return fixed_mi_stripes::wide_f32(x, y, bins, scratch, ranges, u32::MAX)
            .map_or(0.0, |joint| corrected_mi_f64(&joint, bins, bins, true));
    }
    if !fill_fixed_histogram_f32(
        x,
        y,
        bins,
        scratch,
        fixed_mi_stripes::for_rows(x.len()),
        ranges,
    ) {
        return 0.0;
    }
    if fixed_mi_stripes::dense_unary_f32(x.len(), bins, ranges.is_some()) {
        return corrected_mi_f64_with_marginals_and_total(
            &scratch.joint,
            &scratch.hist_x,
            &scratch.hist_y,
            scratch.hist_x.iter().sum(),
            true,
        );
    }
    corrected_mi_f64_with_marginals(&scratch.joint, &scratch.hist_x, &scratch.hist_y, true)
}

pub fn mutual_info_fixed_f64(x: &[f64], y: &[f64], bins: u32) -> f64 {
    let mut scratch = FixedMiScratch::default();
    mutual_info_fixed_f64_with_scratch(x, y, bins, &mut scratch, None)
}

fn mutual_info_fixed_f64_with_scratch(
    x: &[f64],
    y: &[f64],
    bins: u32,
    scratch: &mut FixedMiScratch,
    unary: Option<(&CpuPrecisionMatrix, usize)>,
) -> f64 {
    let bins = sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, bins) as usize;
    if wide_counts(x.len()) {
        let ranges = unary.and_then(|(matrix, col)| matrix.finite_unary_ranges_f64(col));
        return fixed_mi_stripes::wide_f64(x, y, bins, scratch, ranges, u32::MAX)
            .map_or(0.0, |joint| corrected_mi_f64(&joint, bins, bins, true));
    }
    if !fill_fixed_histogram_f64(
        x,
        y,
        bins,
        scratch,
        fixed_mi_stripes::for_rows(x.len()),
        unary,
    ) {
        return 0.0;
    }
    corrected_mi_f64_with_marginals(&scratch.joint, &scratch.hist_x, &scratch.hist_y, true)
}

fn fill_fixed_histogram_f64(
    x: &[f64],
    y: &[f64],
    bins: usize,
    scratch: &mut FixedMiScratch,
    stripe_rows: Option<usize>,
    unary: Option<(&CpuPrecisionMatrix, usize)>,
) -> bool {
    let ranges = unary.and_then(|(matrix, col)| matrix.finite_unary_ranges_f64(col));
    if let Some(stripe_rows) = stripe_rows.or_else(|| ranges.map(|_| x.len())) {
        return fixed_mi_stripes::fill_f64(x, y, bins, scratch, stripe_rows, ranges);
    }
    let FixedMiScratch {
        finite_f64_x,
        finite_f64_y,
        hist_x,
        hist_y,
        joint,
        ..
    } = scratch;
    let [(min_x, max_x), (min_y, max_y)] = fixed_pair_ranges_f64(x, y, finite_f64_x, finite_f64_y);
    if finite_f64_x.len() <= 1 || max_x <= min_x || max_y <= min_y {
        return false;
    }
    let inv_x = bins as f64 / (max_x - min_x);
    let inv_y = bins as f64 / (max_y - min_y);
    resize_fixed_histograms(hist_x, hist_y, joint, bins);
    clear_fixed_histograms(hist_x, hist_y, joint);
    for (&x_value, &y_value) in finite_f64_x.iter().zip(finite_f64_y.iter()) {
        let x_bin = fixed_bin_f64((x_value - min_x) * inv_x, bins) as usize;
        let y_bin = fixed_bin_f64((y_value - min_y) * inv_y, bins) as usize;
        hist_x[x_bin] += 1;
        hist_y[y_bin] += 1;
        joint[x_bin * bins + y_bin] += 1;
    }
    true
}

fn resize_fixed_histograms(
    hist_x: &mut Vec<u32>,
    hist_y: &mut Vec<u32>,
    joint: &mut Vec<u32>,
    bins: usize,
) {
    hist_x.resize(bins, 0);
    hist_y.resize(bins, 0);
    joint.resize(
        bins.checked_mul(bins)
            .expect("sanitized fixed-bin histogram dimensions fit usize"),
        0,
    );
}

fn clear_fixed_histograms(hist_x: &mut [u32], hist_y: &mut [u32], joint: &mut [u32]) {
    hist_x.fill(0);
    hist_y.fill(0);
    joint.fill(0);
}

// Preserve source order and prove coverage during the existing gather.
// Dropping a nonfinite X matters only where Y itself is finite. No extra
// traversal, indices or validity bitmap are needed for this proof.
fn collect_finite_pairs<T: Copy>(
    x: &[T],
    y: &[T],
    finite: impl Fn(T) -> bool,
) -> (Vec<T>, Vec<T>, bool) {
    let mut out_x = Vec::new();
    let mut out_y = Vec::new();
    let covers = finite_pairs_into(x, y, &mut out_x, &mut out_y, finite, |_, _| {});
    (out_x, out_y, covers)
}

#[inline]
fn finite_pairs_into<T: Copy>(
    x: &[T],
    y: &[T],
    out_x: &mut Vec<T>,
    out_y: &mut Vec<T>,
    finite: impl Fn(T) -> bool,
    mut observe: impl FnMut(T, T),
) -> bool {
    out_x.clear();
    out_y.clear();
    if x.len() != y.len() {
        return false;
    }
    out_x.reserve(x.len());
    out_y.reserve(y.len());
    let mut covers = true;
    for (&a, &b) in x.iter().zip(y) {
        let finite_y = finite(b);
        if finite(a) && finite_y {
            out_x.push(a);
            out_y.push(b);
            observe(a, b);
        } else if finite_y {
            covers = false;
        }
    }
    covers
}

fn finite_pairs_f32(x: &[f32], y: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (left, right, _) = collect_finite_pairs(x, y, f32::is_finite);
    (left, right)
}

fn finite_pairs_f32_into(
    x: &[f32],
    y: &[f32],
    out_x: &mut Vec<f32>,
    out_y: &mut Vec<f32>,
    observe: impl FnMut(f32, f32),
) {
    finite_pairs_into(x, y, out_x, out_y, f32::is_finite, observe);
}

fn fixed_pair_ranges_f32(
    x: &[f32],
    y: &[f32],
    out_x: &mut Vec<f32>,
    out_y: &mut Vec<f32>,
) -> [(f32, f32); 2] {
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    finite_pairs_f32_into(x, y, out_x, out_y, |a, b| {
        min_x = min_x.min(a);
        max_x = max_x.max(a);
        min_y = min_y.min(b);
        max_y = max_y.max(b);
    });
    [(min_x, max_x), (min_y, max_y)]
}

fn finite_pairs_f64(x: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (left, right, _) = collect_finite_pairs(x, y, f64::is_finite);
    (left, right)
}

fn finite_pairs_f64_into(
    x: &[f64],
    y: &[f64],
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
    observe: impl FnMut(f64, f64),
) {
    finite_pairs_into(x, y, out_x, out_y, f64::is_finite, observe);
}

fn fixed_pair_ranges_f64(
    x: &[f64],
    y: &[f64],
    out_x: &mut Vec<f64>,
    out_y: &mut Vec<f64>,
) -> [(f64, f64); 2] {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    finite_pairs_f64_into(x, y, out_x, out_y, |a, b| {
        min_x = min_x.min(a);
        max_x = max_x.max(a);
        min_y = min_y.min(b);
        max_y = max_y.max(b);
    });
    [(min_x, max_x), (min_y, max_y)]
}

// Both users first filter nonfinite pairs. Every tied row gets the same
// rank or label, including both zero signs. No row-index tie-break is needed.
fn sort_finite_indices<T: PartialOrd>(values: &[T], order: &mut [usize]) {
    order.sort_unstable_by(|&left, &right| {
        values[left]
            .partial_cmp(&values[right])
            .unwrap_or(Ordering::Equal)
    });
}

// Retain the original stable two-pass ranking as an independent test oracle.
#[cfg(test)]
fn rank_positions_twice<T: PartialOrd + PartialEq>(values: &[T]) -> Vec<u64> {
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| {
        values[left]
            .partial_cmp(&values[right])
            .unwrap_or(Ordering::Equal)
            .then(left.cmp(&right))
    });
    let mut positions = vec![0u64; values.len()];
    let mut begin = 0usize;
    while begin < order.len() {
        let mut end = begin + 1;
        while end < order.len() && values[order[end]] == values[order[begin]] {
            end += 1;
        }
        let rank_twice = begin as u64 + (end - 1) as u64;
        for &row in &order[begin..end] {
            positions[row] = rank_twice;
        }
        begin = end;
    }
    positions
}

fn select_adaptive_mi_bins(n_samples: usize, max_bins: u32) -> u32 {
    let max_bins = sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, max_bins);
    let mut best = 2u32;
    for &level in MI_TEMPLATE_BIN_LEVELS {
        if level > max_bins {
            break;
        }
        let required =
            (MI_SAMPLES_PER_JOINT_BIN as usize).saturating_mul(level.saturating_pow(2) as usize);
        if n_samples >= required {
            best = level;
        }
    }
    best
}

// Only the bin labels are narrow. Row offsets and histogram counts retain
// their original widths, including when a caller supplies a larger ceiling.
const MAX_ADAPTIVE_BINS: u32 = MI_TEMPLATE_BIN_LEVELS[MI_TEMPLATE_BIN_LEVELS.len() - 1];
const _: () = assert!(MAX_ADAPTIVE_BINS <= u8::MAX as u32);

fn adaptive_bin_indices<T: PartialOrd>(values: &[T], max_bins: u32) -> (Vec<u8>, usize) {
    assign_adaptive_bins(values, max_bins, |_, _| {})
}

fn ranked_bins<T: PartialOrd, R: RankValue>(
    values: &[T],
    max_bins: u32,
) -> ((Vec<u8>, usize), Vec<R>) {
    let mut ranks = vec![R::default(); values.len()];
    let bins = assign_adaptive_bins(values, max_bins, |block, twice| {
        let rank = R::from_twice_rank(twice);
        for &row in block {
            ranks[row] = rank;
        }
    });
    (bins, ranks)
}

fn assign_adaptive_bins<T: PartialOrd>(
    values: &[T],
    max_bins: u32,
    mut record_rank: impl FnMut(&[usize], u64),
) -> (Vec<u8>, usize) {
    let n = values.len();
    let max_bins = max_bins.clamp(2, MAX_ADAPTIVE_BINS) as usize;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut order = (0..n).collect::<Vec<_>>();
    sort_finite_indices(values, &mut order);
    let blocks = || order.chunk_by(|&a, &b| values[a] == values[b]);
    let mut out = vec![0u8; n];
    // Stop counting as soon as exact labels no longer fit. Reuse the same
    // order for either exact labels or compacted mid-rank quantiles.
    let distinct = blocks().take(max_bins + 1).count();
    let mut block_start = 0usize;
    if distinct <= max_bins {
        for (label, block) in blocks().enumerate() {
            let block_end = block_start + block.len();
            record_rank(block, block_start as u64 + (block_end - 1) as u64);
            for &row in block {
                out[row] = label as u8;
            }
            block_start = block_end;
        }
        return (out, distinct);
    }

    let bins = max_bins.min(n);
    let mut previous_raw_bin = None;
    let mut compact_bin = 0u8;
    for block in blocks() {
        let block_end = block_start + block.len();
        let midpoint_twice = block_start as u128 + (block_end - 1) as u128;
        // A row-index slice fits in isize bytes, so twice a position fits
        // in u64. Compute MI from the integer midpoint before rank rounding.
        let raw_bin = midpoint_bin(midpoint_twice, bins, n);
        record_rank(block, midpoint_twice as u64);
        if previous_raw_bin.is_some_and(|previous| previous != raw_bin) {
            compact_bin += 1;
        }
        previous_raw_bin = Some(raw_bin);
        for &row in block {
            out[row] = compact_bin;
        }
        block_start = block_end;
    }
    (out, usize::from(compact_bin) + 1)
}

fn midpoint_bin(midpoint_twice: u128, bins: usize, rows: usize) -> usize {
    ((midpoint_twice * bins as u128) / (2 * rows as u128)) as usize
}

// All counts are nonnegative partitions of the same paired population.
// The dispatcher bounds that population by the counter width. Cast each
// integer directly to the reduction type, avoiding double rounding in FP32.
trait MiCount: Copy + Eq + core::ops::AddAssign {
    const ZERO: Self;
    const ONE: Self;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
}

impl MiCount for u32 {
    const ZERO: Self = 0;
    const ONE: Self = 1;

    fn to_f32(self) -> f32 {
        self as f32
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl MiCount for u64 {
    const ZERO: Self = 0;
    const ONE: Self = 1;

    fn to_f32(self) -> f32 {
        self as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }
}

fn mi_marginals<C: MiCount>(
    joint: &[C],
    row_count: usize,
    col_count: usize,
) -> (Vec<C>, Vec<C>, C) {
    let mut rows = vec![C::ZERO; row_count];
    let mut cols = vec![C::ZERO; col_count];
    let mut total = C::ZERO;
    for row in 0..row_count {
        for col in 0..col_count {
            let count = joint[row * col_count + col];
            rows[row] += count;
            cols[col] += count;
            total += count;
        }
    }
    (rows, cols, total)
}

fn corrected_mi_f32<C: MiCount>(
    joint: &[C],
    row_count: usize,
    col_count: usize,
    normalize: bool,
) -> f32 {
    if row_count == 0 || col_count == 0 || joint.is_empty() {
        return 0.0;
    }
    let (rows, cols, total) = mi_marginals(joint, row_count, col_count);
    corrected_mi_f32_with_marginals_and_total(joint, &rows, &cols, total, normalize)
}

fn corrected_mi_f32_with_marginals(
    joint: &[u32],
    rows: &[u32],
    cols: &[u32],
    normalize: bool,
) -> f32 {
    let Some(required) = rows.len().checked_mul(cols.len()) else {
        return 0.0;
    };
    if rows.is_empty() || cols.is_empty() || joint.len() < required {
        return 0.0;
    }
    let mut total = 0u32;
    for row in 0..rows.len() {
        for col in 0..cols.len() {
            total += joint[row * cols.len() + col];
        }
    }
    corrected_mi_f32_with_marginals_and_total(joint, rows, cols, total, normalize)
}

fn corrected_mi_f32_with_marginals_and_total<C: MiCount>(
    joint: &[C],
    rows: &[C],
    cols: &[C],
    total: C,
    normalize: bool,
) -> f32 {
    if total == C::ZERO {
        return 0.0;
    }
    let nonzero_rows = rows.iter().filter(|&&count| count != C::ZERO).count() as u32;
    let nonzero_cols = cols.iter().filter(|&&count| count != C::ZERO).count() as u32;
    if nonzero_rows < 2 || nonzero_cols < 2 {
        return 0.0;
    }
    let total_f = total.to_f32();
    let mut mi = 0.0f32;
    for row in 0..rows.len() {
        for col in 0..cols.len() {
            let count = joint[row * cols.len() + col];
            if count == C::ZERO {
                continue;
            }
            let pxy = count.to_f32() / total_f;
            let px = rows[row].to_f32() / total_f;
            let py = cols[col].to_f32() / total_f;
            mi += pxy * (pxy / (px * py)).ln();
        }
    }
    let correction = ((nonzero_rows - 1) as f32 * (nonzero_cols - 1) as f32) / (2.0 * total_f);
    let corrected = (mi - correction).max(0.0);
    if !normalize {
        return corrected;
    }
    let normalizer = (nonzero_rows.min(nonzero_cols) as f32).ln();
    if normalizer > 0.0 {
        corrected / normalizer
    } else {
        0.0
    }
}

fn corrected_mi_f64<C: MiCount>(
    joint: &[C],
    row_count: usize,
    col_count: usize,
    normalize: bool,
) -> f64 {
    if row_count == 0 || col_count == 0 || joint.is_empty() {
        return 0.0;
    }
    let (rows, cols, total) = mi_marginals(joint, row_count, col_count);
    corrected_mi_f64_with_marginals_and_total(joint, &rows, &cols, total, normalize)
}

fn corrected_mi_f64_with_marginals(
    joint: &[u32],
    rows: &[u32],
    cols: &[u32],
    normalize: bool,
) -> f64 {
    let Some(required) = rows.len().checked_mul(cols.len()) else {
        return 0.0;
    };
    if rows.is_empty() || cols.is_empty() || joint.len() < required {
        return 0.0;
    }
    let mut total = 0u32;
    for row in 0..rows.len() {
        for col in 0..cols.len() {
            total += joint[row * cols.len() + col];
        }
    }
    corrected_mi_f64_with_marginals_and_total(joint, rows, cols, total, normalize)
}

fn corrected_mi_f64_with_marginals_and_total<C: MiCount>(
    joint: &[C],
    rows: &[C],
    cols: &[C],
    total: C,
    normalize: bool,
) -> f64 {
    if total == C::ZERO {
        return 0.0;
    }
    let nonzero_rows = rows.iter().filter(|&&count| count != C::ZERO).count() as u32;
    let nonzero_cols = cols.iter().filter(|&&count| count != C::ZERO).count() as u32;
    if nonzero_rows < 2 || nonzero_cols < 2 {
        return 0.0;
    }
    let total_f = total.to_f64();
    let mut mi = 0.0f64;
    for row in 0..rows.len() {
        for col in 0..cols.len() {
            let count = joint[row * cols.len() + col];
            if count == C::ZERO {
                continue;
            }
            let pxy = count.to_f64() / total_f;
            let px = rows[row].to_f64() / total_f;
            let py = cols[col].to_f64() / total_f;
            mi += pxy * (pxy / (px * py)).ln();
        }
    }
    let correction = ((nonzero_rows - 1) as f64 * (nonzero_cols - 1) as f64) / (2.0 * total_f);
    let corrected = (mi - correction).max(0.0);
    if !normalize {
        return corrected;
    }
    let normalizer = (nonzero_rows.min(nonzero_cols) as f64).ln();
    if normalizer > 0.0 {
        corrected / normalizer
    } else {
        0.0
    }
}

#[cfg(test)]
fn min_max_f32(values: &[f32]) -> (f32, f32) {
    let mut min = values[0];
    let mut max = values[0];
    for &value in values {
        min = min.min(value);
        max = max.max(value);
    }
    (min, max)
}

#[cfg(test)]
fn min_max_f64(values: &[f64]) -> (f64, f64) {
    let mut min = values[0];
    let mut max = values[0];
    for &value in values {
        min = min.min(value);
        max = max.max(value);
    }
    (min, max)
}

#[cfg(test)]
fn fixed_joint_f32(
    x: &[f32],
    y: &[f32],
    min_x: f32,
    inv_x: f32,
    min_y: f32,
    inv_y: f32,
    bins: usize,
) -> Vec<u32> {
    // This standalone helper exists for the direct numerical fixtures. The
    // production executor uses `FixedMiScratch`, retaining these exact-size
    // buffers per Rayon worker instead of allocating them per candidate.
    let mut hist_x = vec![0u32; bins];
    let mut hist_y = vec![0u32; bins];
    let mut joint = vec![0u32; bins * bins];
    crate::simd::fixed_bin_histogram2d(
        x,
        y,
        min_x,
        inv_x,
        min_y,
        inv_y,
        bins as u32,
        &mut hist_x,
        &mut hist_y,
        &mut joint,
    );
    joint
}

#[cfg(test)]
fn fixed_bin_f32(scaled: f32, bins: usize) -> u32 {
    let max_bin = bins.saturating_sub(1) as u32;
    if scaled.is_nan() || scaled <= 0.0 {
        0
    } else if !scaled.is_finite() || scaled >= max_bin as f32 {
        max_bin
    } else {
        scaled as u32
    }
}

fn fixed_bin_f64(scaled: f64, bins: usize) -> u32 {
    let max_bin = bins.saturating_sub(1) as u32;
    if scaled.is_nan() || scaled <= 0.0 {
        0
    } else if !scaled.is_finite() || scaled >= max_bin as f64 {
        max_bin
    } else {
        scaled as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pearson_mixed_scalar_oracle(x: &[f32], y: &[f32]) -> f64 {
        if x.len() != y.len() || x.is_empty() {
            return 0.0;
        }
        let mut n = 0u64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                n += 1;
                sum_x += f64::from(x_value);
                sum_y += f64::from(y_value);
            }
        }
        if n == 0 {
            return 0.0;
        }
        let mean_x = sum_x / n as f64;
        let mean_y = sum_y / n as f64;
        let mut variance_x = 0.0f64;
        let mut variance_y = 0.0f64;
        let mut covariance = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                let dx = f64::from(x_value) - mean_x;
                let dy = f64::from(y_value) - mean_y;
                variance_x += dx * dx;
                variance_y += dy * dy;
                covariance += dx * dy;
            }
        }
        crate::simd::finalize_correlation_f64(variance_x, variance_y, covariance)
    }

    fn pearson_f64_scalar_oracle(x: &[f64], y: &[f64]) -> f64 {
        if x.len() != y.len() || x.is_empty() {
            return 0.0;
        }
        let mut n = 0u64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                n += 1;
                sum_x += x_value;
                sum_y += y_value;
            }
        }
        if n == 0 {
            return 0.0;
        }
        let mean_x = sum_x / n as f64;
        let mean_y = sum_y / n as f64;
        let mut variance_x = 0.0f64;
        let mut variance_y = 0.0f64;
        let mut covariance = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                let dx = x_value - mean_x;
                let dy = y_value - mean_y;
                variance_x += dx * dx;
                variance_y += dy * dy;
                covariance += dx * dy;
            }
        }
        crate::simd::finalize_correlation_f64(variance_x, variance_y, covariance)
    }

    fn fixed_joint_f32_scalar_oracle(
        x: &[f32],
        y: &[f32],
        min_x: f32,
        inv_x: f32,
        min_y: f32,
        inv_y: f32,
        bins: usize,
    ) -> Vec<u32> {
        let mut joint = vec![0u32; bins * bins];
        for (&x_value, &y_value) in x.iter().zip(y) {
            let x_bin = fixed_bin_f32((x_value - min_x) * inv_x, bins) as usize;
            let y_bin = fixed_bin_f32((y_value - min_y) * inv_y, bins) as usize;
            joint[x_bin * bins + y_bin] += 1;
        }
        joint
    }

    fn matrix_f32(
        profile: PrecisionProfile,
        columns: &[Vec<f32>],
        target: Vec<f32>,
    ) -> CpuPrecisionMatrix {
        let rows = target.len();
        let mut features = Vec::with_capacity(rows * columns.len());
        for row in 0..rows {
            for column in columns {
                features.push(column[row]);
            }
        }
        CpuPrecisionMatrix::from_row_major_f32(
            profile,
            rows as u64,
            columns.len() as u32,
            features,
            target,
        )
        .unwrap()
    }

    #[test]
    fn fp32_scores_and_results_are_binary32_without_f64_reduction() {
        let matrix = matrix_f32(
            PrecisionProfile::Fp32,
            &[vec![16_777_216.0, 1.0, -16_777_216.0, 2.0]],
            vec![1.0, 0.0, -1.0, 3.0],
        );
        let scores = score_precision_continuous_combo(
            &matrix,
            &[0],
            &[
                MetricKernel::Pearson,
                MetricKernel::R2,
                MetricKernel::Spearman,
                MetricKernel::MutualInfo,
            ],
            2,
            true,
        )
        .unwrap();
        assert!(matches!(scores, CpuPrecisionValues::F32(_)));
        let CpuPrecisionValues::F32(values) = scores else {
            unreachable!()
        };
        assert_eq!(values.len(), 4);
        assert!(values.iter().all(|value| value.is_finite()));
        assert_eq!(
            values[0].to_bits(),
            pearson_f32(matrix.column_f32(0).unwrap(), matrix.target_f32().unwrap()).to_bits()
        );
    }

    #[test]
    fn mixed_pearson_simd_matches_independent_scalar_f64_oracle() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..100usize {
            let len = 257 + case;
            let mut x = Vec::with_capacity(len);
            let mut y = Vec::with_capacity(len);
            for row in 0..len {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = ((state >> 40) as i32 - (1 << 23)) as f32 * 1.0e-7;
                let value = (row as f32 * 0.013_7).sin() + noise;
                x.push(value);
                y.push((value * 0.71 + (row as f32 * 0.009_1).cos()).sin());
            }
            let expected = pearson_mixed_scalar_oracle(&x, &y);
            let actual = pearson_mixed(&x, &y);
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "case={case} expected={expected:.17e} actual={actual:.17e}"
            );
        }
    }

    #[test]
    fn mixed_pearson_simd_preserves_scalar_edge_classification() {
        let cases = [
            (vec![], vec![]),
            (vec![1.0, 2.0], vec![1.0]),
            (vec![2.0; 33], (0..33).map(|value| value as f32).collect()),
            (vec![f32::NAN; 33], vec![1.0; 33]),
            (
                vec![1.0, 2.0, f32::NAN, 4.0, f32::INFINITY, 6.0],
                vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            ),
        ];
        for (x, y) in cases {
            let expected = pearson_mixed_scalar_oracle(&x, &y);
            let actual = pearson_mixed(&x, &y);
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn fp64_pearson_simd_matches_independent_scalar_oracle_across_tails() {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        for case in 0..100usize {
            let len = 257 + case;
            let mut x = Vec::with_capacity(len);
            let mut y = Vec::with_capacity(len);
            for row in 0..len {
                state = state
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3_037_000_493);
                let noise = ((state >> 12) as i64 as f64) * 1.0e-20;
                let value = (row as f64 * 0.013_7).sin() + noise;
                x.push(value);
                y.push((value * 0.71 + (row as f64 * 0.009_1).cos()).sin());
            }
            let expected = pearson_f64_scalar_oracle(&x, &y);
            let actual = pearson_f64(&x, &y);
            assert!(
                (actual - expected).abs() <= crate::simd::FP64_SIMD_REGROUPING_TOLERANCE,
                "case={case} expected={expected:.17e} actual={actual:.17e}"
            );
            let expected_r2 = crate::simd::finalize_r2_f64(expected);
            let actual_r2 = crate::simd::finalize_r2_f64(actual);
            assert!(
                (actual_r2 - expected_r2).abs() <= crate::simd::FP64_SIMD_REGROUPING_TOLERANCE,
                "case={case} expected_r2={expected_r2:.17e} actual_r2={actual_r2:.17e}"
            );
        }
    }

    #[test]
    fn mixed_and_fp64_spearman_use_binary64_covariance_for_long_tied_ranks() {
        let x_f32 = (0..1027)
            .map(|row| ((row * 37) % 29) as f32)
            .collect::<Vec<_>>();
        let y_f32 = (0..1027)
            .map(|row| ((row * 19 + row / 7) % 31) as f32)
            .collect::<Vec<_>>();
        let x_positions = rank_positions_twice(&x_f32);
        let y_positions = rank_positions_twice(&y_f32);
        let x_ranks = x_positions
            .into_iter()
            .map(|position| position as f64 * 0.5)
            .collect::<Vec<_>>();
        let y_ranks = y_positions
            .into_iter()
            .map(|position| position as f64 * 0.5)
            .collect::<Vec<_>>();
        let expected = pearson_f64_scalar_oracle(&x_ranks, &y_ranks);

        let mixed = spearman_mixed(&x_f32, &y_f32);
        let x_f64 = x_f32
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>();
        let y_f64 = y_f32
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>();
        let fp64 = spearman_f64(&x_f64, &y_f64);
        assert!((mixed - expected).abs() <= crate::simd::FP64_SIMD_REGROUPING_TOLERANCE);
        assert!((fp64 - expected).abs() <= crate::simd::FP64_SIMD_REGROUPING_TOLERANCE);
    }

    #[test]
    fn mixed_materializes_f32_interaction_but_keeps_f64_public_scores() {
        let matrix = matrix_f32(
            PrecisionProfile::Mixed,
            &[vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![2.0, 1.0, 4.0, 3.0, 6.0]],
            vec![0.0, 2.0, 1.0, 4.0, 3.0],
        );
        let mut scratch = PrecisionScoreScratch::new(PrecisionProfile::Mixed);
        let scores = score_precision_continuous_combo_into(
            &matrix,
            &[0, 1],
            &[
                MetricKernel::Pearson,
                MetricKernel::Spearman,
                MetricKernel::MutualInfo,
                MetricKernel::R2,
            ],
            2,
            true,
            &mut scratch,
        )
        .unwrap();
        let CpuPrecisionSlice::F64(values) = scores else {
            unreachable!()
        };
        let score_values = values.to_vec();
        assert_eq!(scratch.interaction_f32.len(), 5);
        assert!(scratch.interaction_f64.is_empty());
        assert_eq!(score_values.len(), 4);
        let expected = pearson_mixed(&scratch.interaction_f32, matrix.target_f32().unwrap());
        assert_eq!(score_values[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn fp64_distinguishes_values_that_collapse_in_fp32_for_all_metrics() {
        let base = 1.0f64;
        // Far enough apart for the independent f64 covariance oracle to avoid
        // cancellation, but still far below one f32 ULP at one.
        let next = f64::from_bits(base.to_bits() + 1024);
        let next_two = f64::from_bits(base.to_bits() + 2048);
        let values = vec![base, next, next_two, f64::from_bits(base.to_bits() + 3072)];
        let target = vec![0.0, 1.0, 2.0, 3.0];
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            4,
            1,
            values.clone(),
            target.clone(),
        )
        .unwrap();
        let scores = score_precision_continuous_combo(
            &matrix,
            &[0],
            &[
                MetricKernel::Pearson,
                MetricKernel::Spearman,
                MetricKernel::MutualInfo,
                MetricKernel::R2,
            ],
            2,
            false,
        )
        .unwrap();
        let CpuPrecisionValues::F64(scores) = scores else {
            panic!("fp64 must expose f64 results")
        };
        assert!((scores[0] - 1.0).abs() < 1.0e-12);
        assert!((scores[1] - 1.0).abs() < 1.0e-12);
        assert!((scores[3] - 1.0).abs() < 1.0e-12);
        assert!(scores[2] > 0.0);
        let collapsed = values
            .into_iter()
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        assert!(collapsed.windows(2).all(|pair| pair[0] == pair[1]));
    }

    #[test]
    fn profile_dispatch_rejects_mismatched_storage_before_metric_execution() {
        let matrix = matrix_f32(PrecisionProfile::Mixed, &[vec![1.0, 2.0]], vec![1.0, 2.0]);
        assert!(score_precision_signal(
            PrecisionProfile::Fp64,
            matrix.column(0),
            matrix.target(),
            MetricKernel::Pearson,
            2,
            false,
        )
        .is_err());
    }

    #[test]
    fn fp32_mi_keeps_integer_histograms_at_boundary_and_nonfinite_inputs_are_skipped() {
        let x = [f32::MIN_POSITIVE, 0.0, 1.0, 2.0, f32::INFINITY, f32::NAN];
        let y = [0.0, 1.0, 1.0, 0.0, 2.0, 3.0];
        let fp32 = mutual_info_fixed_f32(&x, &y, 2);
        let mixed = mutual_info_fixed_mixed(&x, &y, 2);
        assert!(fp32.is_finite());
        assert!(mixed.is_finite());
        assert_eq!(fixed_bin_f32(f32::NEG_INFINITY, 2), 0);
        assert_eq!(fixed_bin_f32(f32::INFINITY, 2), 1);
    }

    #[test]
    fn mixed_fixed_mi_uses_f32_bin_mapping_at_an_exact_boundary() {
        let minimum = f32::from_bits(0x44e8_3674);
        let boundary = f32::from_bits(0x4500_0abe);
        let maximum = f32::from_bits(0x4553_975a);
        let inverse = 8.0f32 / (maximum - minimum);
        let scaled_f32 = (boundary - minimum) * inverse;

        assert_eq!(scaled_f32.to_bits(), 1.0f32.to_bits());
        assert_eq!(fixed_bin_f32(scaled_f32, 8), 1);

        // Widening the already-stored f32 samples before bin placement would
        // cross the boundary and is therefore observably the wrong contract.
        let promoted_scaled = (f64::from(boundary) - f64::from(minimum))
            * (8.0f64 / (f64::from(maximum) - f64::from(minimum)));
        assert!(promoted_scaled < 1.0);
        assert_eq!(fixed_bin_f64(promoted_scaled, 8), 0);
    }

    #[test]
    fn precision_fixed_mi_histogram_matches_scalar_counts_at_f32_boundaries_and_tail() {
        let minimum = f32::from_bits(0x44e8_3674);
        let boundary = f32::from_bits(0x4500_0abe);
        let maximum = f32::from_bits(0x4553_975a);
        let bins = 8usize;
        let inv_x = bins as f32 / (maximum - minimum);
        let min_y = -1.0f32;
        let inv_y = bins as f32 / 2.0;

        // Seventeen finite pairs intentionally exercises an AVX2 tail after two
        // complete eight-lane blocks. The first three values pin the exact f32
        // lower, interior-boundary, and upper-bin behavior.
        let mut x = vec![minimum, boundary, maximum];
        x.extend((0..14).map(|index| {
            minimum + (maximum - minimum) * ((index % bins) as f32 / (bins - 1) as f32)
        }));
        let y = (0..x.len())
            .map(|index| -1.0f32 + 2.0 * ((index * 3 % bins) as f32 / (bins - 1) as f32))
            .collect::<Vec<_>>();
        assert_eq!(x.len(), 17);
        assert_eq!(y.len(), 17);

        let expected = fixed_joint_f32_scalar_oracle(&x, &y, minimum, inv_x, min_y, inv_y, bins);
        let actual = fixed_joint_f32(&x, &y, minimum, inv_x, min_y, inv_y, bins);
        assert_eq!(actual, expected);
        assert_eq!(actual.iter().sum::<u32>(), x.len() as u32);
        assert_eq!(fixed_bin_f32((boundary - minimum) * inv_x, bins), 1);
    }

    #[test]
    fn precision_fixed_mi_keeps_nonfinite_filtering_and_profile_finalization_after_simd_binning() {
        let bins = 8usize;
        let x = [
            0.0,
            0.125,
            0.25,
            0.5,
            0.75,
            1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.375,
            0.625,
        ];
        let y = [
            1.0,
            0.875,
            0.75,
            0.5,
            0.25,
            0.0,
            0.5,
            0.5,
            0.5,
            f32::NAN,
            0.375,
        ];
        let (finite_x, finite_y) = finite_pairs_f32(&x, &y);
        assert_eq!(finite_x.len(), 7);
        assert_eq!(finite_y.len(), 7);
        let (min_x, max_x) = min_max_f32(&finite_x);
        let (min_y, max_y) = min_max_f32(&finite_y);
        let inv_x = bins as f32 / (max_x - min_x);
        let inv_y = bins as f32 / (max_y - min_y);
        let expected_joint =
            fixed_joint_f32_scalar_oracle(&finite_x, &finite_y, min_x, inv_x, min_y, inv_y, bins);
        let actual_joint = fixed_joint_f32(&finite_x, &finite_y, min_x, inv_x, min_y, inv_y, bins);
        assert_eq!(actual_joint, expected_joint);
        assert_eq!(actual_joint.iter().sum::<u32>(), finite_x.len() as u32);

        let expected_fp32 = corrected_mi_f32(&expected_joint, bins, bins, true);
        let expected_mixed = corrected_mi_f64(&expected_joint, bins, bins, true);
        assert_eq!(
            mutual_info_fixed_f32(&x, &y, bins as u32).to_bits(),
            expected_fp32.to_bits()
        );
        assert_eq!(
            mutual_info_fixed_mixed(&x, &y, bins as u32).to_bits(),
            expected_mixed.to_bits()
        );
    }

    #[test]
    fn production_fixed_mi_reuses_worker_owned_buffers_across_candidates() {
        let x = (0..257)
            .map(|row| ((row * 17) % 101) as f32 * 0.03125)
            .collect::<Vec<_>>();
        let y = (0..257)
            .map(|row| ((row * 29 + 7) % 97) as f32 * 0.0625)
            .collect::<Vec<_>>();
        let mut scratch = FixedMiScratch::default();

        let first_fp32 = mutual_info_fixed_f32_with_scratch(&x, &y, 32, &mut scratch, None);
        let f32_pointers = (
            scratch.finite_f32_x.as_ptr(),
            scratch.finite_f32_y.as_ptr(),
            scratch.hist_x.as_ptr(),
            scratch.hist_y.as_ptr(),
            scratch.joint.as_ptr(),
        );
        let f32_capacities = (
            scratch.finite_f32_x.capacity(),
            scratch.finite_f32_y.capacity(),
            scratch.hist_x.capacity(),
            scratch.hist_y.capacity(),
            scratch.joint.capacity(),
        );
        let second_fp32 = mutual_info_fixed_f32_with_scratch(&y, &x, 32, &mut scratch, None);
        assert_eq!(
            f32_pointers,
            (
                scratch.finite_f32_x.as_ptr(),
                scratch.finite_f32_y.as_ptr(),
                scratch.hist_x.as_ptr(),
                scratch.hist_y.as_ptr(),
                scratch.joint.as_ptr(),
            )
        );
        assert_eq!(
            f32_capacities,
            (
                scratch.finite_f32_x.capacity(),
                scratch.finite_f32_y.capacity(),
                scratch.hist_x.capacity(),
                scratch.hist_y.capacity(),
                scratch.joint.capacity(),
            )
        );
        assert_eq!(
            first_fp32.to_bits(),
            mutual_info_fixed_f32(&x, &y, 32).to_bits()
        );
        assert_eq!(
            second_fp32.to_bits(),
            mutual_info_fixed_f32(&y, &x, 32).to_bits()
        );

        let x64 = x.iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
        let y64 = y.iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
        let first_fp64 = mutual_info_fixed_f64_with_scratch(&x64, &y64, 32, &mut scratch, None);
        let f64_pointers = (
            scratch.finite_f64_x.as_ptr(),
            scratch.finite_f64_y.as_ptr(),
            scratch.hist_x.as_ptr(),
            scratch.hist_y.as_ptr(),
            scratch.joint.as_ptr(),
        );
        let second_fp64 = mutual_info_fixed_f64_with_scratch(&y64, &x64, 32, &mut scratch, None);
        assert_eq!(
            f64_pointers,
            (
                scratch.finite_f64_x.as_ptr(),
                scratch.finite_f64_y.as_ptr(),
                scratch.hist_x.as_ptr(),
                scratch.hist_y.as_ptr(),
                scratch.joint.as_ptr(),
            )
        );
        assert_eq!(
            first_fp64.to_bits(),
            mutual_info_fixed_f64(&x64, &y64, 32).to_bits()
        );
        assert_eq!(
            second_fp64.to_bits(),
            mutual_info_fixed_f64(&y64, &x64, 32).to_bits()
        );
    }

    #[test]
    fn correlation_finalization_preserves_arithmetic_failure_as_nan() {
        let x_f32 = [1.0e20f32, -1.0e20, 1.0e20, -1.0e20];
        let y_f32 = [1.0f32, -1.0, -1.0, 1.0];
        let fp32 = pearson_f32(&x_f32, &y_f32);
        assert!(fp32.is_nan());
        assert!(finalize_r2_f32(fp32).is_nan());

        let x_f64 = [1.0e200f64, -1.0e200, 1.0e200, -1.0e200];
        let y_f64 = [1.0f64, -1.0, -1.0, 1.0];
        let fp64 = pearson_f64(&x_f64, &y_f64);
        assert!(fp64.is_nan());
        assert!(crate::simd::finalize_r2_f64(fp64).is_nan());

        assert!(crate::simd::finalize_correlation_f64(f64::INFINITY, 1.0, 0.0).is_nan());
        assert_eq!(pearson_mixed(&[2.0, 2.0], &[1.0, 3.0]), 0.0);
        assert_eq!(pearson_f32(&[2.0, 2.0], &[1.0, 3.0]), 0.0);
        assert_eq!(pearson_f64(&[2.0, 2.0], &[1.0, 3.0]), 0.0);
    }

    #[test]
    fn fixed_mi_profiles_preserve_the_gpu_compatible_normalized_estimator() {
        let x = (0..64).map(|index| (index % 8) as f32).collect::<Vec<_>>();
        let y = (0..64)
            .map(|index| ((index / 2) % 8) as f32)
            .collect::<Vec<_>>();
        let legacy = crate::kernels::mutual_info_fixed(&x, &y, 8);
        let fp32 = mutual_info_fixed_f32(&x, &y, 8);
        let mixed = mutual_info_fixed_mixed(&x, &y, 8);
        let x_f64 = x.iter().map(|&value| value as f64).collect::<Vec<_>>();
        let y_f64 = y.iter().map(|&value| value as f64).collect::<Vec<_>>();
        let fp64 = mutual_info_fixed_f64(&x_f64, &y_f64, 8);

        assert!(legacy > 0.0 && legacy <= 1.0);
        assert!((fp32 - legacy).abs() <= 2.0e-6);
        assert!((mixed - f64::from(legacy)).abs() <= f64::from(f32::EPSILON));
        assert!((fp64 - mixed).abs() <= f64::EPSILON);
    }

    #[test]
    fn spearman_rank_positions_remain_integer_until_selected_reduction() {
        let ranks = rank_positions_twice(&[1.0f32, 1.0, 2.0, 5.0]);
        assert_eq!(ranks, vec![1, 1, 4, 6]);
        assert_eq!(
            spearman_f32(&[1.0, 1.0, 2.0, 5.0], &[4.0, 4.0, 3.0, 2.0]),
            -1.0
        );
        assert_eq!(
            spearman_mixed(&[1.0, 1.0, 2.0, 5.0], &[4.0, 4.0, 3.0, 2.0]),
            -1.0
        );
    }
}
