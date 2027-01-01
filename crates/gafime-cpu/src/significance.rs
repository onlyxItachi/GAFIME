//! Native permutation-test + stability significance (P-A).
//!
//! GAFIME's core differentiator is *is a discovered interaction real, or noise?*
//! This module answers it natively (no Python loop, `rayon`-parallel), for the
//! survivors surfaced in a report:
//!
//! * **Permutation p-value** — shuffle `y`, re-score the (y-independent)
//!   interaction signal, count how often the permuted metric is at least as
//!   extreme as the observed metric. `p = (exceedances + 1) / (permutations + 1)`.
//! * **Stability** — bootstrap-resample the rows, recompute the metric, and take
//!   the mean/std across `num_repeats` resamples (low std = stable).
//!
//! The interaction *signal* (centered-product) is independent of `y`, so fixed
//! families only re-run metric reduction against a shuffled target. Adaptive
//! higher-order families also repeat unary screening and stream the resulting
//! permutation-specific combinations. Determinism comes from a seeded splitmix64
//! stream per permutation/repeat, so results are reproducible and parallel-safe.

use std::{borrow::Cow, collections::HashSet};

use rayon::prelude::*;

use gafime_orchestrator::{
    plan::{
        combos::{legacy_unary_feature_order, select_adaptive_mi_bins_for_backend, ScreeningOrder},
        DescriptorBatchSource, DEFAULT_DESCRIPTOR_BATCH_WORDS,
    },
    CompiledPlan, OrchestratorError, OrchestratorResult,
};
use gafime_types::{BackendKind, PrecisionProfile, GAFIME_BACKEND_CPU, GAFIME_FAMILY_CONTINUOUS};

use crate::kernels::precision::{
    build_precision_interaction_f32_into, build_precision_interaction_f64_into, DrawOrder,
};
use crate::matrix::CpuMatrix;
use crate::permutation::{for_each_swap, splitmix64};
use crate::precision::{
    AdaptiveTarget, CpuPrecisionMatrix, CpuPrecisionScalar, CpuPrecisionSlice, CpuPrecisionValues,
};
use crate::simd;
use crate::{
    decision_path::{
        find_decision_paths_precision, path_membership_precision, DecisionPathParams,
        PrecisionDecisionPath,
    },
    kernels::{self, precision, precision::PairOrders, MetricKernel},
};

/// Inputs that drive the significance passes (mirrors the significance-relevant
/// fields of `EngineConfig`).
#[derive(Clone, Copy, Debug)]
pub struct SignificanceParams {
    pub permutation_tests: u32,
    pub num_repeats: u32,
    pub random_seed: u64,
    pub mi_bins: u32,
    /// Backend that produced `observed`; its MI template ceiling must also govern
    /// the CPU fallback null and stability passes.
    pub backend_kind: BackendKind,
    /// CPU-only request for fixed-width MI. GPU observations always force the
    /// fixed-width estimator regardless of this configured value.
    pub mi_approximate: bool,
}

/// The target-dependent portion of continuous candidate generation. Unary
/// candidates are fixed by planning, but their scores select and order the
/// feature pool used for higher arities. maxT must repeat this selection for
/// every permuted target rather than replay the observed-target shortlist.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveSearchSpec<'a> {
    pub unary_features: &'a [u32],
    pub candidate_feature_count: u32,
    pub max_arity: u32,
    pub max_combinations_per_arity: u64,
    pub top_features_for_higher_arity: u32,
    pub planning_seed_words: &'a [u32],
}

/// Structural recipe for the continuous family produced after decision-path
/// discovery expands the base feature prefix.
///
/// The public candidate rows use `base_candidate_cols + observed_paths.len()`
/// columns.  A target permutation can discover a different number of paths,
/// so a compiled observed descriptor plan is deliberately *not* reused for a
/// null pass.  Instead the null pass starts from the same source feature
/// prefix, rediscovers the paths with its shuffled target, then re-applies this
/// exact continuous planning recipe to its own expanded column set.
///
/// Feature ids, descriptor limits, arities, and the planning seed remain
/// structural integer/control values. Only the numeric storage and metric
/// execution use the selected precision profile.
#[derive(Clone, Copy, Debug)]
pub struct ExpandedDecisionPathSearchSpec<'a> {
    /// Prefix of the original row-major source matrix that participates in the
    /// expanded continuous family. Path nodes are remapped into this prefix.
    pub base_candidate_cols: u32,
    /// Original-prefix feature ids used for target-dependent path discovery.
    /// They may be a strict subset of `0..base_candidate_cols`.
    pub discovery_features: &'a [u32],
    /// Target-dependent CART/residual discovery controls.
    pub discovery: DecisionPathParams,
    /// Continuous planner's maximum arity (the v1 surface exercises 1–5).
    pub max_arity: u32,
    /// Per-arity continuous descriptor limit.
    pub max_combinations_per_arity: u64,
    /// Number of unary survivors available to higher-order planning.
    pub top_features_for_higher_arity: u32,
    /// Existing structural planning-seed words.
    pub planning_seed_words: &'a [u32],
}

/// Per-candidate significance, one value per metric (aligned to the metric set).
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateSignificance {
    /// Permutation p-values (NaN when `permutation_tests == 0`).
    pub pvalues: Vec<f32>,
    /// Bootstrap metric means across resamples.
    pub means: Vec<f32>,
    /// Bootstrap metric standard deviations across resamples.
    pub stds: Vec<f32>,
}

/// Typed significance values for one shortlisted candidate.  fp32 retains f32
/// p-values/means/stds; mixed and fp64 retain f64 values through observed
/// scoring, permutation comparison, bootstrap statistics, and public output.
#[derive(Clone, Debug, PartialEq)]
pub struct PrecisionCandidateSignificance {
    /// Stable candidate identity supplied by the structural planner. It never
    /// participates in floating-point arithmetic.
    pub candidate_id: u64,
    pub pvalues: CpuPrecisionValues,
    pub means: CpuPrecisionValues,
    pub stds: CpuPrecisionValues,
}

/// One materialized family candidate supplied to the typed significance path.
///
/// Time-series and decision-path descriptors remain outside this value because
/// they are structural metadata. This object carries only the profile-typed
/// numeric signal and the existing integer candidate identity.
#[derive(Clone, Debug, PartialEq)]
pub struct PrecisionSignificanceSignal {
    pub candidate_id: u64,
    pub values: CpuPrecisionValues,
}

/// Evaluate a fixed shortlist under a single precision profile.
///
/// The adaptive planner remains structural and owns candidate enumeration.
/// This CPU entrypoint receives those candidate ids/combinations after planning,
/// materializes each interaction in the correct pointwise storage dtype once,
/// then performs observed, permutation/maxT, and bootstrap arithmetic in the
/// declared profile reduction/result dtype.
pub fn evaluate_precision_shortlist(
    matrix: &CpuPrecisionMatrix,
    combos: &[Vec<u32>],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let candidate_ids = (0..combos.len())
        .map(|candidate| candidate as u64)
        .collect::<Vec<_>>();
    evaluate_precision_continuous_shortlist(matrix, combos, &candidate_ids, metrics, params)
}

/// Evaluate a continuous-combo shortlist while preserving the planner's stable
/// candidate ids in the typed significance result.
pub fn evaluate_precision_continuous_shortlist(
    matrix: &CpuPrecisionMatrix,
    combos: &[Vec<u32>],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    if candidate_ids.len() != combos.len() {
        return Err(OrchestratorError::InvalidPlan(
            "continuous significance candidate ids do not match its shortlist",
        ));
    }
    let signals = combos
        .par_iter()
        .enumerate()
        .map(|(candidate_id, result)| {
            precision::materialize_precision_combo(matrix, result).map(|values| {
                PrecisionSignificanceSignal {
                    candidate_id: candidate_ids[candidate_id],
                    values,
                }
            })
        })
        .collect::<OrchestratorResult<Vec<_>>>()?;
    evaluate_precision_signals(matrix.profile(), matrix.target(), &signals, metrics, params)
}

/// Evaluate any fixed, materialized numeric family with the selected profile.
///
/// This is the shared bootstrap/permutation/maxT implementation for continuous
/// interactions, generated time-series columns, and a fixed shortlist of
/// decision-path memberships. It validates the profile before inspecting a
/// candidate value so an fp64 signal cannot be narrowed on the way into a
/// significance pass.
pub fn evaluate_precision_signals(
    profile: PrecisionProfile,
    target: CpuPrecisionSlice<'_>,
    signals: &[PrecisionSignificanceSignal],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let candidate_ids = signals
        .iter()
        .map(|signal| signal.candidate_id)
        .collect::<Vec<_>>();
    match profile {
        PrecisionProfile::Fp32 => {
            let CpuPrecisionSlice::F32(target) = target else {
                return Err(OrchestratorError::InvalidPlan(
                    "fp32 significance target is not f32",
                ));
            };
            let score_signals = signals
                .iter()
                .map(|signal| match signal {
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F32(values),
                        ..
                    } if values.len() == target.len() => Ok(values.as_slice()),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F32(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "fp32 significance signal length does not match target",
                    )),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F64(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "fp32 significance received f64 interaction storage",
                    )),
                })
                .collect::<OrchestratorResult<Vec<_>>>()?;
            evaluate_precision_f32(&score_signals, target, &candidate_ids, metrics, params)
        }
        PrecisionProfile::Mixed => {
            let CpuPrecisionSlice::F32(target) = target else {
                return Err(OrchestratorError::InvalidPlan(
                    "mixed significance target is not f32",
                ));
            };
            let score_signals = signals
                .iter()
                .map(|signal| match signal {
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F32(values),
                        ..
                    } if values.len() == target.len() => Ok(values.as_slice()),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F32(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "mixed significance signal length does not match target",
                    )),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F64(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "mixed significance received f64 interaction storage",
                    )),
                })
                .collect::<OrchestratorResult<Vec<_>>>()?;
            evaluate_precision_mixed(&score_signals, target, &candidate_ids, metrics, params)
        }
        PrecisionProfile::Fp64 => {
            let CpuPrecisionSlice::F64(target) = target else {
                return Err(OrchestratorError::InvalidPlan(
                    "fp64 significance target is not f64",
                ));
            };
            let score_signals = signals
                .iter()
                .map(|signal| match signal {
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F32(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "fp64 significance received f32 interaction storage",
                    )),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F64(values),
                        ..
                    } if values.len() == target.len() => Ok(values.as_slice()),
                    PrecisionSignificanceSignal {
                        values: CpuPrecisionValues::F64(_),
                        ..
                    } => Err(OrchestratorError::InvalidPlan(
                        "fp64 significance signal length does not match target",
                    )),
                })
                .collect::<OrchestratorResult<Vec<_>>>()?;
            evaluate_precision_f64(&score_signals, target, &candidate_ids, metrics, params)
        }
    }
}

/// Evaluate a materialized time-series shortlist. `columns` is column-major,
/// with `rows` entries for each selected generated descriptor. Lags, windows,
/// source feature ids, and descriptor ordering stay outside the numeric values
/// and therefore remain their existing structural types.
/// This helper conditions on that fixed expansion. Target-dependent source
/// screening and ordered expansion caps require the caller to rebuild the full
/// null family; the public temporal boundary does that separately for maxT.
pub fn evaluate_precision_time_series_columns(
    profile: PrecisionProfile,
    columns: CpuPrecisionSlice<'_>,
    rows: usize,
    target: CpuPrecisionSlice<'_>,
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    if rows == 0 {
        if !columns.is_empty() || !candidate_ids.is_empty() {
            return Err(OrchestratorError::InvalidPlan(
                "time-series significance cannot describe columns with zero rows",
            ));
        }
        return evaluate_precision_signals(profile, target, &[], metrics, params);
    }
    if !columns.len().is_multiple_of(rows) || candidate_ids.len() != columns.len() / rows {
        return Err(OrchestratorError::InvalidPlan(
            "time-series significance descriptors do not match generated columns",
        ));
    }
    // Reject an impossible profile/storage request before copying generated
    // columns into per-candidate significance buffers.
    match (profile, columns, target) {
        (
            PrecisionProfile::Fp32,
            CpuPrecisionSlice::F32(columns),
            CpuPrecisionSlice::F32(target),
        )
        | (
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(columns),
            CpuPrecisionSlice::F32(target),
        ) => {
            let signals = candidate_ids
                .par_iter()
                .enumerate()
                .map(|(candidate, &candidate_id)| {
                    let start = candidate * rows;
                    PrecisionSignificanceSignal {
                        candidate_id,
                        values: CpuPrecisionValues::F32(columns[start..start + rows].to_vec()),
                    }
                })
                .collect::<Vec<_>>();
            evaluate_precision_signals(
                profile,
                CpuPrecisionSlice::F32(target),
                &signals,
                metrics,
                params,
            )
        }
        (
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(columns),
            CpuPrecisionSlice::F64(target),
        ) => {
            let signals = candidate_ids
                .par_iter()
                .enumerate()
                .map(|(candidate, &candidate_id)| {
                    let start = candidate * rows;
                    PrecisionSignificanceSignal {
                        candidate_id,
                        values: CpuPrecisionValues::F64(columns[start..start + rows].to_vec()),
                    }
                })
                .collect::<Vec<_>>();
            evaluate_precision_signals(
                profile,
                CpuPrecisionSlice::F64(target),
                &signals,
                metrics,
                params,
            )
        }
        _ => Err(OrchestratorError::InvalidPlan(
            "time-series significance storage dtype does not match the requested precision profile",
        )),
    }
}

/// Evaluate a decision-path family with target-aware maxT null construction.
///
/// Decision paths are discovered from the target/residual. Each permutation
/// rediscovers its own path family before its metric maximum is compared to the
/// observed paths. This prevents a target-dependent observed path from being
/// treated as a fixed null feature. Bootstrap mean/std remain aligned to each
/// observed candidate identity, as they are for the established shortlist API.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_precision_decision_path_family(
    profile: PrecisionProfile,
    columns: CpuPrecisionSlice<'_>,
    rows: usize,
    cols: usize,
    target: CpuPrecisionSlice<'_>,
    observed_paths: &[PrecisionDecisionPath],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    discovery: &DecisionPathParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(OrchestratorError::InvalidPlan(
            "decision-path significance shape exceeds host address space",
        ))?;
    if columns.len() != expected || target.len() != rows {
        return Err(OrchestratorError::InvalidPlan(
            "decision-path significance input does not match the declared shape",
        ));
    }
    if observed_paths.len() != candidate_ids.len() {
        return Err(OrchestratorError::InvalidPlan(
            "decision-path significance candidate ids do not match observed paths",
        ));
    }
    match (profile, columns, target) {
        (
            PrecisionProfile::Fp32,
            CpuPrecisionSlice::F32(columns),
            CpuPrecisionSlice::F32(target),
        ) => evaluate_precision_decision_paths_f32(
            columns,
            rows,
            cols,
            target,
            observed_paths,
            candidate_ids,
            metrics,
            params,
            discovery,
        ),
        (
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(columns),
            CpuPrecisionSlice::F32(target),
        ) => evaluate_precision_decision_paths_mixed(
            columns,
            rows,
            cols,
            target,
            observed_paths,
            candidate_ids,
            metrics,
            params,
            discovery,
        ),
        (
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(columns),
            CpuPrecisionSlice::F64(target),
        ) => evaluate_precision_decision_paths_f64(
            columns,
            rows,
            cols,
            target,
            observed_paths,
            candidate_ids,
            metrics,
            params,
            discovery,
        ),
        _ => Err(OrchestratorError::InvalidPlan(
            "decision-path significance storage dtype does not match the requested precision profile",
        )),
    }
}

/// Discover observed paths and immediately run the complete profile-aware
/// decision-path significance family. The ordinal ids are structural emission
/// positions; integrations with external candidate ids can call
/// [`evaluate_precision_decision_path_family`] directly.
#[allow(clippy::too_many_arguments)]
pub fn discover_and_evaluate_precision_decision_paths(
    profile: PrecisionProfile,
    columns: CpuPrecisionSlice<'_>,
    rows: usize,
    cols: usize,
    target: CpuPrecisionSlice<'_>,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    discovery: &DecisionPathParams,
) -> OrchestratorResult<(
    Vec<PrecisionDecisionPath>,
    Vec<PrecisionCandidateSignificance>,
)> {
    let paths = find_decision_paths_precision(profile, columns, rows, cols, target, discovery)?;
    let candidate_ids = (0..paths.len())
        .map(|candidate| candidate as u64)
        .collect::<Vec<_>>();
    let significance = evaluate_precision_decision_path_family(
        profile,
        columns,
        rows,
        cols,
        target,
        &paths,
        &candidate_ids,
        metrics,
        params,
        discovery,
    )?;
    Ok((paths, significance))
}

/// Evaluate selected rows from the complete, expanded decision-path family.
///
/// Generated decision-path execution first appends target-discovered path
/// memberships to the base feature prefix, then sends that expanded matrix
/// through ordinary continuous planning.  A static null plan over the observed
/// expansion is invalid: a permutation may discover a different path count,
/// ordering, and thresholds.  This entrypoint reconstructs the base plus paths
/// expansion for every permuted target and re-runs the continuous unary and
/// higher-order planning schedule before calculating maxT.
///
/// `selected_combos`, `selected_observed`, and `candidate_ids` must be aligned
/// to the surfaced observed rows. `candidate_ids` are copied through unchanged;
/// null candidates intentionally have no correspondence with observed paths or
/// path-column positions.
///
/// This entry point takes an explicitly fixed set of discovery features.
/// For a target-selected set, use [`evaluate_expanded_family_with_source_limit`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_precision_expanded_decision_path_family(
    profile: PrecisionProfile,
    source_features: CpuPrecisionSlice<'_>,
    rows: usize,
    source_cols: usize,
    target: CpuPrecisionSlice<'_>,
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    evaluate_expanded_family_with_source_limit(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        observed_paths,
        selected_combos,
        selected_observed,
        candidate_ids,
        metrics,
        params,
        search,
        None,
    )
}

/// Evaluate an expanded decision-path family. `Some(k)` repeats the Core
/// source screen for every null, even when all sources fit (CART breaks equal
/// gains by discovery order). `None` preserves the supplied source subset.
/// A GPU observation is valid for bootstrap-only work. Its screened
/// permutation maxima must be computed on the corresponding device.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_expanded_family_with_source_limit(
    profile: PrecisionProfile,
    source_features: CpuPrecisionSlice<'_>,
    rows: usize,
    source_cols: usize,
    target: CpuPrecisionSlice<'_>,
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    source_limit: Option<u32>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    validate_expanded_decision_path_request(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        observed_paths,
        selected_combos,
        selected_observed,
        candidate_ids,
        metrics,
        search,
    )?;
    if !matches!(
        params.backend_kind,
        GAFIME_BACKEND_CPU
            | gafime_types::GAFIME_BACKEND_CUDA
            | gafime_types::GAFIME_BACKEND_ROCM
            | gafime_types::GAFIME_BACKEND_METAL
    ) {
        return Err(OrchestratorError::InvalidPlan(
            "unknown expanded decision-path observation backend",
        ));
    }
    if source_limit.is_some()
        && params.permutation_tests > 0
        && params.backend_kind != GAFIME_BACKEND_CPU
    {
        return Err(OrchestratorError::InvalidPlan(
            "GPU decision-path source screening requires device scoring",
        ));
    }
    if selected_combos.is_empty() {
        return Ok(Vec::new());
    }

    let screen = if let Some(limit) = source_limit.filter(|_| params.permutation_tests > 0) {
        let candidates = if limit == 0 || search.discovery.max_paths == 0 {
            Vec::new()
        } else {
            legacy_unary_feature_order(
                search.base_candidate_cols,
                search.max_combinations_per_arity,
                search.planning_seed_words,
            )
        };
        Some(DiscoveryScreen {
            candidates: candidates.into_boxed_slice(),
            limit: limit as usize,
        })
    } else {
        None
    };

    match (profile, source_features, target) {
        (
            PrecisionProfile::Fp32,
            CpuPrecisionSlice::F32(source_features),
            CpuPrecisionSlice::F32(target),
        ) => evaluate_expanded_decision_path_f32(
            PrecisionProfile::Fp32,
            source_features,
            rows,
            source_cols,
            target,
            observed_paths,
            selected_combos,
            selected_observed,
            candidate_ids,
            metrics,
            params,
            search,
            screen.as_ref(),
        ),
        (
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(source_features),
            CpuPrecisionSlice::F32(target),
        ) => evaluate_expanded_decision_path_mixed(
            source_features,
            rows,
            source_cols,
            target,
            observed_paths,
            selected_combos,
            selected_observed,
            candidate_ids,
            metrics,
            params,
            search,
            screen.as_ref(),
        ),
        (
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(source_features),
            CpuPrecisionSlice::F64(target),
        ) => evaluate_expanded_decision_path_f64(
            source_features,
            rows,
            source_cols,
            target,
            observed_paths,
            selected_combos,
            selected_observed,
            candidate_ids,
            metrics,
            params,
            search,
            screen.as_ref(),
        ),
        _ => Err(OrchestratorError::InvalidPlan(
            "expanded decision-path significance storage dtype does not match the requested precision profile",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_expanded_decision_path_request(
    profile: PrecisionProfile,
    source_features: CpuPrecisionSlice<'_>,
    rows: usize,
    source_cols: usize,
    target: CpuPrecisionSlice<'_>,
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<()> {
    if rows == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path significance requires at least one row",
        ));
    }
    let expected = rows
        .checked_mul(source_cols)
        .ok_or(OrchestratorError::InvalidPlan(
            "expanded decision-path source shape exceeds host address space",
        ))?;
    if source_features.len() != expected || target.len() != rows {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path source input does not match the declared shape",
        ));
    }
    let base_candidate_cols = usize::try_from(search.base_candidate_cols).map_err(|_| {
        OrchestratorError::InvalidPlan(
            "expanded decision-path base candidate count exceeds host address space",
        )
    })?;
    if base_candidate_cols == 0 || base_candidate_cols > source_cols {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path base candidate prefix is outside the source matrix",
        ));
    }
    if search.max_arity == 0 || search.max_combinations_per_arity == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path continuous planner requires non-zero arity and limit",
        ));
    }
    let mut seen_discovery_features = HashSet::with_capacity(search.discovery_features.len());
    if search.discovery_features.iter().any(|&feature| {
        feature as usize >= base_candidate_cols || !seen_discovery_features.insert(feature)
    }) {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path discovery feature is invalid or duplicated",
        ));
    }

    let observed_cols = base_candidate_cols
        .checked_add(observed_paths.len())
        .ok_or(OrchestratorError::InvalidPlan(
            "expanded decision-path observed column count overflows",
        ))?;
    if observed_cols > u32::MAX as usize {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path observed column count exceeds u32",
        ));
    }
    for path in observed_paths {
        if path.nodes.is_empty()
            || path.nodes.iter().any(|node| {
                node.feature as usize >= base_candidate_cols
                    || !precision_path_threshold_matches(profile, node.threshold)
            })
            || !precision_path_gain_matches(profile, path.gain)
        {
            return Err(OrchestratorError::InvalidPlan(
                "expanded decision-path observed path does not match the profile/base prefix",
            ));
        }
    }

    if selected_combos.len() != selected_observed.len()
        || selected_combos.len() != candidate_ids.len()
    {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path selected combos, observed metrics, and candidate ids differ in length",
        ));
    }
    if !selected_combos.is_empty() && metrics.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path selected rows require metrics",
        ));
    }
    let mut seen_candidate_ids = HashSet::with_capacity(candidate_ids.len());
    if candidate_ids
        .iter()
        .any(|&candidate_id| !seen_candidate_ids.insert(candidate_id))
    {
        return Err(OrchestratorError::InvalidPlan(
            "expanded decision-path selected candidate ids must be unique",
        ));
    }
    let unary_features = legacy_unary_feature_order(
        observed_cols as u32,
        search.max_combinations_per_arity,
        search.planning_seed_words,
    );
    let higher_enabled = expanded_decision_path_uses_higher_order(search, &unary_features);
    for (combo, observed) in selected_combos.iter().zip(selected_observed) {
        let mut combo_features = HashSet::with_capacity(combo.len());
        if combo.is_empty()
            || combo.len() > search.max_arity.min(observed_cols as u32) as usize
            || combo.iter().any(|&feature| {
                feature as usize >= observed_cols || !combo_features.insert(feature)
            })
        {
            return Err(OrchestratorError::InvalidPlan(
                "expanded decision-path selected combo is outside the observed continuous family",
            ));
        }
        if combo.len() == 1 && !unary_features.contains(&combo[0]) {
            return Err(OrchestratorError::InvalidPlan(
                "expanded decision-path selected unary is absent from the observed plan",
            ));
        }
        if combo.len() > 1 && !higher_enabled {
            return Err(OrchestratorError::InvalidPlan(
                "expanded decision-path selected higher-order combo is absent from the observed plan",
            ));
        }
        let observed_width_matches_profile = match (profile, observed) {
            (PrecisionProfile::Fp32, CpuPrecisionValues::F32(values)) => {
                values.len() == metrics.len()
            }
            (PrecisionProfile::Mixed | PrecisionProfile::Fp64, CpuPrecisionValues::F64(values)) => {
                values.len() == metrics.len()
            }
            _ => false,
        };
        if !observed_width_matches_profile {
            return Err(OrchestratorError::InvalidPlan(
                "expanded decision-path observed metric oracle does not match the profile result lane",
            ));
        }
    }

    match (profile, source_features, target) {
        (PrecisionProfile::Fp32, CpuPrecisionSlice::F32(_), CpuPrecisionSlice::F32(_))
        | (PrecisionProfile::Mixed, CpuPrecisionSlice::F32(_), CpuPrecisionSlice::F32(_))
        | (PrecisionProfile::Fp64, CpuPrecisionSlice::F64(_), CpuPrecisionSlice::F64(_)) => Ok(()),
        _ => Err(OrchestratorError::InvalidPlan(
            "expanded decision-path input dtype does not match the requested precision profile",
        )),
    }
}

fn precision_path_threshold_matches(profile: PrecisionProfile, value: CpuPrecisionScalar) -> bool {
    matches!(
        (profile, value),
        (
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed,
            CpuPrecisionScalar::F32(_)
        ) | (PrecisionProfile::Fp64, CpuPrecisionScalar::F64(_))
    )
}

fn precision_path_gain_matches(profile: PrecisionProfile, value: CpuPrecisionScalar) -> bool {
    matches!(
        (profile, value),
        (PrecisionProfile::Fp32, CpuPrecisionScalar::F32(_))
            | (
                PrecisionProfile::Mixed | PrecisionProfile::Fp64,
                CpuPrecisionScalar::F64(_)
            )
    )
}

fn expanded_decision_path_uses_higher_order(
    search: &ExpandedDecisionPathSearchSpec<'_>,
    unary_features: &[u32],
) -> bool {
    search.max_arity >= 2 && search.top_features_for_higher_arity >= 2 && unary_features.len() >= 2
}

// A capped source pool is independent of the target. Only the pool may be
// shared across draws. The strengths and discovery order belong to one draw.
struct DiscoveryScreen {
    candidates: Box<[u32]>,
    limit: usize,
}

fn discovery_features_for_draw<'a, T: PartialOrd>(
    screen: Option<&DiscoveryScreen>,
    fixed: &'a [u32],
    profile: PrecisionProfile,
    mut score: impl FnMut(usize, &mut precision::PrecisionScoreScratch) -> OrchestratorResult<T>,
) -> OrchestratorResult<Cow<'a, [u32]>> {
    let Some(screen) = screen else {
        return Ok(Cow::Borrowed(fixed));
    };
    if screen.candidates.is_empty() {
        return Ok(Cow::Borrowed(&[]));
    }
    // The observed matrix already contains every original candidate column.
    // Score those signals against the shuffled target, bypassing resident
    // target caches. Reuse one scratch and release it before tree discovery.
    let mut scratch = precision::PrecisionScoreScratch::new(profile);
    let mut ranked = Vec::with_capacity(screen.candidates.len());
    for &feature in screen.candidates.iter() {
        ranked.push((feature, score(feature as usize, &mut scratch)?));
    }
    // Core inserts by feature ID before its stable strength sort. This total
    // ordering preserves those ties, including zeros and the invalid tail.
    ranked.sort_unstable_by(|(i, a), (j, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| i.cmp(j))
    });
    Ok(Cow::Owned(
        ranked
            .iter()
            .take(screen.limit)
            .map(|(feature, _)| *feature)
            .collect(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_expanded_decision_path_f32(
    profile: PrecisionProfile,
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    screen: Option<&DiscoveryScreen>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let observed_matrix = build_expanded_decision_path_matrix_f32(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        observed_paths,
        search,
    )?;
    let observed = precision_observed_f32(selected_observed)?;
    finish_precision_f32(
        &SelectedCombos {
            matrix: &observed_matrix,
            combos: selected_combos,
        },
        target,
        &observed,
        candidate_ids,
        metrics,
        params,
        OrderFamily::default(),
        |permuted, budget| {
            let sources = discovery_features_for_draw(
                screen,
                search.discovery_features,
                profile,
                |feature, scratch| {
                    let signal = observed_matrix.column_f32(feature).ok_or(
                        OrchestratorError::InvalidPlan("missing f32 decision-path source column"),
                    )?;
                    let scores =
                        score_all_f32_into(profile, signal, permuted, metrics, params, scratch);
                    Ok(screening_strength(scores, metrics))
                },
            )?;
            let search = &ExpandedDecisionPathSearchSpec {
                discovery_features: &sources,
                ..*search
            };
            let null_matrix = rediscover_expanded_decision_path_matrix_f32(
                profile,
                source_features,
                rows,
                source_cols,
                permuted,
                search,
            )?;
            expanded_decision_path_maxima_f32(
                &null_matrix,
                permuted,
                metrics,
                params,
                search,
                budget,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_expanded_decision_path_mixed(
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    screen: Option<&DiscoveryScreen>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let observed_matrix = build_expanded_decision_path_matrix_f32(
        PrecisionProfile::Mixed,
        source_features,
        rows,
        source_cols,
        target,
        observed_paths,
        search,
    )?;
    let observed = precision_observed_f64(selected_observed)?;
    finish_precision_mixed(
        &SelectedCombos {
            matrix: &observed_matrix,
            combos: selected_combos,
        },
        target,
        &observed,
        candidate_ids,
        metrics,
        params,
        OrderFamily::default(),
        |permuted, budget| {
            let sources = discovery_features_for_draw(
                screen,
                search.discovery_features,
                PrecisionProfile::Mixed,
                |feature, scratch| {
                    let signal = observed_matrix.column_f32(feature).ok_or(
                        OrchestratorError::InvalidPlan("missing f32 decision-path source column"),
                    )?;
                    let scores = score_all_f64_from_f32_into(
                        PrecisionProfile::Mixed,
                        signal,
                        permuted,
                        metrics,
                        params,
                        scratch,
                    );
                    Ok(precision_screening_strength_f64(scores, metrics))
                },
            )?;
            let search = &ExpandedDecisionPathSearchSpec {
                discovery_features: &sources,
                ..*search
            };
            let null_matrix = rediscover_expanded_decision_path_matrix_f32(
                PrecisionProfile::Mixed,
                source_features,
                rows,
                source_cols,
                permuted,
                search,
            )?;
            expanded_decision_path_maxima_mixed(
                &null_matrix,
                permuted,
                metrics,
                params,
                search,
                budget,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_expanded_decision_path_f64(
    source_features: &[f64],
    rows: usize,
    source_cols: usize,
    target: &[f64],
    observed_paths: &[PrecisionDecisionPath],
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    screen: Option<&DiscoveryScreen>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let observed_matrix = build_expanded_decision_path_matrix_f64(
        source_features,
        rows,
        source_cols,
        target,
        observed_paths,
        search,
    )?;
    let observed = precision_observed_f64(selected_observed)?;
    finish_precision_f64(
        &SelectedCombos {
            matrix: &observed_matrix,
            combos: selected_combos,
        },
        target,
        &observed,
        candidate_ids,
        metrics,
        params,
        OrderFamily::default(),
        |permuted, budget| {
            let sources = discovery_features_for_draw(
                screen,
                search.discovery_features,
                PrecisionProfile::Fp64,
                |feature, scratch| {
                    let signal = observed_matrix.column_f64(feature).ok_or(
                        OrchestratorError::InvalidPlan("missing f64 decision-path source column"),
                    )?;
                    let scores = score_all_f64_into(
                        PrecisionProfile::Fp64,
                        signal,
                        permuted,
                        metrics,
                        params,
                        scratch,
                    );
                    Ok(precision_screening_strength_f64(scores, metrics))
                },
            )?;
            let search = &ExpandedDecisionPathSearchSpec {
                discovery_features: &sources,
                ..*search
            };
            let null_matrix = rediscover_expanded_decision_path_matrix_f64(
                source_features,
                rows,
                source_cols,
                permuted,
                search,
            )?;
            expanded_decision_path_maxima_f64(
                &null_matrix,
                permuted,
                metrics,
                params,
                search,
                budget,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn rediscover_expanded_decision_path_matrix_f32(
    profile: PrecisionProfile,
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    let paths = rediscover_expanded_decision_paths_f32(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        search,
    )?;
    build_expanded_decision_path_matrix_f32_with_parallelism(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        &paths,
        search,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn rediscover_expanded_decision_path_matrix_f64(
    source_features: &[f64],
    rows: usize,
    source_cols: usize,
    target: &[f64],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    let paths =
        rediscover_expanded_decision_paths_f64(source_features, rows, source_cols, target, search)?;
    build_expanded_decision_path_matrix_f64_with_parallelism(
        source_features,
        rows,
        source_cols,
        target,
        &paths,
        search,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn rediscover_expanded_decision_paths_f32(
    profile: PrecisionProfile,
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<Vec<PrecisionDecisionPath>> {
    if search.discovery_features.is_empty() || search.discovery.max_paths == 0 {
        return Ok(Vec::new());
    }
    let mut discovery_columns = Vec::with_capacity(
        rows.checked_mul(search.discovery_features.len())
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path discovery selection exceeds host address space",
            ))?,
    );
    for &feature in search.discovery_features {
        let feature = feature as usize;
        for row in 0..rows {
            discovery_columns.push(source_features[row * source_cols + feature]);
        }
    }
    let mut paths = find_decision_paths_precision(
        profile,
        CpuPrecisionSlice::F32(&discovery_columns),
        rows,
        search.discovery_features.len(),
        CpuPrecisionSlice::F32(target),
        &search.discovery,
    )?;
    remap_expanded_decision_path_nodes(&mut paths, search.discovery_features)?;
    Ok(paths)
}

#[allow(clippy::too_many_arguments)]
fn rediscover_expanded_decision_paths_f64(
    source_features: &[f64],
    rows: usize,
    source_cols: usize,
    target: &[f64],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<Vec<PrecisionDecisionPath>> {
    if search.discovery_features.is_empty() || search.discovery.max_paths == 0 {
        return Ok(Vec::new());
    }
    let mut discovery_columns = Vec::with_capacity(
        rows.checked_mul(search.discovery_features.len())
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path discovery selection exceeds host address space",
            ))?,
    );
    for &feature in search.discovery_features {
        let feature = feature as usize;
        for row in 0..rows {
            discovery_columns.push(source_features[row * source_cols + feature]);
        }
    }
    let mut paths = find_decision_paths_precision(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(&discovery_columns),
        rows,
        search.discovery_features.len(),
        CpuPrecisionSlice::F64(target),
        &search.discovery,
    )?;
    remap_expanded_decision_path_nodes(&mut paths, search.discovery_features)?;
    Ok(paths)
}

fn remap_expanded_decision_path_nodes(
    paths: &mut [PrecisionDecisionPath],
    discovery_features: &[u32],
) -> OrchestratorResult<()> {
    for path in paths.iter_mut() {
        for node in &mut path.nodes {
            node.feature = discovery_features
                .get(node.feature as usize)
                .copied()
                .ok_or(OrchestratorError::InvalidPlan(
                    "expanded decision-path discovery returned an out-of-range feature",
                ))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_expanded_decision_path_matrix_f32(
    profile: PrecisionProfile,
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    paths: &[PrecisionDecisionPath],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    build_expanded_decision_path_matrix_f32_with_parallelism(
        profile,
        source_features,
        rows,
        source_cols,
        target,
        paths,
        search,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_expanded_decision_path_matrix_f32_with_parallelism(
    profile: PrecisionProfile,
    source_features: &[f32],
    rows: usize,
    source_cols: usize,
    target: &[f32],
    paths: &[PrecisionDecisionPath],
    search: &ExpandedDecisionPathSearchSpec<'_>,
    parallelize: bool,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    let base_candidate_cols = search.base_candidate_cols as usize;
    let expanded_cols =
        base_candidate_cols
            .checked_add(paths.len())
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path column count overflows",
            ))?;
    let capacity = rows
        .checked_mul(expanded_cols)
        .ok_or(OrchestratorError::InvalidPlan(
            "expanded decision-path matrix exceeds host address space",
        ))?;
    let base_capacity =
        rows.checked_mul(base_candidate_cols)
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path base matrix exceeds host address space",
            ))?;
    let mut base_columns = vec![0.0f32; base_capacity];
    if parallelize && rows > 0 {
        base_columns
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(feature, column)| {
                for (row, value) in column.iter_mut().enumerate() {
                    *value = source_features[row * source_cols + feature];
                }
            });
    } else {
        for feature in 0..base_candidate_cols {
            for row in 0..rows {
                base_columns[feature * rows + row] = source_features[row * source_cols + feature];
            }
        }
    }
    let materialize_membership = |path: &PrecisionDecisionPath| {
        let CpuPrecisionValues::F32(values) = path_membership_precision(
            profile,
            CpuPrecisionSlice::F32(&base_columns),
            rows,
            &path.nodes,
        )?
        else {
            return Err(OrchestratorError::InvalidPlan(
                "f32 expanded decision-path membership received f64 storage",
            ));
        };
        Ok(values)
    };
    let memberships = if parallelize {
        paths
            .par_iter()
            .map(materialize_membership)
            .collect::<OrchestratorResult<Vec<_>>>()?
    } else {
        paths
            .iter()
            .map(materialize_membership)
            .collect::<OrchestratorResult<Vec<_>>>()?
    };
    let mut expanded = vec![0.0f32; capacity];
    let fill_row = |row: usize, output: &mut [f32]| {
        let source_start = row * source_cols;
        output[..base_candidate_cols]
            .copy_from_slice(&source_features[source_start..source_start + base_candidate_cols]);
        for (slot, membership) in output[base_candidate_cols..].iter_mut().zip(&memberships) {
            *slot = membership[row];
        }
    };
    if parallelize && expanded_cols > 0 {
        expanded
            .par_chunks_mut(expanded_cols)
            .enumerate()
            .for_each(|(row, output)| fill_row(row, output));
    } else {
        for (row, output) in expanded.chunks_mut(expanded_cols.max(1)).enumerate() {
            if expanded_cols > 0 {
                fill_row(row, output);
            }
        }
    }
    let rows = u64::try_from(rows).map_err(|_| {
        OrchestratorError::InvalidPlan("expanded decision-path row count exceeds u64")
    })?;
    let cols = u32::try_from(expanded_cols).map_err(|_| {
        OrchestratorError::InvalidPlan("expanded decision-path column count exceeds u32")
    })?;
    CpuPrecisionMatrix::from_row_major_f32(profile, rows, cols, expanded, target.to_vec())
}

#[allow(clippy::too_many_arguments)]
fn build_expanded_decision_path_matrix_f64(
    source_features: &[f64],
    rows: usize,
    source_cols: usize,
    target: &[f64],
    paths: &[PrecisionDecisionPath],
    search: &ExpandedDecisionPathSearchSpec<'_>,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    build_expanded_decision_path_matrix_f64_with_parallelism(
        source_features,
        rows,
        source_cols,
        target,
        paths,
        search,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_expanded_decision_path_matrix_f64_with_parallelism(
    source_features: &[f64],
    rows: usize,
    source_cols: usize,
    target: &[f64],
    paths: &[PrecisionDecisionPath],
    search: &ExpandedDecisionPathSearchSpec<'_>,
    parallelize: bool,
) -> OrchestratorResult<CpuPrecisionMatrix> {
    let base_candidate_cols = search.base_candidate_cols as usize;
    let expanded_cols =
        base_candidate_cols
            .checked_add(paths.len())
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path column count overflows",
            ))?;
    let capacity = rows
        .checked_mul(expanded_cols)
        .ok_or(OrchestratorError::InvalidPlan(
            "expanded decision-path matrix exceeds host address space",
        ))?;
    let base_capacity =
        rows.checked_mul(base_candidate_cols)
            .ok_or(OrchestratorError::InvalidPlan(
                "expanded decision-path base matrix exceeds host address space",
            ))?;
    let mut base_columns = vec![0.0f64; base_capacity];
    if parallelize && rows > 0 {
        base_columns
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(feature, column)| {
                for (row, value) in column.iter_mut().enumerate() {
                    *value = source_features[row * source_cols + feature];
                }
            });
    } else {
        for feature in 0..base_candidate_cols {
            for row in 0..rows {
                base_columns[feature * rows + row] = source_features[row * source_cols + feature];
            }
        }
    }
    let materialize_membership = |path: &PrecisionDecisionPath| {
        let CpuPrecisionValues::F64(values) = path_membership_precision(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(&base_columns),
            rows,
            &path.nodes,
        )?
        else {
            return Err(OrchestratorError::InvalidPlan(
                "fp64 expanded decision-path membership received f32 storage",
            ));
        };
        Ok(values)
    };
    let memberships = if parallelize {
        paths
            .par_iter()
            .map(materialize_membership)
            .collect::<OrchestratorResult<Vec<_>>>()?
    } else {
        paths
            .iter()
            .map(materialize_membership)
            .collect::<OrchestratorResult<Vec<_>>>()?
    };
    let mut expanded = vec![0.0f64; capacity];
    let fill_row = |row: usize, output: &mut [f64]| {
        let source_start = row * source_cols;
        output[..base_candidate_cols]
            .copy_from_slice(&source_features[source_start..source_start + base_candidate_cols]);
        for (slot, membership) in output[base_candidate_cols..].iter_mut().zip(&memberships) {
            *slot = membership[row];
        }
    };
    if parallelize && expanded_cols > 0 {
        expanded
            .par_chunks_mut(expanded_cols)
            .enumerate()
            .for_each(|(row, output)| fill_row(row, output));
    } else {
        for (row, output) in expanded.chunks_mut(expanded_cols.max(1)).enumerate() {
            if expanded_cols > 0 {
                fill_row(row, output);
            }
        }
    }
    let rows = u64::try_from(rows).map_err(|_| {
        OrchestratorError::InvalidPlan("expanded decision-path row count exceeds u64")
    })?;
    let cols = u32::try_from(expanded_cols).map_err(|_| {
        OrchestratorError::InvalidPlan("expanded decision-path column count exceeds u32")
    })?;
    CpuPrecisionMatrix::from_row_major_f64(
        PrecisionProfile::Fp64,
        rows,
        cols,
        expanded,
        target.to_vec(),
    )
}

fn expanded_decision_path_maxima_f32(
    matrix: &CpuPrecisionMatrix,
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f32>> {
    let unary_features = legacy_unary_feature_order(
        matrix.cols(),
        search.max_combinations_per_arity,
        search.planning_seed_words,
    );
    if expanded_decision_path_uses_higher_order(search, &unary_features) {
        let adaptive = AdaptiveSearchSpec {
            unary_features: &unary_features,
            candidate_feature_count: matrix.cols(),
            max_arity: search.max_arity,
            max_combinations_per_arity: search.max_combinations_per_arity,
            top_features_for_higher_arity: search.top_features_for_higher_arity,
            planning_seed_words: search.planning_seed_words,
        };
        let adaptive = AdaptiveScreening::new(adaptive, false);
        return adaptive_precision_maxima_f32(matrix, target, metrics, params, &adaptive, budget);
    }
    let mut maxima = vec![f32::NEG_INFINITY; metrics.len()];
    let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32);
    for feature in unary_features {
        let signal = matrix
            .column_f32(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "fp32 expanded decision-path null has f64 resident columns",
            ))?;
        let scores = score_all_f32_into(
            PrecisionProfile::Fp32,
            signal,
            target,
            metrics,
            params,
            &mut score_scratch,
        );
        update_precision_max_f32(&mut maxima, scores, metrics);
    }
    Ok(maxima)
}

fn expanded_decision_path_maxima_mixed(
    matrix: &CpuPrecisionMatrix,
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let unary_features = legacy_unary_feature_order(
        matrix.cols(),
        search.max_combinations_per_arity,
        search.planning_seed_words,
    );
    if expanded_decision_path_uses_higher_order(search, &unary_features) {
        let adaptive = AdaptiveSearchSpec {
            unary_features: &unary_features,
            candidate_feature_count: matrix.cols(),
            max_arity: search.max_arity,
            max_combinations_per_arity: search.max_combinations_per_arity,
            top_features_for_higher_arity: search.top_features_for_higher_arity,
            planning_seed_words: search.planning_seed_words,
        };
        let adaptive = AdaptiveScreening::new(adaptive, false);
        return adaptive_precision_maxima_mixed(matrix, target, metrics, params, &adaptive, budget);
    }
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed);
    for feature in unary_features {
        let signal = matrix
            .column_f32(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "mixed expanded decision-path null has f64 resident columns",
            ))?;
        let scores = score_all_f64_from_f32_into(
            PrecisionProfile::Mixed,
            signal,
            target,
            metrics,
            params,
            &mut score_scratch,
        );
        update_precision_max_f64(&mut maxima, scores, metrics);
    }
    Ok(maxima)
}

fn expanded_decision_path_maxima_f64(
    matrix: &CpuPrecisionMatrix,
    target: &[f64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &ExpandedDecisionPathSearchSpec<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let unary_features = legacy_unary_feature_order(
        matrix.cols(),
        search.max_combinations_per_arity,
        search.planning_seed_words,
    );
    if expanded_decision_path_uses_higher_order(search, &unary_features) {
        let adaptive = AdaptiveSearchSpec {
            unary_features: &unary_features,
            candidate_feature_count: matrix.cols(),
            max_arity: search.max_arity,
            max_combinations_per_arity: search.max_combinations_per_arity,
            top_features_for_higher_arity: search.top_features_for_higher_arity,
            planning_seed_words: search.planning_seed_words,
        };
        let adaptive = AdaptiveScreening::new(adaptive, false);
        return adaptive_precision_maxima_f64(matrix, target, metrics, params, &adaptive, budget);
    }
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64);
    for feature in unary_features {
        let signal = matrix
            .column_f64(feature as usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "fp64 expanded decision-path null has f32 resident columns",
            ))?;
        let scores = score_all_f64_into(
            PrecisionProfile::Fp64,
            signal,
            target,
            metrics,
            params,
            &mut score_scratch,
        );
        update_precision_max_f64(&mut maxima, scores, metrics);
    }
    Ok(maxima)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_precision_decision_paths_f32(
    columns: &[f32],
    rows: usize,
    cols: usize,
    target: &[f32],
    observed_paths: &[PrecisionDecisionPath],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    discovery: &DecisionPathParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let signals = observed_paths
        .par_iter()
        .map(|path| {
            let CpuPrecisionValues::F32(values) = path_membership_precision(
                PrecisionProfile::Fp32,
                CpuPrecisionSlice::F32(columns),
                rows,
                &path.nodes,
            )?
            else {
                return Err(OrchestratorError::InvalidPlan(
                    "fp32 decision-path significance received f64 membership",
                ));
            };
            Ok(values)
        })
        .collect::<OrchestratorResult<Vec<_>>>()?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32),
            |scratch, signal| {
                score_all_f32_into(
                    PrecisionProfile::Fp32,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f32(
        params.permutation_tests,
        &observed,
        metrics,
        "fp32 decision-path significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f32(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let null_paths = find_decision_paths_precision(
                PrecisionProfile::Fp32,
                CpuPrecisionSlice::F32(columns),
                rows,
                cols,
                CpuPrecisionSlice::F32(&permuted),
                discovery,
            )?;
            let mut maximums = vec![f32::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32);
            for path in &null_paths {
                let CpuPrecisionValues::F32(signal) = path_membership_precision(
                    PrecisionProfile::Fp32,
                    CpuPrecisionSlice::F32(columns),
                    rows,
                    &path.nodes,
                )?
                else {
                    return Err(OrchestratorError::InvalidPlan(
                        "fp32 decision-path null received f64 membership",
                    ));
                };
                let scores = score_all_f32_into(
                    PrecisionProfile::Fp32,
                    &signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f32(&mut maximums, scores, metrics);
            }
            Ok(maximums)
        },
    )?;
    let bootstrap = bootstrap_all_f32(
        PrecisionProfile::Fp32,
        signals.as_slice(),
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F32(if params.permutation_tests == 0 {
                    vec![f32::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f32(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F32(means),
                stds: CpuPrecisionValues::F32(stds),
            },
        )
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_precision_decision_paths_mixed(
    columns: &[f32],
    rows: usize,
    cols: usize,
    target: &[f32],
    observed_paths: &[PrecisionDecisionPath],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    discovery: &DecisionPathParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let signals = observed_paths
        .par_iter()
        .map(|path| {
            let CpuPrecisionValues::F32(values) = path_membership_precision(
                PrecisionProfile::Mixed,
                CpuPrecisionSlice::F32(columns),
                rows,
                &path.nodes,
            )?
            else {
                return Err(OrchestratorError::InvalidPlan(
                    "mixed decision-path significance received f64 membership",
                ));
            };
            Ok(values)
        })
        .collect::<OrchestratorResult<Vec<_>>>()?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed),
            |scratch, signal| {
                score_all_f64_from_f32_into(
                    PrecisionProfile::Mixed,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        &observed,
        metrics,
        "mixed decision-path significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f32(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let null_paths = find_decision_paths_precision(
                PrecisionProfile::Mixed,
                CpuPrecisionSlice::F32(columns),
                rows,
                cols,
                CpuPrecisionSlice::F32(&permuted),
                discovery,
            )?;
            let mut maximums = vec![f64::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed);
            for path in &null_paths {
                let CpuPrecisionValues::F32(signal) = path_membership_precision(
                    PrecisionProfile::Mixed,
                    CpuPrecisionSlice::F32(columns),
                    rows,
                    &path.nodes,
                )?
                else {
                    return Err(OrchestratorError::InvalidPlan(
                        "mixed decision-path null received f64 membership",
                    ));
                };
                let scores = score_all_f64_from_f32_into(
                    PrecisionProfile::Mixed,
                    &signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f64(&mut maximums, scores, metrics);
            }
            Ok(maximums)
        },
    )?;
    let bootstrap = bootstrap_all_f64_from_f32(
        PrecisionProfile::Mixed,
        signals.as_slice(),
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(if params.permutation_tests == 0 {
                    vec![f64::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            },
        )
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_precision_decision_paths_f64(
    columns: &[f64],
    rows: usize,
    cols: usize,
    target: &[f64],
    observed_paths: &[PrecisionDecisionPath],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    discovery: &DecisionPathParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let signals = observed_paths
        .par_iter()
        .map(|path| {
            let CpuPrecisionValues::F64(values) = path_membership_precision(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(columns),
                rows,
                &path.nodes,
            )?
            else {
                return Err(OrchestratorError::InvalidPlan(
                    "fp64 decision-path significance received f32 membership",
                ));
            };
            Ok(values)
        })
        .collect::<OrchestratorResult<Vec<_>>>()?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64),
            |scratch, signal| {
                score_all_f64_into(
                    PrecisionProfile::Fp64,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        &observed,
        metrics,
        "fp64 decision-path significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f64(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let null_paths = find_decision_paths_precision(
                PrecisionProfile::Fp64,
                CpuPrecisionSlice::F64(columns),
                rows,
                cols,
                CpuPrecisionSlice::F64(&permuted),
                discovery,
            )?;
            let mut maximums = vec![f64::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64);
            for path in &null_paths {
                let CpuPrecisionValues::F64(signal) = path_membership_precision(
                    PrecisionProfile::Fp64,
                    CpuPrecisionSlice::F64(columns),
                    rows,
                    &path.nodes,
                )?
                else {
                    return Err(OrchestratorError::InvalidPlan(
                        "fp64 decision-path null received f32 membership",
                    ));
                };
                let scores = score_all_f64_into(
                    PrecisionProfile::Fp64,
                    &signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f64(&mut maximums, scores, metrics);
            }
            Ok(maximums)
        },
    )?;
    let bootstrap = bootstrap_all_f64(
        PrecisionProfile::Fp64,
        signals.as_slice(),
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(if params.permutation_tests == 0 {
                    vec![f64::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            },
        )
        .collect())
}

fn evaluate_precision_f32(
    signals: &[&[f32]],
    target: &[f32],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    validate_bootstrap_candidates(signals.len(), candidate_ids)?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32),
            |scratch, signal| {
                score_all_f32_into(
                    PrecisionProfile::Fp32,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f32(
        params.permutation_tests,
        &observed,
        metrics,
        "fp32 precision significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f32(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let mut maxima = vec![f32::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32);
            for signal in signals {
                let scores = score_all_f32_into(
                    PrecisionProfile::Fp32,
                    signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f32(&mut maxima, scores, metrics);
            }
            Ok(maxima)
        },
    )?;
    let bootstrap = bootstrap_all_f32(
        PrecisionProfile::Fp32,
        signals,
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(|(candidate, (means, stds))| {
            let pvalues = if params.permutation_tests == 0 {
                vec![f32::NAN; metrics.len()]
            } else {
                exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                    .iter()
                    .map(|&count| permutation_pvalue_f32(count, params.permutation_tests))
                    .collect()
            };
            PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F32(pvalues),
                means: CpuPrecisionValues::F32(means),
                stds: CpuPrecisionValues::F32(stds),
            }
        })
        .collect())
}

fn evaluate_precision_mixed(
    signals: &[&[f32]],
    target: &[f32],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    validate_bootstrap_candidates(signals.len(), candidate_ids)?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed),
            |scratch, signal| {
                score_all_f64_from_f32_into(
                    PrecisionProfile::Mixed,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        &observed,
        metrics,
        "mixed precision significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f32(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed);
            for signal in signals {
                let scores = score_all_f64_from_f32_into(
                    PrecisionProfile::Mixed,
                    signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f64(&mut maxima, scores, metrics);
            }
            Ok(maxima)
        },
    )?;
    let bootstrap = bootstrap_all_f64_from_f32(
        PrecisionProfile::Mixed,
        signals,
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(|(candidate, (means, stds))| {
            let pvalues = if params.permutation_tests == 0 {
                vec![f64::NAN; metrics.len()]
            } else {
                exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                    .iter()
                    .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                    .collect()
            };
            PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(pvalues),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            }
        })
        .collect())
}

fn evaluate_precision_f64(
    signals: &[&[f64]],
    target: &[f64],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    validate_bootstrap_candidates(signals.len(), candidate_ids)?;
    let observed = signals
        .par_iter()
        .map_init(
            || precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64),
            |scratch, signal| {
                score_all_f64_into(
                    PrecisionProfile::Fp64,
                    signal,
                    target,
                    metrics,
                    params,
                    scratch,
                )
                .to_vec()
            },
        )
        .collect::<Vec<_>>();
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        &observed,
        metrics,
        "fp64 precision significance maxT width does not match metrics",
        |permutation| {
            let permuted = shuffle_f64(
                target,
                mix_seed(params.random_seed, 0xA5A5_A5A5, u64::from(permutation)),
            );
            let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
            let mut score_scratch = precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64);
            for signal in signals {
                let scores = score_all_f64_into(
                    PrecisionProfile::Fp64,
                    signal,
                    &permuted,
                    metrics,
                    params,
                    &mut score_scratch,
                );
                update_precision_max_f64(&mut maxima, scores, metrics);
            }
            Ok(maxima)
        },
    )?;
    let bootstrap = bootstrap_all_f64(
        PrecisionProfile::Fp64,
        signals,
        target,
        metrics,
        params,
        candidate_ids,
    )?;
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(|(candidate, (means, stds))| {
            let pvalues = if params.permutation_tests == 0 {
                vec![f64::NAN; metrics.len()]
            } else {
                exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                    .iter()
                    .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                    .collect()
            };
            PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(pvalues),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            }
        })
        .collect())
}

#[cfg(test)]
fn score_all_f32(
    profile: PrecisionProfile,
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> Vec<f32> {
    let mut scratch = precision::PrecisionScoreScratch::new(profile);
    score_all_f32_into(profile, signal, target, metrics, params, &mut scratch).to_vec()
}

fn score_all_f32_into<'a>(
    profile: PrecisionProfile,
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    scratch: &'a mut precision::PrecisionScoreScratch,
) -> &'a [f32] {
    let CpuPrecisionSlice::F32(scores) = precision::score_precision_signal_metrics_into(
        profile,
        CpuPrecisionSlice::F32(signal),
        CpuPrecisionSlice::F32(target),
        metrics,
        significance_mi_bins(signal.len() as u64, params),
        significance_uses_fixed_width_mi(params),
        scratch,
    )
    .expect("profile-specialized fp32 significance signal is valid") else {
        unreachable!("fp32 profile must return fp32 scores")
    };
    scores
}

#[cfg(test)]
fn score_all_f64_from_f32(
    profile: PrecisionProfile,
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> Vec<f64> {
    let mut scratch = precision::PrecisionScoreScratch::new(profile);
    score_all_f64_from_f32_into(profile, signal, target, metrics, params, &mut scratch).to_vec()
}

fn score_all_f64_from_f32_into<'a>(
    profile: PrecisionProfile,
    signal: &[f32],
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    scratch: &'a mut precision::PrecisionScoreScratch,
) -> &'a [f64] {
    let CpuPrecisionSlice::F64(scores) = precision::score_precision_signal_metrics_into(
        profile,
        CpuPrecisionSlice::F32(signal),
        CpuPrecisionSlice::F32(target),
        metrics,
        significance_mi_bins(signal.len() as u64, params),
        significance_uses_fixed_width_mi(params),
        scratch,
    )
    .expect("profile-specialized mixed significance signal is valid") else {
        unreachable!("mixed profile must return fp64 scores")
    };
    scores
}

#[cfg(test)]
fn score_all_f64(
    profile: PrecisionProfile,
    signal: &[f64],
    target: &[f64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> Vec<f64> {
    let mut scratch = precision::PrecisionScoreScratch::new(profile);
    score_all_f64_into(profile, signal, target, metrics, params, &mut scratch).to_vec()
}

fn score_all_f64_into<'a>(
    profile: PrecisionProfile,
    signal: &[f64],
    target: &[f64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    scratch: &'a mut precision::PrecisionScoreScratch,
) -> &'a [f64] {
    let CpuPrecisionSlice::F64(scores) = precision::score_precision_signal_metrics_into(
        profile,
        CpuPrecisionSlice::F64(signal),
        CpuPrecisionSlice::F64(target),
        metrics,
        significance_mi_bins(signal.len() as u64, params),
        significance_uses_fixed_width_mi(params),
        scratch,
    )
    .expect("profile-specialized fp64 significance signal is valid") else {
        unreachable!("fp64 profile must return fp64 scores")
    };
    scores
}

/// Only a fixed or adaptively re-screened continuous family can
/// use pair orders. Rebuilt decision paths have different identities.
#[derive(Default)]
struct OrderFamily {
    eligible: Vec<u32>,
    pairs: PairOrders,
}

mod bootstrap_order;

/// Resolve a candidate once, before its serial repeat loop. Existing path and
/// signal callers supply materialized slices. Continuous families have already
/// validated the selected descriptors and own the observed metric values, so
/// maxT needs no copy of those candidates' row data.
trait BootstrapSignals<T>: Sync {
    /// A cached order belongs to one immutable generation. A generated
    /// target or other slice of equal length is not an identity witness.
    fn resident_matrix(&self, _target: &[T]) -> Option<&CpuPrecisionMatrix> {
        None
    }

    fn resident_order(&self, target: &[T]) -> Option<&AdaptiveTarget> {
        self.resident_matrix(target)?.adaptive_target().get()
    }

    fn unary_orders(
        &self,
        target: &[T],
        backend: BackendKind,
        budget: &mut precision::DrawOrderBudget,
        family: OrderFamily,
    ) -> Option<precision::UnaryOrders<'_>> {
        if backend != GAFIME_BACKEND_CPU {
            return None;
        }
        precision::UnaryOrders::for_permutations(
            budget,
            self.resident_matrix(target)?,
            family.eligible,
            family.pairs,
        )
    }

    fn candidate_count(&self) -> usize;
    fn signal<'a>(
        &'a self,
        candidate: usize,
        interaction: &'a mut Vec<T>,
    ) -> OrchestratorResult<&'a [T]>;
}

impl<T, S: AsRef<[T]> + Sync> BootstrapSignals<T> for [S] {
    fn candidate_count(&self) -> usize {
        self.len()
    }

    fn signal<'a>(&'a self, candidate: usize, _: &'a mut Vec<T>) -> OrchestratorResult<&'a [T]> {
        Ok(self[candidate].as_ref())
    }
}

struct SelectedCombos<'a> {
    matrix: &'a CpuPrecisionMatrix,
    combos: &'a [Vec<u32>],
}

impl BootstrapSignals<f32> for SelectedCombos<'_> {
    fn resident_matrix(&self, target: &[f32]) -> Option<&CpuPrecisionMatrix> {
        if !std::ptr::eq(target, self.matrix.target_f32()?) || self.matrix.target_has_nonfinite() {
            return None;
        }
        Some(self.matrix)
    }

    fn candidate_count(&self) -> usize {
        self.combos.len()
    }

    fn signal<'a>(
        &'a self,
        candidate: usize,
        interaction: &'a mut Vec<f32>,
    ) -> OrchestratorResult<&'a [f32]> {
        let combo = &self.combos[candidate];
        if let [feature] = combo.as_slice() {
            return self.matrix.column_f32(*feature as usize).ok_or(
                OrchestratorError::InvalidPlan("f32 precision matrix has non-f32 resident columns"),
            );
        }
        build_precision_interaction_f32_into(self.matrix, combo, interaction)?;
        Ok(interaction)
    }
}

impl BootstrapSignals<f64> for SelectedCombos<'_> {
    fn resident_matrix(&self, target: &[f64]) -> Option<&CpuPrecisionMatrix> {
        if !std::ptr::eq(target, self.matrix.target_f64()?) || self.matrix.target_has_nonfinite() {
            return None;
        }
        Some(self.matrix)
    }

    fn candidate_count(&self) -> usize {
        self.combos.len()
    }

    fn signal<'a>(
        &'a self,
        candidate: usize,
        interaction: &'a mut Vec<f64>,
    ) -> OrchestratorResult<&'a [f64]> {
        let combo = &self.combos[candidate];
        if let [feature] = combo.as_slice() {
            return self.matrix.column_f64(*feature as usize).ok_or(
                OrchestratorError::InvalidPlan(
                    "fp64 precision matrix has non-f64 resident columns",
                ),
            );
        }
        build_precision_interaction_f64_into(self.matrix, combo, interaction)?;
        Ok(interaction)
    }
}

struct BootstrapScratchF32 {
    interaction: Vec<f32>,
    signal: Vec<f32>,
    target: Vec<f32>,
    score: precision::PrecisionScoreScratch,
    samples: Vec<Vec<f32>>,
}

impl Default for BootstrapScratchF32 {
    fn default() -> Self {
        Self {
            interaction: Vec::new(),
            signal: Vec::new(),
            target: Vec::new(),
            score: precision::PrecisionScoreScratch::new(PrecisionProfile::Fp32),
            samples: Vec::new(),
        }
    }
}

struct BootstrapScratchMixed {
    interaction: Vec<f32>,
    signal: Vec<f32>,
    target: Vec<f32>,
    score: precision::PrecisionScoreScratch,
    samples: Vec<Vec<f64>>,
}

impl Default for BootstrapScratchMixed {
    fn default() -> Self {
        Self {
            interaction: Vec::new(),
            signal: Vec::new(),
            target: Vec::new(),
            score: precision::PrecisionScoreScratch::new(PrecisionProfile::Mixed),
            samples: Vec::new(),
        }
    }
}

struct BootstrapScratchF64 {
    interaction: Vec<f64>,
    signal: Vec<f64>,
    target: Vec<f64>,
    score: precision::PrecisionScoreScratch,
    samples: Vec<Vec<f64>>,
}

impl Default for BootstrapScratchF64 {
    fn default() -> Self {
        Self {
            interaction: Vec::new(),
            signal: Vec::new(),
            target: Vec::new(),
            score: precision::PrecisionScoreScratch::new(PrecisionProfile::Fp64),
            samples: Vec::new(),
        }
    }
}

fn prepare_bootstrap_buffer<T>(buffer: &mut Vec<T>, required: usize) -> OrchestratorResult<()> {
    buffer.clear();
    if buffer.capacity() < required {
        buffer
            .try_reserve_exact(required)
            .map_err(|_| OrchestratorError::InvalidPlan("bootstrap scratch capacity is invalid"))?;
    }
    Ok(())
}

#[inline]
fn bootstrap_seed(random_seed: u64, candidate_id: u64, repeat: usize) -> u64 {
    mix_seed(random_seed, 0xB007_57A9 ^ candidate_id, repeat as u64)
}

// A typed bootstrap holds the same divisor for the whole sample. Preserve
// the serial stream exactly, including its modulo bias and high input bits.
#[inline]
fn bootstrap_reducer(rows: usize) -> impl Fn(u64) -> usize {
    let d = rows.max(1) as u64; // an empty sample never calls the reducer
    #[cfg(target_pointer_width = "64")]
    {
        // With B = 2^64, m = (B-1) div d gives 1 <= B-md <= d.
        // Thus x*m/B trails x/d by less than one for every x < B.
        // The high word q is exact or one low, q*d <= x, and the
        // remainder fits in u64 even when the proof bound 2*d does not.
        let m = u64::MAX / d;
        move |x: u64| {
            let q = ((u128::from(x) * u128::from(m)) >> 64) as u64;
            let r = x - q * d;
            (if r >= d { r - d } else { r }) as usize
        }
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        move |x: u64| (x % d) as usize
    }
}

#[inline]
fn bootstrap_rows(rows: usize, mut state: u64) -> impl Iterator<Item = usize> {
    let reduce = bootstrap_reducer(rows);
    (0..rows).map(move |_| reduce(splitmix64(&mut state)))
}

// Draw a row once and copy both resident values in draw order. Filtering
// belongs to the scorer: even a nonfinite pair consumes exactly one draw.
// Typed workers retain two sample vectors, saving rows * size_of::<usize>()
// of index storage per live scratch. The serial reference keeps its indices.
fn bootstrap_pair_into<T: Copy>(
    signal: &[T],
    target: &[T],
    state: u64,
    sampled_signal: &mut Vec<T>,
    sampled_target: &mut Vec<T>,
) -> OrchestratorResult<()> {
    let rows = target.len();
    if signal.len() != rows {
        return Err(OrchestratorError::InvalidPlan(
            "bootstrap signal length does not match target",
        ));
    }
    let draws = bootstrap_rows(rows, state);
    if sampled_signal.len() == rows && sampled_target.len() == rows {
        for ((x, y), index) in sampled_signal.iter_mut().zip(sampled_target).zip(draws) {
            *x = signal[index];
            *y = target[index];
        }
        return Ok(());
    }
    prepare_bootstrap_buffer(sampled_signal, rows)?;
    prepare_bootstrap_buffer(sampled_target, rows)?;
    for index in draws {
        sampled_signal.push(signal[index]);
        sampled_target.push(target[index]);
    }
    Ok(())
}

fn prepare_bootstrap_samples<T>(
    samples: &mut Vec<Vec<T>>,
    metric_count: usize,
    repeats: usize,
) -> OrchestratorResult<()> {
    metric_count
        .checked_mul(repeats)
        .ok_or(OrchestratorError::InvalidPlan(
            "bootstrap metric/repeat shape exceeds host address space",
        ))?;
    if samples.len() < metric_count {
        samples
            .try_reserve_exact(metric_count - samples.len())
            .map_err(|_| {
                OrchestratorError::InvalidPlan("bootstrap metric scratch capacity is invalid")
            })?;
        samples.resize_with(metric_count, Vec::new);
    } else {
        samples.truncate(metric_count);
    }
    for metric_samples in samples {
        prepare_bootstrap_buffer(metric_samples, repeats)?;
    }
    Ok(())
}

fn validate_bootstrap_candidates(
    signal_count: usize,
    candidate_ids: &[u64],
) -> OrchestratorResult<()> {
    if signal_count != candidate_ids.len() {
        return Err(OrchestratorError::InvalidPlan(
            "bootstrap candidate ids do not match significance signals",
        ));
    }
    Ok(())
}

fn bootstrap_all_f32<S: BootstrapSignals<f32> + ?Sized>(
    profile: PrecisionProfile,
    signals: &S,
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    candidate_ids: &[u64],
) -> OrchestratorResult<Vec<(Vec<f32>, Vec<f32>)>> {
    validate_bootstrap_candidates(signals.candidate_count(), candidate_ids)?;
    let repeats = params.num_repeats as usize;
    if repeats == 0 {
        return Ok(candidate_ids
            .iter()
            .map(|_| (vec![f32::NAN; metrics.len()], vec![f32::NAN; metrics.len()]))
            .collect());
    }
    if profile == PrecisionProfile::Fp32
        && bootstrap_order::eligible(params, metrics, target.len(), candidate_ids)
    {
        return bootstrap_order::ordered(
            signals,
            target,
            params,
            candidate_ids,
            f32::is_finite,
            mean_std_f32,
        );
    }
    candidate_ids
        .par_iter()
        .enumerate()
        .map_init(
            BootstrapScratchF32::default,
            |scratch, (candidate, &candidate_id)| {
                prepare_bootstrap_samples(&mut scratch.samples, metrics.len(), repeats)?;
                let signal = signals.signal(candidate, &mut scratch.interaction)?;
                for repeat in 0..repeats {
                    bootstrap_pair_into(
                        signal,
                        target,
                        bootstrap_seed(params.random_seed, candidate_id, repeat),
                        &mut scratch.signal,
                        &mut scratch.target,
                    )?;
                    let scores = score_all_f32_into(
                        profile,
                        &scratch.signal,
                        &scratch.target,
                        metrics,
                        params,
                        &mut scratch.score,
                    );
                    for (metric_samples, &value) in scratch.samples.iter_mut().zip(scores) {
                        metric_samples.push(value);
                    }
                }
                Ok(mean_std_f32(&scratch.samples))
            },
        )
        .collect()
}

fn bootstrap_all_f64_from_f32<S: BootstrapSignals<f32> + ?Sized>(
    profile: PrecisionProfile,
    signals: &S,
    target: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    candidate_ids: &[u64],
) -> OrchestratorResult<Vec<(Vec<f64>, Vec<f64>)>> {
    validate_bootstrap_candidates(signals.candidate_count(), candidate_ids)?;
    let repeats = params.num_repeats as usize;
    if repeats == 0 {
        return Ok(candidate_ids
            .iter()
            .map(|_| (vec![f64::NAN; metrics.len()], vec![f64::NAN; metrics.len()]))
            .collect());
    }
    if profile == PrecisionProfile::Mixed
        && bootstrap_order::eligible(params, metrics, target.len(), candidate_ids)
    {
        return bootstrap_order::ordered(
            signals,
            target,
            params,
            candidate_ids,
            f32::is_finite,
            mean_std_f64,
        );
    }
    candidate_ids
        .par_iter()
        .enumerate()
        .map_init(
            BootstrapScratchMixed::default,
            |scratch, (candidate, &candidate_id)| {
                prepare_bootstrap_samples(&mut scratch.samples, metrics.len(), repeats)?;
                let signal = signals.signal(candidate, &mut scratch.interaction)?;
                for repeat in 0..repeats {
                    bootstrap_pair_into(
                        signal,
                        target,
                        bootstrap_seed(params.random_seed, candidate_id, repeat),
                        &mut scratch.signal,
                        &mut scratch.target,
                    )?;
                    let scores = score_all_f64_from_f32_into(
                        profile,
                        &scratch.signal,
                        &scratch.target,
                        metrics,
                        params,
                        &mut scratch.score,
                    );
                    for (metric_samples, &value) in scratch.samples.iter_mut().zip(scores) {
                        metric_samples.push(value);
                    }
                }
                Ok(mean_std_f64(&scratch.samples))
            },
        )
        .collect()
}

fn bootstrap_all_f64<S: BootstrapSignals<f64> + ?Sized>(
    profile: PrecisionProfile,
    signals: &S,
    target: &[f64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    candidate_ids: &[u64],
) -> OrchestratorResult<Vec<(Vec<f64>, Vec<f64>)>> {
    validate_bootstrap_candidates(signals.candidate_count(), candidate_ids)?;
    let repeats = params.num_repeats as usize;
    if repeats == 0 {
        return Ok(candidate_ids
            .iter()
            .map(|_| (vec![f64::NAN; metrics.len()], vec![f64::NAN; metrics.len()]))
            .collect());
    }
    if profile == PrecisionProfile::Fp64
        && bootstrap_order::eligible(params, metrics, target.len(), candidate_ids)
    {
        return bootstrap_order::ordered(
            signals,
            target,
            params,
            candidate_ids,
            f64::is_finite,
            mean_std_f64,
        );
    }
    candidate_ids
        .par_iter()
        .enumerate()
        .map_init(
            BootstrapScratchF64::default,
            |scratch, (candidate, &candidate_id)| {
                prepare_bootstrap_samples(&mut scratch.samples, metrics.len(), repeats)?;
                let signal = signals.signal(candidate, &mut scratch.interaction)?;
                for repeat in 0..repeats {
                    bootstrap_pair_into(
                        signal,
                        target,
                        bootstrap_seed(params.random_seed, candidate_id, repeat),
                        &mut scratch.signal,
                        &mut scratch.target,
                    )?;
                    let scores = score_all_f64_into(
                        profile,
                        &scratch.signal,
                        &scratch.target,
                        metrics,
                        params,
                        &mut scratch.score,
                    );
                    for (metric_samples, &value) in scratch.samples.iter_mut().zip(scores) {
                        metric_samples.push(value);
                    }
                }
                Ok(mean_std_f64(&scratch.samples))
            },
        )
        .collect()
}

fn mean_std_f32(samples: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>) {
    let means = samples
        .iter()
        .map(|values| values.iter().copied().sum::<f32>() / values.len() as f32)
        .collect::<Vec<_>>();
    let stds = samples
        .iter()
        .zip(&means)
        .map(|(values, &mean)| {
            (values
                .iter()
                .map(|&value| {
                    let delta = value - mean;
                    delta * delta
                })
                .sum::<f32>()
                / values.len() as f32)
                .sqrt()
        })
        .collect();
    (means, stds)
}

fn mean_std_f64(samples: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let means = samples
        .iter()
        .map(|values| values.iter().copied().sum::<f64>() / values.len() as f64)
        .collect::<Vec<_>>();
    let stds = samples
        .iter()
        .zip(&means)
        .map(|(values, &mean)| {
            (values
                .iter()
                .map(|&value| {
                    let delta = value - mean;
                    delta * delta
                })
                .sum::<f64>()
                / values.len() as f64)
                .sqrt()
        })
        .collect();
    (means, stds)
}

fn shuffle_f32(values: &[f32], seed: u64) -> Vec<f32> {
    let mut result = values.to_vec();
    for_each_swap(values.len(), seed, |i, j| result.swap(i, j));
    result
}

fn shuffle_f64(values: &[f64], seed: u64) -> Vec<f64> {
    let mut result = values.to_vec();
    for_each_swap(values.len(), seed, |i, j| result.swap(i, j));
    result
}

fn widened_permutation_pvalue_counts(exceedances: u32, permutation_tests: u32) -> (u64, u64) {
    (u64::from(exceedances) + 1, u64::from(permutation_tests) + 1)
}

/// Finalize a positive permutation schedule with at most one hit per draw.
/// Correct both counts as wide integers before rounding each operand to FP32.
pub fn permutation_pvalue_f32(exceedances: u32, permutation_tests: u32) -> f32 {
    let (numerator, denominator) =
        widened_permutation_pvalue_counts(exceedances, permutation_tests);
    numerator as f32 / denominator as f32
}

/// Apply the same integer correction for mixed and FP64 results.
pub fn permutation_pvalue_f64(exceedances: u32, permutation_tests: u32) -> f64 {
    let (numerator, denominator) =
        widened_permutation_pvalue_counts(exceedances, permutation_tests);
    numerator as f64 / denominator as f64
}

fn extremeness_f32(value: f32, kernel: MetricKernel) -> f32 {
    if !value.is_finite() {
        return f32::NEG_INFINITY;
    }
    match kernel {
        MetricKernel::Pearson | MetricKernel::Spearman => value.abs(),
        MetricKernel::R2 | MetricKernel::MutualInfo => value,
    }
}

fn extremeness_f64(value: f64, kernel: MetricKernel) -> f64 {
    if !value.is_finite() {
        return f64::NEG_INFINITY;
    }
    match kernel {
        MetricKernel::Pearson | MetricKernel::Spearman => value.abs(),
        MetricKernel::R2 | MetricKernel::MutualInfo => value,
    }
}

/// Association strength of a metric value. Correlation-style metrics are
/// two-sided (magnitude); variance/MI are one-sided (raw, higher = stronger).
/// Non-finite values map to negative infinity so they never inflate a max.
fn extremeness(value: f32, kernel: MetricKernel) -> f32 {
    if !value.is_finite() {
        return f32::NEG_INFINITY;
    }
    match kernel {
        MetricKernel::Pearson | MetricKernel::Spearman => value.abs(),
        MetricKernel::R2 | MetricKernel::MutualInfo => value,
    }
}

/// Derive an independent, deterministic seed for stream `idx` within `domain`.
fn mix_seed(base: u64, domain: u64, idx: u64) -> u64 {
    let mut state =
        base ^ domain.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ idx.wrapping_mul(0xD1B5_4A32_D192_ED03);
    splitmix64(&mut state)
}

/// Fisher-Yates shuffle of a copy of `target`, seeded deterministically.
fn shuffled_target(target: &[f32], seed: u64) -> Vec<f32> {
    shuffle_f32(target, seed)
}

fn permutation_seed(base_seed: u64, permutation_index: u32) -> u64 {
    mix_seed(base_seed, 0xA5A5_A5A5, u64::from(permutation_index))
}

/// Build the deterministic target permutation shared by host-orchestrated GPU
/// adaptive search and the native CPU maxT implementation.
pub fn permutation_target(target: &[f32], base_seed: u64, permutation_index: u32) -> Vec<f32> {
    let seed = permutation_seed(base_seed, permutation_index);
    shuffled_target(target, seed)
}

/// Build a deterministic profile-typed target permutation.
///
/// Permutation schedule words and positions remain integer/control values; the
/// returned target preserves the resident profile dtype so fp64 never visits an
/// f32 shuffle buffer and mixed remains f32 until its reduction phase.
pub fn precision_permutation_target(
    profile: PrecisionProfile,
    target: CpuPrecisionSlice<'_>,
    base_seed: u64,
    permutation_index: u32,
) -> OrchestratorResult<CpuPrecisionValues> {
    match (profile, target) {
        (PrecisionProfile::Fp32, CpuPrecisionSlice::F32(target))
        | (PrecisionProfile::Mixed, CpuPrecisionSlice::F32(target)) => Ok(CpuPrecisionValues::F32(
            precision_permutation_target_f32(target, base_seed, permutation_index),
        )),
        (PrecisionProfile::Fp64, CpuPrecisionSlice::F64(target)) => Ok(CpuPrecisionValues::F64(
            precision_permutation_target_f64(target, base_seed, permutation_index),
        )),
        _ => Err(OrchestratorError::InvalidPlan(
            "precision permutation target storage dtype does not match the requested profile",
        )),
    }
}

fn precision_permutation_target_f32(
    target: &[f32],
    base_seed: u64,
    permutation_index: u32,
) -> Vec<f32> {
    shuffle_f32(target, permutation_seed(base_seed, permutation_index))
}

fn precision_permutation_target_f64(
    target: &[f64],
    base_seed: u64,
    permutation_index: u32,
) -> Vec<f64> {
    shuffle_f64(target, permutation_seed(base_seed, permutation_index))
}

/// `n` bootstrap row indices sampled with replacement, seeded deterministically.
fn bootstrap_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut indices = Vec::with_capacity(n);
    bootstrap_indices_into(n, seed, &mut indices);
    indices
}

fn bootstrap_indices_into(n: usize, seed: u64, indices: &mut Vec<usize>) {
    indices.clear();
    indices.reserve(n);
    let mut state = seed;
    for _ in 0..n {
        indices.push((splitmix64(&mut state) % n as u64) as usize);
    }
}

/// The y-independent interaction signal for a combo: a single column for arity 1,
/// or the elementwise product of mean-centered columns for higher arity. Matches
/// `kernels::build_interaction_vector_into` so significance scores the same signal
/// the primary pass did.
fn interaction_signal_into(matrix: &CpuMatrix, combo: &[u32], out: &mut Vec<f32>) {
    let rows = matrix.rows() as usize;
    out.clear();
    out.resize(rows, 1.0);
    for &feature in combo {
        let col = matrix.column(feature as usize);
        let mean = matrix.column_mean(feature as usize);
        for (product, &value) in out.iter_mut().zip(col) {
            *product *= value - mean;
        }
    }
}

struct ResampledColumn {
    values: Vec<f32>,
    mean: f32,
}

const BOOTSTRAP_COLUMN_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Gather each selected feature once per bootstrap repeat. Candidate scoring then
/// reuses these columns while preserving the legacy f64 mean order and each
/// combo's multiplication order.
fn gather_resampled_columns(
    matrix: &CpuMatrix,
    features: &[u32],
    indices: &[usize],
) -> Vec<ResampledColumn> {
    features
        .iter()
        .map(|&feature| {
            let source = matrix.column(feature as usize);
            let values = indices
                .iter()
                .map(|&index| source[index])
                .collect::<Vec<_>>();
            let mean = if values.is_empty() {
                0.0
            } else {
                (values.iter().map(|&value| value as f64).sum::<f64>() / values.len() as f64) as f32
            };
            ResampledColumn { values, mean }
        })
        .collect()
}

fn resampled_signal_into(
    combo: &[u32],
    selected_features: &[u32],
    columns: &[ResampledColumn],
    out: &mut Vec<f32>,
) {
    let first_index = selected_features
        .binary_search(&combo[0])
        .expect("selected bootstrap feature was gathered");
    if combo.len() == 1 {
        out.clear();
        out.extend_from_slice(&columns[first_index].values);
        return;
    }

    out.clear();
    out.resize(columns[first_index].values.len(), 1.0);
    for &feature in combo {
        let index = selected_features
            .binary_search(&feature)
            .expect("selected bootstrap feature was gathered");
        let column = &columns[index];
        for (product, &value) in out.iter_mut().zip(&column.values) {
            *product *= value - column.mean;
        }
    }
}

fn resampled_signal_from_matrix_into(
    matrix: &CpuMatrix,
    combo: &[u32],
    indices: &[usize],
    out: &mut Vec<f32>,
) {
    if combo.len() == 1 {
        let column = matrix.column(combo[0] as usize);
        out.clear();
        out.extend(indices.iter().map(|&index| column[index]));
        return;
    }

    out.clear();
    out.resize(indices.len(), 1.0);
    let mut gathered = Vec::with_capacity(indices.len());
    for &feature in combo {
        let column = matrix.column(feature as usize);
        gathered.clear();
        gathered.extend(indices.iter().map(|&index| column[index]));
        let mean = if gathered.is_empty() {
            0.0
        } else {
            (gathered.iter().map(|&value| value as f64).sum::<f64>() / gathered.len() as f64) as f32
        };
        for (product, &value) in out.iter_mut().zip(&gathered) {
            *product *= value - mean;
        }
    }
}

fn score_signal_into(
    signal: &[f32],
    y: &[f32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.extend(metrics.iter().map(|metric| match metric {
        MetricKernel::Pearson => kernels::pearson(signal, y),
        MetricKernel::Spearman => kernels::spearman(signal, y),
        MetricKernel::MutualInfo => {
            if mi_approximate {
                kernels::mutual_info_fixed(signal, y, mi_bins)
            } else {
                kernels::mutual_info(signal, y, mi_bins)
            }
        }
        MetricKernel::R2 => simd::r2_score(signal, y),
    }));
}

#[cfg(test)]
fn score_signal(
    signal: &[f32],
    y: &[f32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(metrics.len());
    score_signal_into(signal, y, metrics, mi_bins, mi_approximate, &mut out);
    out
}

/// Population mean/std of a small sample (std = 0 for fewer than two points).
fn mean_std(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = values.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    if n < 2 {
        return (mean as f32, 0.0);
    }
    let var = values
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    (mean as f32, var.sqrt() as f32)
}

fn significance_mi_bins(rows: u64, params: &SignificanceParams) -> u32 {
    select_adaptive_mi_bins_for_backend(params.backend_kind, rows, params.mi_bins)
}

fn significance_uses_fixed_width_mi(params: &SignificanceParams) -> bool {
    params.mi_approximate || params.backend_kind != GAFIME_BACKEND_CPU
}

#[derive(Clone)]
enum NullFamily<'a> {
    Selected(&'a [Vec<u32>]),
    Plan(DescriptorBatchSource),
}

impl NullFamily<'_> {
    fn for_each_combo(&self, visit: impl FnMut(&[u32])) {
        self.for_each_combo_with_batch_words(DEFAULT_DESCRIPTOR_BATCH_WORDS, visit);
    }

    fn for_each_combo_with_batch_words(
        &self,
        max_descriptor_words: usize,
        mut visit: impl FnMut(&[u32]),
    ) {
        match self {
            Self::Selected(combos) => {
                for combo in *combos {
                    visit(combo);
                }
            }
            Self::Plan(source) => {
                let batches = source
                    .descriptor_batches(max_descriptor_words)
                    .expect("validated null-family plan produces descriptor batches");
                for batch in batches {
                    for combo in batch.combo_indices().chunks_exact(batch.arity() as usize) {
                        visit(combo);
                    }
                }
            }
        }
    }

    fn try_for_each_combo_with_batch_words(
        &self,
        max_descriptor_words: usize,
        mut visit: impl FnMut(&[u32]) -> OrchestratorResult<()>,
    ) -> OrchestratorResult<()> {
        match self {
            Self::Selected(combos) => {
                for combo in *combos {
                    visit(combo)?;
                }
            }
            Self::Plan(source) => {
                let batches = source.descriptor_batches(max_descriptor_words)?;
                for batch in batches {
                    for combo in batch.combo_indices().chunks_exact(batch.arity() as usize) {
                        visit(combo)?;
                    }
                }
            }
        }
        Ok(())
    }
}

enum PermutationFamily<'a> {
    Fixed(NullFamily<'a>),
    Adaptive(AdaptiveScreening<'a>),
}

// A search owns its structural shuffle for this request only. A generated
// decision-path family may have a different width on every draw and must
// construct its own order instead of borrowing one from another target.
struct AdaptiveScreening<'a> {
    search: AdaptiveSearchSpec<'a>,
    order: ScreeningOrder<'a>,
}

impl<'a> AdaptiveScreening<'a> {
    fn new(search: AdaptiveSearchSpec<'a>, replay: bool) -> Self {
        let mut order = ScreeningOrder::new(
            search.candidate_feature_count,
            search.max_combinations_per_arity,
            search.top_features_for_higher_arity,
            search.planning_seed_words,
        );
        if replay {
            order = order.for_replay(search.unary_features.len());
        }
        Self { search, order }
    }

    fn higher_features<T: PartialOrd>(
        &self,
        backend_kind: BackendKind,
        strengths: &mut [(u32, T)],
    ) -> Vec<u32> {
        if backend_kind == GAFIME_BACKEND_CPU {
            // Observed Core ties use ascending ID, GPU ties use unary-plan order.
            strengths.sort_by_key(|(feature, _)| *feature);
        }
        self.order.select(strengths)
    }

    fn higher_arities(&self, shortlist: &[u32]) -> std::ops::RangeInclusive<usize> {
        // The actual pool can be much shorter than either configured bound.
        let max = self
            .search
            .max_arity
            .min(self.search.candidate_feature_count) as usize;
        2..=max.min(shortlist.len())
    }
}

fn validate_adaptive_search(
    matrix: &CpuMatrix,
    search: &AdaptiveSearchSpec<'_>,
) -> OrchestratorResult<()> {
    if search.unary_features.len() < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance search requires at least two unary features",
        ));
    }
    if search.max_arity < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance search requires higher-order candidates",
        ));
    }
    if search.max_combinations_per_arity == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance search requires a non-zero combination limit",
        ));
    }
    if search.top_features_for_higher_arity < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance search requires a shortlist of at least two features",
        ));
    }
    if search.candidate_feature_count > matrix.cols() {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance candidate feature count exceeds matrix features",
        ));
    }
    if search
        .unary_features
        .iter()
        .any(|&feature| feature >= search.candidate_feature_count)
    {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance unary feature exceeds candidate features",
        ));
    }
    let mut seen = HashSet::with_capacity(search.unary_features.len());
    if search
        .unary_features
        .iter()
        .any(|&feature| !seen.insert(feature))
    {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive significance unary features contain a duplicate",
        ));
    }
    Ok(())
}

fn screening_strength(scores: &[f32], metrics: &[MetricKernel]) -> f32 {
    scores
        .iter()
        .zip(metrics)
        .map(|(&score, &metric)| extremeness_f32(score, metric))
        .fold(f32::NEG_INFINITY, f32::max)
}

/// Visit the same prefix of lexicographic combinations emitted by the
/// continuous planner, without materializing a descriptor buffer per
/// permutation.
fn for_each_combination_limited(
    features: &[u32],
    arity: usize,
    limit: u64,
    mut visit: impl FnMut(&[u32]),
) {
    if arity == 0 || arity > features.len() || limit == 0 {
        return;
    }
    // The only descriptor is the prefix in the original screened order.
    // Borrow it for this call without allocating two per-draw vectors.
    if limit == 1 || arity == features.len() {
        visit(&features[..arity]);
        return;
    }
    let mut positions = (0..arity).collect::<Vec<_>>();
    let mut descriptor = vec![0u32; arity];
    let mut generated = 0u64;
    loop {
        for (slot, &position) in descriptor.iter_mut().zip(&positions) {
            *slot = features[position];
        }
        visit(&descriptor);
        generated += 1;
        if generated >= limit {
            return;
        }

        let mut pivot = arity;
        loop {
            if pivot == 0 {
                return;
            }
            pivot -= 1;
            if positions[pivot] != pivot + features.len() - arity {
                break;
            }
        }
        positions[pivot] += 1;
        for index in pivot + 1..arity {
            positions[index] = positions[index - 1] + 1;
        }
    }
}

fn validate_null_family_plan(
    matrix: &CpuMatrix,
    plan: &CompiledPlan,
    backend_kind: BackendKind,
) -> OrchestratorResult<()> {
    plan.validate()?;
    if plan.protocol().n_samples != matrix.rows() || plan.protocol().n_features != matrix.cols() {
        return Err(OrchestratorError::InvalidPlan(
            "significance null family does not match the CPU matrix",
        ));
    }
    if plan.protocol().backend_kind != backend_kind {
        return Err(OrchestratorError::InvalidPlan(
            "significance null family backend does not match the observed backend",
        ));
    }
    if plan.planned_row_count() == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "significance null family has no candidates",
        ));
    }

    for chunk in plan.chunks() {
        if chunk.family != GAFIME_FAMILY_CONTINUOUS {
            return Err(OrchestratorError::InvalidPlan(
                "significance null family must be continuous",
            ));
        }
    }
    Ok(())
}

fn validate_selected_rows(
    matrix: &CpuMatrix,
    selected_combos: &[Vec<u32>],
    selected_observed: &[Vec<f32>],
    null_family: &NullFamily<'_>,
    metrics: &[MetricKernel],
) -> OrchestratorResult<()> {
    if selected_combos.len() != selected_observed.len() {
        return Err(OrchestratorError::InvalidPlan(
            "selected significance combos and observed rows differ in length",
        ));
    }
    if selected_combos.is_empty() {
        return Ok(());
    }
    if metrics.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "selected significance rows require metrics",
        ));
    }
    for (combo, observed) in selected_combos.iter().zip(selected_observed) {
        if combo.is_empty() {
            return Err(OrchestratorError::InvalidPlan(
                "selected significance combo is empty",
            ));
        }
        if combo.iter().any(|&feature| feature >= matrix.cols()) {
            return Err(OrchestratorError::InvalidPlan(
                "selected significance combo exceeds matrix features",
            ));
        }
        if observed.len() != metrics.len() {
            return Err(OrchestratorError::InvalidPlan(
                "selected significance metric row has the wrong width",
            ));
        }
    }

    // Selected output is bounded, so this set stays bounded by report size while
    // the compact plan is streamed exactly once. No full-family combo copy is made.
    let mut missing: HashSet<&[u32]> = selected_combos.iter().map(Vec::as_slice).collect();
    null_family.for_each_combo(|combo| {
        missing.remove(combo);
    });
    if !missing.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "selected significance combo is absent from the null family",
        ));
    }
    Ok(())
}

fn validate_precision_null_family_plan(
    matrix: &CpuPrecisionMatrix,
    plan: &CompiledPlan,
    backend_kind: BackendKind,
) -> OrchestratorResult<DescriptorBatchSource> {
    // descriptor_batch_source validates the complete plan, including hidden
    // descriptors, nonempty chunks and their continuous family. On a shape or
    // backend mismatch preserve plan-error precedence without copying chunks.
    if plan.protocol().n_samples != matrix.rows() || plan.protocol().n_features != matrix.cols() {
        plan.validate()?;
        return Err(OrchestratorError::InvalidPlan(
            "precision significance null family does not match the CPU matrix",
        ));
    }
    if plan.protocol().backend_kind != backend_kind {
        plan.validate()?;
        return Err(OrchestratorError::InvalidPlan(
            "precision significance null family backend does not match the observed backend",
        ));
    }
    let source = plan.descriptor_batch_source()?;
    if plan.planned_row_count() == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance null family has no candidates",
        ));
    }
    if plan
        .chunks()
        .iter()
        .any(|chunk| chunk.family != GAFIME_FAMILY_CONTINUOUS)
    {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance null family must be continuous",
        ));
    }
    Ok(source)
}

fn validate_precision_adaptive_search(
    matrix: &CpuPrecisionMatrix,
    search: &AdaptiveSearchSpec<'_>,
) -> OrchestratorResult<()> {
    if search.unary_features.len() < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance requires at least two unary features",
        ));
    }
    if search.max_arity < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance requires higher-order candidates",
        ));
    }
    if search.max_combinations_per_arity == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance requires a non-zero combination limit",
        ));
    }
    if search.top_features_for_higher_arity < 2 {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance requires a shortlist of at least two features",
        ));
    }
    if search.candidate_feature_count > matrix.cols() {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance candidate feature count exceeds matrix features",
        ));
    }
    if search
        .unary_features
        .iter()
        .any(|&feature| feature >= search.candidate_feature_count)
    {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance unary feature exceeds candidate features",
        ));
    }
    let mut seen = HashSet::with_capacity(search.unary_features.len());
    if search
        .unary_features
        .iter()
        .any(|&feature| !seen.insert(feature))
    {
        return Err(OrchestratorError::InvalidPlan(
            "adaptive precision significance unary features contain a duplicate",
        ));
    }
    Ok(())
}

// Reserve only for a bounded, sparse family. An empty vector leaves the
// dense policy in place, including when the optional reservation fails.
fn candidate_columns(
    matrix: &CpuPrecisionMatrix,
    selected_combos: &[Vec<u32>],
    count: u64,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    pairs: PairOrders,
) -> Vec<u32> {
    // No draws run without an observed selection. In that case a sparse
    // reservation would needlessly query (and possibly initialize) Rayon.
    if selected_combos.is_empty() || params.backend_kind != GAFIME_BACKEND_CPU {
        return Vec::new();
    }
    draw_order_budget(matrix.profile(), matrix.rows() as usize, metrics, params)
        .candidate_columns(matrix, count, pairs)
}

fn remember_unary(ids: &mut Vec<u32>, matrix: &CpuPrecisionMatrix, feature: u32) {
    if ids.len() < ids.capacity() && !matrix.column_has_nonfinite(feature as usize) {
        ids.push(feature);
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_precision_selected_oracles(
    matrix: &CpuPrecisionMatrix,
    profile: PrecisionProfile,
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    source: &DescriptorBatchSource,
    metrics: &[MetricKernel],
    eligible: &mut Vec<u32>,
) -> OrchestratorResult<()> {
    if matrix.profile() != profile {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance profile does not match resident matrix identity",
        ));
    }
    if selected_combos.len() != selected_observed.len()
        || selected_combos.len() != candidate_ids.len()
    {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance combos, observed rows, and candidate ids differ in length",
        ));
    }
    if selected_combos.is_empty() {
        return Ok(());
    }
    if metrics.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance selected rows require metrics",
        ));
    }
    for (combo, observed) in selected_combos.iter().zip(selected_observed) {
        if combo.is_empty() {
            return Err(OrchestratorError::InvalidPlan(
                "precision significance selected combo is empty",
            ));
        }
        if combo.iter().any(|&feature| feature >= matrix.cols()) {
            return Err(OrchestratorError::InvalidPlan(
                "precision significance selected combo exceeds matrix features",
            ));
        }
        let valid_oracle = match (profile, observed) {
            (PrecisionProfile::Fp32, CpuPrecisionValues::F32(values)) => {
                values.len() == metrics.len()
            }
            (PrecisionProfile::Mixed | PrecisionProfile::Fp64, CpuPrecisionValues::F64(values)) => {
                values.len() == metrics.len()
            }
            _ => false,
        };
        if !valid_oracle {
            return Err(OrchestratorError::InvalidPlan(
                "precision significance observed oracle does not match the profile metric lane",
            ));
        }
    }
    // Check the batch limit even when no descriptor batch needs to be built.
    let batches = source.descriptor_batches(DEFAULT_DESCRIPTOR_BATCH_WORDS)?;
    // A report typically carries logical row IDs. They are only hints here:
    // prove membership by comparing the entire ordered descriptor. Arbitrary
    // external IDs remain valid and retain their original bootstrap seeds.
    if eligible.capacity() == 0
        && candidate_ids
            .iter()
            .zip(selected_combos)
            .all(|(&id, combo)| source.materialized_row(id) == Some(combo.as_slice()))
    {
        return Ok(());
    }

    // Generated storage, an unconfirmed hint, or a request for the full
    // competing unary pool still requires the bounded family walk.
    let mut missing: HashSet<&[u32]> = selected_combos.iter().map(Vec::as_slice).collect();
    for batch in batches {
        for combo in batch.combo_indices().chunks_exact(batch.arity() as usize) {
            if let [feature] = combo {
                remember_unary(eligible, matrix, *feature);
            }
            missing.remove(combo);
        }
    }
    if !missing.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "precision significance selected combo is absent from the null family",
        ));
    }
    Ok(())
}

/// Profile-aware version of [`evaluate_with_null_family`].
///
/// The selected observed scores are typed oracles from the actual profile
/// execution (f32 only for fp32, f64 for mixed/fp64). Each permutation streams
/// the entire compiled continuous null family without converting profile scores
/// through the legacy f32 table.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_precision_with_null_family(
    matrix: &CpuPrecisionMatrix,
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    null_family: &CompiledPlan,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let profile = matrix.profile();
    let source = validate_precision_null_family_plan(matrix, null_family, params.backend_kind)?;
    let unary_count = null_family
        .chunks()
        .iter()
        .filter(|chunk| chunk.arity == 1)
        .fold(0u64, |count, chunk| count.saturating_add(chunk.combo_count));
    let pairs = if null_family
        .chunks()
        .iter()
        .any(|chunk| chunk.arity == 2 && chunk.combo_count != 0)
    {
        PairOrders::Physical
    } else {
        PairOrders::None
    };
    let mut eligible =
        candidate_columns(matrix, selected_combos, unary_count, metrics, params, pairs);
    validate_precision_selected_oracles(
        matrix,
        profile,
        selected_combos,
        selected_observed,
        candidate_ids,
        &source,
        metrics,
        &mut eligible,
    )?;
    let null_family = NullFamily::Plan(source);
    let signals = SelectedCombos {
        matrix,
        combos: selected_combos,
    };
    match profile {
        PrecisionProfile::Fp32 => {
            let observed = precision_observed_f32(selected_observed)?;
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "fp32 significance matrix has non-f32 target",
            ))?;
            finish_precision_f32(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    fixed_precision_maxima_f32(
                        matrix,
                        permuted,
                        &null_family,
                        metrics,
                        params,
                        budget,
                    )
                },
            )
        }
        PrecisionProfile::Mixed => {
            let observed = precision_observed_f64(selected_observed)?;
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "mixed significance matrix has non-f32 target",
            ))?;
            finish_precision_mixed(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    fixed_precision_maxima_mixed(
                        matrix,
                        permuted,
                        &null_family,
                        metrics,
                        params,
                        budget,
                    )
                },
            )
        }
        PrecisionProfile::Fp64 => {
            let observed = precision_observed_f64(selected_observed)?;
            let target = matrix.target_f64().ok_or(OrchestratorError::InvalidPlan(
                "fp64 significance matrix has non-f64 target",
            ))?;
            finish_precision_f64(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    fixed_precision_maxima_f64(
                        matrix,
                        permuted,
                        &null_family,
                        metrics,
                        params,
                        budget,
                    )
                },
            )
        }
    }
}

/// Profile-aware version of [`evaluate_with_adaptive_search`].
///
/// Every permutation scores the profile-typed unary pool, ranks it in the
/// visible profile lane, rebuilds the higher-order feature schedule, and then
/// takes maxT maxima over that rebuilt family.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_precision_with_adaptive_search(
    matrix: &CpuPrecisionMatrix,
    selected_combos: &[Vec<u32>],
    selected_observed: &[CpuPrecisionValues],
    candidate_ids: &[u64],
    observed_family: &CompiledPlan,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &AdaptiveSearchSpec<'_>,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    let profile = matrix.profile();
    let source = validate_precision_null_family_plan(matrix, observed_family, params.backend_kind)?;
    validate_precision_selected_oracles(
        matrix,
        profile,
        selected_combos,
        selected_observed,
        candidate_ids,
        &source,
        metrics,
        &mut Vec::new(),
    )?;
    validate_precision_adaptive_search(matrix, search)?;
    // The validated screen admits pairs and draws both axes from
    // unary_features. A fixed plan need not satisfy this restriction.
    let pairs = PairOrders::Screened;
    // Re-screening can visit unaries absent from the observed shortlist.
    let mut eligible = candidate_columns(
        matrix,
        selected_combos,
        search.unary_features.len() as u64,
        metrics,
        params,
        pairs,
    );
    if eligible.capacity() != 0 {
        for &feature in search.unary_features {
            remember_unary(&mut eligible, matrix, feature);
        }
    }
    let screening = AdaptiveScreening::new(
        *search,
        !selected_combos.is_empty() && params.permutation_tests > 1,
    );
    let signals = SelectedCombos {
        matrix,
        combos: selected_combos,
    };
    match profile {
        PrecisionProfile::Fp32 => {
            let observed = precision_observed_f32(selected_observed)?;
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "fp32 significance matrix has non-f32 target",
            ))?;
            finish_precision_f32(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    adaptive_precision_maxima_f32(
                        matrix, permuted, metrics, params, &screening, budget,
                    )
                },
            )
        }
        PrecisionProfile::Mixed => {
            let observed = precision_observed_f64(selected_observed)?;
            let target = matrix.target_f32().ok_or(OrchestratorError::InvalidPlan(
                "mixed significance matrix has non-f32 target",
            ))?;
            finish_precision_mixed(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    adaptive_precision_maxima_mixed(
                        matrix, permuted, metrics, params, &screening, budget,
                    )
                },
            )
        }
        PrecisionProfile::Fp64 => {
            let observed = precision_observed_f64(selected_observed)?;
            let target = matrix.target_f64().ok_or(OrchestratorError::InvalidPlan(
                "fp64 significance matrix has non-f64 target",
            ))?;
            finish_precision_f64(
                &signals,
                target,
                &observed,
                candidate_ids,
                metrics,
                params,
                OrderFamily { eligible, pairs },
                |permuted, budget| {
                    adaptive_precision_maxima_f64(
                        matrix, permuted, metrics, params, &screening, budget,
                    )
                },
            )
        }
    }
}

fn precision_observed_f32(observed: &[CpuPrecisionValues]) -> OrchestratorResult<Vec<&[f32]>> {
    observed
        .iter()
        .map(|values| {
            values.as_f32().ok_or(OrchestratorError::InvalidPlan(
                "fp32 precision significance observed oracle is not f32",
            ))
        })
        .collect()
}

fn precision_observed_f64(observed: &[CpuPrecisionValues]) -> OrchestratorResult<Vec<&[f64]>> {
    observed
        .iter()
        .map(|values| {
            values.as_f64().ok_or(OrchestratorError::InvalidPlan(
                "mixed/fp64 precision significance observed oracle is not f64",
            ))
        })
        .collect()
}

// Retain eager materialization as the reference for worker-local bootstrap.
#[cfg(test)]
fn precision_continuous_signals_f32(
    matrix: &CpuPrecisionMatrix,
    combos: &[Vec<u32>],
) -> OrchestratorResult<Vec<Vec<f32>>> {
    combos
        .par_iter()
        .map(|combo| {
            let CpuPrecisionValues::F32(values) =
                precision::materialize_precision_combo(matrix, combo)?
            else {
                return Err(OrchestratorError::InvalidPlan(
                    "f32 precision significance materialized an f64 interaction",
                ));
            };
            Ok(values)
        })
        .collect()
}

#[cfg(test)]
fn precision_continuous_signals_f64(
    matrix: &CpuPrecisionMatrix,
    combos: &[Vec<u32>],
) -> OrchestratorResult<Vec<Vec<f64>>> {
    combos
        .par_iter()
        .map(|combo| {
            let CpuPrecisionValues::F64(values) =
                precision::materialize_precision_combo(matrix, combo)?
            else {
                return Err(OrchestratorError::InvalidPlan(
                    "fp64 precision significance materialized an f32 interaction",
                ));
            };
            Ok(values)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn finish_precision_f32(
    signals: &impl BootstrapSignals<f32>,
    target: &[f32],
    observed: &[&[f32]],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    eligible: OrderFamily,
    maxima_for_permutation: impl Fn(&[f32], DrawOrder<'_>) -> OrchestratorResult<Vec<f32>> + Sync,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    if observed.is_empty() {
        return Ok(Vec::new());
    }
    let mut budget = draw_order_budget(PrecisionProfile::Fp32, target.len(), metrics, params);
    let resident = signals.resident_order(target);
    let unary = signals.unary_orders(target, params.backend_kind, &mut budget, eligible);
    let exceedances = parallel_precision_exceedances_f32(
        params.permutation_tests,
        observed,
        metrics,
        "fp32 precision significance maxT width does not match metrics",
        |permutation| {
            let seed = permutation_seed(params.random_seed, permutation);
            let permuted = shuffle_f32(target, seed);
            maxima_for_permutation(
                &permuted,
                DrawOrder {
                    budget: &budget,
                    resident,
                    unary: unary.as_ref(),
                    seed,
                },
            )
        },
    )?;
    drop((unary, budget));
    let bootstrap = if params.num_repeats > 1 {
        bootstrap_all_f32(
            PrecisionProfile::Fp32,
            signals,
            target,
            metrics,
            params,
            candidate_ids,
        )?
    } else {
        observed
            .iter()
            .map(|scores| (scores.to_vec(), vec![0.0f32; metrics.len()]))
            .collect()
    };
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F32(if params.permutation_tests == 0 {
                    vec![f32::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f32(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F32(means),
                stds: CpuPrecisionValues::F32(stds),
            },
        )
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn finish_precision_mixed(
    signals: &impl BootstrapSignals<f32>,
    target: &[f32],
    observed: &[&[f64]],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    eligible: OrderFamily,
    maxima_for_permutation: impl Fn(&[f32], DrawOrder<'_>) -> OrchestratorResult<Vec<f64>> + Sync,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    if observed.is_empty() {
        return Ok(Vec::new());
    }
    let mut budget = draw_order_budget(PrecisionProfile::Mixed, target.len(), metrics, params);
    let resident = signals.resident_order(target);
    let unary = signals.unary_orders(target, params.backend_kind, &mut budget, eligible);
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        observed,
        metrics,
        "mixed precision significance maxT width does not match metrics",
        |permutation| {
            let seed = permutation_seed(params.random_seed, permutation);
            let permuted = shuffle_f32(target, seed);
            maxima_for_permutation(
                &permuted,
                DrawOrder {
                    budget: &budget,
                    resident,
                    unary: unary.as_ref(),
                    seed,
                },
            )
        },
    )?;
    drop((unary, budget));
    let bootstrap = if params.num_repeats > 1 {
        bootstrap_all_f64_from_f32(
            PrecisionProfile::Mixed,
            signals,
            target,
            metrics,
            params,
            candidate_ids,
        )?
    } else {
        observed
            .iter()
            .map(|scores| (scores.to_vec(), vec![0.0f64; metrics.len()]))
            .collect()
    };
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(if params.permutation_tests == 0 {
                    vec![f64::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            },
        )
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn finish_precision_f64(
    signals: &impl BootstrapSignals<f64>,
    target: &[f64],
    observed: &[&[f64]],
    candidate_ids: &[u64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    eligible: OrderFamily,
    maxima_for_permutation: impl Fn(&[f64], DrawOrder<'_>) -> OrchestratorResult<Vec<f64>> + Sync,
) -> OrchestratorResult<Vec<PrecisionCandidateSignificance>> {
    if observed.is_empty() {
        return Ok(Vec::new());
    }
    let mut budget = draw_order_budget(PrecisionProfile::Fp64, target.len(), metrics, params);
    let resident = signals.resident_order(target);
    let unary = signals.unary_orders(target, params.backend_kind, &mut budget, eligible);
    let exceedances = parallel_precision_exceedances_f64(
        params.permutation_tests,
        observed,
        metrics,
        "fp64 precision significance maxT width does not match metrics",
        |permutation| {
            let seed = permutation_seed(params.random_seed, permutation);
            let permuted = shuffle_f64(target, seed);
            maxima_for_permutation(
                &permuted,
                DrawOrder {
                    budget: &budget,
                    resident,
                    unary: unary.as_ref(),
                    seed,
                },
            )
        },
    )?;
    drop((unary, budget));
    let bootstrap = if params.num_repeats > 1 {
        bootstrap_all_f64(
            PrecisionProfile::Fp64,
            signals,
            target,
            metrics,
            params,
            candidate_ids,
        )?
    } else {
        observed
            .iter()
            .map(|scores| (scores.to_vec(), vec![0.0f64; metrics.len()]))
            .collect()
    };
    Ok(bootstrap
        .into_iter()
        .enumerate()
        .map(
            |(candidate, (means, stds))| PrecisionCandidateSignificance {
                candidate_id: candidate_ids[candidate],
                pvalues: CpuPrecisionValues::F64(if params.permutation_tests == 0 {
                    vec![f64::NAN; metrics.len()]
                } else {
                    exceedances[candidate * metrics.len()..(candidate + 1) * metrics.len()]
                        .iter()
                        .map(|&count| permutation_pvalue_f64(count, params.permutation_tests))
                        .collect()
                }),
                means: CpuPrecisionValues::F64(means),
                stds: CpuPrecisionValues::F64(stds),
            },
        )
        .collect())
}

// A request owns one budget across all complete and partial maxT windows.
// Each permutation drops its target order before returning its maxima.
// Shared column orders occupy only the remaining capacity. They survive
// across windows and are released before any bootstrap work.
fn draw_order_budget(
    profile: PrecisionProfile,
    rows: usize,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> precision::DrawOrderBudget {
    precision::DrawOrderBudget::new(
        profile,
        rows,
        metrics,
        significance_uses_fixed_width_mi(params),
        params
            .permutation_tests
            .min(PRECISION_MAXT_PERMUTATION_BATCH_SIZE) as usize,
    )
}

struct PrecisionSignificanceScratch<'a> {
    interaction_f32: Vec<f32>,
    interaction_f64: Vec<f64>,
    score: precision::PrecisionScoreScratch,
    draw: precision::PermutationTarget<'a>,
}

impl<'a> PrecisionSignificanceScratch<'a> {
    fn new(
        profile: PrecisionProfile,
        shuffled: CpuPrecisionSlice<'a>,
        metrics: &'a [MetricKernel],
        params: &SignificanceParams,
        budget: DrawOrder<'a>,
    ) -> Self {
        Self {
            interaction_f32: Vec::new(),
            interaction_f64: Vec::new(),
            score: precision::PrecisionScoreScratch::new(profile),
            draw: precision::PermutationTarget::new(
                profile,
                shuffled,
                metrics,
                significance_mi_bins(shuffled.len() as u64, params),
                significance_uses_fixed_width_mi(params),
                budget,
            ),
        }
    }
}

fn score_precision_combo_f32_into<'a>(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    scratch: &'a mut PrecisionSignificanceScratch<'_>,
) -> OrchestratorResult<&'a [f32]> {
    scratch
        .draw
        .score_descriptor(
            matrix,
            combo,
            &mut scratch.interaction_f32,
            &mut scratch.interaction_f64,
            &mut scratch.score,
        )?
        .as_f32()
        .ok_or(OrchestratorError::InvalidPlan(
            "f32 permutation score has the wrong result width",
        ))
}

fn score_precision_combo_mixed_into<'a>(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    scratch: &'a mut PrecisionSignificanceScratch<'_>,
) -> OrchestratorResult<&'a [f64]> {
    scratch
        .draw
        .score_descriptor(
            matrix,
            combo,
            &mut scratch.interaction_f32,
            &mut scratch.interaction_f64,
            &mut scratch.score,
        )?
        .as_f64()
        .ok_or(OrchestratorError::InvalidPlan(
            "mixed permutation score has the wrong result width",
        ))
}

fn score_precision_combo_f64_into<'a>(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
    scratch: &'a mut PrecisionSignificanceScratch<'_>,
) -> OrchestratorResult<&'a [f64]> {
    scratch
        .draw
        .score_descriptor(
            matrix,
            combo,
            &mut scratch.interaction_f32,
            &mut scratch.interaction_f64,
            &mut scratch.score,
        )?
        .as_f64()
        .ok_or(OrchestratorError::InvalidPlan(
            "f64 permutation score has the wrong result width",
        ))
}

fn update_precision_max_f32(maxima: &mut [f32], scores: &[f32], metrics: &[MetricKernel]) {
    for (maximum, (&score, &metric)) in maxima.iter_mut().zip(scores.iter().zip(metrics)) {
        *maximum = (*maximum).max(extremeness_f32(score, metric));
    }
}

fn update_precision_max_f64(maxima: &mut [f64], scores: &[f64], metrics: &[MetricKernel]) {
    for (maximum, (&score, &metric)) in maxima.iter_mut().zip(scores.iter().zip(metrics)) {
        *maximum = (*maximum).max(extremeness_f64(score, metric));
    }
}

fn precision_exceedance_slots(
    candidate_count: usize,
    metric_count: usize,
) -> OrchestratorResult<usize> {
    candidate_count
        .checked_mul(metric_count)
        .ok_or(OrchestratorError::InvalidPlan(
            "precision significance exceedance table exceeds host address space",
        ))
}

// Retain only a bounded window of per-permutation metric maxima. Candidate
// comparisons accumulate into the one final count table after each parallel
// window completes, so temporary count storage never multiplies by workers.
const PRECISION_MAXT_PERMUTATION_BATCH_SIZE: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrecisionExceedanceMemoryShape {
    final_count_slots: usize,
    maximum_batch_permutations: usize,
    maximum_batch_value_slots: usize,
}

fn precision_exceedance_memory_shape(
    candidate_count: usize,
    metric_count: usize,
    permutation_tests: u32,
) -> OrchestratorResult<PrecisionExceedanceMemoryShape> {
    let final_count_slots = precision_exceedance_slots(candidate_count, metric_count)?;
    let maximum_batch_permutations = usize::try_from(
        permutation_tests.min(PRECISION_MAXT_PERMUTATION_BATCH_SIZE),
    )
    .map_err(|_| {
        OrchestratorError::InvalidPlan(
            "precision significance permutation batch exceeds host address space",
        )
    })?;
    let maximum_batch_value_slots = maximum_batch_permutations.checked_mul(metric_count).ok_or(
        OrchestratorError::InvalidPlan(
            "precision significance permutation maxima batch exceeds host address space",
        ),
    )?;
    Ok(PrecisionExceedanceMemoryShape {
        final_count_slots,
        maximum_batch_permutations,
        maximum_batch_value_slots,
    })
}

fn parallel_precision_exceedances_f32<O, F>(
    permutation_tests: u32,
    observed: &[O],
    metrics: &[MetricKernel],
    width_error: &'static str,
    maxima_for_permutation: F,
) -> OrchestratorResult<Vec<u32>>
where
    O: AsRef<[f32]> + Sync,
    F: Fn(u32) -> OrchestratorResult<Vec<f32>> + Sync,
{
    if metrics.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "fp32 precision significance requires at least one metric",
        ));
    }
    if observed
        .iter()
        .any(|scores| scores.as_ref().len() != metrics.len())
    {
        return Err(OrchestratorError::InvalidPlan(
            "fp32 precision significance observed width does not match metrics",
        ));
    }
    let memory_shape =
        precision_exceedance_memory_shape(observed.len(), metrics.len(), permutation_tests)?;
    let mut counts = vec![0u32; memory_shape.final_count_slots];
    let mut batch_start = 0u32;
    while batch_start < permutation_tests {
        let batch_end = batch_start
            .saturating_add(PRECISION_MAXT_PERMUTATION_BATCH_SIZE)
            .min(permutation_tests);
        let maxima_batch = (batch_start..batch_end)
            .into_par_iter()
            .map(&maxima_for_permutation)
            .collect::<OrchestratorResult<Vec<_>>>()?;
        if maxima_batch.len() > memory_shape.maximum_batch_permutations {
            return Err(OrchestratorError::InvalidPlan(
                "precision significance permutation batch exceeded its bounded shape",
            ));
        }
        let batch_value_slots = maxima_batch.iter().try_fold(0usize, |slots, maxima| {
            slots
                .checked_add(maxima.len())
                .ok_or(OrchestratorError::InvalidPlan(
                    "precision significance permutation maxima batch exceeds host address space",
                ))
        })?;
        if batch_value_slots > memory_shape.maximum_batch_value_slots {
            return Err(OrchestratorError::InvalidPlan(width_error));
        }
        if maxima_batch
            .iter()
            .any(|maxima| maxima.len() != metrics.len())
        {
            return Err(OrchestratorError::InvalidPlan(width_error));
        }
        // The permutation maxima phase above has completed before this phase
        // begins, so this is not nested Rayon. Each worker owns one disjoint
        // candidate row in the final count table and visits the bounded maxima
        // batch in permutation order, retaining deterministic checked sums
        // without atomics or a worker-sized C x M temporary table.
        counts
            .par_chunks_mut(metrics.len())
            .enumerate()
            .try_for_each(|(candidate, candidate_counts)| {
                let observed_scores = observed[candidate].as_ref();
                for maxima in &maxima_batch {
                    for (metric_index, (&maximum, &metric)) in
                        maxima.iter().zip(metrics).enumerate()
                    {
                        if maximum >= extremeness_f32(observed_scores[metric_index], metric) {
                            candidate_counts[metric_index] = candidate_counts[metric_index]
                                .checked_add(1)
                                .ok_or(OrchestratorError::InvalidPlan(
                                    "precision significance exceedance count overflowed u32",
                                ))?;
                        }
                    }
                }
                Ok(())
            })?;
        batch_start = batch_end;
    }
    Ok(counts)
}

fn parallel_precision_exceedances_f64<O, F>(
    permutation_tests: u32,
    observed: &[O],
    metrics: &[MetricKernel],
    width_error: &'static str,
    maxima_for_permutation: F,
) -> OrchestratorResult<Vec<u32>>
where
    O: AsRef<[f64]> + Sync,
    F: Fn(u32) -> OrchestratorResult<Vec<f64>> + Sync,
{
    if metrics.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "mixed/fp64 precision significance requires at least one metric",
        ));
    }
    if observed
        .iter()
        .any(|scores| scores.as_ref().len() != metrics.len())
    {
        return Err(OrchestratorError::InvalidPlan(
            "mixed/fp64 precision significance observed width does not match metrics",
        ));
    }
    let memory_shape =
        precision_exceedance_memory_shape(observed.len(), metrics.len(), permutation_tests)?;
    let mut counts = vec![0u32; memory_shape.final_count_slots];
    let mut batch_start = 0u32;
    while batch_start < permutation_tests {
        let batch_end = batch_start
            .saturating_add(PRECISION_MAXT_PERMUTATION_BATCH_SIZE)
            .min(permutation_tests);
        let maxima_batch = (batch_start..batch_end)
            .into_par_iter()
            .map(&maxima_for_permutation)
            .collect::<OrchestratorResult<Vec<_>>>()?;
        if maxima_batch.len() > memory_shape.maximum_batch_permutations {
            return Err(OrchestratorError::InvalidPlan(
                "precision significance permutation batch exceeded its bounded shape",
            ));
        }
        let batch_value_slots = maxima_batch.iter().try_fold(0usize, |slots, maxima| {
            slots
                .checked_add(maxima.len())
                .ok_or(OrchestratorError::InvalidPlan(
                    "precision significance permutation maxima batch exceeds host address space",
                ))
        })?;
        if batch_value_slots > memory_shape.maximum_batch_value_slots {
            return Err(OrchestratorError::InvalidPlan(width_error));
        }
        if maxima_batch
            .iter()
            .any(|maxima| maxima.len() != metrics.len())
        {
            return Err(OrchestratorError::InvalidPlan(width_error));
        }
        counts
            .par_chunks_mut(metrics.len())
            .enumerate()
            .try_for_each(|(candidate, candidate_counts)| {
                let observed_scores = observed[candidate].as_ref();
                for maxima in &maxima_batch {
                    for (metric_index, (&maximum, &metric)) in
                        maxima.iter().zip(metrics).enumerate()
                    {
                        if maximum >= extremeness_f64(observed_scores[metric_index], metric) {
                            candidate_counts[metric_index] = candidate_counts[metric_index]
                                .checked_add(1)
                                .ok_or(OrchestratorError::InvalidPlan(
                                    "precision significance exceedance count overflowed u32",
                                ))?;
                        }
                    }
                }
                Ok(())
            })?;
        batch_start = batch_end;
    }
    Ok(counts)
}

fn fixed_precision_maxima_f32(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f32],
    null_family: &NullFamily<'_>,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f32>> {
    let mut maxima = vec![f32::NEG_INFINITY; metrics.len()];
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Fp32,
        CpuPrecisionSlice::F32(shuffled),
        metrics,
        params,
        budget,
    );
    null_family.try_for_each_combo_with_batch_words(DEFAULT_DESCRIPTOR_BATCH_WORDS, |combo| {
        let scores = score_precision_combo_f32_into(matrix, combo, &mut scratch)?;
        update_precision_max_f32(&mut maxima, scores, metrics);
        Ok(())
    })?;
    Ok(maxima)
}

fn fixed_precision_maxima_mixed(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f32],
    null_family: &NullFamily<'_>,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Mixed,
        CpuPrecisionSlice::F32(shuffled),
        metrics,
        params,
        budget,
    );
    null_family.try_for_each_combo_with_batch_words(DEFAULT_DESCRIPTOR_BATCH_WORDS, |combo| {
        let scores = score_precision_combo_mixed_into(matrix, combo, &mut scratch)?;
        update_precision_max_f64(&mut maxima, scores, metrics);
        Ok(())
    })?;
    Ok(maxima)
}

fn fixed_precision_maxima_f64(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f64],
    null_family: &NullFamily<'_>,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(shuffled),
        metrics,
        params,
        budget,
    );
    null_family.try_for_each_combo_with_batch_words(DEFAULT_DESCRIPTOR_BATCH_WORDS, |combo| {
        let scores = score_precision_combo_f64_into(matrix, combo, &mut scratch)?;
        update_precision_max_f64(&mut maxima, scores, metrics);
        Ok(())
    })?;
    Ok(maxima)
}

fn precision_screening_strength_f64(scores: &[f64], metrics: &[MetricKernel]) -> f64 {
    scores
        .iter()
        .zip(metrics)
        .map(|(&score, &metric)| extremeness_f64(score, metric))
        .fold(f64::NEG_INFINITY, f64::max)
}

fn adaptive_precision_maxima_f32(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    screening: &AdaptiveScreening<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f32>> {
    let search = &screening.search;
    let mut maxima = vec![f32::NEG_INFINITY; metrics.len()];
    let mut unary_strengths = Vec::with_capacity(search.unary_features.len());
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Fp32,
        CpuPrecisionSlice::F32(shuffled),
        metrics,
        params,
        budget,
    );
    for &feature in search.unary_features {
        let scores = score_precision_combo_f32_into(matrix, &[feature], &mut scratch)?;
        update_precision_max_f32(&mut maxima, scores, metrics);
        unary_strengths.push((feature, screening_strength(scores, metrics)));
    }
    let higher_features = screening.higher_features(params.backend_kind, &mut unary_strengths);
    for arity in screening.higher_arities(&higher_features) {
        let mut failure = None;
        for_each_combination_limited(
            &higher_features,
            arity,
            search.max_combinations_per_arity,
            |combo| {
                if failure.is_some() {
                    return;
                }
                match score_precision_combo_f32_into(matrix, combo, &mut scratch) {
                    Ok(scores) => update_precision_max_f32(&mut maxima, scores, metrics),
                    Err(error) => failure = Some(error),
                }
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
    }
    Ok(maxima)
}

fn adaptive_precision_maxima_mixed(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f32],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    screening: &AdaptiveScreening<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let search = &screening.search;
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut unary_strengths = Vec::with_capacity(search.unary_features.len());
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Mixed,
        CpuPrecisionSlice::F32(shuffled),
        metrics,
        params,
        budget,
    );
    for &feature in search.unary_features {
        let scores = score_precision_combo_mixed_into(matrix, &[feature], &mut scratch)?;
        update_precision_max_f64(&mut maxima, scores, metrics);
        unary_strengths.push((feature, precision_screening_strength_f64(scores, metrics)));
    }
    let higher_features = screening.higher_features(params.backend_kind, &mut unary_strengths);
    for arity in screening.higher_arities(&higher_features) {
        let mut failure = None;
        for_each_combination_limited(
            &higher_features,
            arity,
            search.max_combinations_per_arity,
            |combo| {
                if failure.is_some() {
                    return;
                }
                match score_precision_combo_mixed_into(matrix, combo, &mut scratch) {
                    Ok(scores) => update_precision_max_f64(&mut maxima, scores, metrics),
                    Err(error) => failure = Some(error),
                }
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
    }
    Ok(maxima)
}

fn adaptive_precision_maxima_f64(
    matrix: &CpuPrecisionMatrix,
    shuffled: &[f64],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    screening: &AdaptiveScreening<'_>,
    budget: DrawOrder<'_>,
) -> OrchestratorResult<Vec<f64>> {
    let search = &screening.search;
    let mut maxima = vec![f64::NEG_INFINITY; metrics.len()];
    let mut unary_strengths = Vec::with_capacity(search.unary_features.len());
    let mut scratch = PrecisionSignificanceScratch::new(
        PrecisionProfile::Fp64,
        CpuPrecisionSlice::F64(shuffled),
        metrics,
        params,
        budget,
    );
    for &feature in search.unary_features {
        let scores = score_precision_combo_f64_into(matrix, &[feature], &mut scratch)?;
        update_precision_max_f64(&mut maxima, scores, metrics);
        unary_strengths.push((feature, precision_screening_strength_f64(scores, metrics)));
    }
    let higher_features = screening.higher_features(params.backend_kind, &mut unary_strengths);
    for arity in screening.higher_arities(&higher_features) {
        let mut failure = None;
        for_each_combination_limited(
            &higher_features,
            arity,
            search.max_combinations_per_arity,
            |combo| {
                if failure.is_some() {
                    return;
                }
                match score_precision_combo_f64_into(matrix, combo, &mut scratch) {
                    Ok(scores) => update_precision_max_f64(&mut maxima, scores, metrics),
                    Err(error) => failure = Some(error),
                }
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
    }
    Ok(maxima)
}

/// Evaluate permutation p-values + bootstrap stability for a set of candidate
/// `combos` whose observed metric values are `observed` (aligned to `combos`,
/// each inner slice aligned to `metrics`). Returns one `CandidateSignificance`
/// per combo, in the same order. This compatibility entrypoint uses the selected
/// combos as the permutation family. Callers with a larger fixed family must use
/// [`evaluate_with_null_family`]; target-dependent screening must use
/// [`evaluate_with_adaptive_search`].
pub fn evaluate(
    matrix: &CpuMatrix,
    combos: &[Vec<u32>],
    observed: &[Vec<f32>],
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> Vec<CandidateSignificance> {
    evaluate_impl(
        matrix,
        combos,
        observed,
        PermutationFamily::Fixed(NullFamily::Selected(combos)),
        metrics,
        params,
    )
}

/// Evaluate selected report rows while deriving each permutation's maxT null
/// statistic from every candidate in `null_family`. The plan stays in compact,
/// borrowed descriptor form: permutations stream its chunks and retain only one
/// maximum per metric. This path is valid only when candidate generation is
/// target-independent. Bootstrap stability remains selected-only.
pub fn evaluate_with_null_family(
    matrix: &CpuMatrix,
    selected_combos: &[Vec<u32>],
    selected_observed: &[Vec<f32>],
    null_family: &CompiledPlan,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> OrchestratorResult<Vec<CandidateSignificance>> {
    validate_null_family_plan(matrix, null_family, params.backend_kind)?;
    let null_family = NullFamily::Plan(null_family.descriptor_batch_source()?);
    validate_selected_rows(
        matrix,
        selected_combos,
        selected_observed,
        &null_family,
        metrics,
    )?;
    Ok(evaluate_impl(
        matrix,
        selected_combos,
        selected_observed,
        PermutationFamily::Fixed(null_family),
        metrics,
        params,
    ))
}

/// Evaluate selected report rows against the same adaptive search that produced
/// the observed higher-order family. `observed_family` validates candidate
/// identity, while each permutation independently re-scores the unary pool and
/// rebuilds its own higher-order shortlist before taking maxT maxima.
pub fn evaluate_with_adaptive_search(
    matrix: &CpuMatrix,
    selected_combos: &[Vec<u32>],
    selected_observed: &[Vec<f32>],
    observed_family: &CompiledPlan,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
    search: &AdaptiveSearchSpec<'_>,
) -> OrchestratorResult<Vec<CandidateSignificance>> {
    validate_null_family_plan(matrix, observed_family, params.backend_kind)?;
    let observed_family = NullFamily::Plan(observed_family.descriptor_batch_source()?);
    validate_selected_rows(
        matrix,
        selected_combos,
        selected_observed,
        &observed_family,
        metrics,
    )?;
    validate_adaptive_search(matrix, search)?;
    Ok(evaluate_impl(
        matrix,
        selected_combos,
        selected_observed,
        PermutationFamily::Adaptive(AdaptiveScreening::new(
            *search,
            !selected_combos.is_empty() && params.permutation_tests > 1,
        )),
        metrics,
        params,
    ))
}

fn update_permutation_max(maxima: &mut [f32], scores: &[f32], metrics: &[MetricKernel]) {
    for (metric_index, &value) in scores.iter().enumerate() {
        let strength = extremeness(value, metrics[metric_index]);
        if strength > maxima[metric_index] {
            maxima[metric_index] = strength;
        }
    }
}

fn fixed_permutation_maxima(
    matrix: &CpuMatrix,
    shuffled: &[f32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    null_family: &NullFamily<'_>,
    max_descriptor_words: usize,
) -> Vec<f32> {
    let mut maxima = vec![f32::NEG_INFINITY; metrics.len()];
    let mut interaction_scratch = Vec::with_capacity(matrix.rows() as usize);
    let mut score_scratch = Vec::with_capacity(metrics.len());
    null_family.for_each_combo_with_batch_words(max_descriptor_words, |combo| {
        if combo.len() == 1 {
            score_signal_into(
                matrix.column(combo[0] as usize),
                shuffled,
                metrics,
                mi_bins,
                mi_approximate,
                &mut score_scratch,
            );
        } else {
            interaction_signal_into(matrix, combo, &mut interaction_scratch);
            score_signal_into(
                &interaction_scratch,
                shuffled,
                metrics,
                mi_bins,
                mi_approximate,
                &mut score_scratch,
            );
        }
        update_permutation_max(&mut maxima, &score_scratch, metrics);
    });
    maxima
}

fn adaptive_permutation_maxima(
    matrix: &CpuMatrix,
    shuffled: &[f32],
    metrics: &[MetricKernel],
    mi_bins: u32,
    mi_approximate: bool,
    backend_kind: BackendKind,
    screening: &AdaptiveScreening<'_>,
) -> Vec<f32> {
    let search = &screening.search;
    let metric_count = metrics.len();
    let mut maxima = vec![f32::NEG_INFINITY; metric_count];
    let mut unary_strengths = Vec::with_capacity(search.unary_features.len());
    let mut score_scratch = Vec::with_capacity(metric_count);

    for &feature in search.unary_features {
        score_signal_into(
            matrix.column(feature as usize),
            shuffled,
            metrics,
            mi_bins,
            mi_approximate,
            &mut score_scratch,
        );
        update_permutation_max(&mut maxima, &score_scratch, metrics);
        unary_strengths.push((feature, screening_strength(&score_scratch, metrics)));
    }
    let higher_features = screening.higher_features(backend_kind, &mut unary_strengths);
    let mut interaction_scratch = Vec::with_capacity(matrix.rows() as usize);
    for arity in screening.higher_arities(&higher_features) {
        for_each_combination_limited(
            &higher_features,
            arity,
            search.max_combinations_per_arity,
            |combo| {
                interaction_signal_into(matrix, combo, &mut interaction_scratch);
                score_signal_into(
                    &interaction_scratch,
                    shuffled,
                    metrics,
                    mi_bins,
                    mi_approximate,
                    &mut score_scratch,
                );
                update_permutation_max(&mut maxima, &score_scratch, metrics);
            },
        );
    }
    maxima
}

fn evaluate_impl(
    matrix: &CpuMatrix,
    combos: &[Vec<u32>],
    observed: &[Vec<f32>],
    permutation_family: PermutationFamily<'_>,
    metrics: &[MetricKernel],
    params: &SignificanceParams,
) -> Vec<CandidateSignificance> {
    let candidate_count = combos.len();
    let metric_count = metrics.len();
    if candidate_count == 0 || metric_count == 0 {
        return Vec::new();
    }
    let mi_bins = significance_mi_bins(matrix.rows(), params);
    let mi_approximate = significance_uses_fixed_width_mi(params);

    // Permutation pass (Westfall-Young maxT). Each permutation is independent ->
    // rayon-parallel, with a per-permutation seeded target shuffle. The null
    // statistic per metric is the MAX association across the full screened family;
    // counting each candidate's observed association against this max-null yields
    // family-wise multiplicity-corrected p-values. This is what stops screening
    // many candidates from manufacturing "significant" hits out of pure noise:
    // the winning candidate is judged against the distribution of the winner under
    // the null, not against its own marginal null.
    let permutations = params.permutation_tests as usize;
    let mut counts = vec![0u32; candidate_count * metric_count];
    if permutations > 0 {
        let target = matrix.target();
        let observed_ext: Vec<f32> = (0..candidate_count)
            .flat_map(|ci| (0..metric_count).map(move |mi| (ci, mi)))
            .map(|(ci, mi)| extremeness(observed[ci][mi], metrics[mi]))
            .collect();
        counts = (0..permutations)
            .into_par_iter()
            .map(|p| {
                let shuffled = permutation_target(target, params.random_seed, p as u32);
                let perm_max = match &permutation_family {
                    PermutationFamily::Fixed(null_family) => fixed_permutation_maxima(
                        matrix,
                        &shuffled,
                        metrics,
                        mi_bins,
                        mi_approximate,
                        null_family,
                        DEFAULT_DESCRIPTOR_BATCH_WORDS,
                    ),
                    PermutationFamily::Adaptive(search) => adaptive_permutation_maxima(
                        matrix,
                        &shuffled,
                        metrics,
                        mi_bins,
                        mi_approximate,
                        params.backend_kind,
                        search,
                    ),
                };
                let mut local = vec![0u32; candidate_count * metric_count];
                for ci in 0..candidate_count {
                    for mi in 0..metric_count {
                        if perm_max[mi] >= observed_ext[ci * metric_count + mi] {
                            local[ci * metric_count + mi] += 1;
                        }
                    }
                }
                local
            })
            .reduce(
                || vec![0u32; candidate_count * metric_count],
                |mut acc, local| {
                    for (slot, value) in acc.iter_mut().zip(local) {
                        *slot += value;
                    }
                    acc
                },
            );
    }

    // Stability pass: each bootstrap resample is independent -> rayon-parallel.
    // Collect the metric grid per repeat, then fold into per-candidate mean/std.
    let repeats = params.num_repeats as usize;
    let rows = matrix.rows() as usize;
    let mut selected_features = combos
        .iter()
        .flat_map(|combo| combo.iter().copied())
        .collect::<Vec<_>>();
    selected_features.sort_unstable();
    selected_features.dedup();
    let parallel_repeats = repeats.min(rayon::current_num_threads()).max(1);
    let per_repeat_cache_budget = BOOTSTRAP_COLUMN_CACHE_BUDGET_BYTES / parallel_repeats;
    let column_cache_bytes = selected_features
        .len()
        .saturating_mul(rows)
        .saturating_mul(std::mem::size_of::<f32>());
    let cache_resampled_columns = column_cache_bytes <= per_repeat_cache_budget;
    let repeat_grids: Vec<Vec<f32>> = if repeats <= 1 {
        Vec::new()
    } else {
        (0..repeats)
            .into_par_iter()
            .map(|r| {
                let seed = mix_seed(params.random_seed, 0x5A5A_5A5A, r as u64);
                let indices = bootstrap_indices(rows, seed);
                let y = indices
                    .iter()
                    .map(|&index| matrix.target()[index])
                    .collect::<Vec<_>>();
                let columns = cache_resampled_columns
                    .then(|| gather_resampled_columns(matrix, &selected_features, &indices));
                let mut signal = Vec::with_capacity(rows);
                let mut scores = Vec::with_capacity(metric_count);
                let mut flat = vec![0.0f32; candidate_count * metric_count];
                for (ci, combo) in combos.iter().enumerate() {
                    if let Some(columns) = &columns {
                        resampled_signal_into(combo, &selected_features, columns, &mut signal);
                    } else {
                        resampled_signal_from_matrix_into(matrix, combo, &indices, &mut signal);
                    }
                    score_signal_into(&signal, &y, metrics, mi_bins, mi_approximate, &mut scores);
                    for (mi, &value) in scores.iter().enumerate() {
                        flat[ci * metric_count + mi] = value;
                    }
                }
                flat
            })
            .collect()
    };

    (0..candidate_count)
        .map(|ci| {
            let mut pvalues = vec![f32::NAN; metric_count];
            let mut means = vec![0.0f32; metric_count];
            let mut stds = vec![0.0f32; metric_count];
            for mi in 0..metric_count {
                if permutations > 0 {
                    pvalues[mi] = permutation_pvalue_f32(
                        counts[ci * metric_count + mi],
                        params.permutation_tests,
                    );
                }
                if repeats > 1 {
                    let samples: Vec<f32> = repeat_grids
                        .iter()
                        .map(|grid| grid[ci * metric_count + mi])
                        .collect();
                    let (mean, std) = mean_std(&samples);
                    means[mi] = mean;
                    stds[mi] = std;
                } else {
                    means[mi] = observed[ci][mi];
                }
            }
            CandidateSignificance {
                pvalues,
                means,
                stds,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_orchestrator::plan::combos::{
        build_continuous_plan, build_continuous_plan_for_feature_orders, ContinuousPlanRequest,
    };
    use gafime_types::{
        GafimeRankSpec, GAFIME_BACKEND_CUDA, GAFIME_BACKEND_METAL, GAFIME_METRIC_PEARSON,
        GAFIME_METRIC_R2,
    };

    fn pearson_r2() -> Vec<MetricKernel> {
        vec![MetricKernel::Pearson, MetricKernel::R2]
    }

    fn precision_profiles() -> [PrecisionProfile; 3] {
        [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ]
    }

    fn precision_parity_metrics() -> [MetricKernel; 4] {
        [
            MetricKernel::Pearson,
            MetricKernel::Spearman,
            MetricKernel::MutualInfo,
            MetricKernel::R2,
        ]
    }

    fn precision_parity_params() -> SignificanceParams {
        SignificanceParams {
            permutation_tests: 5,
            num_repeats: 4,
            random_seed: 0x51A7_7E57,
            mi_bins: 4,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: true,
        }
    }

    fn precision_parity_data(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let features = (0..rows * cols)
            .map(|index| {
                let row = (index / cols) as f32 + 1.0;
                let column = (index % cols) as f32 + 1.0;
                (row * column * 0.071).sin()
                    + (row * (column + 0.5) * 0.037).cos()
                    + row * column * 0.000_7
            })
            .collect();
        let target = (0..rows)
            .map(|row| {
                let row = row as f32 + 1.0;
                (row * 0.113).sin() + (row * 0.047).cos() + row * 0.001_3
            })
            .collect();
        (features, target)
    }

    fn precision_parity_matrix(
        profile: PrecisionProfile,
        rows: usize,
        cols: usize,
    ) -> CpuPrecisionMatrix {
        let (features, target) = precision_parity_data(rows, cols);
        match profile {
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                CpuPrecisionMatrix::from_row_major_f32(
                    profile,
                    rows as u64,
                    cols as u32,
                    features,
                    target,
                )
                .unwrap()
            }
            PrecisionProfile::Fp64 => CpuPrecisionMatrix::from_row_major_f64(
                profile,
                rows as u64,
                cols as u32,
                features.into_iter().map(f64::from).collect(),
                target.into_iter().map(f64::from).collect(),
            )
            .unwrap(),
        }
    }

    fn column_major_f32(row_major: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut columns = Vec::with_capacity(row_major.len());
        for column in 0..cols {
            for row in 0..rows {
                columns.push(row_major[row * cols + column]);
            }
        }
        columns
    }

    fn precision_test_pools() -> (rayon::ThreadPool, rayon::ThreadPool) {
        (
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        )
    }

    fn assert_precision_values_bit_equal(
        single: &CpuPrecisionValues,
        parallel: &CpuPrecisionValues,
        context: &str,
    ) {
        match (single, parallel) {
            (CpuPrecisionValues::F32(single), CpuPrecisionValues::F32(parallel)) => {
                assert_eq!(single.len(), parallel.len(), "{context}");
                assert_eq!(
                    single
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    parallel
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{context}"
                );
            }
            (CpuPrecisionValues::F64(single), CpuPrecisionValues::F64(parallel)) => {
                assert_eq!(single.len(), parallel.len(), "{context}");
                assert_eq!(
                    single
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    parallel
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{context}"
                );
            }
            _ => panic!("precision result dtype changed: {context}"),
        }
    }

    fn assert_precision_results_bit_equal(
        single: &[PrecisionCandidateSignificance],
        parallel: &[PrecisionCandidateSignificance],
        context: &str,
    ) {
        assert_eq!(single.len(), parallel.len(), "{context}");
        for (row, (single, parallel)) in single.iter().zip(parallel).enumerate() {
            assert_eq!(
                single.candidate_id, parallel.candidate_id,
                "{context} row={row}"
            );
            assert_precision_values_bit_equal(
                &single.pvalues,
                &parallel.pvalues,
                &format!("{context} row={row} pvalues"),
            );
            assert_precision_values_bit_equal(
                &single.means,
                &parallel.means,
                &format!("{context} row={row} means"),
            );
            assert_precision_values_bit_equal(
                &single.stds,
                &parallel.stds,
                &format!("{context} row={row} stds"),
            );
        }
    }

    fn expanded_paths_for_profile(profile: PrecisionProfile) -> Vec<PrecisionDecisionPath> {
        let mut paths = expanded_f32_paths();
        match profile {
            PrecisionProfile::Fp32 => paths,
            PrecisionProfile::Mixed => {
                for path in &mut paths {
                    let CpuPrecisionScalar::F32(gain) = path.gain else {
                        unreachable!()
                    };
                    path.gain = CpuPrecisionScalar::F64(f64::from(gain));
                }
                paths
            }
            PrecisionProfile::Fp64 => {
                for path in &mut paths {
                    for node in &mut path.nodes {
                        let CpuPrecisionScalar::F32(threshold) = node.threshold else {
                            unreachable!()
                        };
                        node.threshold = CpuPrecisionScalar::F64(f64::from(threshold));
                    }
                    let CpuPrecisionScalar::F32(gain) = path.gain else {
                        unreachable!()
                    };
                    path.gain = CpuPrecisionScalar::F64(f64::from(gain));
                }
                paths
            }
        }
    }

    fn serial_bootstrap_reference_f32(
        signals: &[Vec<f32>],
        target: &[f32],
        metrics: &[MetricKernel],
        params: &SignificanceParams,
        candidate_ids: &[u64],
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let repeats = params.num_repeats as usize;
        signals
            .iter()
            .enumerate()
            .map(|(candidate, signal)| {
                let mut samples = vec![Vec::with_capacity(repeats); metrics.len()];
                for repeat in 0..repeats {
                    let indices = bootstrap_indices(
                        target.len(),
                        mix_seed(
                            params.random_seed,
                            0xB007_57A9 ^ candidate_ids[candidate],
                            repeat as u64,
                        ),
                    );
                    let x = indices
                        .iter()
                        .map(|&index| signal[index])
                        .collect::<Vec<_>>();
                    let y = indices
                        .iter()
                        .map(|&index| target[index])
                        .collect::<Vec<_>>();
                    let scores = score_all_f32(PrecisionProfile::Fp32, &x, &y, metrics, params);
                    for (metric_samples, &value) in samples.iter_mut().zip(&scores) {
                        metric_samples.push(value);
                    }
                }
                mean_std_f32(&samples)
            })
            .collect()
    }

    fn serial_bootstrap_reference_mixed(
        signals: &[Vec<f32>],
        target: &[f32],
        metrics: &[MetricKernel],
        params: &SignificanceParams,
        candidate_ids: &[u64],
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let repeats = params.num_repeats as usize;
        signals
            .iter()
            .enumerate()
            .map(|(candidate, signal)| {
                let mut samples = vec![Vec::with_capacity(repeats); metrics.len()];
                for repeat in 0..repeats {
                    let indices = bootstrap_indices(
                        target.len(),
                        mix_seed(
                            params.random_seed,
                            0xB007_57A9 ^ candidate_ids[candidate],
                            repeat as u64,
                        ),
                    );
                    let x = indices
                        .iter()
                        .map(|&index| signal[index])
                        .collect::<Vec<_>>();
                    let y = indices
                        .iter()
                        .map(|&index| target[index])
                        .collect::<Vec<_>>();
                    let scores =
                        score_all_f64_from_f32(PrecisionProfile::Mixed, &x, &y, metrics, params);
                    for (metric_samples, &value) in samples.iter_mut().zip(&scores) {
                        metric_samples.push(value);
                    }
                }
                mean_std_f64(&samples)
            })
            .collect()
    }

    fn serial_bootstrap_reference_f64(
        signals: &[Vec<f64>],
        target: &[f64],
        metrics: &[MetricKernel],
        params: &SignificanceParams,
        candidate_ids: &[u64],
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let repeats = params.num_repeats as usize;
        signals
            .iter()
            .enumerate()
            .map(|(candidate, signal)| {
                let mut samples = vec![Vec::with_capacity(repeats); metrics.len()];
                for repeat in 0..repeats {
                    let indices = bootstrap_indices(
                        target.len(),
                        mix_seed(
                            params.random_seed,
                            0xB007_57A9 ^ candidate_ids[candidate],
                            repeat as u64,
                        ),
                    );
                    let x = indices
                        .iter()
                        .map(|&index| signal[index])
                        .collect::<Vec<_>>();
                    let y = indices
                        .iter()
                        .map(|&index| target[index])
                        .collect::<Vec<_>>();
                    let scores = score_all_f64(PrecisionProfile::Fp64, &x, &y, metrics, params);
                    for (metric_samples, &value) in samples.iter_mut().zip(&scores) {
                        metric_samples.push(value);
                    }
                }
                mean_std_f64(&samples)
            })
            .collect()
    }

    fn assert_bootstrap_summary_f32_bits(
        expected: &[(Vec<f32>, Vec<f32>)],
        actual: &[(Vec<f32>, Vec<f32>)],
    ) {
        assert_eq!(expected.len(), actual.len());
        for ((expected_mean, expected_std), (actual_mean, actual_std)) in
            expected.iter().zip(actual)
        {
            assert_precision_values_bit_equal(
                &CpuPrecisionValues::F32(expected_mean.clone()),
                &CpuPrecisionValues::F32(actual_mean.clone()),
                "bootstrap fp32 mean",
            );
            assert_precision_values_bit_equal(
                &CpuPrecisionValues::F32(expected_std.clone()),
                &CpuPrecisionValues::F32(actual_std.clone()),
                "bootstrap fp32 std",
            );
        }
    }

    fn assert_bootstrap_summary_f64_bits(
        expected: &[(Vec<f64>, Vec<f64>)],
        actual: &[(Vec<f64>, Vec<f64>)],
    ) {
        assert_eq!(expected.len(), actual.len());
        for ((expected_mean, expected_std), (actual_mean, actual_std)) in
            expected.iter().zip(actual)
        {
            assert_precision_values_bit_equal(
                &CpuPrecisionValues::F64(expected_mean.clone()),
                &CpuPrecisionValues::F64(actual_mean.clone()),
                "bootstrap f64 mean",
            );
            assert_precision_values_bit_equal(
                &CpuPrecisionValues::F64(expected_std.clone()),
                &CpuPrecisionValues::F64(actual_std.clone()),
                "bootstrap f64 std",
            );
        }
    }

    #[test]
    fn precision_significance_keeps_each_profile_public_dtype() {
        let params = SignificanceParams {
            permutation_tests: 3,
            num_repeats: 3,
            random_seed: 19,
            mi_bins: 2,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: true,
        };
        let combos = vec![vec![0]];
        let metrics = vec![MetricKernel::Pearson, MetricKernel::MutualInfo];
        let fp32 = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Fp32,
            5,
            1,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 1.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        let mixed = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Mixed,
            5,
            1,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 1.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        let fp32_values = evaluate_precision_shortlist(&fp32, &combos, &metrics, &params).unwrap();
        let mixed_values =
            evaluate_precision_shortlist(&mixed, &combos, &metrics, &params).unwrap();
        assert!(matches!(fp32_values[0].pvalues, CpuPrecisionValues::F32(_)));
        assert!(matches!(fp32_values[0].means, CpuPrecisionValues::F32(_)));
        assert!(matches!(fp32_values[0].stds, CpuPrecisionValues::F32(_)));
        assert!(matches!(
            mixed_values[0].pvalues,
            CpuPrecisionValues::F64(_)
        ));
        assert!(matches!(mixed_values[0].means, CpuPrecisionValues::F64(_)));
        assert!(matches!(mixed_values[0].stds, CpuPrecisionValues::F64(_)));
    }

    #[test]
    fn precision_significance_is_identical_in_single_and_multi_worker_pools() {
        const ROWS: usize = 127;
        const COLS: usize = 24;
        let f32_values = (0..ROWS * COLS)
            .map(|index| {
                let row = (index / COLS) as f32;
                let column = (index % COLS) as f32 + 1.0;
                (row * (0.011 * column)).sin() + row * column * 0.000_3
            })
            .collect::<Vec<_>>();
        let f32_target = (0..ROWS)
            .map(|row| {
                let row = row as f32;
                (row * 0.037).cos() + row * 0.002
            })
            .collect::<Vec<_>>();
        let combos = (0..COLS)
            .map(|column| vec![column as u32])
            .collect::<Vec<_>>();
        let metrics = [
            MetricKernel::Pearson,
            MetricKernel::Spearman,
            MetricKernel::MutualInfo,
            MetricKernel::R2,
        ];
        let params = SignificanceParams {
            permutation_tests: 8,
            num_repeats: 8,
            random_seed: 0xC011_AB1E,
            mi_bins: 8,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: true,
        };
        let one_worker = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let multi_worker = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let matrix = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                    CpuPrecisionMatrix::from_row_major_f32(
                        profile,
                        ROWS as u64,
                        COLS as u32,
                        f32_values.clone(),
                        f32_target.clone(),
                    )
                    .unwrap()
                }
                PrecisionProfile::Fp64 => CpuPrecisionMatrix::from_row_major_f64(
                    profile,
                    ROWS as u64,
                    COLS as u32,
                    f32_values.iter().map(|&value| f64::from(value)).collect(),
                    f32_target.iter().map(|&value| f64::from(value)).collect(),
                )
                .unwrap(),
            };
            let single = one_worker
                .install(|| evaluate_precision_shortlist(&matrix, &combos, &metrics, &params))
                .unwrap();
            let parallel = multi_worker
                .install(|| evaluate_precision_shortlist(&matrix, &combos, &metrics, &params))
                .unwrap();
            assert_eq!(single, parallel, "profile={profile:?}");
            assert_eq!(
                parallel
                    .iter()
                    .map(|result| result.candidate_id)
                    .collect::<Vec<_>>(),
                (0..COLS as u64).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn precision_fixed_null_family_is_bit_identical_across_worker_counts() {
        const ROWS: usize = 24;
        const COLS: usize = 5;
        let metrics = precision_parity_metrics();
        let params = precision_parity_params();
        let combos = vec![vec![0], vec![1], vec![0, 2], vec![1, 3, 4]];
        let candidate_ids = [101, 207, 309, 411];
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let matrix = precision_parity_matrix(profile, ROWS, COLS);
            let observed = combos
                .iter()
                .map(|combo| {
                    precision::score_precision_continuous_combo(
                        &matrix,
                        combo,
                        &metrics,
                        params.mi_bins,
                        params.mi_approximate,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let single = one_worker
                .install(|| {
                    let plan = precision_plan(ROWS as u64, COLS as u32, 3);
                    evaluate_precision_with_null_family(
                        &matrix,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &plan,
                        &metrics,
                        &params,
                    )
                })
                .unwrap();
            let parallel = four_workers
                .install(|| {
                    let plan = precision_plan(ROWS as u64, COLS as u32, 3);
                    evaluate_precision_with_null_family(
                        &matrix,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &plan,
                        &metrics,
                        &params,
                    )
                })
                .unwrap();
            assert_precision_results_bit_equal(
                &single,
                &parallel,
                &format!("fixed-null profile={profile:?}"),
            );
        }
    }

    #[test]
    fn replay_requires_the_same_warm_target_generation() {
        fn check<T: Copy>(signals: &impl BootstrapSignals<T>, y: &[T], warm: bool) {
            assert_eq!(signals.resident_order(y).is_some(), warm);
            let mut copy = y.to_vec();
            assert!(signals.resident_order(&copy).is_none());
            copy.reverse();
            assert!(signals.resident_order(&copy).is_none());
            assert!(signals.resident_order(&y[..y.len() - 1]).is_none());
        }
        let verify = |matrix: &CpuPrecisionMatrix, warm| {
            let signals = SelectedCombos {
                matrix,
                combos: &[],
            };
            match matrix.target() {
                CpuPrecisionSlice::F32(y) => check(&signals, y, warm),
                CpuPrecisionSlice::F64(y) => check(&signals, y, warm),
            }
        };
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        for profile in precision_profiles() {
            let mut matrix = precision_parity_matrix(profile, 128, 2);
            let observe = |matrix: &CpuPrecisionMatrix, metrics: &[MetricKernel], fixed| {
                precision::score_precision_continuous_combo(matrix, &[0], metrics, 96, fixed)
                    .unwrap();
            };
            observe(&matrix, &metrics[..1], false);
            observe(&matrix, &metrics, true);
            verify(&matrix, false);
            observe(&matrix, &metrics, false);
            verify(&matrix, true);
            verify(&matrix.clone(), false);
            assert!(matrix.replace_target_f64(vec![1.0; 127]).is_err());
            verify(&matrix, true);
            let mut next: Vec<_> = (0..128).rev().map(f64::from).collect();
            matrix.replace_target_f64(next.clone()).unwrap();
            verify(&matrix, false);
            observe(&matrix, &metrics, false);
            verify(&matrix, true);
            next[63] = f64::NAN;
            matrix.replace_target_f64(next).unwrap();
            observe(&matrix, &metrics, false);
            verify(&matrix, false);
        }
    }

    #[test]
    fn unary_orders_cannot_follow_a_moving_missing_target() {
        use gafime_types::{GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_SPEARMAN};

        // Seed 129 gives permutations [0,1,2,3] and [0,2,1,3]. Both
        // leave y = [1,2,3] after filtering. X ranks change from [0,1,2]
        // to [0,1.5,1.5] as the signed zeros become a tie. Thus rho drops
        // from 1 to sqrt(3)/2. X labels change from 001 to 011 against
        // 001, lowering corrected MI from 0.470 to 0.008 nats. Only the
        // first draw meets either observed score, including equality.
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let params = SignificanceParams {
            permutation_tests: 2,
            num_repeats: 1,
            random_seed: 129,
            mi_bins: 2,
            mi_approximate: false,
            ..precision_parity_params()
        };
        for profile in precision_profiles() {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                4,
                1,
                vec![-2., -1., -0., 0.],
                vec![1., 2., f64::NAN, 3.],
            )
            .unwrap();
            let plan = build_continuous_plan(ContinuousPlanRequest {
                precision: profile,
                backend_kind: params.backend_kind,
                n_samples: 4,
                n_features: 1,
                max_arity: 1,
                max_combinations_per_arity: 1,
                metric_ids: vec![GAFIME_METRIC_SPEARMAN, GAFIME_METRIC_MUTUAL_INFO],
                mi_bins: params.mi_bins,
                rank: GafimeRankSpec::default(),
            })
            .unwrap();
            let observed =
                precision::score_precision_continuous_combo(&matrix, &[0], &metrics, 2, false)
                    .unwrap();
            let results = evaluate_precision_with_null_family(
                &matrix,
                &[vec![0]],
                &[observed],
                &[0],
                &plan,
                &metrics,
                &params,
            )
            .unwrap();
            let expected = match profile {
                PrecisionProfile::Fp32 => CpuPrecisionValues::F32(vec![2. / 3.; 2]),
                _ => CpuPrecisionValues::F64(vec![2. / 3.; 2]),
            };
            assert_eq!(results[0].pvalues, expected, "{profile:?}");
        }
    }

    #[test]
    fn fixed_mi_draws_follow_replaced_ranges_across_the_stripe_boundary() {
        let params = SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            mi_bins: 2,
            ..precision_parity_params()
        };
        let metrics = [MetricKernel::MutualInfo];
        let combos = [vec![0]];
        let family = NullFamily::Selected(&combos);
        for n in [4, 16_384, 16_385] {
            let y: Vec<_> = (0..n).map(|i| f32::from(i >= n / 2)).collect();
            // Make the one draw perfectly associated even after rescaling.
            // Stale [0,1] bounds collapse [0,0.125] into a single bin.
            let x = shuffle_f32(&y, permutation_seed(params.random_seed, 0));
            let mut matrix = CpuPrecisionMatrix::from_row_major_f32(
                PrecisionProfile::Mixed,
                n as u64,
                1,
                x.clone(),
                y.clone(),
            )
            .unwrap();
            for high in [1., 0.125, 1.] {
                matrix
                    .replace_target_f32(y.iter().map(|v| v * high).collect())
                    .unwrap();
                let signals = SelectedCombos {
                    matrix: &matrix,
                    combos: &combos,
                };
                let observed =
                    precision::score_precision_continuous_combo(&matrix, &[0], &metrics, 2, true)
                        .unwrap();
                finish_precision_mixed(
                    &signals,
                    matrix.target_f32().unwrap(),
                    &[observed.as_f64().unwrap()],
                    &[0],
                    &metrics,
                    &params,
                    OrderFamily::default(),
                    |permuted, order| {
                        assert!(order.unary.is_some());
                        assert!(permuted.iter().zip(&x).all(|(a, b)| *a == *b * high));
                        let score = |o| {
                            fixed_precision_maxima_mixed(
                                &matrix, permuted, &family, &metrics, &params, o,
                            )
                        };
                        let actual = score(order)?;
                        let plain = score(DrawOrder::local(order.budget))?;
                        assert!(plain[0] > 0.0);
                        assert_eq!(actual[0].to_bits(), plain[0].to_bits());
                        Ok(actual)
                    },
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn sparse_unary_index_keeps_a_hidden_winner_in_the_null_family() {
        use gafime_types::GAFIME_METRIC_SPEARMAN;
        let y: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let draw = permutation_target(&y, 7, 0);
        const WIDTH: usize = 4_097;
        let mut features = vec![0.; 8 * WIDTH];
        for i in 0..8 {
            features[i * WIDTH + 7] = if i < 2 { (1 - i) as f32 } else { i as f32 };
            features[i * WIDTH + 4_096] = draw[i];
        }
        let matrix = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Mixed,
            8,
            WIDTH as u32,
            features,
            y,
        )
        .unwrap();
        let params = SignificanceParams {
            permutation_tests: 33,
            num_repeats: 1,
            random_seed: 7,
            ..precision_parity_params()
        };
        let metrics = [MetricKernel::Spearman];
        let observed =
            precision::score_precision_continuous_combo(&matrix, &[7], &metrics, 4, false).unwrap();
        let plan = |ids| {
            CompiledPlan::single_chunk(
                GAFIME_BACKEND_CPU,
                8,
                WIDTH as u32,
                GAFIME_FAMILY_CONTINUOUS,
                1,
                ids,
                vec![GAFIME_METRIC_SPEARMAN],
            )
        };
        let evaluate = |ids: Vec<u32>| {
            let results = evaluate_precision_with_null_family(
                &matrix,
                &[vec![7]],
                std::slice::from_ref(&observed),
                &[0],
                &plan(ids),
                &metrics,
                &params,
            )
            .unwrap();
            results[0].pvalues.as_f64().unwrap()[0]
        };
        // Draw zero exactly matches hidden column 4096. It is a strict hit
        // against feature 7's observed 41/42 whereas 7 alone misses.
        let full = evaluate(vec![4096, 7]);
        assert!(full > evaluate(vec![7]));
        assert_eq!(full, evaluate(vec![7, 4096]));

        // Adaptive screening visits an extra physical column absent
        // from the observed family. Check every draw through the tail.
        let search = AdaptiveSearchSpec {
            unary_features: &[4096, 7],
            candidate_feature_count: WIDTH as u32,
            max_arity: 2,
            max_combinations_per_arity: 2,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[7],
        };
        let combos = [vec![7]];
        let actual = evaluate_precision_with_adaptive_search(
            &matrix,
            &combos,
            std::slice::from_ref(&observed),
            &[0],
            &plan(vec![7]),
            &metrics,
            &params,
            &search,
        )
        .unwrap();
        assert_eq!(
            candidate_columns(&matrix, &[], 2, &metrics, &params, PairOrders::Screened).capacity(),
            0
        );
        let mut ids =
            candidate_columns(&matrix, &combos, 2, &metrics, &params, PairOrders::Screened);
        for &feature in search.unary_features {
            remember_unary(&mut ids, &matrix, feature);
        }
        let search = AdaptiveScreening::new(search, params.permutation_tests > 1);
        let checked = finish_precision_mixed(
            &SelectedCombos {
                matrix: &matrix,
                combos: &combos,
            },
            matrix.target_f32().unwrap(),
            &[observed.as_f64().unwrap()],
            &[0],
            &metrics,
            &params,
            OrderFamily {
                eligible: ids,
                pairs: PairOrders::Screened,
            },
            |shuffled, order| {
                assert_eq!(order.budget.held_ids(), [7, 4096]);
                let score = |o| {
                    adaptive_precision_maxima_mixed(
                        &matrix, shuffled, &metrics, &params, &search, o,
                    )
                };
                let maxima = score(order)?;
                let table = order.unary.unwrap();
                assert_eq!(table.initialized_prefix(order.budget), 3);
                assert!((1..=2).contains(&table.initialized_pairs(order.budget)));
                assert_eq!(
                    maxima[0].to_bits(),
                    score(DrawOrder::local(order.budget))?[0].to_bits()
                );
                Ok(maxima)
            },
        )
        .unwrap();
        assert_eq!(actual[0].pvalues.as_f64(), checked[0].pvalues.as_f64());
    }

    #[test]
    fn unary_orders_follow_the_null_family_across_windows() {
        let profile = PrecisionProfile::Mixed;
        let mut matrix = precision_parity_matrix(profile, 129, 3);
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let params = SignificanceParams {
            permutation_tests: 33,
            num_repeats: 1,
            mi_approximate: false,
            ..precision_parity_params()
        };
        // One reported candidate, two fixed unaries, three screened unaries.
        let combos = [vec![1], vec![0], vec![0, 1]];
        let signals = SelectedCombos {
            matrix: &matrix,
            combos: &combos[..1],
        };
        let family = NullFamily::Selected(&combos);
        let search = AdaptiveSearchSpec {
            unary_features: &[2, 1, 0],
            candidate_feature_count: 3,
            max_arity: 2,
            max_combinations_per_arity: 3,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[201],
        };
        let search = AdaptiveScreening::new(search, params.permutation_tests > 1);
        let y = matrix.target_f32().unwrap();
        let observed =
            precision::score_precision_continuous_combo(&matrix, &[1], &metrics, 4, false).unwrap();
        let mut budget = draw_order_budget(profile, y.len(), &metrics, &params);
        let copied = y.to_vec();
        assert!(signals
            .unary_orders(
                &copied,
                GAFIME_BACKEND_CPU,
                &mut budget,
                OrderFamily::default()
            )
            .is_none());
        assert!(signals
            .unary_orders(y, GAFIME_BACKEND_CUDA, &mut budget, OrderFamily::default())
            .is_none());
        for adaptive in [false, true] {
            finish_precision_mixed(
                &signals,
                y,
                &[observed.as_f64().unwrap()],
                &[1],
                &metrics,
                &params,
                OrderFamily {
                    eligible: Vec::new(),
                    pairs: if adaptive {
                        PairOrders::Screened
                    } else {
                        PairOrders::Physical
                    },
                },
                |shuffled, order| {
                    let maxima = |o| {
                        if adaptive {
                            adaptive_precision_maxima_mixed(
                                &matrix, shuffled, &metrics, &params, &search, o,
                            )
                        } else {
                            fixed_precision_maxima_mixed(
                                &matrix, shuffled, &family, &metrics, &params, o,
                            )
                        }
                    };
                    let actual = maxima(order)?;
                    let orders = order.unary.unwrap();
                    let pairs = orders.initialized_pairs(order.budget);
                    if adaptive {
                        assert!((1..=6).contains(&pairs));
                    } else {
                        assert_eq!(pairs, 1);
                    }
                    assert_eq!(
                        orders.initialized_prefix(order.budget),
                        if adaptive { 3 } else { 2 }
                    );
                    let ordinary = maxima(DrawOrder::local(order.budget))?;
                    for (a, b) in actual.iter().zip(ordinary) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                    Ok(actual)
                },
            )
            .unwrap();
        }
        // One missing target moves under permutation, changing the valid
        // signal rows even if every draw still has exactly 128 pairs.
        let mut masked = copied;
        masked[17] = f32::NAN;
        matrix.replace_target_f32(masked).unwrap();
        assert!(budget.unary_orders(&matrix).is_none());
    }

    #[test]
    fn cold_rank_replay_spans_partial_windows_and_tracks_target_replacement() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Balanced signs have centered midranks +/-2. The exact absolute
        // Spearman score is the absolute dot product divided by eight.
        // Both schedules visit A, B and their centered product AB.
        let a = [1., -1., 1., -1., 1., -1., 1., -1.];
        let b = [1., 1., -1., -1., 1., 1., -1., -1.];
        let c = [1., 1., 1., 1., -1., -1., -1., -1.];
        let ab = std::array::from_fn(|i| a[i] * b[i]);
        let rho = |x: [f32; 8], y: &[f32]| {
            let dot: f32 = x.into_iter().zip(y).map(|(u, &v)| u * v).sum();
            f64::from(dot.abs()) / 8.
        };
        let metrics = [MetricKernel::Spearman];
        let params = SignificanceParams {
            permutation_tests: 33,
            num_repeats: 1,
            random_seed: 7,
            ..precision_parity_params()
        };
        let combos = [vec![0], vec![1], vec![0, 1]];
        let family = NullFamily::Selected(&combos);
        let search = AdaptiveSearchSpec {
            unary_features: &[1, 0],
            candidate_feature_count: 2,
            max_arity: 2,
            max_combinations_per_arity: 2,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[7],
        };
        let search = AdaptiveScreening::new(search, params.permutation_tests > 1);
        for (adaptive, pairs) in [(false, false), (true, false), (false, true), (true, true)] {
            let check = |matrix: &CpuPrecisionMatrix| {
                let observed =
                    precision::score_precision_continuous_combo(matrix, &[0], &metrics, 4, true)
                        .unwrap();
                let last = AtomicUsize::new(0);
                let result = finish_precision_mixed(
                    &SelectedCombos {
                        matrix,
                        combos: &combos[..1],
                    },
                    matrix.target_f32().unwrap(),
                    &[observed.as_f64().unwrap()],
                    &[0],
                    &metrics,
                    &params,
                    OrderFamily {
                        eligible: Vec::new(),
                        pairs: if !pairs {
                            PairOrders::None
                        } else if adaptive {
                            PairOrders::Screened
                        } else {
                            PairOrders::Physical
                        },
                    },
                    |y, order| {
                        assert!(order.resident.is_none());
                        // The singleton starts after the first 32 callbacks join.
                        // A, B and the source must still be warm before it scores.
                        let final_draw = order.seed == permutation_seed(params.random_seed, 32);
                        if final_draw {
                            let orders = order.unary.unwrap();
                            assert_eq!(orders.initialized_prefix(order.budget), 3);
                            let retained = orders.initialized_pairs(order.budget);
                            if pairs && adaptive {
                                assert!((1..=2).contains(&retained));
                            } else {
                                assert_eq!(retained, usize::from(pairs));
                            }
                            assert_eq!(order.budget.replays(), 32);
                        }
                        let scores = if adaptive {
                            adaptive_precision_maxima_mixed(
                                matrix, y, &metrics, &params, &search, order,
                            )?
                        } else {
                            fixed_precision_maxima_mixed(
                                matrix, y, &family, &metrics, &params, order,
                            )?
                        };
                        let expected = rho(a, y).max(rho(b, y)).max(rho(ab, y));
                        assert_eq!(scores[0].to_bits(), expected.to_bits());
                        if final_draw {
                            last.store(order.budget.replays(), Ordering::Relaxed);
                        }
                        Ok(scores)
                    },
                )
                .unwrap();
                assert_eq!(last.into_inner(), 33);
                assert!(matrix.adaptive_target().get().is_none());
                result[0].pvalues.as_f64().unwrap()[0]
            };
            let x = (0..8).flat_map(|i| [a[i], b[i]]).collect();
            let mut matrix = CpuPrecisionMatrix::from_row_major_f32(
                PrecisionProfile::Mixed,
                8,
                2,
                x,
                a.to_vec(),
            )
            .unwrap();
            let before = check(&matrix);
            assert!(before < 1.);
            assert!(matrix.replace_target_f32(c[..7].to_vec()).is_err());
            assert_eq!(matrix.target_f32().unwrap(), &a);
            assert_eq!(check(&matrix), before);
            matrix.replace_target_f32(c.to_vec()).unwrap();
            assert_eq!(matrix.target_f32().unwrap(), &c);
            assert_eq!(check(&matrix), 1.); // C is orthogonal to A.
        }
    }

    #[test]
    fn only_an_unreported_pair_hits_on_draw_thirty_three() {
        use gafime_types::{GAFIME_METRIC_MUTUAL_INFO as MI, GAFIME_METRIC_SPEARMAN as RANK};
        // Retain the order-only case. Also force the typed product on
        // every draw, with standalone ranks and with joint adaptive MI.
        check_hidden_pair(&[RANK], true);
        check_hidden_pair(&[RANK, GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2], true);
        check_hidden_pair(&[RANK, MI, GAFIME_METRIC_PEARSON], false);
    }

    fn check_hidden_pair(metric_ids: &[gafime_types::MetricId], mi_approximate: bool) {
        // Balanced binary columns. Absolute Spearman reaches 1 exactly
        // for equal or opposite sign vectors. Independent Fisher-Yates
        // replay (time_draw_axes.py, shuffled(a, i, 381)) selects AB
        // on the singleton after a 32-draw window without any hits.
        // The same partitions alone attain perfect |Pearson| and R².
        // Binary adaptive MI reaches the observed maximum exactly when
        // both occupied target bins are determined by the feature.
        let a = [1., -1., 1., -1., 1., -1., 1., -1.];
        let b = [1., 1., -1., -1., 1., 1., -1., -1.];
        let ab = [1., -1., -1., 1., 1., -1., -1., 1.];
        for index in 0..33 {
            let y = permutation_target(&a, 381, index);
            for x in [a, b, ab] {
                let dot: f32 = x.into_iter().zip(&y).map(|(u, v)| u * v).sum();
                assert_eq!(dot.abs() == 8., index == 32 && x == ab);
            }
        }
        let metrics: Vec<_> = metric_ids
            .iter()
            .map(|&id| MetricKernel::try_from(id).unwrap())
            .collect();
        let search = AdaptiveSearchSpec {
            unary_features: &[1, 0],
            candidate_feature_count: 2,
            max_arity: 2,
            max_combinations_per_arity: 1,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[381],
        };
        let (one, four) = precision_test_pools();
        for precision in precision_profiles() {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                precision,
                8,
                2,
                (0..8).flat_map(|i| [a[i].into(), b[i].into()]).collect(),
                a.map(f64::from).to_vec(),
            )
            .unwrap();
            let make_plan = || {
                build_continuous_plan(ContinuousPlanRequest {
                    precision,
                    backend_kind: GAFIME_BACKEND_CPU,
                    n_samples: 8,
                    n_features: 2,
                    max_arity: 2,
                    max_combinations_per_arity: 2,
                    metric_ids: metric_ids.to_vec(),
                    mi_bins: 4,
                    rank: GafimeRankSpec::default(),
                })
                .unwrap()
            };
            let observed = [precision::score_precision_continuous_combo(
                &matrix,
                &[0],
                &metrics,
                4,
                mi_approximate,
            )
            .unwrap()];
            for (permutation_tests, hits) in [(32, 0), (33, 1)] {
                let params = SignificanceParams {
                    permutation_tests,
                    num_repeats: 1,
                    random_seed: 381,
                    mi_approximate,
                    ..precision_parity_params()
                };
                let expected = match precision {
                    PrecisionProfile::Fp32 => CpuPrecisionValues::F32(vec![
                        (hits + 1) as f32
                            / (permutation_tests + 1)
                                as f32;
                        metrics.len()
                    ]),
                    _ => CpuPrecisionValues::F64(vec![
                        (hits + 1) as f64
                            / (permutation_tests + 1) as f64;
                        metrics.len()
                    ]),
                };
                for pool in [&one, &four] {
                    let (fixed, adaptive) = pool.install(|| {
                        let plan = make_plan();
                        (
                            evaluate_precision_with_null_family(
                                &matrix,
                                &[vec![0]],
                                &observed,
                                &[41],
                                &plan,
                                &metrics,
                                &params,
                            )
                            .unwrap(),
                            evaluate_precision_with_adaptive_search(
                                &matrix,
                                &[vec![0]],
                                &observed,
                                &[41],
                                &plan,
                                &metrics,
                                &params,
                                &search,
                            )
                            .unwrap(),
                        )
                    });
                    for actual in [fixed, adaptive] {
                        assert_eq!(actual.len(), 1);
                        assert_eq!(actual[0].candidate_id, 41);
                        assert_eq!(actual[0].pvalues, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn replay_reaches_fixed_and_rescreened_maxima_in_every_lane() {
        // Independent Fisher-Yates result for base 7, draw 0 on 0..8.
        // The first column must have a perfect rank score *after* shuffling.
        let first = [3., 1., 5., 2., 7., 0., 6., 4.];
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let params = SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            random_seed: 7,
            mi_bins: 96,
            mi_approximate: false,
            ..precision_parity_params()
        };
        let combos = [vec![0], vec![1], vec![0, 1]];
        let family = NullFamily::Selected(&combos);
        let search = AdaptiveSearchSpec {
            unary_features: &[1, 0],
            candidate_feature_count: 2,
            max_arity: 2,
            max_combinations_per_arity: 2,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[7],
        };
        let search = AdaptiveScreening::new(search, params.permutation_tests > 1);
        for profile in precision_profiles() {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                8,
                2,
                first.into_iter().flat_map(|v| [v, v % 2.]).collect(),
                (0..8).map(f64::from).collect(),
            )
            .unwrap();
            let observed = precision::score_precision_continuous_combo(
                &matrix,
                &[0],
                &metrics,
                params.mi_bins,
                false,
            )
            .unwrap();
            let signals = SelectedCombos {
                matrix: &matrix,
                combos: &combos[..1],
            };
            macro_rules! check {
                ($input:ident, $result:ident, $finish:ident, $fixed:ident, $screen:ident) => {{
                    $finish(
                        &signals,
                        matrix.target().$input().unwrap(),
                        &[observed.$result().unwrap()],
                        &[0],
                        &metrics,
                        &params,
                        OrderFamily {
                            eligible: Vec::new(),
                            pairs: PairOrders::Physical,
                        },
                        |y, order| {
                            assert_eq!(order.seed, 0x6dcd_50c7_f3ed_c106);
                            assert_eq!(y, matrix.column(0).$input().unwrap());
                            assert!(std::ptr::eq(
                                order.resident.unwrap(),
                                matrix.adaptive_target().get().unwrap()
                            ));
                            let fixed = $fixed(&matrix, y, &family, &metrics, &params, order)?;
                            assert_eq!(order.budget.replays(), 1);
                            let screened = $screen(&matrix, y, &metrics, &params, &search, order)?;
                            assert_eq!(order.budget.replays(), 2);
                            assert!(fixed[0] > 0.99);
                            assert_eq!(fixed, screened);
                            Ok(fixed)
                        },
                    )
                    .unwrap()
                }};
            }
            let result = match profile {
                PrecisionProfile::Fp32 => check!(
                    as_f32,
                    as_f32,
                    finish_precision_f32,
                    fixed_precision_maxima_f32,
                    adaptive_precision_maxima_f32
                ),
                PrecisionProfile::Mixed => check!(
                    as_f32,
                    as_f64,
                    finish_precision_mixed,
                    fixed_precision_maxima_mixed,
                    adaptive_precision_maxima_mixed
                ),
                PrecisionProfile::Fp64 => check!(
                    as_f64,
                    as_f64,
                    finish_precision_f64,
                    fixed_precision_maxima_f64,
                    adaptive_precision_maxima_f64
                ),
            };
            assert_eq!(result.len(), 1);
        }
    }

    #[test]
    fn draw_order_preserves_single_draw_fixed_and_rescreened_maxima_bits() {
        // Independent balanced signs. Against y = A*B each unary has zero
        // strength, so Core takes feature IDs 0 and 1 despite reverse input.
        // Their centered product is exactly y. The resident target C*D is
        // orthogonal to every member of this five-candidate null family.
        // Reusing that warm order would lose the perfect pair entirely.
        let sign = |i: usize, bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
        let x: Vec<f64> = (0..128)
            .flat_map(|i| [1, 2, 4, 8].map(|bit| sign(i, bit)))
            .collect();
        let observed = (0..128)
            .map(|i| sign(i, 4) * sign(i, 8))
            .collect::<Vec<_>>();
        let y = (0..128)
            .map(|i| sign(i, 1) * sign(i, 2))
            .collect::<Vec<_>>();
        let y32 = y.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let params = SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            mi_approximate: false,
            ..precision_parity_params()
        };
        let combos = [vec![0], vec![1], vec![2], vec![3], vec![0, 1]];
        let family = NullFamily::Selected(&combos);
        let search = AdaptiveSearchSpec {
            unary_features: &[3, 2, 1, 0],
            candidate_feature_count: 4,
            max_arity: 2,
            max_combinations_per_arity: 4,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[201],
        };
        let search = AdaptiveScreening::new(search, params.permutation_tests > 1);
        for profile in precision_profiles() {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                128,
                4,
                x.clone(),
                observed.clone(),
            )
            .unwrap();
            precision::score_precision_continuous_combo(&matrix, &[1], &metrics, 4, false).unwrap();
            assert!(matrix.adaptive_target().get().is_some());
            macro_rules! compare {
                ($draw:expr, $lane:ident, $uncached:ident, $fixed:ident, $screen:ident) => {{
                    let expected = $uncached(profile, $draw, $draw, &metrics, &params);
                    assert!(expected[0] > 0.99 && expected[1] > 0.0);
                    let check = |budget: &precision::DrawOrderBudget| {
                        let budget = DrawOrder::local(budget);
                        let fixed =
                            $fixed(&matrix, $draw, &family, &metrics, &params, budget).unwrap();
                        let adaptive =
                            $screen(&matrix, $draw, &metrics, &params, &search, budget).unwrap();
                        for m in 0..metrics.len() {
                            assert_eq!(fixed[m].to_bits(), expected[m].to_bits());
                            assert_eq!(adaptive[m].to_bits(), expected[m].to_bits());
                        }
                    };
                    check(&draw_order_budget(profile, 128, &metrics, &params));
                    // Charge the tiny fixture for a full-size order. At both
                    // five and nine bytes per row only one such order fits.
                    let budget =
                        precision::DrawOrderBudget::new(profile, 1_800_000, &metrics, false, 25);
                    assert_eq!(budget.available_slots(), Some(1));
                    check(&budget);
                    let target = CpuPrecisionSlice::$lane($draw);
                    let mut held = PrecisionSignificanceScratch::new(
                        profile,
                        target,
                        &metrics,
                        &params,
                        DrawOrder::local(&budget),
                    );
                    held.draw.score(target, &mut held.score).unwrap();
                    assert_eq!(budget.available_slots(), Some(0));
                    check(&budget);
                    assert_eq!(budget.available_slots(), Some(0));
                    drop(held);
                    // An invalid descriptor follows a complete, scored unary.
                    let invalid = [vec![0], vec![]];
                    let invalid = NullFamily::Selected(&invalid);
                    assert!($fixed(
                        &matrix,
                        $draw,
                        &invalid,
                        &metrics,
                        &params,
                        DrawOrder::local(&budget)
                    )
                    .is_err());
                    assert_eq!(budget.available_slots(), Some(1));
                    check(&budget);
                }};
            }
            match profile {
                PrecisionProfile::Fp32 => compare!(
                    &y32,
                    F32,
                    score_all_f32,
                    fixed_precision_maxima_f32,
                    adaptive_precision_maxima_f32
                ),
                PrecisionProfile::Mixed => compare!(
                    &y32,
                    F32,
                    score_all_f64_from_f32,
                    fixed_precision_maxima_mixed,
                    adaptive_precision_maxima_mixed
                ),
                PrecisionProfile::Fp64 => compare!(
                    &y,
                    F64,
                    score_all_f64,
                    fixed_precision_maxima_f64,
                    adaptive_precision_maxima_f64
                ),
            }
        }
    }

    #[test]
    fn resident_order_and_resampling_follow_the_complete_pair_population() {
        use crate::precision::AdaptiveTarget;
        use gafime_types::{GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_SPEARMAN};

        let (one, four) = precision_test_pools();
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let combos = [vec![0], vec![1], vec![0, 1]];
        let ids = [0, 1, 2];
        let params = SignificanceParams {
            permutation_tests: 33, // One full maxT window plus its tail.
            num_repeats: 3,
            random_seed: 201,
            mi_bins: 96,
            mi_approximate: false,
            backend_kind: GAFIME_BACKEND_CPU,
        };
        // A complete 7 x 73 grid sums to zero on both axes. The two huge
        // rows also cancel in each mean but overflow in the centered product.
        let small: Vec<_> = (0..511)
            .map(|i| [f64::from(i % 7 - 3), f64::from(i % 73 - 36)])
            .collect();
        let products: Vec<_> = small.iter().map(|[a, b]| a * b).collect();
        let mut original = vec![17.0, -11.0];
        original.extend_from_slice(&products);
        let mut changed = vec![1.0, -1.0];
        changed.extend(small.iter().map(|row| row[1]));
        // The pair crosses the eight-bin boundary even within bootstrap.
        let retained = [0, 1, 2].map(|repeat| {
            let seed = mix_seed(params.random_seed, 0xB007_57A9 ^ ids[2], repeat);
            bootstrap_indices(513, seed)
                .into_iter()
                .filter(|&i| i >= 2)
                .count()
        });
        assert_eq!(retained, [512, 513, 511]);

        for profile in precision_profiles() {
            let huge = if profile == PrecisionProfile::Fp64 {
                1e200
            } else {
                1e21
            };
            let mut x = vec![huge, huge, -huge, -huge];
            x.extend(small.iter().flatten().copied());
            let fresh = |y: &[f64]| {
                CpuPrecisionMatrix::from_row_major_f64(profile, 513, 2, x.clone(), y.to_vec())
                    .unwrap()
            };
            let reference = |y: &[f64]| {
                // All three candidates form the whole null family. This
                // path materializes them and computes its own observations.
                one.install(|| evaluate_precision_shortlist(&fresh(y), &combos, &metrics, &params))
                    .unwrap()
            };
            let resident = |matrix: &CpuPrecisionMatrix, y: &[f64], pool: &rayon::ThreadPool| {
                let score = |m: &CpuPrecisionMatrix, combo: &[u32], bins| {
                    precision::score_precision_continuous_combo(m, combo, &metrics, bins, false)
                        .unwrap()
                };
                let observed: Vec<_> = combos
                    .iter()
                    .map(|c| score(matrix, c, params.mi_bins))
                    .collect();
                let cached = match matrix.adaptive_target().get().unwrap() {
                    AdaptiveTarget::F32(axis) => (axis.template, axis.ranks.len()),
                    AdaptiveTarget::F64(axis) => (axis.template, axis.ranks.len()),
                };
                assert_eq!(cached, (8, 513));
                // Score only the known finite rows with the lower template.
                let paired = CpuPrecisionMatrix::from_row_major_f64(
                    profile,
                    511,
                    1,
                    products.clone(),
                    y[2..].to_vec(),
                )
                .unwrap();
                assert_precision_values_bit_equal(
                    &observed[2],
                    &score(&paired, &[0], 4),
                    "filtered pair",
                );
                pool.install(|| {
                    let plan = build_continuous_plan(ContinuousPlanRequest {
                        precision: profile,
                        backend_kind: params.backend_kind,
                        n_samples: 513,
                        n_features: 2,
                        max_arity: 2,
                        max_combinations_per_arity: 2,
                        metric_ids: vec![GAFIME_METRIC_SPEARMAN, GAFIME_METRIC_MUTUAL_INFO],
                        mi_bins: params.mi_bins,
                        rank: GafimeRankSpec::default(),
                    })
                    .unwrap();
                    evaluate_precision_with_null_family(
                        matrix, &combos, &observed, &ids, &plan, &metrics, &params,
                    )
                })
                .unwrap()
            };
            let mut matrix = fresh(&original);
            let expected = reference(&original);
            let first = resident(&matrix, &original, &one);
            assert_precision_results_bit_equal(&expected, &first, "initial");
            assert!(matrix.replace_target_f64(vec![0.0]).is_err());
            assert!(matrix.adaptive_target().get().is_some());
            let rejected = resident(&matrix, &original, &four);
            assert_precision_results_bit_equal(&first, &rejected, "rejected");
            matrix.replace_target_f64(changed.clone()).unwrap();
            assert!(matrix.adaptive_target().get().is_none());
            let replaced = resident(&matrix, &changed, &four);
            assert_ne!(first, replaced);
            assert_precision_results_bit_equal(&reference(&changed), &replaced, "replaced");
            matrix.replace_target_f64(original.clone()).unwrap();
            assert!(matrix.adaptive_target().get().is_none());
            let restored = resident(&matrix, &original, &four);
            assert_precision_results_bit_equal(&expected, &restored, "restored");
        }
    }

    #[test]
    fn adaptive_arities_stop_at_the_actual_shortlist() {
        // A custom pool need not fill the declared candidate width or cap.
        for (top, max_arity, last) in [(2, u32::MAX, 2), (9, 2, 2), (9, u32::MAX, 3)] {
            let search = AdaptiveSearchSpec {
                unary_features: &[5, 1, 7],
                candidate_feature_count: u32::MAX,
                max_arity,
                max_combinations_per_arity: u64::MAX,
                top_features_for_higher_arity: top,
                planning_seed_words: &[7],
            };
            for replay in [false, true] {
                let screening = AdaptiveScreening::new(search, replay);
                let mut scores = [(5, 0.0), (1, -0.0), (7, 1.0)];
                let pool = screening.higher_features(GAFIME_BACKEND_CPU, &mut scores);
                assert_eq!(screening.higher_arities(&pool), 2..=last);
            }
        }
    }

    #[test]
    fn adaptive_screening_applies_the_same_positions_to_distinct_tie_orders() {
        let search = AdaptiveSearchSpec {
            unary_features: &[5, 1, 7],
            candidate_feature_count: 9,
            max_arity: 2,
            max_combinations_per_arity: 5,
            top_features_for_higher_arity: u32::MAX,
            planning_seed_words: &[5, 0, 0, 0, 4],
        };
        // CPython permutes these three ranks as [1, 2, 0].
        for replay in [false, true] {
            let screen = AdaptiveScreening::new(search, replay);
            let ties = [(5, 0.0f32), (1, -0.0), (7, 0.0)];
            let mut core = ties;
            let mut device = ties;
            assert_eq!(
                screen.higher_features(GAFIME_BACKEND_CPU, &mut core),
                [5, 7, 1]
            );
            assert_eq!(
                screen.higher_features(GAFIME_BACKEND_CUDA, &mut device),
                [1, 7, 5]
            );
        }
    }

    #[test]
    fn adaptive_screening_keeps_invalid_tails_and_precision_ties_on_replay() {
        let search = AdaptiveSearchSpec {
            unary_features: &[5, 1, 7, 2, 4],
            candidate_feature_count: 9,
            max_arity: 2,
            max_combinations_per_arity: 5,
            top_features_for_higher_arity: 4,
            planning_seed_words: &[5, 0, 0, 0, 4],
        };
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let rows = [
            (5, [f64::NAN, f64::INFINITY]),
            (1, [0.0, -0.0]),
            (7, [-0.5 - f64::EPSILON, f64::NAN]),
            (2, [f64::NEG_INFINITY, f64::NAN]),
            (4, [f64::NAN, 0.5]),
        ];
        // Only one invalid row fits behind the finite zero. Core keeps 2
        // and device order keeps 5. Features 4 and 7 tie only in FP32.
        // CPython selects rank positions [2, 3, 0, 1] after unary sampling.
        for replay in [false, true] {
            let screening = AdaptiveScreening::new(search, replay);
            for (backend, narrow, wide) in [
                (GAFIME_BACKEND_CPU, [1, 2, 4, 7], [1, 2, 7, 4]),
                (GAFIME_BACKEND_CUDA, [1, 5, 7, 4], [1, 5, 7, 4]),
            ] {
                let mut single = rows.map(|(id, scores)| {
                    (id, screening_strength(&scores.map(|x| x as f32), &metrics))
                });
                let mut double = rows
                    .map(|(id, scores)| (id, precision_screening_strength_f64(&scores, &metrics)));
                assert_eq!(screening.higher_features(backend, &mut single), narrow);
                assert_eq!(screening.higher_features(backend, &mut double), wide);
            }
        }
    }

    #[test]
    fn adaptive_screening_rescores_targets_before_applying_the_cached_shuffle() {
        // CPython Random((1 << 130) + 5) shuffles range(9) to a prefix of
        // [5, 1, 7, 2, 4], then range(4) to [2, 3, 0, 1]. Five pairs omit
        // exactly the pair of leading ranks. Tied Core scores follow feature ID.
        let search = AdaptiveSearchSpec {
            unary_features: &[5, 1, 7, 2, 4],
            candidate_feature_count: 9,
            max_arity: 2,
            max_combinations_per_arity: 5,
            top_features_for_higher_arity: 4,
            planning_seed_words: &[5, 0, 0, 0, 4],
        };
        let mut features = vec![0.0f32; 32 * 9];
        for (i, row) in features.as_chunks_mut::<9>().0.iter_mut().enumerate() {
            for (bit, &id) in search.unary_features.iter().enumerate() {
                row[id as usize] = if i & (1 << bit) == 0 { -1.0 } else { 1.0 };
            }
        }
        // Balanced independent signs. Each y = a + 4ab has the same multiset.
        // The best unary score is 1/sqrt(17). A selected ab scores 4/sqrt(17).
        let target = |a: usize, b: usize| {
            features
                .as_chunks::<9>()
                .0
                .iter()
                .map(|x| x[a] + 4.0 * x[a] * x[b])
                .collect::<Vec<_>>()
        };
        let wide = |v: &[f32]| v.iter().copied().map(f64::from).collect::<Vec<_>>();
        let y = target(1, 2);
        let legacy = CpuMatrix::from_row_major(32, 9, features.clone(), y.clone()).unwrap();
        let narrow = |profile| {
            CpuPrecisionMatrix::from_row_major_f32(profile, 32, 9, features.clone(), y.clone())
                .unwrap()
        };
        let fp32 = narrow(PrecisionProfile::Fp32);
        let mixed = narrow(PrecisionProfile::Mixed);
        let fp64 = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            32,
            9,
            wide(&features),
            wide(&y),
        )
        .unwrap();
        let params = precision_parity_params();
        let metrics = [MetricKernel::Pearson];
        let screening = AdaptiveScreening::new(search, true);
        let budget = |profile| draw_order_budget(profile, 32, &metrics, &params);
        let fp32_budget = budget(PrecisionProfile::Fp32);
        let mixed_budget = budget(PrecisionProfile::Mixed);
        let fp64_budget = budget(PrecisionProfile::Fp64);
        for (a, b, included) in [(1, 2, false), (7, 4, true), (7, 1, false), (1, 5, true)] {
            let shuffled = target(a, b);
            let maxima = [
                f64::from(
                    adaptive_permutation_maxima(
                        &legacy,
                        &shuffled,
                        &metrics,
                        4,
                        true,
                        GAFIME_BACKEND_CPU,
                        &screening,
                    )[0],
                ),
                f64::from(
                    adaptive_precision_maxima_f32(
                        &fp32,
                        &shuffled,
                        &metrics,
                        &params,
                        &screening,
                        DrawOrder::local(&fp32_budget),
                    )
                    .unwrap()[0],
                ),
                adaptive_precision_maxima_mixed(
                    &mixed,
                    &shuffled,
                    &metrics,
                    &params,
                    &screening,
                    DrawOrder::local(&mixed_budget),
                )
                .unwrap()[0],
                adaptive_precision_maxima_f64(
                    &fp64,
                    &wide(&shuffled),
                    &metrics,
                    &params,
                    &screening,
                    DrawOrder::local(&fp64_budget),
                )
                .unwrap()[0],
            ];
            let expected = (if included { 4.0 } else { 1.0 }) / 17.0f64.sqrt();
            for (maximum, tolerance) in maxima.into_iter().zip([1e-6, 1e-6, 1e-13, 1e-13]) {
                assert!(
                    (maximum - expected).abs() < tolerance,
                    "a={a} b={b} maximum={maximum}"
                );
            }
        }
    }

    #[test]
    fn precision_adaptive_family_is_bit_identical_across_worker_counts() {
        const ROWS: usize = 24;
        const COLS: usize = 5;
        let metrics = precision_parity_metrics();
        let params = precision_parity_params();
        let combos = vec![vec![0], vec![2], vec![0, 1], vec![1, 3, 4]];
        let candidate_ids = [501, 607, 709, 811];
        let unary_features = [0, 1, 2, 3, 4];
        let planning_seed_words = [0x0ADA_B71E];
        let search = AdaptiveSearchSpec {
            unary_features: &unary_features,
            candidate_feature_count: COLS as u32,
            max_arity: 3,
            max_combinations_per_arity: 8,
            top_features_for_higher_arity: 4,
            planning_seed_words: &planning_seed_words,
        };
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let matrix = precision_parity_matrix(profile, ROWS, COLS);
            let observed = combos
                .iter()
                .map(|combo| {
                    precision::score_precision_continuous_combo(
                        &matrix,
                        combo,
                        &metrics,
                        params.mi_bins,
                        params.mi_approximate,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let single = one_worker
                .install(|| {
                    let plan = precision_plan(ROWS as u64, COLS as u32, 3);
                    evaluate_precision_with_adaptive_search(
                        &matrix,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &plan,
                        &metrics,
                        &params,
                        &search,
                    )
                })
                .unwrap();
            let parallel = four_workers
                .install(|| {
                    let plan = precision_plan(ROWS as u64, COLS as u32, 3);
                    evaluate_precision_with_adaptive_search(
                        &matrix,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &plan,
                        &metrics,
                        &params,
                        &search,
                    )
                })
                .unwrap();
            assert_precision_results_bit_equal(
                &single,
                &parallel,
                &format!("adaptive profile={profile:?}"),
            );
        }
    }

    #[test]
    fn precision_time_series_significance_is_bit_identical_across_worker_counts() {
        const ROWS: usize = 24;
        const COLS: usize = 3;
        let (row_major, target) = precision_parity_data(ROWS, COLS);
        let columns = column_major_f32(&row_major, ROWS, COLS);
        let columns_f64 = columns.iter().copied().map(f64::from).collect::<Vec<_>>();
        let target_f64 = target.iter().copied().map(f64::from).collect::<Vec<_>>();
        let metrics = precision_parity_metrics();
        let params = precision_parity_params();
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let source = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                    CpuPrecisionSlice::F32(&columns)
                }
                PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&columns_f64),
            };
            let (generated, descriptors) = crate::time_series::time_series_columns_precision(
                profile,
                source,
                ROWS,
                COLS,
                &[1, 3],
                &[4],
                true,
            )
            .unwrap();
            let candidate_ids = (0..descriptors.len())
                .map(|candidate| 1_000 + candidate as u64 * 7)
                .collect::<Vec<_>>();
            let generated_slice = match &generated {
                CpuPrecisionValues::F32(values) => CpuPrecisionSlice::F32(values),
                CpuPrecisionValues::F64(values) => CpuPrecisionSlice::F64(values),
            };
            let single = one_worker
                .install(|| {
                    evaluate_precision_time_series_columns(
                        profile,
                        generated_slice,
                        ROWS,
                        match profile {
                            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                                CpuPrecisionSlice::F32(&target)
                            }
                            PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&target_f64),
                        },
                        &candidate_ids,
                        &metrics,
                        &params,
                    )
                })
                .unwrap();
            let parallel = four_workers
                .install(|| {
                    evaluate_precision_time_series_columns(
                        profile,
                        generated_slice,
                        ROWS,
                        match profile {
                            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                                CpuPrecisionSlice::F32(&target)
                            }
                            PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&target_f64),
                        },
                        &candidate_ids,
                        &metrics,
                        &params,
                    )
                })
                .unwrap();
            assert_precision_results_bit_equal(
                &single,
                &parallel,
                &format!("time-series profile={profile:?}"),
            );
        }
    }

    #[test]
    fn precision_decision_path_significance_is_bit_identical_across_worker_counts() {
        const ROWS: usize = 24;
        const COLS: usize = 4;
        let (row_major, target) = precision_parity_data(ROWS, COLS);
        let columns = column_major_f32(&row_major, ROWS, COLS);
        let columns_f64 = columns.iter().copied().map(f64::from).collect::<Vec<_>>();
        let target_f64 = target.iter().copied().map(f64::from).collect::<Vec<_>>();
        let metrics = precision_parity_metrics();
        let params = precision_parity_params();
        let discovery = DecisionPathParams {
            max_depth: 2,
            rounds: 2,
            max_paths: 6,
            max_bins: 8,
            min_leaf: 2,
            learning_rate: 0.75,
        };
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let (source, target_slice) = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => (
                    CpuPrecisionSlice::F32(&columns),
                    CpuPrecisionSlice::F32(&target),
                ),
                PrecisionProfile::Fp64 => (
                    CpuPrecisionSlice::F64(&columns_f64),
                    CpuPrecisionSlice::F64(&target_f64),
                ),
            };
            let paths = find_decision_paths_precision(
                profile,
                source,
                ROWS,
                COLS,
                target_slice,
                &discovery,
            )
            .unwrap();
            assert!(!paths.is_empty(), "profile={profile:?}");
            let candidate_ids = (0..paths.len())
                .map(|candidate| 2_000 + candidate as u64 * 11)
                .collect::<Vec<_>>();
            let single = one_worker
                .install(|| {
                    evaluate_precision_decision_path_family(
                        profile,
                        source,
                        ROWS,
                        COLS,
                        target_slice,
                        &paths,
                        &candidate_ids,
                        &metrics,
                        &params,
                        &discovery,
                    )
                })
                .unwrap();
            let parallel = four_workers
                .install(|| {
                    evaluate_precision_decision_path_family(
                        profile,
                        source,
                        ROWS,
                        COLS,
                        target_slice,
                        &paths,
                        &candidate_ids,
                        &metrics,
                        &params,
                        &discovery,
                    )
                })
                .unwrap();
            assert_precision_results_bit_equal(
                &single,
                &parallel,
                &format!("decision-path profile={profile:?}"),
            );
        }
    }

    #[test]
    fn precision_expanded_decision_path_is_bit_identical_across_worker_counts() {
        const ROWS: usize = 8;
        const COLS: usize = 3;
        let source = expanded_f32_source();
        let source_f64 = source.iter().copied().map(f64::from).collect::<Vec<_>>();
        let target = [0.0f32, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0];
        let target_f64 = target.map(f64::from);
        let discovery_features = [0, 1];
        let planning_seed_words = [0xD15C_0A7A];
        let search = ExpandedDecisionPathSearchSpec {
            base_candidate_cols: COLS as u32,
            discovery_features: &discovery_features,
            discovery: DecisionPathParams {
                max_depth: 1,
                rounds: 1,
                max_paths: 2,
                max_bins: 4,
                min_leaf: 1,
                learning_rate: 1.0,
            },
            max_arity: 2,
            max_combinations_per_arity: 8,
            top_features_for_higher_arity: 5,
            planning_seed_words: &planning_seed_words,
        };
        let combo = vec![0, 3];
        let combos = vec![combo.clone()];
        let candidate_ids = [3_001];
        let metrics = precision_parity_metrics();
        let params = precision_parity_params();
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let paths = expanded_paths_for_profile(profile);
            let (source_slice, target_slice, observed_matrix) = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => (
                    CpuPrecisionSlice::F32(&source),
                    CpuPrecisionSlice::F32(&target),
                    build_expanded_decision_path_matrix_f32(
                        profile, &source, ROWS, COLS, &target, &paths, &search,
                    )
                    .unwrap(),
                ),
                PrecisionProfile::Fp64 => (
                    CpuPrecisionSlice::F64(&source_f64),
                    CpuPrecisionSlice::F64(&target_f64),
                    build_expanded_decision_path_matrix_f64(
                        &source_f64,
                        ROWS,
                        COLS,
                        &target_f64,
                        &paths,
                        &search,
                    )
                    .unwrap(),
                ),
            };
            let observed = vec![precision::score_precision_continuous_combo(
                &observed_matrix,
                &combo,
                &metrics,
                params.mi_bins,
                params.mi_approximate,
            )
            .unwrap()];
            let single = one_worker
                .install(|| {
                    evaluate_precision_expanded_decision_path_family(
                        profile,
                        source_slice,
                        ROWS,
                        COLS,
                        target_slice,
                        &paths,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &metrics,
                        &params,
                        &search,
                    )
                })
                .unwrap();
            let parallel = four_workers
                .install(|| {
                    evaluate_precision_expanded_decision_path_family(
                        profile,
                        source_slice,
                        ROWS,
                        COLS,
                        target_slice,
                        &paths,
                        &combos,
                        &observed,
                        &candidate_ids,
                        &metrics,
                        &params,
                        &search,
                    )
                })
                .unwrap();
            assert_precision_results_bit_equal(
                &single,
                &parallel,
                &format!("expanded-decision-path profile={profile:?}"),
            );
            let replay = || {
                evaluate_expanded_family_with_source_limit(
                    profile,
                    source_slice,
                    ROWS,
                    COLS,
                    target_slice,
                    &paths,
                    &combos,
                    &observed,
                    &candidate_ids,
                    &metrics,
                    &params,
                    &search,
                    Some(2),
                )
            };
            assert_precision_results_bit_equal(
                &one_worker.install(replay).unwrap(),
                &four_workers.install(replay).unwrap(),
                &format!("rescreened-decision-path profile={profile:?}"),
            );
        }
    }

    #[test]
    fn precision_parallel_significance_edges_are_deterministic_and_fail_closed() {
        const ROWS: usize = 8;
        const COLS: usize = 2;
        let metrics = precision_parity_metrics();
        let combos = vec![vec![0], vec![1]];
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let matrix = precision_parity_matrix(profile, ROWS, COLS);
            for (permutation_tests, num_repeats) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let params = SignificanceParams {
                    permutation_tests,
                    num_repeats,
                    ..precision_parity_params()
                };
                let single = one_worker
                    .install(|| evaluate_precision_shortlist(&matrix, &combos, &metrics, &params))
                    .unwrap();
                let parallel = four_workers
                    .install(|| evaluate_precision_shortlist(&matrix, &combos, &metrics, &params))
                    .unwrap();
                assert_precision_results_bit_equal(
                    &single,
                    &parallel,
                    &format!(
                        "edge profile={profile:?} permutations={permutation_tests} repeats={num_repeats}"
                    ),
                );
            }

            let empty = four_workers
                .install(|| {
                    evaluate_precision_shortlist(&matrix, &[], &metrics, &precision_parity_params())
                })
                .unwrap();
            assert!(empty.is_empty(), "profile={profile:?}");

            let single_error = one_worker
                .install(|| {
                    evaluate_precision_continuous_shortlist(
                        &matrix,
                        &combos,
                        &[17],
                        &metrics,
                        &precision_parity_params(),
                    )
                })
                .unwrap_err();
            let parallel_error = four_workers
                .install(|| {
                    evaluate_precision_continuous_shortlist(
                        &matrix,
                        &combos,
                        &[17],
                        &metrics,
                        &precision_parity_params(),
                    )
                })
                .unwrap_err();
            assert_eq!(
                format!("{single_error:?}"),
                format!("{parallel_error:?}"),
                "profile={profile:?}"
            );
        }
    }

    #[test]
    fn selected_bootstrap_borrows_unary_and_reuses_interaction_storage() {
        fn check<T>(signals: &impl BootstrapSignals<T>, resident: &[T]) {
            let mut scratch = Vec::new();
            assert!(std::ptr::eq(
                signals.signal(0, &mut scratch).unwrap(),
                resident
            ));
            assert_eq!(scratch.capacity(), 0);
            let buffer = signals.signal(1, &mut scratch).unwrap().as_ptr();
            assert_eq!(scratch.len(), resident.len());
            assert_eq!(signals.signal(2, &mut scratch).unwrap().as_ptr(), buffer);
            assert!(std::ptr::eq(
                signals.signal(0, &mut scratch).unwrap(),
                resident
            ));
        }
        let combos = [vec![1], vec![0, 1], vec![0, 1, 2]];
        for profile in precision_profiles() {
            let matrix = precision_parity_matrix(profile, 37, 3);
            let selected = SelectedCombos {
                matrix: &matrix,
                combos: &combos,
            };
            match matrix.column(1) {
                CpuPrecisionSlice::F32(x) => check(&selected, x),
                CpuPrecisionSlice::F64(x) => check(&selected, x),
            }
        }
    }

    #[test]
    fn permutation_only_uses_supplied_observations_without_resolving_signals() {
        struct Unread;
        impl<T> BootstrapSignals<T> for Unread {
            fn candidate_count(&self) -> usize {
                2
            }

            fn signal<'a>(&'a self, _: usize, _: &'a mut Vec<T>) -> OrchestratorResult<&'a [T]> {
                panic!("permutation-only call requested a bootstrap signal");
            }
        }

        let ids = [91, 7];
        let metrics = [MetricKernel::Pearson];
        for num_repeats in [0, 1] {
            let params = SignificanceParams {
                permutation_tests: 33,
                num_repeats,
                ..precision_parity_params()
            };
            let fp32 = finish_precision_f32(
                &Unread,
                &[0.0, 1.0],
                &[&[-0.125], &[0.25]],
                &ids,
                &metrics,
                &params,
                OrderFamily::default(),
                |_, _| Ok(vec![0.125]),
            )
            .unwrap();
            let mixed = finish_precision_mixed(
                &Unread,
                &[0.0, 1.0],
                &[&[-0.125], &[0.25]],
                &ids,
                &metrics,
                &params,
                OrderFamily::default(),
                |_, _| Ok(vec![0.125]),
            )
            .unwrap();
            let fp64 = finish_precision_f64(
                &Unread,
                &[0.0, 1.0],
                &[&[-0.125], &[0.25]],
                &ids,
                &metrics,
                &params,
                OrderFamily::default(),
                |_, _| Ok(vec![0.125]),
            )
            .unwrap();
            assert_precision_results_bit_equal(&mixed, &fp64, "no bootstrap");
            // A negative exact tie is a hit. The larger threshold has only
            // the pseudocount, including across the 32-permutation boundary.
            for (j, (observed, p)) in [(-0.125, 1.0), (0.25, 1.0 / 34.0)].into_iter().enumerate() {
                assert_eq!(fp32[j].candidate_id, ids[j]);
                assert_eq!(fp64[j].candidate_id, ids[j]);
                assert_eq!(fp32[j].pvalues, CpuPrecisionValues::F32(vec![p as f32]));
                assert_eq!(fp64[j].pvalues, CpuPrecisionValues::F64(vec![p]));
                assert_eq!(
                    fp32[j].means,
                    CpuPrecisionValues::F32(vec![observed as f32])
                );
                assert_eq!(fp64[j].means, CpuPrecisionValues::F64(vec![observed]));
                assert_eq!(fp32[j].stds, CpuPrecisionValues::F32(vec![0.0]));
                assert_eq!(fp64[j].stds, CpuPrecisionValues::F64(vec![0.0]));
            }
        }
    }

    #[test]
    fn selected_membership_checks_exact_rows_and_falls_back_for_external_ids() {
        let matrix = precision_parity_matrix(PrecisionProfile::Fp64, 19, 5);
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: matrix.profile(),
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: matrix.rows(),
                n_features: matrix.cols(),
                max_arity: 3,
                max_combinations_per_arity: 2,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 4,
                rank: GafimeRankSpec::default(),
            },
            &[4, 2, 0],
            &[3, 1, 2, 0],
            true,
        )
        .unwrap();
        let source = plan.descriptor_batch_source().unwrap();
        let rows: &[&[u32]] = &[&[4], &[2], &[3, 1], &[3, 2], &[3, 1, 2], &[3, 1, 0]];
        for (id, &combo) in rows.iter().enumerate() {
            assert_eq!(source.materialized_row(id as u64), Some(combo));
        }
        assert_eq!(source.materialized_row(6), None);
        assert_eq!(source.materialized_row(u64::MAX), None);

        let validate = |combos: &[Vec<u32>], ids: &[u64], eligible: &mut Vec<u32>| {
            validate_precision_selected_oracles(
                &matrix,
                matrix.profile(),
                combos,
                &vec![CpuPrecisionValues::F64(vec![0.5]); combos.len()],
                ids,
                &source,
                &[MetricKernel::Pearson],
                eligible,
            )
        };
        let selected = [vec![3, 1, 0], vec![2], vec![3, 1]];
        validate(&selected, &[5, 1, 2], &mut Vec::new()).unwrap();
        validate(&selected, &[3, u64::MAX, 3], &mut Vec::new()).unwrap();
        // A fixed maxT index needs every competing unary, even hidden rows.
        let mut eligible = Vec::with_capacity(2);
        validate(&selected, &[5, 1, 2], &mut eligible).unwrap();
        assert_eq!(eligible, [4, 2]);

        // A valid first ID must not mask a reversed, truncated or capped row.
        for absent in [vec![1, 3], vec![3], vec![3, 0], vec![3, 2, 0]] {
            assert_eq!(
                validate(&[vec![4], absent], &[0, 2], &mut Vec::new()),
                Err(OrchestratorError::InvalidPlan(
                    "precision significance selected combo is absent from the null family"
                ))
            );
        }
    }

    #[test]
    fn selected_membership_rejects_an_invalid_unselected_suffix_first() {
        let matrix = precision_parity_matrix(PrecisionProfile::Fp64, 19, 3);
        // Even on a simultaneous shape mismatch the malformed plan wins.
        for rows in [matrix.rows(), matrix.rows() + 1] {
            let plan = CompiledPlan::single_chunk(
                GAFIME_BACKEND_CPU,
                rows,
                matrix.cols(),
                GAFIME_FAMILY_CONTINUOUS,
                1,
                vec![0, 3],
                vec![GAFIME_METRIC_PEARSON],
            );
            let result = evaluate_precision_with_null_family(
                &matrix,
                &[vec![0]],
                &[CpuPrecisionValues::F64(vec![0.5])],
                &[0],
                &plan,
                &[MetricKernel::Pearson],
                &precision_parity_params(),
            );
            assert_eq!(
                result.unwrap_err(),
                OrchestratorError::InvalidPlan("chunk references a feature outside the matrix")
            );
        }
    }

    #[test]
    fn permutation_only_rejects_invalid_combos_before_resampling() {
        let matrix = precision_parity_matrix(PrecisionProfile::Fp64, 19, 3);
        let plan = precision_plan(19, 3, 1);
        let params = SignificanceParams {
            num_repeats: 1,
            ..precision_parity_params()
        };
        for (combo, reason) in [
            (vec![], "precision significance selected combo is empty"),
            (
                vec![3],
                "precision significance selected combo exceeds matrix features",
            ),
            (
                vec![0, 1],
                "precision significance selected combo is absent from the null family",
            ),
        ] {
            let result = evaluate_precision_with_null_family(
                &matrix,
                &[combo],
                &[CpuPrecisionValues::F64(vec![0.5])],
                &[99],
                &plan,
                &[MetricKernel::Pearson],
                &params,
            );
            assert_eq!(result.unwrap_err(), OrchestratorError::InvalidPlan(reason));
        }
    }

    #[test]
    fn bootstrap_reduction_preserves_the_full_word_modulo_stream() {
        assert_eq!(bootstrap_rows(0, u64::MAX).next(), None);
        let mut state = 201;
        for bits in 0..usize::BITS {
            let power = 1usize << bits;
            for rows in [
                power.saturating_sub(1).max(1),
                power,
                power + 1,
                usize::MAX - power,
                0xe000_0000,
                usize::MAX,
            ] {
                let reduce = bootstrap_reducer(rows);
                let d = rows as u64;
                let edge = (u64::MAX / d) * d;
                for word in [
                    0,
                    1,
                    d - 1,
                    d,
                    d.saturating_add(1),
                    1 << 32,
                    1 << 63,
                    edge - 1,
                    edge,
                    edge.saturating_add(1),
                    u64::MAX,
                ]
                .into_iter()
                .chain((0..97).map(|_| splitmix64(&mut state)))
                {
                    assert_eq!(reduce(word) as u64, word % d, "{rows} rows, word {word}");
                }
                let mut serial = state;
                let mut draws = bootstrap_rows(rows, state);
                for _ in 0..rows.min(17) {
                    assert_eq!(draws.next(), Some((splitmix64(&mut serial) % d) as usize));
                }
                if rows <= 17 {
                    assert_eq!(draws.next(), None);
                }
            }
        }
    }

    #[test]
    fn bootstrap_refills_both_buffers_after_asymmetric_reuse() {
        let signal = [1.0f32, -0.0, f32::from_bits(0x7fc0_1234)];
        let target = [f32::INFINITY, f32::from_bits(1), -2.0];
        let mut sx = vec![42.0; 3];
        let mut sy = vec![43.0; 3];
        for (nx, ny, seed) in [(3, 3, 0), (2, 3, 1), (3, 1, 2), (3, 3, 3)] {
            sx.truncate(nx);
            sy.truncate(ny);
            bootstrap_pair_into(&signal, &target, seed, &mut sx, &mut sy).unwrap();
            assert_eq!((sx.len(), sy.len()), (3, 3));
            for (k, row) in bootstrap_indices(3, seed).into_iter().enumerate() {
                assert_eq!(sx[k].to_bits(), signal[row].to_bits());
                assert_eq!(sy[k].to_bits(), target[row].to_bits());
            }
        }
    }

    #[test]
    fn bootstrap_pair_copies_draws_bitwise_and_reuses_both_buffers() {
        let x = [
            -0.0,
            f64::from_bits(1),
            f64::from_bits(1.0f64.to_bits() + 1),
            f64::from_bits(0x7ff8_0000_0000_1234),
            f64::INFINITY,
            0.0,
            -7.0,
        ];
        let y = [1.0, -3.0, 4.0, -0.0, 1.0, f64::NEG_INFINITY, 0.0];
        let mut sx = Vec::with_capacity(x.len());
        let mut sy = Vec::with_capacity(y.len());
        let storage = (sx.as_ptr(), sy.as_ptr());
        for n in [7, 0, 1, 4, 7] {
            for seed in [0, 1, 123, u64::MAX] {
                bootstrap_pair_into(&x[..n], &y[..n], seed, &mut sx, &mut sy).unwrap();
                assert_eq!((sx.len(), sy.len()), (n, n));
                assert_eq!((sx.as_ptr(), sy.as_ptr()), storage);
                for (draw, row) in bootstrap_indices(n, seed).into_iter().enumerate() {
                    assert_eq!(sx[draw].to_bits(), x[row].to_bits());
                    assert_eq!(sy[draw].to_bits(), y[row].to_bits());
                }
            }
        }
    }

    #[test]
    fn bootstrap_pair_rejects_invalid_shapes_before_drawing() {
        let mut sx = vec![1.0f32];
        let mut sy = vec![2.0f32];
        for (x, y) in [(&[1.0][..], &[][..]), (&[][..], &[1.0][..])] {
            assert_eq!(
                bootstrap_pair_into(x, y, 0, &mut sx, &mut sy),
                Err(OrchestratorError::InvalidPlan(
                    "bootstrap signal length does not match target"
                ))
            );
            assert_eq!((&sx[..], &sy[..]), (&[1.0][..], &[2.0][..]));
        }
        assert_eq!(
            prepare_bootstrap_buffer(&mut sx, usize::MAX),
            Err(OrchestratorError::InvalidPlan(
                "bootstrap scratch capacity is invalid"
            ))
        );
    }

    #[test]
    fn masked_bootstrap_matches_serial_draws_in_each_precision() {
        let metrics = precision_parity_metrics();
        let ids = [u64::MAX, 4, 1 << 63];
        let target = [0.0f32, 1.0, -0.0, -1.0, 1.0, f32::INFINITY, 0.5, -2.0, 2.0];
        let signals = [
            vec![
                f32::NAN,
                -0.0,
                2.0,
                -1.0,
                1.0,
                -2.0,
                f32::NEG_INFINITY,
                2.0,
                0.0,
            ],
            vec![f32::NAN; target.len()],
            vec![1.0; target.len()],
        ];
        check_masked_bootstrap(signals, target, metrics, ids);
    }

    #[test]
    fn spearman_bootstrap_spans_degenerate_masked_and_shared_targets() {
        let target: [f32; 257] = std::array::from_fn(|i| i as f32);
        let descending: Vec<_> = target.iter().map(|v| -v).collect();
        let signals = [
            descending.clone(),
            vec![f32::NAN; 257],
            (0..257)
                .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
                .collect(),
            (0..257)
                .map(|i| {
                    if i % 17 == 0 {
                        (i % 7) as f32
                    } else {
                        f32::INFINITY
                    }
                })
                .collect(),
            descending,
        ];
        check_masked_bootstrap(
            signals,
            target,
            [MetricKernel::Spearman],
            [91, 16, 7, u64::MAX, 63],
        );
    }

    fn check_masked_bootstrap<const K: usize, const N: usize, const M: usize>(
        signals: [Vec<f32>; K],
        target: [f32; N],
        metrics: [MetricKernel; M],
        ids: [u64; K],
    ) {
        let target64 = target.map(f64::from);
        let mut signals64 = signals
            .each_ref()
            .map(|s| s.iter().copied().map(f64::from).collect::<Vec<_>>());
        if M == 1 {
            signals64[0][4] = signals64[0][3].next_down();
            assert_ne!(signals64[0][3], signals64[0][4]);
            assert_eq!(signals64[0][3] as f32, signals64[0][4] as f32);
        } else {
            signals64[0][4] += f64::EPSILON;
        }
        for (num_repeats, mi_approximate) in [(1, false), (2, true), (3, true), (5, false)] {
            let params = SignificanceParams {
                num_repeats,
                mi_approximate,
                random_seed: u64::MAX,
                ..precision_parity_params()
            };
            assert_bootstrap_summary_f32_bits(
                &serial_bootstrap_reference_f32(&signals, &target, &metrics, &params, &ids),
                &bootstrap_all_f32(
                    PrecisionProfile::Fp32,
                    &signals[..],
                    &target,
                    &metrics,
                    &params,
                    &ids,
                )
                .unwrap(),
            );
            assert_bootstrap_summary_f64_bits(
                &serial_bootstrap_reference_mixed(&signals, &target, &metrics, &params, &ids),
                &bootstrap_all_f64_from_f32(
                    PrecisionProfile::Mixed,
                    &signals[..],
                    &target,
                    &metrics,
                    &params,
                    &ids,
                )
                .unwrap(),
            );
            assert_bootstrap_summary_f64_bits(
                &serial_bootstrap_reference_f64(&signals64, &target64, &metrics, &params, &ids),
                &bootstrap_all_f64(
                    PrecisionProfile::Fp64,
                    &signals64[..],
                    &target64,
                    &metrics,
                    &params,
                    &ids,
                )
                .unwrap(),
            );
        }
    }

    #[test]
    fn candidate_parallel_bootstrap_matches_serial_repeat_order_bitwise() {
        check_bootstrap_repeats::<19, 4>(precision_parity_metrics());
        check_bootstrap_repeats::<257, 1>([MetricKernel::Spearman]);
    }

    fn check_bootstrap_repeats<const ROWS: usize, const N: usize>(metrics: [MetricKernel; N]) {
        const COLS: usize = 4;
        let params = SignificanceParams {
            num_repeats: 7,
            ..precision_parity_params()
        };
        let combos = vec![vec![0], vec![1, 2], vec![0, 2, 3]];
        let candidate_ids = [91, 207, 4_009];
        let (one_worker, four_workers) = precision_test_pools();

        for profile in precision_profiles() {
            let matrix = precision_parity_matrix(profile, ROWS, COLS);
            let selected = SelectedCombos {
                matrix: &matrix,
                combos: &combos,
            };
            match profile {
                PrecisionProfile::Fp32 => {
                    let signals = precision_continuous_signals_f32(&matrix, &combos).unwrap();
                    let target = matrix.target_f32().unwrap();
                    let expected = serial_bootstrap_reference_f32(
                        &signals,
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    );
                    let materialized = bootstrap_all_f32(
                        profile,
                        signals.as_slice(),
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    )
                    .unwrap();
                    assert_bootstrap_summary_f32_bits(&expected, &materialized);
                    let single = one_worker
                        .install(|| {
                            bootstrap_all_f32(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    let parallel = four_workers
                        .install(|| {
                            bootstrap_all_f32(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    assert_bootstrap_summary_f32_bits(&expected, &single);
                    assert_bootstrap_summary_f32_bits(&expected, &parallel);
                }
                PrecisionProfile::Mixed => {
                    let signals = precision_continuous_signals_f32(&matrix, &combos).unwrap();
                    let target = matrix.target_f32().unwrap();
                    let expected = serial_bootstrap_reference_mixed(
                        &signals,
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    );
                    let materialized = bootstrap_all_f64_from_f32(
                        profile,
                        signals.as_slice(),
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    )
                    .unwrap();
                    assert_bootstrap_summary_f64_bits(&expected, &materialized);
                    let single = one_worker
                        .install(|| {
                            bootstrap_all_f64_from_f32(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    let parallel = four_workers
                        .install(|| {
                            bootstrap_all_f64_from_f32(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    assert_bootstrap_summary_f64_bits(&expected, &single);
                    assert_bootstrap_summary_f64_bits(&expected, &parallel);
                }
                PrecisionProfile::Fp64 => {
                    let signals = precision_continuous_signals_f64(&matrix, &combos).unwrap();
                    let target = matrix.target_f64().unwrap();
                    let expected = serial_bootstrap_reference_f64(
                        &signals,
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    );
                    let materialized = bootstrap_all_f64(
                        profile,
                        signals.as_slice(),
                        target,
                        &metrics,
                        &params,
                        &candidate_ids,
                    )
                    .unwrap();
                    assert_bootstrap_summary_f64_bits(&expected, &materialized);
                    let single = one_worker
                        .install(|| {
                            bootstrap_all_f64(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    let parallel = four_workers
                        .install(|| {
                            bootstrap_all_f64(
                                profile,
                                &selected,
                                target,
                                &metrics,
                                &params,
                                &candidate_ids,
                            )
                        })
                        .unwrap();
                    assert_bootstrap_summary_f64_bits(&expected, &single);
                    assert_bootstrap_summary_f64_bits(&expected, &parallel);
                }
            }
        }

        let error = bootstrap_all_f32(
            PrecisionProfile::Fp32,
            &[vec![1.0f32, 2.0]][..],
            &[1.0f32, 2.0],
            &metrics,
            &params,
            &[],
        )
        .unwrap_err();
        assert_eq!(
            error,
            OrchestratorError::InvalidPlan(
                "bootstrap candidate ids do not match significance signals"
            )
        );

        let overflow =
            prepare_bootstrap_samples::<f32>(&mut Vec::new(), usize::MAX, 2).unwrap_err();
        assert_eq!(
            overflow,
            OrchestratorError::InvalidPlan(
                "bootstrap metric/repeat shape exceeds host address space"
            )
        );
    }

    #[test]
    fn precision_exceedance_memory_is_one_count_table_plus_bounded_maxima() {
        let small = precision_exceedance_memory_shape(3, 4, u32::MAX).unwrap();
        let large = precision_exceedance_memory_shape(30_000, 4, u32::MAX).unwrap();

        assert_eq!(small.final_count_slots, 12);
        assert_eq!(large.final_count_slots, 120_000);
        assert_eq!(small.maximum_batch_permutations, 32);
        assert_eq!(large.maximum_batch_permutations, 32);
        assert_eq!(small.maximum_batch_value_slots, 32 * 4);
        assert_eq!(large.maximum_batch_value_slots, 32 * 4);

        // The temporary maxima shape is independent of candidate count and of
        // Rayon worker count. Only the one final table scales with candidates.
        let (one_worker, four_workers) = precision_test_pools();
        let one_worker_shape = one_worker
            .install(|| precision_exceedance_memory_shape(30_000, 4, 65))
            .unwrap();
        let four_worker_shape = four_workers
            .install(|| precision_exceedance_memory_shape(30_000, 4, 65))
            .unwrap();
        assert_eq!(one_worker_shape, four_worker_shape);
        assert_eq!(one_worker_shape.maximum_batch_value_slots, 32 * 4);
    }

    #[test]
    fn bounded_precision_exceedance_batches_preserve_exact_counts() {
        const PERMUTATIONS: u32 = 65;
        let metrics = [MetricKernel::Pearson, MetricKernel::R2];
        let observed_f32 = [vec![2.0f32, 2.0], vec![4.0, 4.0]];
        let observed_f64 = [vec![2.0f64, 2.0], vec![4.0, 4.0]];
        let mut expected = vec![0u32; observed_f32.len() * metrics.len()];
        for permutation in 0..PERMUTATIONS {
            let maxima = [(permutation % 7) as f64, (permutation % 5) as f64];
            for (candidate, observed) in observed_f64.iter().enumerate() {
                for (metric_index, &metric) in metrics.iter().enumerate() {
                    if maxima[metric_index] >= extremeness_f64(observed[metric_index], metric) {
                        expected[candidate * metrics.len() + metric_index] += 1;
                    }
                }
            }
        }

        let (_, four_workers) = precision_test_pools();
        let actual_f32 = four_workers
            .install(|| {
                parallel_precision_exceedances_f32(
                    PERMUTATIONS,
                    &observed_f32,
                    &metrics,
                    "test fp32 maxima width",
                    |permutation| Ok(vec![(permutation % 7) as f32, (permutation % 5) as f32]),
                )
            })
            .unwrap();
        let actual_f64 = four_workers
            .install(|| {
                parallel_precision_exceedances_f64(
                    PERMUTATIONS,
                    &observed_f64,
                    &metrics,
                    "test f64 maxima width",
                    |permutation| Ok(vec![(permutation % 7) as f64, (permutation % 5) as f64]),
                )
            })
            .unwrap();
        assert_eq!(actual_f32, expected);
        assert_eq!(actual_f64, expected);
    }

    #[test]
    fn planner_candidate_ids_bind_bootstrap_streams_across_reordering() {
        const ROWS: usize = 29;
        let target_f32 = (0..ROWS)
            .map(|row| {
                let row = row as f32 + 1.0;
                (row * 0.131).sin() + (row * 0.043).cos() + row * 0.002
            })
            .collect::<Vec<_>>();
        let signal_a_f32 = (0..ROWS)
            .map(|row| {
                let row = row as f32 + 1.0;
                (row * 0.077).sin() + row * 0.011
            })
            .collect::<Vec<_>>();
        let signal_b_f32 = (0..ROWS)
            .map(|row| {
                let row = row as f32 + 1.0;
                (row * 0.193).cos() - row * 0.004
            })
            .collect::<Vec<_>>();
        let target_f64 = target_f32
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let metrics = precision_parity_metrics();
        let params = SignificanceParams {
            permutation_tests: 3,
            num_repeats: 7,
            random_seed: 0x1D5_B007,
            ..precision_parity_params()
        };

        for profile in precision_profiles() {
            let values = |values: &[f32]| match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                    CpuPrecisionValues::F32(values.to_vec())
                }
                PrecisionProfile::Fp64 => {
                    CpuPrecisionValues::F64(values.iter().copied().map(f64::from).collect())
                }
            };
            let original = vec![
                PrecisionSignificanceSignal {
                    candidate_id: 9_001,
                    values: values(&signal_a_f32),
                },
                PrecisionSignificanceSignal {
                    candidate_id: 17,
                    values: values(&signal_b_f32),
                },
            ];
            let reordered = vec![original[1].clone(), original[0].clone()];
            let target = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                    CpuPrecisionSlice::F32(&target_f32)
                }
                PrecisionProfile::Fp64 => CpuPrecisionSlice::F64(&target_f64),
            };

            let original_results =
                evaluate_precision_signals(profile, target, &original, &metrics, &params).unwrap();
            let reordered_results =
                evaluate_precision_signals(profile, target, &reordered, &metrics, &params).unwrap();
            assert_eq!(
                original_results
                    .iter()
                    .map(|result| result.candidate_id)
                    .collect::<Vec<_>>(),
                vec![9_001, 17],
                "profile={profile:?}"
            );
            assert_eq!(
                reordered_results
                    .iter()
                    .map(|result| result.candidate_id)
                    .collect::<Vec<_>>(),
                vec![17, 9_001],
                "profile={profile:?}"
            );
            for original_result in &original_results {
                let reordered_result = reordered_results
                    .iter()
                    .find(|result| result.candidate_id == original_result.candidate_id)
                    .unwrap();
                assert_precision_values_bit_equal(
                    &original_result.pvalues,
                    &reordered_result.pvalues,
                    &format!(
                        "profile={profile:?} candidate={} pvalues",
                        original_result.candidate_id
                    ),
                );
                assert_precision_values_bit_equal(
                    &original_result.means,
                    &reordered_result.means,
                    &format!(
                        "profile={profile:?} candidate={} means",
                        original_result.candidate_id
                    ),
                );
                assert_precision_values_bit_equal(
                    &original_result.stds,
                    &reordered_result.stds,
                    &format!(
                        "profile={profile:?} candidate={} stds",
                        original_result.candidate_id
                    ),
                );
            }
        }
    }

    #[test]
    fn permutation_pvalue_corrects_before_fp32_rounding_and_division() {
        // The first case also detects dividing in FP64 and rounding only the result.
        for (hits, draws, expected) in [
            (0, 16_777_216, 0x3380_0000),
            (0, 16_777_217, 0x337f_fffe),
            (8_388_607, 16_777_217, 0x3eff_fffe),
            (16_777_215, 16_777_217, 0x3f7f_fffe),
            (16_777_217, 16_777_218, 0x3f7f_fffe),
            (16_777_217, 33_554_432, 0x3f00_0001),
            (1_677_721, 33_554_437, 0x3d4c_cccd),
            (53_687_093, 1_073_741_824, 0x3d4c_ccce),
        ] {
            assert_eq!(
                permutation_pvalue_f32(hits, draws).to_bits(),
                expected,
                "hits={hits}, draws={draws}"
            );
        }
    }

    #[test]
    fn permutation_pvalue_pseudocount_widens_before_u32_max_boundary() {
        let widened = widened_permutation_pvalue_counts(u32::MAX, u32::MAX);
        assert_eq!(widened, (1u64 << 32, 1u64 << 32));
        assert_eq!(
            permutation_pvalue_f32(u32::MAX, u32::MAX).to_bits(),
            1.0f32.to_bits()
        );
        assert_eq!(
            permutation_pvalue_f64(u32::MAX, u32::MAX).to_bits(),
            1.0f64.to_bits()
        );
        assert_eq!(
            permutation_pvalue_f32(0, u32::MAX).to_bits(),
            (1.0f32 / 4_294_967_296.0f32).to_bits()
        );
        assert_eq!(
            permutation_pvalue_f64(0, u32::MAX).to_bits(),
            (1.0f64 / 4_294_967_296.0f64).to_bits()
        );
        assert_eq!(
            permutation_pvalue_f32(1, 5).to_bits(),
            (2.0f32 / 6.0f32).to_bits()
        );
        assert_eq!(
            permutation_pvalue_f64(1, 5).to_bits(),
            (2.0f64 / 6.0f64).to_bits()
        );
    }

    #[test]
    fn fp64_significance_preserves_non_f32_target_distinctions() {
        let base = 1.0f64;
        let values = (0..6)
            .map(|offset| f64::from_bits(base.to_bits() + offset * 4096))
            .collect::<Vec<_>>();
        let target = (0..6)
            .map(|offset| f64::from_bits(base.to_bits() + offset * 8192))
            .collect::<Vec<_>>();
        assert!(values
            .windows(2)
            .all(|pair| pair[0] as f32 == pair[1] as f32));
        let matrix =
            CpuPrecisionMatrix::from_row_major_f64(PrecisionProfile::Fp64, 6, 1, values, target)
                .unwrap();
        let params = SignificanceParams {
            permutation_tests: 2,
            num_repeats: 2,
            random_seed: 7,
            mi_bins: 2,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let values = evaluate_precision_shortlist(
            &matrix,
            &[vec![0]],
            &[MetricKernel::Pearson, MetricKernel::Spearman],
            &params,
        )
        .unwrap();
        let CpuPrecisionValues::F64(means) = &values[0].means else {
            panic!("fp64 significance must return f64 means")
        };
        assert!(means.iter().all(|value| value.is_finite()));
    }

    fn typed_significance_params() -> SignificanceParams {
        SignificanceParams {
            permutation_tests: 3,
            num_repeats: 3,
            random_seed: 0x51A7,
            mi_bins: 2,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: true,
        }
    }

    #[test]
    fn time_series_significance_keeps_candidate_ids_and_profile_result_lanes() {
        let source = [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0];
        let (generated, descriptors) = crate::time_series::time_series_columns_precision(
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(&source),
            source.len(),
            1,
            &[1],
            &[],
            false,
        )
        .unwrap();
        let CpuPrecisionValues::F32(generated) = generated else {
            panic!("mixed time-series storage must remain f32")
        };
        let candidate_ids = (0..descriptors.len())
            .map(|index| 40 + index as u64)
            .collect::<Vec<_>>();
        let target = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let results = evaluate_precision_time_series_columns(
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(&generated),
            source.len(),
            CpuPrecisionSlice::F32(&target),
            &candidate_ids,
            &[MetricKernel::Pearson, MetricKernel::Spearman],
            &typed_significance_params(),
        )
        .unwrap();
        assert_eq!(results.len(), descriptors.len());
        assert_eq!(
            results
                .iter()
                .map(|result| result.candidate_id)
                .collect::<Vec<_>>(),
            candidate_ids
        );
        assert!(results.iter().all(|result| {
            matches!(result.pvalues, CpuPrecisionValues::F64(_))
                && matches!(result.means, CpuPrecisionValues::F64(_))
                && matches!(result.stds, CpuPrecisionValues::F64(_))
        }));
    }

    #[test]
    fn fp64_decision_path_maxt_rediscovery_preserves_non_f32_values_and_public_f64() {
        let base = 1.0f64;
        let columns = [
            base,
            f64::from_bits(base.to_bits() + 8),
            f64::from_bits(base.to_bits() + 16),
            f64::from_bits(base.to_bits() + 24),
        ];
        assert!(columns
            .windows(2)
            .all(|pair| (pair[0] as f32).to_bits() == (pair[1] as f32).to_bits()));
        let target = [0.0f64, 0.0, 1.0, 1.0];
        let discovery = DecisionPathParams {
            max_depth: 1,
            rounds: 1,
            max_paths: 4,
            max_bins: 0,
            min_leaf: 1,
            learning_rate: 1.0,
        };
        let (paths, results) = discover_and_evaluate_precision_decision_paths(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(&columns),
            4,
            1,
            CpuPrecisionSlice::F64(&target),
            &[MetricKernel::Pearson, MetricKernel::R2],
            &typed_significance_params(),
            &discovery,
        )
        .unwrap();
        assert!(!paths.is_empty());
        assert_eq!(results.len(), paths.len());
        assert!(results.iter().all(|result| {
            matches!(result.pvalues, CpuPrecisionValues::F64(_))
                && matches!(result.means, CpuPrecisionValues::F64(_))
                && matches!(result.stds, CpuPrecisionValues::F64(_))
        }));
        assert!(paths.iter().all(|path| {
            matches!(path.gain, CpuPrecisionScalar::F64(_))
                && path
                    .nodes
                    .iter()
                    .all(|node| matches!(node.threshold, CpuPrecisionScalar::F64(_)))
        }));
    }

    #[test]
    fn typed_significance_rejects_fp64_f32_signals_before_resampling() {
        let error = evaluate_precision_signals(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F32(&[0.0, 1.0]),
            &[PrecisionSignificanceSignal {
                candidate_id: 9,
                values: CpuPrecisionValues::F32(vec![0.0, 1.0]),
            }],
            &[MetricKernel::Pearson],
            &typed_significance_params(),
        )
        .unwrap_err();
        assert_eq!(
            error,
            OrchestratorError::InvalidPlan("fp64 significance target is not f64")
        );
    }

    fn precision_plan(rows: u64, cols: u32, max_arity: u32) -> CompiledPlan {
        build_continuous_plan(ContinuousPlanRequest {
            precision: PrecisionProfile::Fp32,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: rows,
            n_features: cols,
            max_arity,
            max_combinations_per_arity: 16,
            metric_ids: vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2],
            mi_bins: 2,
            rank: GafimeRankSpec::default(),
        })
        .unwrap()
    }

    #[test]
    fn typed_null_family_preserves_fp32_oracles_and_candidate_identity() {
        let matrix = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Fp32,
            6,
            3,
            vec![
                0.0, 4.0, 1.0, 1.0, 3.0, 0.0, 2.0, 2.0, 1.0, 3.0, 1.0, 0.0, 4.0, 0.0, 1.0, 5.0,
                -1.0, 0.0,
            ],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        let combos = vec![vec![0], vec![0, 1]];
        let metrics = vec![MetricKernel::Pearson, MetricKernel::R2];
        let observed = combos
            .iter()
            .map(|combo| {
                precision::score_precision_continuous_combo(&matrix, combo, &metrics, 2, true)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let params = typed_significance_params();
        let output = evaluate_precision_with_null_family(
            &matrix,
            &combos,
            &observed,
            &[91, 92],
            &precision_plan(6, 3, 2),
            &metrics,
            &params,
        )
        .unwrap();
        assert_eq!(
            output
                .iter()
                .map(|result| result.candidate_id)
                .collect::<Vec<_>>(),
            vec![91, 92]
        );
        assert!(output.iter().all(|result| {
            matches!(result.pvalues, CpuPrecisionValues::F32(_))
                && matches!(result.means, CpuPrecisionValues::F32(_))
                && matches!(result.stds, CpuPrecisionValues::F32(_))
        }));
    }

    #[test]
    fn invalid_unary_metrics_cannot_promote_a_null_screening_candidate() {
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        for (scores, strength) in [
            ([f32::NAN, f32::INFINITY], f32::NEG_INFINITY),
            ([f32::NEG_INFINITY, 0.0], 0.0),
            ([-0.5, f32::INFINITY], 0.5),
            ([0.25, 0.75], 0.75),
        ] {
            assert_eq!(screening_strength(&scores, &metrics), strength);
            assert_eq!(
                precision_screening_strength_f64(&scores.map(f64::from), &metrics),
                f64::from(strength)
            );
        }
    }

    #[test]
    fn typed_adaptive_significance_rescreens_mixed_in_f64_result_lane() {
        let matrix = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Mixed,
            6,
            3,
            vec![
                0.0, 4.0, 1.0, 1.0, 3.0, 0.0, 2.0, 2.0, 1.0, 3.0, 1.0, 0.0, 4.0, 0.0, 1.0, 5.0,
                -1.0, 0.0,
            ],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        let combos = vec![vec![0], vec![0, 1]];
        let metrics = vec![MetricKernel::Pearson, MetricKernel::R2];
        let observed = combos
            .iter()
            .map(|combo| {
                precision::score_precision_continuous_combo(&matrix, combo, &metrics, 2, true)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let search = AdaptiveSearchSpec {
            unary_features: &[0, 1, 2],
            candidate_feature_count: 3,
            max_arity: 2,
            max_combinations_per_arity: 3,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[17],
        };
        let output = evaluate_precision_with_adaptive_search(
            &matrix,
            &combos,
            &observed,
            &[101, 102],
            &precision_plan(6, 3, 2),
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();
        assert_eq!(
            output
                .iter()
                .map(|result| result.candidate_id)
                .collect::<Vec<_>>(),
            vec![101, 102]
        );
        assert!(output.iter().all(|result| {
            matches!(result.pvalues, CpuPrecisionValues::F64(_))
                && matches!(result.means, CpuPrecisionValues::F64(_))
                && matches!(result.stds, CpuPrecisionValues::F64(_))
        }));
    }

    #[test]
    fn fp64_adaptive_oracle_and_permutation_never_visit_f32() {
        let base = 1.0f64;
        let feature = [
            base,
            f64::from_bits(base.to_bits() + 8),
            f64::from_bits(base.to_bits() + 16),
            f64::from_bits(base.to_bits() + 24),
            f64::from_bits(base.to_bits() + 32),
            f64::from_bits(base.to_bits() + 40),
        ];
        assert!(feature
            .windows(2)
            .all(|pair| (pair[0] as f32).to_bits() == (pair[1] as f32).to_bits()));
        let mut features = Vec::new();
        for (index, &value) in feature.iter().enumerate() {
            features.push(value);
            features.push(index as f64);
        }
        let target = (0..feature.len())
            .map(|index| index as f64)
            .collect::<Vec<_>>();
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            feature.len() as u64,
            2,
            features,
            target,
        )
        .unwrap();
        let metrics = vec![MetricKernel::Pearson, MetricKernel::Spearman];
        let observed =
            vec![
                precision::score_precision_continuous_combo(&matrix, &[0], &metrics, 2, false)
                    .unwrap(),
            ];
        let search = AdaptiveSearchSpec {
            unary_features: &[0, 1],
            candidate_feature_count: 2,
            max_arity: 2,
            max_combinations_per_arity: 1,
            top_features_for_higher_arity: 2,
            planning_seed_words: &[23],
        };
        let output = evaluate_precision_with_adaptive_search(
            &matrix,
            &[vec![0]],
            &observed,
            &[77],
            &precision_plan(feature.len() as u64, 2, 2),
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();
        let CpuPrecisionValues::F64(means) = &output[0].means else {
            panic!("fp64 adaptive significance must expose f64 means")
        };
        assert!(means.iter().all(|value| value.is_finite()));
        let permuted = precision_permutation_target(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(matrix.target_f64().unwrap()),
            99,
            1,
        )
        .unwrap();
        let CpuPrecisionValues::F64(permuted) = permuted else {
            panic!("fp64 permutation target must remain f64")
        };
        let mut expected = matrix
            .target_f64()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        let mut actual = permuted
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }

    fn expanded_decision_path_search() -> ExpandedDecisionPathSearchSpec<'static> {
        ExpandedDecisionPathSearchSpec {
            base_candidate_cols: 3,
            discovery_features: &[0, 1],
            discovery: DecisionPathParams {
                max_depth: 1,
                rounds: 1,
                max_paths: 2,
                max_bins: 0,
                min_leaf: 1,
                learning_rate: 1.0,
            },
            max_arity: 5,
            max_combinations_per_arity: 32,
            top_features_for_higher_arity: 5,
            planning_seed_words: &[0xD15C_0A7A],
        }
    }

    fn expanded_f32_paths() -> Vec<PrecisionDecisionPath> {
        use crate::decision_path::{PrecisionPathNode, SplitSign};

        vec![
            PrecisionDecisionPath {
                nodes: vec![PrecisionPathNode {
                    feature: 0,
                    threshold: CpuPrecisionScalar::F32(4.5),
                    sign: SplitSign::Le,
                }],
                gain: CpuPrecisionScalar::F32(1.0),
                support: 4,
                round: 0,
            },
            PrecisionDecisionPath {
                nodes: vec![PrecisionPathNode {
                    feature: 1,
                    threshold: CpuPrecisionScalar::F32(4.5),
                    sign: SplitSign::Gt,
                }],
                gain: CpuPrecisionScalar::F32(1.0),
                support: 4,
                round: 0,
            },
        ]
    }

    fn expanded_f64_paths() -> Vec<PrecisionDecisionPath> {
        use crate::decision_path::{PrecisionPathNode, SplitSign};

        let base = 1.0f64;
        vec![
            PrecisionDecisionPath {
                nodes: vec![PrecisionPathNode {
                    feature: 0,
                    threshold: CpuPrecisionScalar::F64(f64::from_bits(base.to_bits() + 24)),
                    sign: SplitSign::Le,
                }],
                gain: CpuPrecisionScalar::F64(1.0),
                support: 4,
                round: 0,
            },
            PrecisionDecisionPath {
                nodes: vec![PrecisionPathNode {
                    feature: 1,
                    threshold: CpuPrecisionScalar::F64(4.5),
                    sign: SplitSign::Gt,
                }],
                gain: CpuPrecisionScalar::F64(1.0),
                support: 4,
                round: 0,
            },
        ]
    }

    fn expanded_f32_source() -> Vec<f32> {
        vec![
            1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 3.0, 2.0, 4.0, 4.0, 5.0, 3.0, 5.0, 4.0, 5.0, 6.0, 7.0,
            6.0, 7.0, 6.0, 8.0, 8.0, 8.0, 7.0,
        ]
    }

    #[test]
    fn expanded_decision_path_maxt_enumerates_full_arity_five_family() {
        let source = expanded_f32_source();
        let paths = expanded_f32_paths();
        let search = expanded_decision_path_search();
        let combo = vec![0, 1, 2, 3, 4];
        let preliminary = build_expanded_decision_path_matrix_f32(
            PrecisionProfile::Fp32,
            &source,
            8,
            3,
            &[0.0; 8],
            &paths,
            &search,
        )
        .unwrap();
        let CpuPrecisionValues::F32(target) =
            precision::materialize_precision_combo(&preliminary, &combo).unwrap()
        else {
            panic!("fp32 expanded interaction must remain f32")
        };
        let matrix = build_expanded_decision_path_matrix_f32(
            PrecisionProfile::Fp32,
            &source,
            8,
            3,
            &target,
            &paths,
            &search,
        )
        .unwrap();
        let metrics = [MetricKernel::Pearson];
        let unary_peak = (0..matrix.cols())
            .map(|feature| {
                score_all_f32(
                    PrecisionProfile::Fp32,
                    matrix.column_f32(feature as usize).unwrap(),
                    &target,
                    &metrics,
                    &typed_significance_params(),
                )[0]
                .abs()
            })
            .fold(f32::NEG_INFINITY, f32::max);
        let maximum = expanded_decision_path_maxima_f32(
            &matrix,
            &target,
            &metrics,
            &typed_significance_params(),
            &search,
            DrawOrder::local(&draw_order_budget(
                PrecisionProfile::Fp32,
                target.len(),
                &metrics,
                &typed_significance_params(),
            )),
        )
        .unwrap();
        assert!(
            unary_peak < 0.999,
            "fixture must require the arity-five signal"
        );
        assert!(
            maximum[0] > 0.999,
            "full maxT family must score the arity-five base-plus-path interaction"
        );
    }

    #[test]
    fn expanded_decision_path_significance_preserves_profile_lanes_and_ids() {
        let source = expanded_f32_source();
        let paths = expanded_f32_paths();
        let search = expanded_decision_path_search();
        let combo = vec![0, 1, 2, 3, 4];
        let metrics = [MetricKernel::Pearson, MetricKernel::Spearman];

        let fp32_matrix = build_expanded_decision_path_matrix_f32(
            PrecisionProfile::Fp32,
            &source,
            8,
            3,
            &[0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0],
            &paths,
            &search,
        )
        .unwrap();
        let fp32_observed =
            precision::score_precision_continuous_combo(&fp32_matrix, &combo, &metrics, 2, true)
                .unwrap();
        let fp32 = evaluate_precision_expanded_decision_path_family(
            PrecisionProfile::Fp32,
            CpuPrecisionSlice::F32(&source),
            8,
            3,
            CpuPrecisionSlice::F32(&[0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0]),
            &paths,
            std::slice::from_ref(&combo),
            std::slice::from_ref(&fp32_observed),
            &[701],
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();
        assert_eq!(fp32[0].candidate_id, 701);
        assert!(matches!(fp32[0].pvalues, CpuPrecisionValues::F32(_)));

        let mixed_matrix = build_expanded_decision_path_matrix_f32(
            PrecisionProfile::Mixed,
            &source,
            8,
            3,
            &[0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0],
            &paths,
            &search,
        )
        .unwrap();
        let mixed_paths = paths
            .iter()
            .cloned()
            .map(|mut path| {
                path.gain = CpuPrecisionScalar::F64(1.0);
                path
            })
            .collect::<Vec<_>>();
        let mixed_observed =
            precision::score_precision_continuous_combo(&mixed_matrix, &combo, &metrics, 2, true)
                .unwrap();
        let mixed = evaluate_precision_expanded_decision_path_family(
            PrecisionProfile::Mixed,
            CpuPrecisionSlice::F32(&source),
            8,
            3,
            CpuPrecisionSlice::F32(&[0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0]),
            &mixed_paths,
            std::slice::from_ref(&combo),
            std::slice::from_ref(&mixed_observed),
            &[702],
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();
        assert_eq!(mixed[0].candidate_id, 702);
        assert!(matches!(mixed[0].pvalues, CpuPrecisionValues::F64(_)));
        assert!(matches!(mixed[0].means, CpuPrecisionValues::F64(_)));

        let base = 1.0f64;
        let mut fp64_source = Vec::with_capacity(24);
        for row in 0..8 {
            fp64_source.push(f64::from_bits(base.to_bits() + row * 8));
            fp64_source.push(row as f64 + 1.0);
            fp64_source.push((row * row + 1) as f64);
        }
        assert!(fp64_source
            .as_chunks::<3>()
            .0
            .iter()
            .map(|row| row[0] as f32)
            .collect::<Vec<_>>()
            .windows(2)
            .all(|pair| pair[0].to_bits() == pair[1].to_bits()));
        let fp64_paths = expanded_f64_paths();
        let fp64_target = [0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0];
        let fp64_matrix = build_expanded_decision_path_matrix_f64(
            &fp64_source,
            8,
            3,
            &fp64_target,
            &fp64_paths,
            &search,
        )
        .unwrap();
        assert_eq!(
            fp64_matrix.column_f64(0).unwrap()[3].to_bits(),
            fp64_source[3 * 3].to_bits(),
            "the expanded fp64 source must not visit f32 storage"
        );
        let fp64_observed =
            precision::score_precision_continuous_combo(&fp64_matrix, &combo, &metrics, 2, false)
                .unwrap();
        let fp64 = evaluate_precision_expanded_decision_path_family(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(&fp64_source),
            8,
            3,
            CpuPrecisionSlice::F64(&fp64_target),
            &fp64_paths,
            std::slice::from_ref(&combo),
            std::slice::from_ref(&fp64_observed),
            &[703],
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();
        assert_eq!(fp64[0].candidate_id, 703);
        assert!(matches!(fp64[0].pvalues, CpuPrecisionValues::F64(_)));
        assert!(matches!(fp64[0].stds, CpuPrecisionValues::F64(_)));
    }

    #[test]
    fn decision_path_fixed_sources_stay_fixed_while_screened_sources_follow_the_draw() {
        let source = [1.0f32, 1.0, 1.0, -2.0, -1.0, -1.0, -1.0, 2.0];
        let target = [1.0f32, 1.0, -1.0, -1.0];
        let profile = PrecisionProfile::Fp32;
        let params = SignificanceParams {
            permutation_tests: 1,
            random_seed: 7,
            ..typed_significance_params()
        };
        let mut search = expanded_decision_path_search();
        search.base_candidate_cols = 2;
        search.discovery_features = &[0];
        search.max_arity = 1;
        search.discovery.min_leaf = 2;
        search.discovery.max_paths = 1;
        let paths =
            rediscover_expanded_decision_paths_f32(profile, &source, 4, 2, &target, &search)
                .unwrap();
        assert_eq!(paths.len(), 1);
        let combos = [vec![0]];
        let observed = [CpuPrecisionValues::F32(vec![1.0])];
        let fixed = evaluate_precision_expanded_decision_path_family(
            profile,
            CpuPrecisionSlice::F32(&source),
            4,
            2,
            CpuPrecisionSlice::F32(&target),
            &paths,
            &combos,
            &observed,
            &[31],
            &[MetricKernel::Pearson],
            &params,
            &search,
        )
        .unwrap();
        // The first draw [1,-1,-1,1] has no gain on source 0. Source 1
        // separates it perfectly, even though its raw correlation is < 1.
        assert_eq!(fixed[0].pvalues, CpuPrecisionValues::F32(vec![0.5]));
        for (limit, expected) in [(0, 0.5), (1, 1.0), (2, 1.0)] {
            let screened = evaluate_expanded_family_with_source_limit(
                profile,
                CpuPrecisionSlice::F32(&source),
                4,
                2,
                CpuPrecisionSlice::F32(&target),
                &paths,
                &combos,
                &observed,
                &[31],
                &[MetricKernel::Pearson],
                &params,
                &search,
                Some(limit),
            )
            .unwrap();
            assert_eq!(screened[0].pvalues, CpuPrecisionValues::F32(vec![expected]));
            assert_eq!(screened[0].candidate_id, fixed[0].candidate_id);
            assert_eq!(screened[0].means, fixed[0].means);
            assert_eq!(screened[0].stds, fixed[0].stds);
        }
    }

    #[test]
    fn screened_decision_path_requires_known_backends_before_empty_shortcuts() {
        let mut search = expanded_decision_path_search();
        search.base_candidate_cols = 2;
        search.discovery_features = &[0];
        let check = |backend_kind, permutation_tests, n| {
            evaluate_expanded_family_with_source_limit(
                PrecisionProfile::Fp32,
                CpuPrecisionSlice::F32(&[1.0, 1.0, 1.0, -2.0, -1.0, -1.0, -1.0, 2.0]),
                4,
                2,
                CpuPrecisionSlice::F32(&[1.0, 1.0, -1.0, -1.0]),
                &[],
                &[vec![0]][..n],
                &[CpuPrecisionValues::F32(vec![1.0])][..n],
                &[31][..n],
                &[MetricKernel::Pearson],
                &SignificanceParams {
                    permutation_tests,
                    num_repeats: 3,
                    backend_kind,
                    ..typed_significance_params()
                },
                &search,
                Some(1),
            )
        };
        for n in 0..=1 {
            assert!(check(u32::MAX, 0, n).is_err());
            assert!(check(0, 1, n).is_err());
            for gpu in [
                GAFIME_BACKEND_CUDA,
                gafime_types::GAFIME_BACKEND_ROCM,
                GAFIME_BACKEND_METAL,
            ] {
                assert!(check(gpu, 1, n).is_err());
                assert_eq!(check(gpu, 0, n).unwrap().len(), n);
            }
        }
    }

    #[test]
    fn decision_path_screen_resorts_the_full_capped_pool_in_result_precision() {
        let screen = DiscoveryScreen {
            candidates: Box::new([4, 1, 3, 0, 2]),
            limit: 5,
        };
        let strengths = [
            -0.0,
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            1.0,
        ];
        let order = discovery_features_for_draw(
            Some(&screen),
            &[0, 1, 2, 3, 4],
            PrecisionProfile::Mixed,
            |feature, _| Ok(strengths[feature]),
        )
        .unwrap();
        assert_eq!(order.as_ref(), [4, 0, 2, 1, 3]);
    }

    #[test]
    fn expanded_decision_path_significance_preserves_planner_combo_order() {
        let source = expanded_f32_source();
        let paths = expanded_f32_paths();
        let search = expanded_decision_path_search();
        // Screened planner output is ordered by the selected feature ranking,
        // not by numeric feature id. Significance must preserve that identity
        // instead of requiring a canonicalized ascending tuple.
        let combo = vec![4, 2];
        let target = [0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0];
        let matrix = build_expanded_decision_path_matrix_f32(
            PrecisionProfile::Fp32,
            &source,
            8,
            3,
            &target,
            &paths,
            &search,
        )
        .unwrap();
        let metrics = [MetricKernel::Pearson];
        let observed =
            precision::score_precision_continuous_combo(&matrix, &combo, &metrics, 2, true)
                .unwrap();

        let evaluated = evaluate_precision_expanded_decision_path_family(
            PrecisionProfile::Fp32,
            CpuPrecisionSlice::F32(&source),
            8,
            3,
            CpuPrecisionSlice::F32(&target),
            &paths,
            std::slice::from_ref(&combo),
            std::slice::from_ref(&observed),
            &[704],
            &metrics,
            &typed_significance_params(),
            &search,
        )
        .unwrap();

        assert_eq!(evaluated[0].candidate_id, 704);
    }

    #[test]
    fn splitmix_shuffle_is_deterministic() {
        let y = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(shuffled_target(&y, 42), shuffled_target(&y, 42));
    }

    #[test]
    fn replay_schedule_matches_known_positions_across_windows() {
        // Literal source rows from an independent integer shuffle. A shared
        // change to both the value and order streams must fail this check.
        let y = [0.0_f32, 1., 2., 3., 4., 5., 6., 7.];
        for (draw, rows) in [
            (0, [3.0_f32, 1., 5., 2., 7., 0., 6., 4.]),
            (1, [3., 2., 4., 5., 1., 6., 0., 7.]),
            (32, [0., 6., 5., 2., 7., 4., 1., 3.]),
        ] {
            assert_eq!(permutation_target(&y, 7, draw), rows);
            assert_eq!(precision_permutation_target_f32(&y, 7, draw), rows);
            assert_eq!(
                precision_permutation_target_f64(&y.map(f64::from), 7, draw),
                rows.map(f64::from)
            );
        }
    }

    #[test]
    fn single_screened_combination_borrows_the_ordered_prefix() {
        let order = [5, 1, 7];
        for (arity, cap, expected) in [
            (0, 1, 0),
            (2, 0, 0),
            (2, 1, 1),
            (2, 2, 2),
            (3, 1, 1),
            (3, 2, 1),
            (3, u64::MAX, 1),
            (4, 1, 0),
        ] {
            let mut seen = Vec::new();
            for_each_combination_limited(&order, arity, cap, |combo| {
                if expected == 1 {
                    assert_eq!(combo.as_ptr(), order.as_ptr());
                }
                seen.push(combo.to_vec());
            });
            assert_eq!(seen.len(), expected);
            if expected > 0 {
                assert_eq!(seen[0], order[..arity]);
            }
            if expected == 2 {
                assert_eq!(seen[1], [5, 7]);
            }
        }
    }

    #[test]
    fn adaptive_combination_stream_matches_the_planner_prefix() {
        let higher_features = vec![4u32, 0, 5, 2];
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 32,
                n_features: 6,
                max_arity: 3,
                max_combinations_per_arity: 4,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec::default(),
            },
            &[],
            &higher_features,
            false,
        )
        .unwrap();

        for chunk in plan.chunks() {
            let arity = chunk.arity as usize;
            let start = chunk.descriptor_offset as usize;
            let end = start + chunk.combo_count as usize * arity;
            let mut streamed = Vec::new();
            for_each_combination_limited(&higher_features, arity, chunk.combo_count, |combo| {
                streamed.extend_from_slice(combo)
            });
            assert_eq!(streamed, plan.combo_indices()[start..end]);
        }
    }

    #[test]
    fn hundred_million_empty_selection_returns_without_materializing_descriptors() {
        let higher_features = (0..20_000).collect::<Vec<_>>();
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 2,
                n_features: 20_000,
                max_arity: 2,
                max_combinations_per_arity: 100_000_000,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec {
                    top_k: 1,
                    primary_metric: GAFIME_METRIC_PEARSON,
                    descending: 1,
                    include_ties: 0,
                    reserved: [0; 4],
                },
            },
            &[],
            &higher_features,
            false,
        )
        .unwrap();
        let matrix =
            CpuMatrix::from_row_major(2, 20_000, vec![0.0; 40_000], vec![0.0, 0.0]).unwrap();
        let params = SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            random_seed: 7,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };

        let significance =
            evaluate_with_null_family(&matrix, &[], &[], &plan, &[MetricKernel::Pearson], &params)
                .unwrap();

        assert!(significance.is_empty());
        assert_eq!(plan.planned_row_count(), 100_000_000);
        assert_eq!(plan.materialized_descriptor_words(), 0);
    }

    #[test]
    fn generated_null_family_maxt_scans_every_descriptor_batch() {
        let cols = 1_025u32;
        let target = vec![1.0f32, -1.0, 1.0, -1.0];
        let shuffled = permutation_target(&target, 7, 0);
        let positive = shuffled
            .iter()
            .position(|&value| value > 0.0)
            .expect("test target contains a positive value");
        let negative = shuffled
            .iter()
            .position(|&value| value < 0.0)
            .expect("test target contains a negative value");
        let mut left = vec![-1.0f32; target.len()];
        left[positive] = 1.0;
        left[negative] = 1.0;
        let right = shuffled
            .iter()
            .zip(&left)
            .map(|(&value, &sign)| value * sign)
            .collect::<Vec<_>>();
        assert_eq!(left.iter().sum::<f32>(), 0.0);
        assert_eq!(right.iter().sum::<f32>(), 0.0);

        let mut features = vec![0.0f32; target.len() * cols as usize];
        for row in 0..target.len() {
            features[row * cols as usize + cols as usize - 2] = left[row];
            features[row * cols as usize + cols as usize - 1] = right[row];
        }
        let matrix =
            CpuMatrix::from_row_major(target.len() as u64, cols, features, target).unwrap();
        let higher_features = (0..cols).collect::<Vec<_>>();
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: matrix.rows(),
                n_features: cols,
                max_arity: 2,
                max_combinations_per_arity: u64::MAX,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec {
                    top_k: 1,
                    primary_metric: GAFIME_METRIC_PEARSON,
                    descending: 1,
                    include_ties: 0,
                    reserved: [0; 4],
                },
            },
            &[],
            &higher_features,
            false,
        )
        .unwrap();
        assert!(plan.uses_generated_descriptors());
        assert_eq!(plan.materialized_descriptor_words(), 0);

        let source = plan.descriptor_batch_source().unwrap();
        assert_eq!(source.materialized_row(0), None);
        let typed = precision_parity_matrix(
            PrecisionProfile::Fp32,
            matrix.rows() as usize,
            cols as usize,
        );
        // The last member is in the second generated batch. Its logical ID
        // alone cannot certify membership, and lookup must not materialize.
        validate_precision_selected_oracles(
            &typed,
            typed.profile(),
            &[vec![cols - 2, cols - 1]],
            &[CpuPrecisionValues::F32(vec![1.0])],
            &[plan.planned_row_count() - 1],
            &source,
            &[MetricKernel::Pearson],
            &mut Vec::new(),
        )
        .unwrap();
        let batches = source
            .descriptor_batches(DEFAULT_DESCRIPTOR_BATCH_WORDS)
            .unwrap()
            .map(|batch| (batch.logical_row_offset(), batch.combo_count()))
            .collect::<Vec<_>>();
        assert_eq!(batches, vec![(0, 524_288), (524_288, 512)]);

        let maxima = fixed_permutation_maxima(
            &matrix,
            &shuffled,
            &[MetricKernel::Pearson],
            96,
            false,
            &NullFamily::Plan(plan.descriptor_batch_source().unwrap()),
            DEFAULT_DESCRIPTOR_BATCH_WORDS,
        );
        assert!(maxima[0] > 0.999_999);
        assert_eq!(plan.materialized_descriptor_words(), 0);
    }

    #[test]
    fn cached_bootstrap_columns_match_bounded_fallback_bitwise() {
        let matrix = CpuMatrix::from_row_major(
            5,
            3,
            vec![
                1.0, 10.0, -2.0, 3.0, 8.0, -1.0, 2.0, 7.0, 4.0, 9.0, 6.0, 3.0, 5.0, 4.0, 0.0,
            ],
            vec![0.0; 5],
        )
        .unwrap();
        let indices = vec![4usize, 1, 4, 0, 2];
        let selected_features = vec![0u32, 1, 2];
        let columns = gather_resampled_columns(&matrix, &selected_features, &indices);

        for combo in [vec![0u32], vec![2], vec![0, 2], vec![2, 1, 0]] {
            let mut cached = Vec::new();
            let mut fallback = Vec::new();
            resampled_signal_into(&combo, &selected_features, &columns, &mut cached);
            resampled_signal_from_matrix_into(&matrix, &combo, &indices, &mut fallback);
            assert_eq!(
                cached
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                fallback
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn strong_linear_signal_has_low_pvalue() {
        // y == x0 exactly -> pearson/r2 == 1.0; permutations should almost never
        // reach that, so the p-value is near the (1)/(P+1) floor.
        let n = 64usize;
        let mut features = Vec::with_capacity(n);
        let mut target = Vec::with_capacity(n);
        for i in 0..n {
            let v = i as f32;
            features.push(v); // single feature, arity 1
            target.push(v);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, 1, features, target).unwrap();
        let metrics = pearson_r2();
        let combos = vec![vec![0u32]];
        let observed = vec![score_signal(
            matrix.column(0),
            matrix.target(),
            &metrics,
            96,
            false,
        )];

        let params = SignificanceParams {
            permutation_tests: 200,
            num_repeats: 5,
            random_seed: 7,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let out = evaluate(&matrix, &combos, &observed, &metrics, &params);
        assert_eq!(out.len(), 1);
        // pearson p-value at/near the permutation floor
        assert!(out[0].pvalues[0] <= 0.02, "pearson p={}", out[0].pvalues[0]);
        // a perfect signal is highly stable across resamples
        assert!(out[0].stds[0] < 0.05, "pearson std={}", out[0].stds[0]);
        // stability mean recovers ~1.0
        assert!((out[0].means[0] - 1.0).abs() < 0.05);
    }

    #[test]
    fn pure_noise_has_high_pvalue() {
        // target uncorrelated with the feature -> observed ~0, permutations reach
        // it easily -> large p-value (not significant).
        let n = 96usize;
        let mut features = Vec::with_capacity(n);
        let mut target = Vec::with_capacity(n);
        for i in 0..n {
            features.push((i % 7) as f32);
            target.push(((i * 13 + 5) % 11) as f32);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, 1, features, target).unwrap();
        let metrics = pearson_r2();
        let combos = vec![vec![0u32]];
        let observed = vec![score_signal(
            matrix.column(0),
            matrix.target(),
            &metrics,
            96,
            false,
        )];

        let params = SignificanceParams {
            permutation_tests: 200,
            num_repeats: 5,
            random_seed: 11,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let out = evaluate(&matrix, &combos, &observed, &metrics, &params);
        assert!(
            out[0].pvalues[0] > 0.05,
            "noise pearson p should be non-significant, got {}",
            out[0].pvalues[0]
        );
    }

    #[test]
    fn zero_permutations_yields_nan_pvalues_but_still_stability() {
        let n = 32usize;
        let features: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let target: Vec<f32> = (0..n).map(|i| (2 * i) as f32).collect();
        let matrix = CpuMatrix::from_row_major(n as u64, 1, features, target).unwrap();
        let metrics = vec![MetricKernel::Pearson];
        let combos = vec![vec![0u32]];
        let observed = vec![score_signal(
            matrix.column(0),
            matrix.target(),
            &metrics,
            96,
            false,
        )];
        let params = SignificanceParams {
            permutation_tests: 0,
            num_repeats: 4,
            random_seed: 1,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let out = evaluate(&matrix, &combos, &observed, &metrics, &params);
        assert!(out[0].pvalues[0].is_nan());
        assert!(out[0].stds[0].is_finite());
    }

    #[test]
    fn static_compiled_family_matches_the_selected_family_path() {
        let n = 48usize;
        let cols = 3u32;
        let mut features = Vec::with_capacity(n * cols as usize);
        let mut target = Vec::with_capacity(n);
        for row in 0..n {
            features.extend_from_slice(&[
                row as f32,
                ((row * 7 + 3) % 19) as f32,
                ((row * 11 + 5) % 23) as f32,
            ]);
            target.push(((row * 13 + 1) % 29) as f32);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, cols, features, target).unwrap();
        let metrics = vec![MetricKernel::Pearson];
        let combos = (0..cols).map(|feature| vec![feature]).collect::<Vec<_>>();
        let observed = combos
            .iter()
            .map(|combo| {
                score_signal(
                    matrix.column(combo[0] as usize),
                    matrix.target(),
                    &metrics,
                    96,
                    false,
                )
            })
            .collect::<Vec<_>>();
        let plan = build_continuous_plan(ContinuousPlanRequest {
            precision: PrecisionProfile::Fp32,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: n as u64,
            n_features: cols,
            max_arity: 1,
            max_combinations_per_arity: u64::MAX,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec::default(),
        })
        .unwrap();
        let params = SignificanceParams {
            permutation_tests: 31,
            num_repeats: 3,
            random_seed: 19,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };

        assert_eq!(
            evaluate_with_null_family(&matrix, &combos, &observed, &plan, &metrics, &params)
                .unwrap(),
            evaluate(&matrix, &combos, &observed, &metrics, &params)
        );
    }

    fn uniform_stream(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| (splitmix64(&mut state) >> 11) as f32 / (1u64 << 53) as f32)
            .collect()
    }

    #[test]
    fn maxt_controls_false_positives_across_many_noise_candidates() {
        // 8 independent noise features vs an independent noise target. Family-wise
        // maxT must give even the best-looking candidate a non-tiny p-value, i.e.
        // searching many candidates must not manufacture a "signal".
        let n = 128usize;
        let cols = 8u32;
        let draws = uniform_stream(0x1234_5678, n * (cols as usize + 1));
        let mut features = Vec::with_capacity(n * cols as usize);
        let mut target = Vec::with_capacity(n);
        for row in 0..n {
            let base = row * (cols as usize + 1);
            for c in 0..cols as usize {
                features.push(draws[base + c]);
            }
            target.push(draws[base + cols as usize]);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, cols, features, target).unwrap();
        let metrics = vec![MetricKernel::Pearson];
        let combos: Vec<Vec<u32>> = (0..cols).map(|c| vec![c]).collect();
        let observed: Vec<Vec<f32>> = combos
            .iter()
            .map(|c| {
                score_signal(
                    matrix.column(c[0] as usize),
                    matrix.target(),
                    &metrics,
                    96,
                    false,
                )
            })
            .collect();
        let params = SignificanceParams {
            permutation_tests: 200,
            num_repeats: 3,
            random_seed: 3,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let out = evaluate(&matrix, &combos, &observed, &metrics, &params);
        let best_p = out
            .iter()
            .map(|c| c.pvalues[0])
            .fold(f32::INFINITY, f32::min);
        assert!(
            best_p > 0.05,
            "maxT should not flag pure noise, best p={best_p}"
        );
    }

    #[test]
    fn maxt_detects_a_real_signal_among_noise() {
        // Feature 0 drives the target; five others are noise. Family-wise maxT
        // must still call feature 0 significant.
        let n = 128usize;
        let cols = 6u32;
        let draws = uniform_stream(0x0000_BEEF, n * (cols as usize + 1));
        let mut features = Vec::with_capacity(n * cols as usize);
        let mut target = Vec::with_capacity(n);
        for row in 0..n {
            let base = row * (cols as usize + 1);
            let f0 = draws[base];
            for c in 0..cols as usize {
                features.push(draws[base + c]);
            }
            target.push(3.0 * f0 + 0.01 * draws[base + cols as usize]);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, cols, features, target).unwrap();
        let metrics = vec![MetricKernel::Pearson];
        let combos: Vec<Vec<u32>> = (0..cols).map(|c| vec![c]).collect();
        let observed: Vec<Vec<f32>> = combos
            .iter()
            .map(|c| {
                score_signal(
                    matrix.column(c[0] as usize),
                    matrix.target(),
                    &metrics,
                    96,
                    false,
                )
            })
            .collect();
        let params = SignificanceParams {
            permutation_tests: 200,
            num_repeats: 3,
            random_seed: 5,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let out = evaluate(&matrix, &combos, &observed, &metrics, &params);
        assert!(
            out[0].pvalues[0] <= 0.05,
            "real signal should survive family-wise correction, p={}",
            out[0].pvalues[0]
        );
    }

    #[test]
    fn hidden_null_family_candidates_change_selected_row_pvalue() {
        let n = 128usize;
        let cols = 8u32;
        let draws = uniform_stream(0xC0DE_CAFE, n * (cols as usize + 1));
        let mut features = Vec::with_capacity(n * cols as usize);
        let mut target = Vec::with_capacity(n);
        for row in 0..n {
            let base = row * (cols as usize + 1);
            features.extend_from_slice(&draws[base..base + cols as usize]);
            target.push(draws[base + cols as usize]);
        }
        let matrix = CpuMatrix::from_row_major(n as u64, cols, features, target).unwrap();
        let plan = build_continuous_plan(ContinuousPlanRequest {
            precision: PrecisionProfile::Fp32,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: n as u64,
            n_features: cols,
            max_arity: 2,
            max_combinations_per_arity: u64::MAX,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec::default(),
        })
        .unwrap();

        // Model a bounded report by selecting only the strongest observed row.
        // Every other unary/pairwise plan row remains hidden but must still
        // contribute to each permutation's family maximum.
        let family = NullFamily::Plan(plan.descriptor_batch_source().unwrap());
        let mut selected_combo = Vec::new();
        let mut selected_value = 0.0f32;
        let mut selected_strength = f32::NEG_INFINITY;
        let mut interaction_scratch = Vec::new();
        family.for_each_combo(|combo| {
            let value = if combo.len() == 1 {
                kernels::pearson(matrix.column(combo[0] as usize), matrix.target())
            } else {
                interaction_signal_into(&matrix, combo, &mut interaction_scratch);
                kernels::pearson(&interaction_scratch, matrix.target())
            };
            if value.abs() > selected_strength {
                selected_combo = combo.to_vec();
                selected_value = value;
                selected_strength = value.abs();
            }
        });

        let metrics = vec![MetricKernel::Pearson];
        let selected_combos = vec![selected_combo];
        let selected_observed = vec![vec![selected_value]];
        let params = SignificanceParams {
            permutation_tests: 255,
            num_repeats: 3,
            random_seed: 0x5151,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };

        let selected_only = evaluate(
            &matrix,
            &selected_combos,
            &selected_observed,
            &metrics,
            &params,
        );
        let full_family = evaluate_with_null_family(
            &matrix,
            &selected_combos,
            &selected_observed,
            &plan,
            &metrics,
            &params,
        )
        .unwrap();

        assert!(
            full_family[0].pvalues[0] > selected_only[0].pvalues[0],
            "hidden candidates must raise maxT p: selected-only={}, full-family={}",
            selected_only[0].pvalues[0],
            full_family[0].pvalues[0]
        );
        assert_eq!(full_family[0].means, selected_only[0].means);
        assert_eq!(full_family[0].stds, selected_only[0].stds);
    }

    #[test]
    fn fixed_mi_significance_uses_the_observed_adaptive_template() {
        let n = 1_152usize;
        let features = (0..n)
            .map(|index| index as f32 / (n - 1) as f32)
            .collect::<Vec<_>>();
        let target = features
            .iter()
            .map(|&value| if value > 0.55 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let matrix =
            CpuMatrix::from_row_major(n as u64, 1, features.clone(), target.clone()).unwrap();
        let metrics = vec![MetricKernel::MutualInfo];
        let combos = vec![vec![0u32]];
        let observed = vec![vec![kernels::mutual_info_fixed(&features, &target, 12)]];
        let params = |mi_bins| SignificanceParams {
            permutation_tests: 2,
            num_repeats: 2,
            random_seed: 17,
            mi_bins,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: true,
        };

        assert_eq!(
            evaluate(&matrix, &combos, &observed, &metrics, &params(96)),
            evaluate(&matrix, &combos, &observed, &metrics, &params(12))
        );
    }

    #[test]
    fn significance_mi_bins_follow_the_observed_backend_ceiling() {
        let params = |backend_kind| SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            random_seed: 1,
            mi_bins: 96,
            backend_kind,
            mi_approximate: true,
        };

        assert_eq!(
            significance_mi_bins(73_728, &params(GAFIME_BACKEND_CPU)),
            96
        );
        assert_eq!(
            significance_mi_bins(73_728, &params(GAFIME_BACKEND_METAL)),
            48
        );
    }

    #[test]
    fn gpu_observations_force_fixed_width_mi_for_the_cpu_fallback() {
        let params = |backend_kind, mi_approximate| SignificanceParams {
            permutation_tests: 1,
            num_repeats: 1,
            random_seed: 1,
            mi_bins: 96,
            backend_kind,
            mi_approximate,
        };

        assert!(!significance_uses_fixed_width_mi(&params(
            GAFIME_BACKEND_CPU,
            false
        )));
        assert!(significance_uses_fixed_width_mi(&params(
            GAFIME_BACKEND_CPU,
            true
        )));
        assert!(significance_uses_fixed_width_mi(&params(
            GAFIME_BACKEND_METAL,
            false
        )));
    }

    #[test]
    fn typed_gpu_observations_execute_the_same_fixed_mi_fallback_for_every_profile() {
        let rows = 1_152usize;
        let signal_f32 = (0..rows)
            .map(|index| {
                let unit = index as f32 / (rows - 1) as f32;
                (unit * 13.0).sin() + unit * 0.25
            })
            .collect::<Vec<_>>();
        let target_f32 = signal_f32
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                if index % 11 == 0 {
                    value * -0.5
                } else if value > 0.35 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let signal_f64 = signal_f32
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let target_f64 = target_f32
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let metrics = [MetricKernel::MutualInfo];
        let params = |mi_approximate| SignificanceParams {
            permutation_tests: 3,
            num_repeats: 3,
            random_seed: 0xC0DE_71A1,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CUDA,
            mi_approximate,
        };

        for profile in precision_profiles() {
            let (target, values) = match profile {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => (
                    CpuPrecisionSlice::F32(&target_f32),
                    CpuPrecisionValues::F32(signal_f32.clone()),
                ),
                PrecisionProfile::Fp64 => (
                    CpuPrecisionSlice::F64(&target_f64),
                    CpuPrecisionValues::F64(signal_f64.clone()),
                ),
            };
            let signals = [PrecisionSignificanceSignal {
                candidate_id: 91,
                values,
            }];
            let forced =
                evaluate_precision_signals(profile, target, &signals, &metrics, &params(false))
                    .unwrap();
            let explicit =
                evaluate_precision_signals(profile, target, &signals, &metrics, &params(true))
                    .unwrap();
            assert_eq!(forced, explicit, "profile={profile:?}");
            assert_eq!(forced[0].candidate_id, 91);
        }
    }

    #[test]
    fn metric_id_kernels_map_as_expected() {
        assert_eq!(
            MetricKernel::try_from(GAFIME_METRIC_PEARSON).unwrap(),
            MetricKernel::Pearson
        );
        assert_eq!(
            MetricKernel::try_from(GAFIME_METRIC_R2).unwrap(),
            MetricKernel::R2
        );
    }
}
