use std::{borrow::Cow, collections::HashSet};

use gafime_cpu::{
    kernels::MetricKernel,
    precision::{CpuPrecisionScalar, CpuPrecisionSlice, CpuPrecisionValues},
    result::PrecisionOwnedResultTable,
    significance::{self, ExpandedDecisionPathSearchSpec, SignificanceParams},
};
use gafime_orchestrator::{config::EngineConfig, plan::combos::legacy_unary_feature_order};
use gafime_types::{
    PrecisionProfile, GAFIME_BACKEND_CPU, GAFIME_BACKEND_CUDA, GAFIME_BACKEND_METAL,
    GAFIME_BACKEND_ROCM,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

use crate::artifact::{
    compile_continuous_input, execute_compiled_artifact, PyCompiledContinuousArtifact,
};
use crate::common::{
    combo_from_table, validate_shape, ContinuousReport, DecisionPathResultParams, NumericInput,
    NumericView, OwnedNumericInput, PyBoundaryError, ResultTableView, SignificanceEntry,
};
use crate::continuous::{
    analyze_continuous_input_once, analyze_generated_screen_once, bounded_ranked_indices,
    execute_device_decision_path_null_maxima, execute_generated_null_maxima,
    unary_strengths_from_table,
};
use crate::py_api::PyContinuousReport;
use crate::runtime::{get_u32, parse_engine_config};

#[cfg(feature = "local-cmake-experiment")]
pub(crate) mod local_cmake_experiment;

fn extract_generated_input(
    precision: PrecisionProfile,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<OwnedNumericInput> {
    match precision {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => OwnedNumericInput::from_f32(
            precision,
            features.extract::<Vec<f32>>()?,
            target.extract::<Vec<f32>>()?,
        )
        .map_err(PyErr::from),
        PrecisionProfile::Fp64 => OwnedNumericInput::from_f64(
            precision,
            features.extract::<Vec<f64>>()?,
            target.extract::<Vec<f64>>()?,
        )
        .map_err(PyErr::from),
    }
}

type DecisionPathDraw<'a> = NumericInput<Cow<'a, [f32]>, Cow<'a, [f64]>>;

impl OwnedNumericInput {
    // Unknown-length streams may leave surplus capacity. Keep only the
    // initialized values when X will survive successive target replacements.
    fn compact_for_retention(self) -> Self {
        match self {
            Self::F32 { features, target } => Self::F32 {
                features: features.into_boxed_slice().into_vec(),
                target: target.into_boxed_slice().into_vec(),
            },
            Self::F64 { features, target } => Self::F64 {
                features: features.into_boxed_slice().into_vec(),
                target: target.into_boxed_slice().into_vec(),
            },
        }
    }

    fn staged_view<'a>(
        &'a self,
        staged: Option<&'a CpuPrecisionValues>,
        mismatch: &'static str,
    ) -> Result<NumericView<'a>, PyBoundaryError> {
        match (self, staged) {
            (_, None) => Ok(self.view()),
            (Self::F32 { features, .. }, Some(CpuPrecisionValues::F32(target))) => {
                Ok(NumericView::F32 { features, target })
            }
            (Self::F64 { features, .. }, Some(CpuPrecisionValues::F64(target))) => {
                Ok(NumericView::F64 { features, target })
            }
            _ => Err(PyBoundaryError::InvalidInput(mismatch.into())),
        }
    }

    // Discovery reads both slices. Expansion consumes the draw's target via
    // Into<Vec<_>> and only needs the retained source features by reference.
    fn decision_path_draw(
        &self,
        target: CpuPrecisionValues,
        mismatch: &'static str,
    ) -> Result<DecisionPathDraw<'_>, PyBoundaryError> {
        match (self, target) {
            (Self::F32 { features, .. }, CpuPrecisionValues::F32(target)) => {
                Ok(DecisionPathDraw::F32 {
                    features: Cow::Borrowed(features.as_slice()),
                    target: Cow::Owned(target),
                })
            }
            (Self::F64 { features, .. }, CpuPrecisionValues::F64(target)) => {
                Ok(DecisionPathDraw::F64 {
                    features: Cow::Borrowed(features.as_slice()),
                    target: Cow::Owned(target),
                })
            }
            _ => Err(PyBoundaryError::InvalidInput(mismatch.into())),
        }
    }

    // A failed preparation leaves the retained target and its allocation intact.
    // Reseeding no longer clones (and thereby compacts) decision-path inputs.
    fn commit_staged_target(
        &mut self,
        staged: Option<CpuPrecisionValues>,
    ) -> Result<(), PyBoundaryError> {
        match (self, staged) {
            (_, None) => (),
            (Self::F32 { target, .. }, Some(CpuPrecisionValues::F32(next))) => {
                *target = next.into_boxed_slice().into_vec()
            }
            (Self::F64 { target, .. }, Some(CpuPrecisionValues::F64(next))) => {
                *target = next.into_boxed_slice().into_vec()
            }
            _ => {
                return Err(PyBoundaryError::InvalidInput(
                    "staged target storage changed before commit".into(),
                ))
            }
        }
        Ok(())
    }
}

impl<'a> NumericView<'a> {
    fn owned_copy(self) -> OwnedNumericInput {
        match self {
            Self::F32 { features, target } => OwnedNumericInput::F32 {
                features: features.to_vec(),
                target: target.to_vec(),
            },
            Self::F64 { features, target } => OwnedNumericInput::F64 {
                features: features.to_vec(),
                target: target.to_vec(),
            },
        }
    }

    pub(crate) fn slices(self) -> (CpuPrecisionSlice<'a>, CpuPrecisionSlice<'a>) {
        match self {
            Self::F32 { features, target } => (
                CpuPrecisionSlice::F32(features),
                CpuPrecisionSlice::F32(target),
            ),
            Self::F64 { features, target } => (
                CpuPrecisionSlice::F64(features),
                CpuPrecisionSlice::F64(target),
            ),
        }
    }
}

fn column_major_feature_selection_precision(
    input: NumericView<'_>,
    rows: usize,
    source_cols: usize,
    selected_features: &[u32],
) -> Result<CpuPrecisionValues, PyBoundaryError> {
    if selected_features
        .iter()
        .any(|&feature| feature as usize >= source_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "generated-family source feature is out of range".to_string(),
        ));
    }
    let capacity = rows.checked_mul(selected_features.len()).ok_or_else(|| {
        PyBoundaryError::InvalidInput(
            "generated-family source selection exceeds host address space".to_string(),
        )
    })?;
    match input {
        NumericView::F32 { features, .. } => {
            let mut selected = Vec::with_capacity(capacity);
            for &feature in selected_features {
                let feature = feature as usize;
                for row in 0..rows {
                    selected.push(features[row * source_cols + feature]);
                }
            }
            Ok(CpuPrecisionValues::F32(selected))
        }
        NumericView::F64 { features, .. } => {
            let mut selected = Vec::with_capacity(capacity);
            for &feature in selected_features {
                let feature = feature as usize;
                for row in 0..rows {
                    selected.push(features[row * source_cols + feature]);
                }
            }
            Ok(CpuPrecisionValues::F64(selected))
        }
    }
}

fn select_generated_source_features_precision(
    config: &EngineConfig,
    rows: u64,
    cols: u32,
    input: NumericView<'_>,
    top_k: u32,
) -> Result<Vec<u32>, PyBoundaryError> {
    screen_generated_sources(config, rows, cols, top_k, || Ok(input))
}

fn screen_generated_sources<'a>(
    config: &EngineConfig,
    rows: u64,
    cols: u32,
    top_k: u32,
    input: impl FnOnce() -> Result<NumericView<'a>, PyBoundaryError>,
) -> Result<Vec<u32>, PyBoundaryError> {
    let candidate_cols = config.effective_feature_candidate_count(cols);
    if candidate_cols == 0 || top_k == 0 {
        return Ok(Vec::new());
    }
    let unary_features = legacy_unary_feature_order(
        candidate_cols,
        config.budget.max_combinations_per_k,
        &config.effective_planning_seed_words(),
    );
    if unary_features.is_empty() {
        return Ok(Vec::new());
    }
    let screening = analyze_generated_screen_once(config, rows, cols, candidate_cols, input()?)?;
    let mut strengths =
        unary_strengths_from_table(&screening.table, &unary_features, &config.metric_ids)?;
    if config.backend_kind == GAFIME_BACKEND_CPU {
        strengths.sort_by_feature();
    }
    Ok(strengths.into_ranked_features(top_k))
}

#[cfg(any(test, feature = "local-cmake-experiment"))]
fn row_major_feature_prefix(
    features: &[f32],
    rows: usize,
    source_cols: usize,
    selected_cols: usize,
) -> Vec<f32> {
    let mut selected = Vec::with_capacity(rows.saturating_mul(selected_cols));
    for row in 0..rows {
        let start = row * source_cols;
        selected.extend_from_slice(&features[start..start + selected_cols]);
    }
    selected
}

#[cfg(test)]
fn column_major_feature_selection(
    features: &[f32],
    rows: usize,
    source_cols: usize,
    selected_features: &[u32],
) -> Result<Vec<f32>, PyBoundaryError> {
    if selected_features
        .iter()
        .any(|&feature| feature as usize >= source_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "generated-family source feature is out of range".to_string(),
        ));
    }
    let capacity = rows.checked_mul(selected_features.len()).ok_or_else(|| {
        PyBoundaryError::InvalidInput(
            "generated-family source selection exceeds host address space".to_string(),
        )
    })?;
    let mut selected = Vec::with_capacity(capacity);
    for &feature in selected_features {
        let feature = feature as usize;
        for row in 0..rows {
            selected.push(features[row * source_cols + feature]);
        }
    }
    Ok(selected)
}

#[cfg(any(test, feature = "local-cmake-experiment"))]
fn column_major_feature_prefix(
    features: &[f32],
    rows: usize,
    source_cols: usize,
    selected_cols: usize,
) -> Vec<f32> {
    let mut selected = Vec::with_capacity(rows.saturating_mul(selected_cols));
    for feature in 0..selected_cols {
        for row in 0..rows {
            selected.push(features[row * source_cols + feature]);
        }
    }
    selected
}

fn generated_feature_limit(
    configured_limit: u64,
    rows: usize,
    base_candidate_cols: usize,
) -> usize {
    let configured_limit = usize::try_from(configured_limit).unwrap_or(usize::MAX);
    let addressable_limit = (usize::MAX / rows).saturating_sub(base_candidate_cols);
    let column_limit = (u32::MAX as usize).saturating_sub(base_candidate_cols);
    configured_limit.min(addressable_limit).min(column_limit)
}

fn expanded_column_count(cols: usize) -> PyResult<u32> {
    u32::try_from(cols).map_err(|_| PyValueError::new_err("expanded feature count exceeds u32"))
}

fn append_unique_generated_names(
    names: &mut Vec<String>,
    generated_names: impl IntoIterator<Item = String>,
) {
    let mut used: HashSet<String> = names.iter().cloned().collect();
    for generated_name in generated_names {
        if used.insert(generated_name.clone()) {
            names.push(generated_name);
            continue;
        }
        for suffix in 1usize.. {
            let unique_name = format!("{generated_name}#generated{suffix}");
            if used.insert(unique_name.clone()) {
                names.push(unique_name);
                break;
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "profile-aware generated-family expansion keeps shape, selected sources, operations, and admission explicit"
)]
fn expand_time_series_precision(
    profile: PrecisionProfile,
    input: NumericView<'_>,
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    source_features: &[u32],
    lags: &[u32],
    windows: &[u32],
    velocity: bool,
    generated_limit: usize,
) -> Result<
    (
        OwnedNumericInput,
        usize,
        Vec<gafime_cpu::time_series::TimeSeriesFeature>,
    ),
    PyBoundaryError,
> {
    if base_candidate_cols > source_cols
        || source_features
            .iter()
            .any(|&feature| feature as usize >= base_candidate_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "time-series source feature is outside the candidate prefix".to_string(),
        ));
    }
    // Every selected source has the same eligible transforms. If any are
    // emitted, a later source cannot contribute to the capped prefix.
    let source_features = &source_features[..source_features.len().min(generated_limit)];
    let selected =
        column_major_feature_selection_precision(input, rows, source_cols, source_features)?;
    let selected_slice = match &selected {
        CpuPrecisionValues::F32(values) => CpuPrecisionSlice::F32(values),
        CpuPrecisionValues::F64(values) => CpuPrecisionSlice::F64(values),
    };
    let (generated, mut descriptors) =
        gafime_cpu::time_series::time_series_columns_precision_bounded(
            profile,
            selected_slice,
            rows,
            source_features.len(),
            lags,
            windows,
            velocity,
            generated_limit,
        )?;
    // Only the generated values and original rows enter the expanded matrix.
    drop(selected);
    for descriptor in &mut descriptors {
        descriptor.base_feature = source_features
            .get(descriptor.base_feature as usize)
            .copied()
            .ok_or_else(|| {
                PyBoundaryError::InvalidInput(
                    "time-series generation returned an out-of-range source feature".to_string(),
                )
            })?;
    }
    let generated_count = descriptors.len();
    let expanded_cols = base_candidate_cols
        .checked_add(generated_count)
        .ok_or_else(|| {
            PyBoundaryError::InvalidInput("time-series expanded column count overflows".to_string())
        })?;
    let capacity = rows.checked_mul(expanded_cols).ok_or_else(|| {
        PyBoundaryError::InvalidInput(
            "time-series expanded matrix exceeds host address space".to_string(),
        )
    })?;
    match (input, generated) {
        (NumericView::F32 { features, target }, CpuPrecisionValues::F32(generated)) => {
            let mut expanded = vec![0.0f32; capacity];
            for row in 0..rows {
                let source = row * source_cols;
                let destination = row * expanded_cols;
                expanded[destination..destination + base_candidate_cols]
                    .copy_from_slice(&features[source..source + base_candidate_cols]);
                for generated_index in 0..generated_count {
                    expanded[destination + base_candidate_cols + generated_index] =
                        generated[generated_index * rows + row];
                }
            }
            Ok((
                OwnedNumericInput::F32 {
                    features: expanded,
                    target: target.to_vec(),
                },
                expanded_cols,
                descriptors,
            ))
        }
        (NumericView::F64 { features, target }, CpuPrecisionValues::F64(generated)) => {
            let mut expanded = vec![0.0f64; capacity];
            for row in 0..rows {
                let source = row * source_cols;
                let destination = row * expanded_cols;
                expanded[destination..destination + base_candidate_cols]
                    .copy_from_slice(&features[source..source + base_candidate_cols]);
                for generated_index in 0..generated_count {
                    expanded[destination + base_candidate_cols + generated_index] =
                        generated[generated_index * rows + row];
                }
            }
            Ok((
                OwnedNumericInput::F64 {
                    features: expanded,
                    target: target.to_vec(),
                },
                expanded_cols,
                descriptors,
            ))
        }
        _ => Err(PyBoundaryError::InvalidInput(
            "time-series generated dtype does not match the requested precision profile"
                .to_string(),
        )),
    }
}

#[cfg(test)]
fn discover_decision_paths_bounded(
    features: &[f32],
    target: &[f32],
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    discovery_features: &[u32],
    params: &gafime_cpu::decision_path::DecisionPathParams,
) -> Result<Vec<gafime_cpu::decision_path::DecisionPath>, PyBoundaryError> {
    if base_candidate_cols > source_cols
        || discovery_features
            .iter()
            .any(|&feature| feature as usize >= base_candidate_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "decision-path source feature is outside the candidate prefix".to_string(),
        ));
    }
    if discovery_features.is_empty() || params.max_paths == 0 {
        return Ok(Vec::new());
    }
    let discovery_columns =
        column_major_feature_selection(features, rows, source_cols, discovery_features)?;
    let discovery_cols = discovery_features.len();
    let mut paths = gafime_cpu::decision_path::find_decision_paths(
        &discovery_columns,
        rows,
        discovery_cols,
        target,
        params,
    );
    for path in &mut paths {
        for node in &mut path.nodes {
            node.feature = discovery_features
                .get(node.feature as usize)
                .copied()
                .ok_or_else(|| {
                    PyBoundaryError::InvalidInput(
                        "decision-path discovery returned an out-of-range node".to_string(),
                    )
                })?;
        }
    }
    Ok(paths)
}

#[cfg(any(test, feature = "local-cmake-experiment"))]
fn materialize_decision_path_expansion(
    features: &[f32],
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    paths: &[gafime_cpu::decision_path::DecisionPath],
) -> Result<(Vec<f32>, usize), PyBoundaryError> {
    if base_candidate_cols > source_cols
        || paths
            .iter()
            .flat_map(|path| &path.nodes)
            .any(|node| node.feature as usize >= base_candidate_cols || !node.threshold.is_finite())
    {
        return Err(PyBoundaryError::InvalidInput(
            "decision-path source feature is outside the candidate prefix".to_string(),
        ));
    }
    let expanded_cols = base_candidate_cols
        .checked_add(paths.len())
        .ok_or_else(|| {
            PyBoundaryError::InvalidInput(
                "decision-path expanded column count overflows".to_string(),
            )
        })?;
    let base_features = row_major_feature_prefix(features, rows, source_cols, base_candidate_cols);
    if paths.is_empty() {
        return Ok((base_features, expanded_cols));
    }

    // Membership remains intentionally confined to the established fallback.
    // The compact CUDA score route consumes descriptors directly instead.
    let base_columns =
        column_major_feature_prefix(features, rows, source_cols, base_candidate_cols);
    let memberships = paths
        .iter()
        .map(|path| gafime_cpu::decision_path::path_membership(&base_columns, rows, &path.nodes))
        .collect::<Vec<_>>();
    let capacity = rows.checked_mul(expanded_cols).ok_or_else(|| {
        PyBoundaryError::InvalidInput(
            "decision-path expanded matrix exceeds host address space".to_string(),
        )
    })?;
    let mut expanded = vec![0.0f32; capacity];
    for row in 0..rows {
        let base_source = row * base_candidate_cols;
        let destination = row * expanded_cols;
        expanded[destination..destination + base_candidate_cols]
            .copy_from_slice(&base_features[base_source..base_source + base_candidate_cols]);
        for (path_index, membership) in memberships.iter().enumerate() {
            expanded[destination + base_candidate_cols + path_index] = membership[row];
        }
    }
    Ok((expanded, expanded_cols))
}

fn discover_decision_paths_precision(
    profile: PrecisionProfile,
    input: NumericView<'_>,
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    discovery_features: &[u32],
    params: &gafime_cpu::decision_path::DecisionPathParams,
) -> Result<Vec<gafime_cpu::decision_path::PrecisionDecisionPath>, PyBoundaryError> {
    if base_candidate_cols > source_cols
        || discovery_features
            .iter()
            .any(|&feature| feature as usize >= base_candidate_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "decision-path source feature is outside the candidate prefix".to_string(),
        ));
    }
    if discovery_features.is_empty() || params.max_paths == 0 {
        return Ok(Vec::new());
    }
    let selected =
        column_major_feature_selection_precision(input, rows, source_cols, discovery_features)?;
    let columns = match &selected {
        CpuPrecisionValues::F32(values) => CpuPrecisionSlice::F32(values),
        CpuPrecisionValues::F64(values) => CpuPrecisionSlice::F64(values),
    };
    let (_, target) = input.slices();
    let mut paths = gafime_cpu::decision_path::find_decision_paths_precision(
        profile,
        columns,
        rows,
        discovery_features.len(),
        target,
        params,
    )?;
    for path in &mut paths {
        for node in &mut path.nodes {
            node.feature = discovery_features
                .get(node.feature as usize)
                .copied()
                .ok_or_else(|| {
                    PyBoundaryError::InvalidInput(
                        "decision-path discovery returned an out-of-range node".to_string(),
                    )
                })?;
        }
    }
    Ok(paths)
}

// Eager callers move their target into the expansion. Rebuilds borrow X and
// copy only the target needed by the newly compiled artifact.
fn materialize_decision_path_expansion_precision<T32, T64>(
    profile: PrecisionProfile,
    input: NumericInput<T32, T64>,
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    paths: &[gafime_cpu::decision_path::PrecisionDecisionPath],
) -> Result<(OwnedNumericInput, usize), PyBoundaryError>
where
    T32: AsRef<[f32]> + Into<Vec<f32>>,
    T64: AsRef<[f64]> + Into<Vec<f64>>,
{
    if base_candidate_cols > source_cols
        || paths
            .iter()
            .flat_map(|path| &path.nodes)
            .any(|node| node.feature as usize >= base_candidate_cols)
    {
        return Err(PyBoundaryError::InvalidInput(
            "decision-path source feature is outside the candidate prefix".to_string(),
        ));
    }
    let expanded_cols = base_candidate_cols
        .checked_add(paths.len())
        .ok_or_else(|| {
            PyBoundaryError::InvalidInput(
                "decision-path expanded column count overflows".to_string(),
            )
        })?;
    let base_features = (0..base_candidate_cols)
        .map(|feature| feature as u32)
        .collect::<Vec<_>>();
    let base_columns =
        column_major_feature_selection_precision(input.view(), rows, source_cols, &base_features)?;
    let base_slice = match &base_columns {
        CpuPrecisionValues::F32(values) => CpuPrecisionSlice::F32(values),
        CpuPrecisionValues::F64(values) => CpuPrecisionSlice::F64(values),
    };
    let memberships = paths
        .iter()
        .map(|path| {
            gafime_cpu::decision_path::path_membership_precision(
                profile,
                base_slice,
                rows,
                &path.nodes,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let capacity = rows.checked_mul(expanded_cols).ok_or_else(|| {
        PyBoundaryError::InvalidInput(
            "decision-path expanded matrix exceeds host address space".to_string(),
        )
    })?;
    match input {
        NumericInput::F32 { features, target } => {
            let features = features.as_ref();
            let mut expanded = vec![0.0f32; capacity];
            for row in 0..rows {
                let source = row * source_cols;
                let destination = row * expanded_cols;
                expanded[destination..destination + base_candidate_cols]
                    .copy_from_slice(&features[source..source + base_candidate_cols]);
                for (path_index, membership) in memberships.iter().enumerate() {
                    let CpuPrecisionValues::F32(membership) = membership else {
                        return Err(PyBoundaryError::InvalidInput(
                            "f32 decision-path expansion received f64 membership".to_string(),
                        ));
                    };
                    expanded[destination + base_candidate_cols + path_index] = membership[row];
                }
            }
            Ok((
                OwnedNumericInput::F32 {
                    features: expanded,
                    target: target.into(),
                },
                expanded_cols,
            ))
        }
        NumericInput::F64 { features, target } => {
            let features = features.as_ref();
            let mut expanded = vec![0.0f64; capacity];
            for row in 0..rows {
                let source = row * source_cols;
                let destination = row * expanded_cols;
                expanded[destination..destination + base_candidate_cols]
                    .copy_from_slice(&features[source..source + base_candidate_cols]);
                for (path_index, membership) in memberships.iter().enumerate() {
                    let CpuPrecisionValues::F64(membership) = membership else {
                        return Err(PyBoundaryError::InvalidInput(
                            "fp64 decision-path expansion received f32 membership".to_string(),
                        ));
                    };
                    expanded[destination + base_candidate_cols + path_index] = membership[row];
                }
            }
            Ok((
                OwnedNumericInput::F64 {
                    features: expanded,
                    target: target.into(),
                },
                expanded_cols,
            ))
        }
    }
}

fn precision_path_label(
    feature_names: &[String],
    path: &gafime_cpu::decision_path::PrecisionDecisionPath,
) -> String {
    let parts = path
        .nodes
        .iter()
        .map(|node| {
            let name = feature_names
                .get(node.feature as usize)
                .map(String::as_str)
                .unwrap_or("f");
            let op = match node.sign {
                gafime_cpu::decision_path::SplitSign::Le => "<=",
                gafime_cpu::decision_path::SplitSign::Gt => ">",
            };
            let threshold = match node.threshold {
                CpuPrecisionScalar::F32(value) => f64::from(value),
                CpuPrecisionScalar::F64(value) => value,
            };
            format!("{name}{op}{threshold:.4}")
        })
        .collect::<Vec<_>>();
    format!("path[{}]", parts.join(" & "))
}

fn decision_path_extremeness_f32(value: f32, kernel: MetricKernel) -> f32 {
    if !value.is_finite() {
        return f32::NEG_INFINITY;
    }
    match kernel {
        MetricKernel::Pearson | MetricKernel::Spearman => value.abs(),
        MetricKernel::MutualInfo | MetricKernel::R2 => value,
    }
}

fn decision_path_extremeness_f64(value: f64, kernel: MetricKernel) -> f64 {
    if !value.is_finite() {
        return f64::NEG_INFINITY;
    }
    match kernel {
        MetricKernel::Pearson | MetricKernel::Spearman => value.abs(),
        MetricKernel::MutualInfo | MetricKernel::R2 => value,
    }
}

fn corrected_permutation_row(
    precision: PrecisionProfile,
    counts: Vec<u32>,
    permutations: u32,
) -> CpuPrecisionValues {
    match precision {
        PrecisionProfile::Fp32 => CpuPrecisionValues::F32(
            counts
                .into_iter()
                .map(|count| significance::permutation_pvalue_f32(count, permutations))
                .collect(),
        ),
        PrecisionProfile::Mixed | PrecisionProfile::Fp64 => CpuPrecisionValues::F64(
            counts
                .into_iter()
                .map(|count| significance::permutation_pvalue_f64(count, permutations))
                .collect(),
        ),
    }
}

fn update_decision_path_device_exceedances(
    counts: &mut [Vec<u32>],
    observed: &[CpuPrecisionValues],
    maxima: &CpuPrecisionValues,
    kernels: &[MetricKernel],
) -> Result<(), PyBoundaryError> {
    if counts.len() != observed.len() || counts.iter().any(|row| row.len() != kernels.len()) {
        return Err(PyBoundaryError::InvalidInput(
            "decision-path device exceedance table has the wrong shape".to_string(),
        ));
    }
    match maxima {
        CpuPrecisionValues::F32(maxima) if maxima.len() == kernels.len() => {
            for (counts, observed) in counts.iter_mut().zip(observed) {
                let CpuPrecisionValues::F32(observed) = observed else {
                    return Err(PyBoundaryError::InvalidInput(
                        "fp32 decision-path device maximum received an f64 oracle".to_string(),
                    ));
                };
                if observed.len() != kernels.len() {
                    return Err(PyBoundaryError::InvalidInput(
                        "fp32 decision-path observed metric width is invalid".to_string(),
                    ));
                }
                for (metric_index, &kernel) in kernels.iter().enumerate() {
                    if decision_path_extremeness_f32(maxima[metric_index], kernel)
                        >= decision_path_extremeness_f32(observed[metric_index], kernel)
                    {
                        counts[metric_index] += 1;
                    }
                }
            }
            Ok(())
        }
        CpuPrecisionValues::F64(maxima) if maxima.len() == kernels.len() => {
            for (counts, observed) in counts.iter_mut().zip(observed) {
                let CpuPrecisionValues::F64(observed) = observed else {
                    return Err(PyBoundaryError::InvalidInput(
                        "mixed/fp64 decision-path device maximum received an f32 oracle"
                            .to_string(),
                    ));
                };
                if observed.len() != kernels.len() {
                    return Err(PyBoundaryError::InvalidInput(
                        "mixed/fp64 decision-path observed metric width is invalid".to_string(),
                    ));
                }
                for (metric_index, &kernel) in kernels.iter().enumerate() {
                    if decision_path_extremeness_f64(maxima[metric_index], kernel)
                        >= decision_path_extremeness_f64(observed[metric_index], kernel)
                    {
                        counts[metric_index] += 1;
                    }
                }
            }
            Ok(())
        }
        CpuPrecisionValues::F32(_) | CpuPrecisionValues::F64(_) => {
            Err(PyBoundaryError::InvalidInput(
                "decision-path device maximum width does not match its metrics".to_string(),
            ))
        }
    }
}

/// Original typed decision-path inputs and structural discovery policy retained
/// by a compiled artifact. Target replacement rebuilds a fresh expanded matrix
/// and execution state, then swaps it atomically into the public artifact.
pub(crate) struct PrecisionDecisionPathCompiledState {
    input: OwnedNumericInput,
    selection_config: EngineConfig,
    source_cols: u32,
    base_candidate_cols: usize,
    base_names: Vec<String>,
    top_k_features: u32,
    params: gafime_cpu::decision_path::DecisionPathParams,
    current_discovery_features: Vec<u32>,
    current_paths: Vec<gafime_cpu::decision_path::PrecisionDecisionPath>,
}

pub(crate) struct PrecisionDecisionPathRebuild {
    pub(crate) artifact: PyCompiledContinuousArtifact,
    pub(crate) paths: Vec<gafime_cpu::decision_path::PrecisionDecisionPath>,
    pub(crate) feature_names: Vec<String>,
}

impl PrecisionDecisionPathCompiledState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        input: OwnedNumericInput,
        selection_config: EngineConfig,
        source_cols: u32,
        base_candidate_cols: usize,
        base_names: Vec<String>,
        top_k_features: u32,
        params: gafime_cpu::decision_path::DecisionPathParams,
        current_discovery_features: Vec<u32>,
        current_paths: Vec<gafime_cpu::decision_path::PrecisionDecisionPath>,
    ) -> Self {
        Self {
            input,
            selection_config,
            source_cols,
            base_candidate_cols,
            base_names,
            top_k_features,
            params,
            current_discovery_features,
            current_paths,
        }
    }

    pub(crate) fn base_candidate_cols(&self) -> usize {
        self.base_candidate_cols
    }

    pub(crate) fn execution_config(&self, current_config: &EngineConfig) -> EngineConfig {
        let mut config = current_config.clone();
        // Expanded decision-path significance is target-dependent and runs
        // through the family-specific rediscovery oracle below. The ordinary
        // continuous significance path would incorrectly freeze observed paths.
        config.permutation_tests = 0;
        config.num_repeats = 1;
        config
    }

    fn device_permutation_pvalues(
        &self,
        current_config: &EngineConfig,
        metric_ids: &[u32],
        kernels: &[MetricKernel],
        observed: &[CpuPrecisionValues],
    ) -> Result<Vec<CpuPrecisionValues>, PyBoundaryError> {
        let requested = &self.selection_config;
        if requested.permutation_tests == 0 {
            return Err(PyBoundaryError::InvalidInput(
                "decision-path device p-values require at least one permutation".to_string(),
            ));
        }
        if current_config.precision != requested.precision {
            return Err(PyBoundaryError::InvalidInput(
                "decision-path significance precision differs from the compiled artifact"
                    .to_string(),
            ));
        }
        if !matches!(
            current_config.backend_kind,
            GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM | GAFIME_BACKEND_METAL
        ) {
            return Err(PyBoundaryError::InvalidInput(
                "decision-path device p-values require an explicit GPU backend".to_string(),
            ));
        }
        if metric_ids.len() != kernels.len()
            || observed.iter().any(|values| match values {
                CpuPrecisionValues::F32(values) => {
                    requested.precision != PrecisionProfile::Fp32
                        || values.len() != metric_ids.len()
                }
                CpuPrecisionValues::F64(values) => {
                    requested.precision == PrecisionProfile::Fp32
                        || values.len() != metric_ids.len()
                }
            })
        {
            return Err(PyBoundaryError::InvalidInput(
                "decision-path device significance oracle does not match its precision lane"
                    .to_string(),
            ));
        }

        let (_, original_target) = self.input.view().slices();
        let rows = self.input.target_len();
        let mut counts = vec![vec![0u32; metric_ids.len()]; observed.len()];
        let mut null_config = current_config.clone();
        null_config.metric_ids = metric_ids.to_vec();
        null_config.budget.max_feature_candidate = -2;
        null_config.graph_requested = false;

        for permutation_index in 0..requested.permutation_tests {
            let target = significance::precision_permutation_target(
                requested.precision,
                original_target,
                current_config.random_seed,
                permutation_index,
            )?;
            let mismatch = "decision-path permutation target changed the resident dtype";
            // Keep the original prefix and device tie order during screening.
            // Its temporary matrix is released before the expansion pass,
            // which alone uses the -2 override in null_config.
            let discovery_features = screen_generated_sources(
                requested,
                rows as u64,
                self.source_cols,
                self.top_k_features,
                || self.input.staged_view(Some(&target), mismatch),
            )?;
            let permuted_input = self.input.decision_path_draw(target, mismatch)?;
            let paths = discover_decision_paths_precision(
                requested.precision,
                permuted_input.view(),
                rows,
                self.source_cols as usize,
                self.base_candidate_cols,
                &discovery_features,
                &self.params,
            )?;
            let (expanded, expanded_cols) = materialize_decision_path_expansion_precision(
                requested.precision,
                permuted_input,
                rows,
                self.source_cols as usize,
                self.base_candidate_cols,
                &paths,
            )?;
            let maxima = execute_device_decision_path_null_maxima(
                &null_config,
                rows as u64,
                u32::try_from(expanded_cols).map_err(|_| {
                    PyBoundaryError::InvalidInput(
                        "decision-path null-family feature count exceeds u32".to_string(),
                    )
                })?,
                expanded,
            )?;
            update_decision_path_device_exceedances(&mut counts, observed, &maxima, kernels)?;
        }

        Ok(counts
            .into_iter()
            .map(|row| {
                corrected_permutation_row(requested.precision, row, requested.permutation_tests)
            })
            .collect())
    }

    pub(crate) fn apply_significance(
        &self,
        current_config: &EngineConfig,
        report: &mut ContinuousReport,
    ) -> Result<(), PyBoundaryError> {
        let requested = &self.selection_config;
        if requested.permutation_tests == 0 && requested.num_repeats <= 1 {
            report.significance.clear();
            return Ok(());
        }
        if report.table.row_count() == 0 {
            report.significance.clear();
            return Ok(());
        }
        let order = bounded_ranked_indices(
            &report.table,
            &report.metric_ids,
            None,
            true,
            requested.significance_top_n.max(1) as usize,
        );
        let kernels = report
            .metric_ids
            .iter()
            .copied()
            .map(MetricKernel::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                PyBoundaryError::InvalidInput(
                    "unknown metric id for decision-path significance".to_string(),
                )
            })?;
        let mut combos = Vec::with_capacity(order.len());
        let mut observed = Vec::with_capacity(order.len());
        let mut candidate_ids = Vec::with_capacity(order.len());
        for &row in &order {
            combos.push(combo_from_table(&report.table, row).ok_or_else(|| {
                PyBoundaryError::InvalidInput(
                    "decision-path significance combo row is out of range".to_string(),
                )
            })?);
            candidate_ids.push(report.table.candidate_ids()[row]);
            let base = row * report.metric_ids.len();
            observed.push(match &report.table {
                PrecisionOwnedResultTable::Fp32(table) => CpuPrecisionValues::F32(
                    table.metric_values()[base..base + report.metric_ids.len()].to_vec(),
                ),
                PrecisionOwnedResultTable::F64 { table, .. } => CpuPrecisionValues::F64(
                    table.metric_values()[base..base + report.metric_ids.len()].to_vec(),
                ),
            });
        }
        let (source_features, target) = self.input.view().slices();
        let planning_seed_words = requested.effective_planning_seed_words();
        let search = ExpandedDecisionPathSearchSpec {
            base_candidate_cols: self.base_candidate_cols as u32,
            discovery_features: &self.current_discovery_features,
            discovery: self.params,
            max_arity: requested.budget.max_comb_size,
            max_combinations_per_arity: requested.budget.max_combinations_per_k,
            top_features_for_higher_arity: requested.budget.top_features_for_higher_k,
            planning_seed_words: &planning_seed_words,
        };
        let params = SignificanceParams {
            permutation_tests: requested.permutation_tests,
            num_repeats: requested.num_repeats,
            random_seed: current_config.random_seed,
            mi_bins: requested.mi_bins,
            backend_kind: current_config.backend_kind,
            mi_approximate: requested.mi_approximate,
        };
        let evaluated = if current_config.backend_kind == GAFIME_BACKEND_CPU {
            significance::evaluate_expanded_family_with_source_limit(
                requested.precision,
                source_features,
                self.input.target_len(),
                self.source_cols as usize,
                target,
                &self.current_paths,
                &combos,
                &observed,
                &candidate_ids,
                &kernels,
                &params,
                &search,
                Some(self.top_k_features),
            )?
        } else {
            if !matches!(
                current_config.backend_kind,
                GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM | GAFIME_BACKEND_METAL
            ) {
                return Err(PyBoundaryError::UnsupportedFeature(
                    "decision-path significance requires Core, CUDA, ROCm, or Metal".to_string(),
                ));
            }
            // Host work is limited to target permutation, path rediscovery,
            // membership materialization, and bootstrap statistics. Setting
            // permutations to zero is the fail-closed boundary that prevents
            // the CPU significance scorer from computing a GPU maxT maximum.
            let mut bootstrap_params = params;
            bootstrap_params.permutation_tests = 0;
            let mut evaluated = significance::evaluate_precision_expanded_decision_path_family(
                requested.precision,
                source_features,
                self.input.target_len(),
                self.source_cols as usize,
                target,
                &self.current_paths,
                &combos,
                &observed,
                &candidate_ids,
                &kernels,
                &bootstrap_params,
                &search,
            )?;
            if requested.permutation_tests > 0 {
                let pvalues = self.device_permutation_pvalues(
                    current_config,
                    &report.metric_ids,
                    &kernels,
                    &observed,
                )?;
                if pvalues.len() != evaluated.len() {
                    return Err(PyBoundaryError::InvalidInput(
                        "decision-path device p-values differ from the surfaced shortlist"
                            .to_string(),
                    ));
                }
                for (candidate, pvalues) in evaluated.iter_mut().zip(pvalues) {
                    candidate.pvalues = pvalues;
                }
            }
            evaluated
        };
        report.significance = order
            .into_iter()
            .zip(evaluated)
            .zip(candidate_ids)
            .map(|((row, significance), expected_candidate_id)| {
                if significance.candidate_id != expected_candidate_id {
                    return Err(PyBoundaryError::InvalidInput(
                        "decision-path significance candidate identity changed".to_string(),
                    ));
                }
                Ok(SignificanceEntry {
                    row,
                    pvalues: significance.pvalues,
                    means: significance.means,
                    stds: significance.stds,
                })
            })
            .collect::<Result<Vec<_>, PyBoundaryError>>()?;
        Ok(())
    }

    pub(crate) fn rebuild_target_f32(
        &mut self,
        current_config: &EngineConfig,
        target: Vec<f32>,
    ) -> Result<PrecisionDecisionPathRebuild, PyBoundaryError> {
        self.rebuild(current_config, Some(CpuPrecisionValues::F32(target)))
    }

    pub(crate) fn rebuild_target_f64(
        &mut self,
        current_config: &EngineConfig,
        target: Vec<f64>,
    ) -> Result<PrecisionDecisionPathRebuild, PyBoundaryError> {
        self.rebuild(current_config, Some(CpuPrecisionValues::F64(target)))
    }

    pub(crate) fn rebuild_current(
        &mut self,
        current_config: &EngineConfig,
    ) -> Result<PrecisionDecisionPathRebuild, PyBoundaryError> {
        self.rebuild(current_config, None)
    }

    fn rebuild(
        &mut self,
        current_config: &EngineConfig,
        replacement: Option<CpuPrecisionValues>,
    ) -> Result<PrecisionDecisionPathRebuild, PyBoundaryError> {
        let mismatch = match &self.input {
            OwnedNumericInput::F32 { .. } => {
                "fp32/mixed decision-path artifact requires an f32 target update"
            }
            OwnedNumericInput::F64 { .. } => {
                "fp64 decision-path artifact requires an f64 target update"
            }
        };
        let input = self.input.staged_view(replacement.as_ref(), mismatch)?;
        let mut selection_config = self.selection_config.clone();
        selection_config.random_seed = current_config.random_seed;
        selection_config.planning_seed_words = current_config.planning_seed_words.clone();
        selection_config.graph_requested = current_config.graph_requested;
        let rows = input.target_len() as u64;
        validate_shape(
            rows,
            self.source_cols,
            input.feature_len(),
            input.target_len(),
        )?;
        let source_features = if self.base_candidate_cols == 0 || self.params.max_paths == 0 {
            Vec::new()
        } else {
            select_generated_source_features_precision(
                &selection_config,
                rows,
                self.source_cols,
                input,
                self.top_k_features,
            )?
        };
        let paths = discover_decision_paths_precision(
            selection_config.precision,
            input,
            rows as usize,
            self.source_cols as usize,
            self.base_candidate_cols,
            &source_features,
            &self.params,
        )?;
        let (expanded, expanded_cols) = materialize_decision_path_expansion_precision(
            selection_config.precision,
            input,
            rows as usize,
            self.source_cols as usize,
            self.base_candidate_cols,
            &paths,
        )?;
        let mut execution_config = selection_config.clone();
        execution_config.budget.max_feature_candidate = -2;
        let artifact = compile_continuous_input(
            execution_config,
            rows,
            u32::try_from(expanded_cols).map_err(|_| {
                PyBoundaryError::InvalidInput(
                    "decision-path expanded feature count exceeds u32".to_string(),
                )
            })?,
            expanded,
        )?;
        let mut feature_names =
            self.base_names[..self.base_candidate_cols.min(self.base_names.len())].to_vec();
        append_unique_generated_names(
            &mut feature_names,
            paths
                .iter()
                .map(|path| precision_path_label(&self.base_names, path)),
        );
        self.input.commit_staged_target(replacement)?;
        self.selection_config = selection_config;
        self.current_discovery_features = source_features;
        self.current_paths.clone_from(&paths);
        Ok(PrecisionDecisionPathRebuild {
            artifact,
            paths,
            feature_names,
        })
    }
}

#[cfg(feature = "local-cmake-experiment")]
fn fp32_precision_paths_as_legacy(
    paths: &[gafime_cpu::decision_path::PrecisionDecisionPath],
) -> Result<Vec<gafime_cpu::decision_path::DecisionPath>, PyBoundaryError> {
    paths
        .iter()
        .map(|path| {
            let nodes = path
                .nodes
                .iter()
                .map(|node| {
                    let CpuPrecisionScalar::F32(threshold) = node.threshold else {
                        return Err(PyBoundaryError::InvalidInput(
                            "local RT experiment cannot consume an fp64 decision-path threshold"
                                .to_string(),
                        ));
                    };
                    Ok(gafime_cpu::decision_path::PathNode {
                        feature: node.feature,
                        threshold,
                        sign: node.sign,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let CpuPrecisionScalar::F32(gain) = path.gain else {
                return Err(PyBoundaryError::InvalidInput(
                    "local RT experiment cannot consume an fp64 decision-path score".to_string(),
                ));
            };
            Ok(gafime_cpu::decision_path::DecisionPath {
                nodes,
                gain,
                support: path.support,
                round: path.round,
            })
        })
        .collect()
}

#[cfg(test)]
fn expand_decision_path_bounded(
    features: &[f32],
    target: &[f32],
    rows: usize,
    source_cols: usize,
    base_candidate_cols: usize,
    discovery_features: &[u32],
    params: &gafime_cpu::decision_path::DecisionPathParams,
) -> Result<
    (
        Vec<f32>,
        usize,
        Vec<gafime_cpu::decision_path::DecisionPath>,
    ),
    PyBoundaryError,
> {
    let paths = discover_decision_paths_bounded(
        features,
        target,
        rows,
        source_cols,
        base_candidate_cols,
        discovery_features,
        params,
    )?;
    let (expanded, expanded_cols) = materialize_decision_path_expansion(
        features,
        rows,
        source_cols,
        base_candidate_cols,
        &paths,
    )?;
    Ok((expanded, expanded_cols, paths))
}

/// Original temporal inputs and selection policy. Source ranking is adaptive
/// even when top_k includes every source: generated-column and downstream
/// candidate caps can make the ranking order affect the executed family.
pub(crate) struct PrecisionTimeSeriesCompiledState {
    input: OwnedNumericInput,
    selection_config: EngineConfig,
    source_cols: u32,
    base_names: Vec<String>,
    lags: Vec<u32>,
    windows: Vec<u32>,
    velocity: bool,
}

struct TimeSeriesExpansion {
    config: EngineConfig,
    input: OwnedNumericInput,
    cols: u32,
    names: Vec<String>,
}

impl PrecisionTimeSeriesCompiledState {
    pub(crate) fn base_candidate_cols(&self) -> usize {
        self.selection_config
            .effective_feature_candidate_count(self.source_cols) as usize
    }

    pub(crate) fn execution_config(&self, current: &EngineConfig) -> EngineConfig {
        let mut config = current.clone();
        // Ordinary continuous bootstrap describes the observed, materialized
        // candidates. Its fixed-expansion permutation family is not valid here.
        config.permutation_tests = 0;
        config
    }

    fn prepare(
        &self,
        current: &EngineConfig,
        input: NumericView<'_>,
    ) -> Result<TimeSeriesExpansion, PyBoundaryError> {
        let rows = input.target_len();
        validate_shape(rows as u64, self.source_cols, input.feature_len(), rows)?;
        let mut config = self.selection_config.clone();
        config.random_seed = current.random_seed;
        config
            .planning_seed_words
            .clone_from(&current.planning_seed_words);
        config.graph_requested = current.graph_requested;
        let base_cols = self.base_candidate_cols();
        let limit =
            generated_feature_limit(config.budget.max_time_series_candidates, rows, base_cols);
        let sources = if base_cols == 0 || limit == 0 {
            Vec::new()
        } else {
            select_generated_source_features_precision(
                &config,
                rows as u64,
                self.source_cols,
                input,
                config.budget.top_k_features_for_time_series,
            )?
        };
        let (expanded, cols, descriptors) = if base_cols == 0 {
            (input.owned_copy(), self.source_cols as usize, Vec::new())
        } else {
            config.budget.max_feature_candidate = -2;
            expand_time_series_precision(
                config.precision,
                input,
                rows,
                self.source_cols as usize,
                base_cols,
                &sources,
                &self.lags,
                &self.windows,
                self.velocity,
                limit,
            )?
        };
        let mut names = if base_cols == 0 {
            self.base_names.clone()
        } else {
            self.base_names[..base_cols.min(self.base_names.len())].to_vec()
        };
        append_unique_generated_names(
            &mut names,
            descriptors.iter().map(|descriptor| {
                let base = self
                    .base_names
                    .get(descriptor.base_feature as usize)
                    .map(String::as_str)
                    .unwrap_or("feature");
                gafime_cpu::time_series::feature_label(base, descriptor.op)
            }),
        );
        Ok(TimeSeriesExpansion {
            config,
            input: expanded,
            cols: u32::try_from(cols).map_err(|_| {
                PyBoundaryError::InvalidInput(
                    "time-series expanded feature count exceeds u32".to_string(),
                )
            })?,
            names,
        })
    }

    pub(crate) fn rebuild_target(
        &mut self,
        current: &EngineConfig,
        target: CpuPrecisionValues,
    ) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
        self.rebuild(current, Some(target))
    }

    pub(crate) fn rebuild_current(
        &mut self,
        current: &EngineConfig,
    ) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
        self.rebuild(current, None)
    }

    fn rebuild(
        &mut self,
        current: &EngineConfig,
        replacement: Option<CpuPrecisionValues>,
    ) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
        let input = self.input.staged_view(
            replacement.as_ref(),
            "time-series target replacement changed the resident dtype",
        )?;
        let expanded = self.prepare(current, input)?;
        let mut artifact = compile_continuous_input(
            expanded.config,
            input.target_len() as u64,
            expanded.cols,
            expanded.input,
        )?;
        artifact.feature_names = expanded.names;
        artifact.generated_family = true;
        // Commit retained discovery inputs only after native preparation succeeds.
        // The caller's final artifact/state swap is infallible.
        self.input.commit_staged_target(replacement)?;
        self.selection_config.random_seed = current.random_seed;
        self.selection_config
            .planning_seed_words
            .clone_from(&current.planning_seed_words);
        self.selection_config.graph_requested = current.graph_requested;
        Ok(artifact)
    }

    pub(crate) fn apply_significance(
        &self,
        current: &EngineConfig,
        report: &mut ContinuousReport,
    ) -> Result<(), PyBoundaryError> {
        let permutations = self.selection_config.permutation_tests;
        if permutations == 0 || report.table.row_count() == 0 {
            return Ok(());
        }
        let order = bounded_ranked_indices(
            &report.table,
            &report.metric_ids,
            None,
            true,
            self.selection_config.significance_top_n.max(1) as usize,
        );
        let kernels = report
            .metric_ids
            .iter()
            .copied()
            .map(MetricKernel::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                PyBoundaryError::InvalidInput(
                    "unknown metric id for time-series significance".to_string(),
                )
            })?;
        let observed = order
            .iter()
            .map(|&row| {
                let base = row * report.metric_ids.len();
                match &report.table {
                    PrecisionOwnedResultTable::Fp32(table) => CpuPrecisionValues::F32(
                        table.metric_values()[base..base + report.metric_ids.len()].to_vec(),
                    ),
                    PrecisionOwnedResultTable::F64 { table, .. } => CpuPrecisionValues::F64(
                        table.metric_values()[base..base + report.metric_ids.len()].to_vec(),
                    ),
                }
            })
            .collect::<Vec<_>>();
        let mut counts = vec![vec![0_u32; kernels.len()]; observed.len()];
        let (_, target) = self.input.view().slices();
        let mut null_current = current.clone();
        null_current.graph_requested = false;
        for index in 0..permutations {
            let target = significance::precision_permutation_target(
                current.precision,
                target,
                current.random_seed,
                index,
            )?;
            let input = self.input.staged_view(
                Some(&target),
                "time-series permutation changed the resident dtype",
            )?;
            // Replay source screening, ordered expansion/truncation, and all
            // downstream candidate screening with this permutation's target.
            let expanded = self.prepare(&null_current, input)?;
            let rows = input.target_len() as u64;
            drop(target);
            let maxima = execute_generated_null_maxima(
                &expanded.config,
                rows,
                expanded.cols,
                expanded.input,
            )?;
            update_decision_path_device_exceedances(&mut counts, &observed, &maxima, &kernels)?;
        }
        if report.significance.is_empty() {
            report.significance = order
                .iter()
                .zip(&observed)
                .map(|(&row, values)| {
                    let stds = match values {
                        CpuPrecisionValues::F32(values) => {
                            CpuPrecisionValues::F32(vec![0.0; values.len()])
                        }
                        CpuPrecisionValues::F64(values) => {
                            CpuPrecisionValues::F64(vec![0.0; values.len()])
                        }
                    };
                    SignificanceEntry {
                        row,
                        pvalues: stds.clone(),
                        means: values.clone(),
                        stds,
                    }
                })
                .collect();
        }
        if report.significance.len() != order.len() {
            return Err(PyBoundaryError::InvalidInput(
                "time-series significance shortlist changed".to_string(),
            ));
        }
        for ((entry, row), counts) in report.significance.iter_mut().zip(order).zip(counts) {
            if entry.row != row {
                return Err(PyBoundaryError::InvalidInput(
                    "time-series significance candidate identity changed".to_string(),
                ));
            }
            entry.pvalues = corrected_permutation_row(current.precision, counts, permutations);
        }
        Ok(())
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the native temporal boundary"
)]
pub(crate) fn compile_time_series_input(
    config: EngineConfig,
    rows: u64,
    cols: u32,
    input: OwnedNumericInput,
    base_names: Vec<String>,
    lags: Vec<u32>,
    windows: Vec<u32>,
    velocity: bool,
) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
    validate_shape(rows, cols, input.feature_len(), input.target_len())?;
    let mut state = PrecisionTimeSeriesCompiledState {
        input: input.compact_for_retention(),
        selection_config: config.clone(),
        source_cols: cols,
        base_names,
        lags,
        windows,
        velocity,
    };
    let mut artifact = state.rebuild_current(&config)?;
    artifact.time_series_state = Some(state);
    Ok(artifact)
}

/// time_series family: expand the feature matrix with lag/delta/velocity/
/// acceleration and rolling mean/std/sum columns, then mine the expanded matrix
/// through the normal continuous path
/// (which dispatches to CPU or GPU per config). The expanded matrix stays
/// native; only the report + expanded feature names cross back. Returns
/// (report, all_feature_names = base ++ time-series).
#[pyfunction]
#[pyo3(signature = (config, features, target, rows, cols, base_names, lags, windows, velocity=true))]
#[allow(
    clippy::too_many_arguments,
    reason = "the Python time-series API exposes each user-configurable input explicitly"
)]
pub(crate) fn analyze_time_series(
    config: &Bound<'_, PyDict>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    rows: u64,
    cols: u32,
    base_names: Vec<String>,
    lags: Vec<u32>,
    windows: Vec<u32>,
    velocity: bool,
) -> PyResult<(PyContinuousReport, Vec<String>)> {
    let (mut artifact, names) = compile_time_series(
        config, features, target, rows, cols, base_names, lags, windows, velocity,
    )?;
    let report = execute_compiled_artifact(&mut artifact)
        .map(PyContinuousReport::from)
        .map_err(PyErr::from)?;
    Ok((report, names))
}

/// time_series compile path: expand native lag/delta/velocity/acceleration and
/// rolling mean/std/sum columns, then return a resident compiled continuous
/// artifact over the expanded matrix.
#[pyfunction]
#[pyo3(signature = (config, features, target, rows, cols, base_names, lags, windows, velocity=true))]
#[allow(
    clippy::too_many_arguments,
    reason = "the Python time-series compile API mirrors the analyze boundary"
)]
pub(crate) fn compile_time_series(
    config: &Bound<'_, PyDict>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    rows: u64,
    cols: u32,
    base_names: Vec<String>,
    lags: Vec<u32>,
    windows: Vec<u32>,
    velocity: bool,
) -> PyResult<(PyCompiledContinuousArtifact, Vec<String>)> {
    let parsed = parse_engine_config(config)?;
    let input = extract_generated_input(parsed.precision, features, target)?;
    let artifact = compile_time_series_input(
        parsed, rows, cols, input, base_names, lags, windows, velocity,
    )
    .map_err(PyErr::from)?;
    let names = artifact.feature_names.clone();
    Ok((artifact, names))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_source_screen_keeps_the_original_seeded_ids_diagnostics_and_core_ties() {
        // CPython Random(7) shuffles the six eligible IDs to [4, 0, 5, ...].
        // IDs 0 and 4 have equal absolute Pearson scores. Only ID 5 has a gap.
        let y = [1.0, -1.0, 1.0, -1.0];
        let x: Vec<_> = y
            .iter()
            .enumerate()
            .flat_map(|(row, &v)| {
                let gapped = if row == 0 { f64::NAN } else { row as f64 };
                [-v, 0.0, 0.0, 0.0, v, gapped, v]
            })
            .collect();
        let xf = x.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let yf = y.map(|v| v as f32);
        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let input = if precision == PrecisionProfile::Fp64 {
                NumericView::F64 {
                    features: &x,
                    target: &y,
                }
            } else {
                NumericView::F32 {
                    features: &xf,
                    target: &yf,
                }
            };
            let mut config = EngineConfig {
                precision,
                backend_kind: GAFIME_BACKEND_CPU,
                random_seed: 7,
                metric_ids: vec![gafime_types::GAFIME_METRIC_PEARSON],
                permutation_tests: 3,
                num_repeats: 2,
                graph_requested: true,
                ..Default::default()
            };
            config.budget.max_feature_candidate = 6;
            config.budget.max_comb_size = 2;
            config.budget.max_combinations_per_k = 3;
            let screen = analyze_generated_screen_once(&config, 4, 7, 6, input).unwrap();
            assert_eq!((screen.rows, screen.cols, screen.max_arity), (4, 7, 1));
            assert_eq!(screen.precision, precision);
            assert!(screen.significance.is_empty());
            assert!(!screen.graph_replayed);
            assert_eq!(
                select_generated_source_features_precision(&config, 4, 7, input, 3).unwrap(),
                [0, 4, 5]
            );

            config.budget.max_comb_size = 1;
            config.permutation_tests = 0;
            config.num_repeats = 1;
            config.graph_requested = false;
            let owned = analyze_continuous_input_once(config, 4, 7, input.owned_copy()).unwrap();
            assert_eq!(screen.len(), 3);
            assert_eq!(
                screen.interaction_diagnostics,
                owned.interaction_diagnostics
            );
            let diagnostics = screen.interaction_diagnostics.as_ref().unwrap();
            for (row, id) in [4, 0, 5].into_iter().enumerate() {
                assert_eq!(screen.combo(row).unwrap(), [id]);
                assert_eq!(screen.candidate_id(row), owned.candidate_id(row));
                assert_eq!(screen.metric_values(row), owned.metric_values(row));
                assert_eq!(diagnostics[row].source_nonfinite, id == 5);
                assert_eq!(diagnostics[row].overflow_row_count, 0);
            }
        }
    }

    #[test]
    fn empty_source_screens_do_not_request_buffers() {
        for (prefix, cap, top) in [(0, 3, 1), (3, 0, 1), (3, 3, 0)] {
            let mut config = EngineConfig::default();
            config.budget.max_feature_candidate = prefix;
            config.budget.max_combinations_per_k = cap;
            let selected = screen_generated_sources(&config, 4, 3, top, || {
                panic!("empty screen tried to acquire an input")
            })
            .unwrap();
            assert!(selected.is_empty());
        }
    }

    #[test]
    fn generated_permutation_rows_correct_the_full_u32_count_range_in_metric_order() {
        let counts = vec![u32::MAX - 1, 0, u32::MAX];
        let minimum = 1.0 / 4_294_967_296.0;
        assert_eq!(
            corrected_permutation_row(PrecisionProfile::Fp32, counts.clone(), u32::MAX),
            CpuPrecisionValues::F32(vec![1.0, minimum as f32, 1.0])
        );
        for precision in [PrecisionProfile::Mixed, PrecisionProfile::Fp64] {
            assert_eq!(
                corrected_permutation_row(precision, counts.clone(), u32::MAX),
                CpuPrecisionValues::F64(vec![1.0 - minimum, minimum, 1.0])
            );
        }
        assert_eq!(
            corrected_permutation_row(PrecisionProfile::Fp32, vec![0, 8_388_607], 16_777_217),
            CpuPrecisionValues::F32(vec![
                f32::from_bits(0x337f_fffe),
                f32::from_bits(0x3eff_fffe),
            ])
        );
    }

    #[test]
    fn generated_feature_names_are_unique_without_changing_clean_labels() {
        let mut names = vec![
            "signal".to_string(),
            "signal_lag1".to_string(),
            "signal_lag1#generated1".to_string(),
        ];

        append_unique_generated_names(
            &mut names,
            ["signal_lag1", "other_lag1", "signal_lag1"]
                .into_iter()
                .map(str::to_string),
        );

        assert_eq!(
            names,
            [
                "signal",
                "signal_lag1",
                "signal_lag1#generated1",
                "signal_lag1#generated2",
                "other_lag1",
                "signal_lag1#generated3",
            ]
        );
    }

    #[test]
    fn generated_retention_discards_unknown_length_stream_surplus() {
        macro_rules! check {
            ($variant:ident) => {{
                let mut features = Vec::with_capacity(64);
                features.extend_from_slice(&[1., -0., 3., 4.]);
                let mut target = Vec::with_capacity(32);
                target.extend_from_slice(&[5., 6.]);
                let mut input =
                    OwnedNumericInput::$variant { features, target }.compact_for_retention();
                let OwnedNumericInput::$variant { features, target } = &input else {
                    panic!("wrong storage lane");
                };
                assert_eq!((features.capacity(), target.capacity()), (4, 2));
                assert_eq!(features.as_slice(), [1., -0., 3., 4.]);
                assert!(features[1].is_sign_negative());
                assert_eq!(target.as_slice(), [5., 6.]);
                let mut next = Vec::with_capacity(32);
                next.extend_from_slice(&[7., 8.]);
                input
                    .commit_staged_target(Some(CpuPrecisionValues::$variant(next)))
                    .unwrap();
                let OwnedNumericInput::$variant { target, .. } = input else {
                    panic!("wrong replacement lane");
                };
                assert_eq!(target.capacity(), 2);
                assert_eq!(target, [7., 8.]);
            }};
        }
        check!(F32);
        check!(F64);
    }

    fn owners(input: NumericView<'_>) -> (*const (), *const ()) {
        match input {
            NumericView::F32 { features, target } => {
                (features.as_ptr().cast(), target.as_ptr().cast())
            }
            NumericView::F64 { features, target } => {
                (features.as_ptr().cast(), target.as_ptr().cast())
            }
        }
    }

    // The first feature matches the original target, the second the replacement.
    fn rebuild_fixture(
        precision: PrecisionProfile,
    ) -> (EngineConfig, OwnedNumericInput, CpuPrecisionValues) {
        let mut config = EngineConfig {
            precision,
            metric_ids: vec![gafime_types::GAFIME_METRIC_PEARSON],
            permutation_tests: 0,
            num_repeats: 1,
            random_seed: 201,
            ..Default::default()
        };
        config.budget.max_comb_size = 1;
        config.budget.max_time_series_candidates = 1;
        config.budget.top_k_features_for_time_series = 1;
        let (input, next) = if precision == PrecisionProfile::Fp64 {
            (
                OwnedNumericInput::F64 {
                    features: vec![1.0, 4.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0],
                    target: vec![1.0, 2.0, 3.0, 4.0],
                },
                CpuPrecisionValues::F64(vec![4.0, 8.0, 7.0, 6.0]),
            )
        } else {
            (
                OwnedNumericInput::F32 {
                    features: vec![1.0, 4.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0],
                    target: vec![1.0, 2.0, 3.0, 4.0],
                },
                CpuPrecisionValues::F32(vec![4.0, 8.0, 7.0, 6.0]),
            )
        };
        (config, input, next)
    }

    #[test]
    fn decision_path_draw_borrows_features_and_moves_target_into_expansion() {
        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let (_, input, next) = rebuild_fixture(precision);
            let original = owners(input.view());
            let mismatch = "wrong decision-path draw dtype";
            let staged = input.staged_view(Some(&next), mismatch).unwrap();
            let draw_owners = owners(staged);
            // Keep only the first of the two source columns in the expansion.
            let expected = materialize_decision_path_expansion_precision(
                precision,
                staged.owned_copy(),
                4,
                2,
                1,
                &[],
            )
            .unwrap();
            let draw = input.decision_path_draw(next, mismatch).unwrap();
            assert_eq!(owners(draw.view()), (original.0, draw_owners.1));
            let actual =
                materialize_decision_path_expansion_precision(precision, draw, 4, 2, 1, &[])
                    .unwrap();
            assert_eq!(owners(actual.0.view()).1, draw_owners.1);
            assert_eq!(actual, expected);

            let wrong = if precision == PrecisionProfile::Fp64 {
                CpuPrecisionValues::F32(vec![0.; 4])
            } else {
                CpuPrecisionValues::F64(vec![0.; 4])
            };
            assert!(matches!(
                input.decision_path_draw(wrong, mismatch),
                Err(PyBoundaryError::InvalidInput(message)) if message == mismatch
            ));
            assert_eq!(owners(input.view()), original);
        }
    }

    fn assert_rejected_expanded_plan<T>(result: Result<T, PyBoundaryError>) {
        assert!(matches!(
            result,
            Err(PyBoundaryError::Orchestrator(
                gafime_orchestrator::OrchestratorError::InvalidPlan(
                    "continuous plan requires non-zero max arity"
                )
            ))
        ));
    }

    #[test]
    fn decision_path_rebuilds_borrow_features_and_commit_only_after_preparation() {
        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let (mut config, input, next) = rebuild_fixture(precision);
            let original = owners(input.view());
            let expected = input.clone();
            let mut state = PrecisionDecisionPathCompiledState::new(
                input,
                config.clone(),
                2,
                2,
                vec!["a".into(), "b".into()],
                1,
                gafime_cpu::decision_path::DecisionPathParams {
                    max_depth: 1,
                    rounds: 1,
                    max_paths: 1,
                    max_bins: 4,
                    min_leaf: 1,
                    learning_rate: 1.0,
                },
                vec![],
                vec![],
            );
            config.random_seed = 202;
            let rebuilt = state.rebuild_current(&config).unwrap();
            assert_eq!(owners(state.input.view()), original);
            assert_eq!(state.current_discovery_features, [0]);
            assert!(!rebuilt.paths.is_empty());

            config.random_seed = 203;
            let wrong_dtype = if precision == PrecisionProfile::Fp64 {
                state.rebuild_target_f32(&config, vec![0.; 4])
            } else {
                state.rebuild_target_f64(&config, vec![0.; 4])
            };
            assert!(matches!(wrong_dtype, Err(PyBoundaryError::InvalidInput(_))));
            // Source screening forces arity one. Reject the later expanded plan.
            state.selection_config.budget.max_comb_size = 0;
            assert_rejected_expanded_plan(state.rebuild(&config, Some(next.clone())));
            assert_eq!(owners(state.input.view()), original);
            assert_eq!(state.input, expected);
            assert_eq!(state.selection_config.random_seed, 202);
            assert_eq!(state.current_discovery_features, [0]);
            assert_eq!(state.current_paths, rebuilt.paths);

            state.selection_config.budget.max_comb_size = 1;
            let y: *const () = match next {
                CpuPrecisionValues::F32(values) => {
                    let ptr = values.as_ptr().cast();
                    state.rebuild_target_f32(&config, values).unwrap();
                    ptr
                }
                CpuPrecisionValues::F64(values) => {
                    let ptr = values.as_ptr().cast();
                    state.rebuild_target_f64(&config, values).unwrap();
                    ptr
                }
            };
            assert_eq!(owners(state.input.view()), (original.0, y));
            assert_eq!(state.selection_config.random_seed, 203);
            assert_eq!(state.current_discovery_features, [1]);
        }
    }

    #[test]
    fn time_series_retains_acquired_buffers_through_reseed_and_rejected_update() {
        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let (mut config, input, next) = rebuild_fixture(precision);
            let invalid = if precision == PrecisionProfile::Fp64 {
                CpuPrecisionValues::F64(vec![0.0; 3])
            } else {
                CpuPrecisionValues::F32(vec![0.0; 3])
            };
            let original = owners(input.view());
            let expected = input.clone();
            let mut artifact = compile_time_series_input(
                config.clone(),
                4,
                2,
                input,
                vec!["a".into(), "b".into()],
                vec![1],
                vec![],
                false,
            )
            .unwrap();
            assert_eq!(artifact.feature_names, ["a", "b", "a_lag1"]);
            let state = artifact.time_series_state.as_mut().unwrap();
            assert_eq!(owners(state.input.view()), original);
            config.random_seed = 202;
            let reseeded = state.rebuild_current(&config).unwrap();
            assert_eq!(reseeded.feature_names, artifact.feature_names);
            assert_eq!(owners(state.input.view()), original);
            // Exercise failure after staging a same-width replacement with
            // the wrong row count. No input or planning state may advance.
            config.random_seed = 203;
            assert!(state.rebuild_target(&config, invalid).is_err());
            assert_eq!(state.selection_config.random_seed, 202);
            assert_eq!(owners(state.input.view()), original);
            assert_eq!(state.input, expected);

            let y: *const () = match &next {
                CpuPrecisionValues::F32(values) => values.as_ptr().cast(),
                CpuPrecisionValues::F64(values) => values.as_ptr().cast(),
            };
            let staged = state
                .input
                .staged_view(Some(&next), "unexpected dtype")
                .unwrap();
            assert_eq!(owners(staged), (original.0, y));
            // Draw preparation must see the staged target without installing it.
            let expanded = state.prepare(&config, staged).unwrap();
            assert_eq!(expanded.names, ["a", "b", "b_lag1"]);
            assert_eq!(owners(state.input.view()), original);
            assert_eq!(state.input, expected);

            state.selection_config.budget.max_comb_size = 0;
            config.planning_seed_words = vec![203, 5];
            assert_rejected_expanded_plan(state.rebuild_target(&config, next.clone()));
            assert_eq!(owners(state.input.view()), original);
            assert_eq!(state.input, expected);
            assert_eq!(state.selection_config.random_seed, 202);
            assert!(state.selection_config.planning_seed_words.is_empty());

            state.selection_config.budget.max_comb_size = 1;
            let rebuilt = state.rebuild_target(&config, next).unwrap();
            assert_eq!(rebuilt.feature_names, expanded.names);
            assert_eq!(owners(state.input.view()), (original.0, y));
            assert_eq!(state.selection_config.random_seed, 203);
            assert_eq!(state.selection_config.planning_seed_words, [203, 5]);
        }
    }

    #[test]
    fn time_series_expansion_honors_source_and_candidate_caps() {
        let features = vec![
            1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 4.0, 40.0, 400.0, 8.0, 80.0, 800.0,
        ];
        let input = OwnedNumericInput::F32 {
            features,
            target: vec![-0.0, 1.0, 2.0, 3.0],
        };
        let (expanded, cols, descriptors) = expand_time_series_precision(
            PrecisionProfile::Fp32,
            input.view(),
            4,
            3,
            3,
            &[0],
            &[1],
            &[],
            true,
            2,
        )
        .unwrap();
        let OwnedNumericInput::F32 {
            features: expanded,
            target,
        } = expanded
        else {
            panic!("fp32 time-series expansion must retain f32 storage")
        };

        let (_, original) = input.view().slices();
        let original = original.as_f32().unwrap();
        assert_ne!(target.as_ptr(), original.as_ptr());
        assert_eq!(target, original);
        assert_eq!(target[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(cols, 5);
        assert_eq!(descriptors.len(), 2);
        assert!(descriptors.iter().all(|item| item.base_feature == 0));
        assert!(expanded[3].is_nan() && expanded[4].is_nan());
        assert_eq!(&expanded[5..10], &[2.0, 20.0, 200.0, 1.0, 1.0]);

        let (_, uncapped_base_cols, none) = expand_time_series_precision(
            PrecisionProfile::Fp32,
            input.view(),
            4,
            3,
            3,
            &[0, 1, 2],
            &[1],
            &[2],
            true,
            0,
        )
        .unwrap();
        assert_eq!(uncapped_base_cols, 3);
        assert!(none.is_empty());
    }

    #[test]
    fn fp64_time_series_expansion_never_stages_through_fp32() {
        let base = 1.0f64;
        let adjacent = f64::from_bits(base.to_bits() + 1);
        assert_eq!(base as f32, adjacent as f32);
        let input = OwnedNumericInput::F64 {
            features: vec![base, adjacent, 2.0],
            target: vec![0.0, 1.0, 2.0],
        };
        let (expanded, cols, descriptors) = expand_time_series_precision(
            PrecisionProfile::Fp64,
            input.view(),
            3,
            1,
            1,
            &[0],
            &[1],
            &[],
            false,
            1,
        )
        .unwrap();
        let OwnedNumericInput::F64 { features, .. } = expanded else {
            panic!("fp64 time-series expansion must retain f64 storage")
        };

        assert_eq!(cols, 2);
        assert_eq!(descriptors.len(), 1);
        assert_eq!(features[2].to_bits(), adjacent.to_bits());
        assert_eq!(features[3].to_bits(), base.to_bits());
    }

    #[test]
    fn fp64_decision_path_membership_stays_in_f64_expansion() {
        let base = 1.0f64;
        let adjacent = f64::from_bits(base.to_bits() + 1);
        let path = gafime_cpu::decision_path::PrecisionDecisionPath {
            nodes: vec![gafime_cpu::decision_path::PrecisionPathNode {
                feature: 0,
                threshold: CpuPrecisionScalar::F64(base),
                sign: gafime_cpu::decision_path::SplitSign::Gt,
            }],
            gain: CpuPrecisionScalar::F64(1.0),
            support: 1,
            round: 0,
        };
        let input = OwnedNumericInput::F64 {
            features: vec![base, adjacent],
            target: vec![0.0, 1.0],
        };
        let (expanded, cols) = materialize_decision_path_expansion_precision(
            PrecisionProfile::Fp64,
            input,
            2,
            1,
            1,
            &[path],
        )
        .unwrap();
        let OwnedNumericInput::F64 { features, .. } = expanded else {
            panic!("fp64 decision-path expansion must retain f64 storage")
        };

        assert_eq!(cols, 2);
        assert_eq!(features, vec![base, 0.0, adjacent, 1.0]);
    }

    #[test]
    fn device_decision_path_exceedances_preserve_fp32_metric_semantics() {
        let kernels = [MetricKernel::Pearson, MetricKernel::R2];
        let observed = vec![
            CpuPrecisionValues::F32(vec![-0.75, 0.50]),
            CpuPrecisionValues::F32(vec![0.90, 0.20]),
        ];
        let mut counts = vec![vec![0; kernels.len()]; observed.len()];

        update_decision_path_device_exceedances(
            &mut counts,
            &observed,
            &CpuPrecisionValues::F32(vec![0.80, 0.30]),
            &kernels,
        )
        .unwrap();

        assert_eq!(counts, vec![vec![1, 0], vec![0, 1]]);
    }

    #[test]
    fn device_decision_path_exceedances_preserve_fp64_metric_semantics() {
        let kernels = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let observed = vec![CpuPrecisionValues::F64(vec![-0.75, 0.50])];
        let mut counts = vec![vec![0; kernels.len()]];

        update_decision_path_device_exceedances(
            &mut counts,
            &observed,
            &CpuPrecisionValues::F64(vec![0.80, 0.40]),
            &kernels,
        )
        .unwrap();

        assert_eq!(counts, vec![vec![1, 0]]);
    }

    #[test]
    fn decision_path_device_maxima_reject_core_before_building_state() {
        let error = execute_device_decision_path_null_maxima(
            &EngineConfig::default(),
            0,
            0,
            OwnedNumericInput::F32 {
                features: Vec::new(),
                target: Vec::new(),
            },
        )
        .unwrap_err();

        assert!(error
            .to_string()
            .contains("requires an explicit GPU backend"));
    }

    #[test]
    fn decision_path_expansion_honors_zero_and_feature_caps() {
        let features = vec![
            0.0, 100.0, 0.1, 90.0, 0.2, 80.0, 0.8, 70.0, 0.9, 60.0, 1.0, 50.0,
        ];
        let target = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut params = gafime_cpu::decision_path::DecisionPathParams {
            max_depth: 1,
            rounds: 1,
            max_paths: 0,
            max_bins: 0,
            min_leaf: 2,
            learning_rate: 1.0,
        };
        let (_, cols, paths) =
            expand_decision_path_bounded(&features, &target, 6, 2, 2, &[0], &params).unwrap();
        assert_eq!(cols, 2);
        assert!(paths.is_empty());

        params.max_paths = 1;
        let (_, cols, paths) =
            expand_decision_path_bounded(&features, &target, 6, 2, 2, &[0], &params).unwrap();
        assert_eq!(cols, 3);
        assert_eq!(paths.len(), 1);
        assert!(paths[0].nodes.iter().all(|node| node.feature == 0));
    }
}

/// decision_path family: discover depth-k GBDT conjunction paths (with residual
/// boosting) natively. CUDA can score the exactly equivalent complete unary
/// base-plus-path request through compact descriptors; all other shapes retain
/// the established membership expansion and continuous scoring path. Returns
/// (report, all_feature_names = base ++ path labels).
#[pyfunction]
#[pyo3(signature = (config, features, target, rows, cols, base_names, max_depth, rounds, max_paths, max_bins, min_leaf, learning_rate))]
#[allow(
    clippy::too_many_arguments,
    reason = "the Python decision-path API exposes each discovery parameter explicitly"
)]
pub(crate) fn analyze_decision_path(
    config: &Bound<'_, PyDict>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    rows: u64,
    cols: u32,
    base_names: Vec<String>,
    max_depth: u32,
    rounds: u32,
    max_paths: u32,
    max_bins: u32,
    min_leaf: u32,
    learning_rate: f64,
) -> PyResult<(PyContinuousReport, Vec<String>)> {
    let mut parsed = parse_engine_config(config)?;
    let input = extract_generated_input(parsed.precision, features, target)?;
    validate_shape(rows, cols, input.feature_len(), input.target_len()).map_err(PyErr::from)?;
    let retained_input = input.clone();
    let selection_config = parsed.clone();
    let params = gafime_cpu::decision_path::DecisionPathParams {
        max_depth,
        rounds,
        max_paths,
        max_bins,
        min_leaf,
        learning_rate,
    };
    let rows_usize = usize::try_from(rows)
        .map_err(|_| PyValueError::new_err("rows exceed host address space"))?;
    let cols_usize = cols as usize;
    let base_candidate_cols = parsed.effective_feature_candidate_count(cols) as usize;
    let top_k_features = get_u32(config, "decision_path_top_k_features", 50)?;
    let discovery_features = if base_candidate_cols == 0 || params.max_paths == 0 {
        Vec::new()
    } else {
        select_generated_source_features_precision(
            &parsed,
            rows,
            cols,
            input.view(),
            top_k_features,
        )
        .map_err(PyErr::from)?
    };
    let (paths, native_report) = if base_candidate_cols == 0 {
        (
            Vec::new(),
            analyze_continuous_input_once(parsed, rows, cols, input).map_err(PyErr::from)?,
        )
    } else {
        parsed.budget.max_feature_candidate = -2;
        let paths = discover_decision_paths_precision(
            parsed.precision,
            input.view(),
            rows_usize,
            cols_usize,
            base_candidate_cols,
            &discovery_features,
            &params,
        )
        .map_err(PyErr::from)?;
        let mut execution_config = parsed.clone();
        execution_config.permutation_tests = 0;
        execution_config.num_repeats = 1;
        #[cfg(feature = "local-cmake-experiment")]
        let local_report = if execution_config.precision == PrecisionProfile::Fp32 {
            let legacy_paths = fp32_precision_paths_as_legacy(&paths).map_err(PyErr::from)?;
            let OwnedNumericInput::F32 { features, target } = &input else {
                unreachable!("fp32 precision input was validated before local RT admission")
            };
            local_cmake_experiment::try_analyze(
                &execution_config,
                rows,
                cols_usize,
                base_candidate_cols,
                features,
                target,
                &legacy_paths,
            )
            .map_err(PyErr::from)?
        } else {
            None
        };
        #[cfg(not(feature = "local-cmake-experiment"))]
        let local_report: Option<ContinuousReport> = None;
        let native_report = match local_report {
            Some(report) => report,
            None => {
                let (expanded, expanded_cols) = materialize_decision_path_expansion_precision(
                    parsed.precision,
                    input,
                    rows_usize,
                    cols_usize,
                    base_candidate_cols,
                    &paths,
                )
                .map_err(PyErr::from)?;
                analyze_continuous_input_once(
                    execution_config,
                    rows,
                    expanded_column_count(expanded_cols)?,
                    expanded,
                )
                .map_err(PyErr::from)?
            }
        };
        (paths, native_report)
    };
    let mut native_report = native_report;
    if base_candidate_cols != 0 {
        let significance_state = PrecisionDecisionPathCompiledState::new(
            retained_input,
            selection_config.clone(),
            cols,
            base_candidate_cols,
            base_names.clone(),
            top_k_features,
            params,
            discovery_features,
            paths.clone(),
        );
        significance_state
            .apply_significance(&selection_config, &mut native_report)
            .map_err(PyErr::from)?;
    }
    let mut report = PyContinuousReport::from(native_report);
    report.decision_path_params = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            DecisionPathResultParams::from_precision_path(
                (base_candidate_cols + index) as u32,
                selection_config.precision,
                path,
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyErr::from)?;
    let mut names = if base_candidate_cols == 0 {
        base_names.clone()
    } else {
        base_names[..base_candidate_cols.min(base_names.len())].to_vec()
    };
    append_unique_generated_names(
        &mut names,
        paths
            .iter()
            .map(|path| precision_path_label(&base_names, path)),
    );
    Ok((report, names))
}

/// decision_path compile path: discover native GBDT conjunction paths, retain a
/// compact CUDA score artifact for the exact unary route, or otherwise return a
/// resident continuous artifact over the established expanded matrix.
#[pyfunction]
#[pyo3(signature = (config, features, target, rows, cols, base_names, max_depth, rounds, max_paths, max_bins, min_leaf, learning_rate))]
#[allow(
    clippy::too_many_arguments,
    reason = "the Python decision-path compile API mirrors the analyze boundary"
)]
pub(crate) fn compile_decision_path(
    config: &Bound<'_, PyDict>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    rows: u64,
    cols: u32,
    base_names: Vec<String>,
    max_depth: u32,
    rounds: u32,
    max_paths: u32,
    max_bins: u32,
    min_leaf: u32,
    learning_rate: f64,
) -> PyResult<(PyCompiledContinuousArtifact, Vec<String>)> {
    let parsed = parse_engine_config(config)?;
    let input = extract_generated_input(parsed.precision, features, target)?;
    validate_shape(rows, cols, input.feature_len(), input.target_len()).map_err(PyErr::from)?;
    let params = gafime_cpu::decision_path::DecisionPathParams {
        max_depth,
        rounds,
        max_paths,
        max_bins,
        min_leaf,
        learning_rate,
    };
    let top_k_features = get_u32(config, "decision_path_top_k_features", 50)?;
    compile_decision_path_input(
        parsed,
        rows,
        cols,
        input,
        base_names,
        params,
        top_k_features,
    )
}

/// Both sequence and Arrow acquisition enter the same discovery/retention path.
/// Keeping ownership below extraction avoids a second planner or a Python
/// serialization round trip for file-backed input.
pub(crate) fn compile_decision_path_input(
    mut parsed: EngineConfig,
    rows: u64,
    cols: u32,
    input: OwnedNumericInput,
    base_names: Vec<String>,
    params: gafime_cpu::decision_path::DecisionPathParams,
    top_k_features: u32,
) -> PyResult<(PyCompiledContinuousArtifact, Vec<String>)> {
    validate_shape(rows, cols, input.feature_len(), input.target_len()).map_err(PyErr::from)?;
    let retained_input = input.clone();
    let selection_config = parsed.clone();
    let rows_usize = usize::try_from(rows)
        .map_err(|_| PyValueError::new_err("rows exceed host address space"))?;
    let cols_usize = cols as usize;
    let base_candidate_cols = parsed.effective_feature_candidate_count(cols) as usize;
    let discovery_features = if base_candidate_cols == 0 || params.max_paths == 0 {
        Vec::new()
    } else {
        select_generated_source_features_precision(
            &parsed,
            rows,
            cols,
            input.view(),
            top_k_features,
        )
        .map_err(PyErr::from)?
    };
    let (mut artifact, paths) = if base_candidate_cols == 0 {
        (
            compile_continuous_input(parsed, rows, cols, input).map_err(PyErr::from)?,
            Vec::new(),
        )
    } else {
        parsed.budget.max_feature_candidate = -2;
        let paths = discover_decision_paths_precision(
            parsed.precision,
            input.view(),
            rows_usize,
            cols_usize,
            base_candidate_cols,
            &discovery_features,
            &params,
        )
        .map_err(PyErr::from)?;
        #[cfg(feature = "local-cmake-experiment")]
        let local_artifact = if parsed.precision == PrecisionProfile::Fp32 {
            let legacy_paths = fp32_precision_paths_as_legacy(&paths).map_err(PyErr::from)?;
            let OwnedNumericInput::F32 { features, target } = &input else {
                unreachable!("fp32 precision input was validated before local RT admission")
            };
            local_cmake_experiment::try_compile(
                &parsed,
                rows,
                cols_usize,
                base_candidate_cols,
                features,
                target,
                &legacy_paths,
            )
            .map_err(PyErr::from)?
        } else {
            None
        };
        #[cfg(not(feature = "local-cmake-experiment"))]
        let local_artifact: Option<PyCompiledContinuousArtifact> = None;
        if let Some(artifact) = local_artifact {
            (artifact, paths)
        } else {
            let (expanded, expanded_cols) = materialize_decision_path_expansion_precision(
                parsed.precision,
                input,
                rows_usize,
                cols_usize,
                base_candidate_cols,
                &paths,
            )
            .map_err(PyErr::from)?;
            (
                compile_continuous_input(
                    parsed,
                    rows,
                    expanded_column_count(expanded_cols)?,
                    expanded,
                )
                .map_err(PyErr::from)?,
                paths,
            )
        }
    };
    artifact.decision_path_params = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            DecisionPathResultParams::from_precision_path(
                (base_candidate_cols + index) as u32,
                selection_config.precision,
                path,
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyErr::from)?;
    let mut names = if base_candidate_cols == 0 {
        base_names.clone()
    } else {
        base_names[..base_candidate_cols.min(base_names.len())].to_vec()
    };
    append_unique_generated_names(
        &mut names,
        paths
            .iter()
            .map(|path| precision_path_label(&base_names, path)),
    );
    artifact.feature_names.clone_from(&names);
    artifact.generated_family = true;
    if base_candidate_cols != 0 {
        artifact.decision_path_state = Some(PrecisionDecisionPathCompiledState::new(
            retained_input,
            selection_config,
            cols,
            base_candidate_cols,
            base_names,
            top_k_features,
            params,
            discovery_features,
            paths.clone(),
        ));
    }
    artifact.target_updates_supported = true;
    Ok((artifact, names))
}
