use std::cell::RefCell;

use gafime_cpu::precision::{CpuPrecisionMatrix, CpuPrecisionValues};
use gafime_orchestrator::config::EngineConfig;
use gafime_types::PrecisionProfile;
use gafime_types::GAFIME_BACKEND_CPU;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyAny, PyBytes, PyTuple},
};

use crate::acquisition::PyAcquiredNumericInput;
use crate::common::{
    decode_f32_le, decode_f64_le, validate_shape, ContinuousReport, DecisionPathResultParams,
    OwnedNumericInput, PyBoundaryError,
};
use crate::continuous::{
    build_continuous_state, execute_continuous_state, prepare_screened_continuous_execution,
    CompiledContinuousBackend, ContinuousRunState,
};
#[cfg(feature = "local-cmake-experiment")]
use crate::generated::local_cmake_experiment::CompactDecisionPathState;
use crate::generated::{
    PrecisionDecisionPathCompiledState, PrecisionDecisionPathRebuild,
    PrecisionTimeSeriesCompiledState,
};
use crate::py_api::PyContinuousReport;
use crate::runtime::{
    backend_capability_name_for_kind, backend_device_for_kind, backend_is_gpu,
    backend_name_for_kind, execution_placement_for_kind, parse_python_integer_seed,
    RuntimeCacheCounters,
};

#[cfg(test)]
fn compile_continuous_cpu_rows(
    config: EngineConfig,
    rows: u64,
    cols: u32,
    features: Vec<f32>,
    target: Vec<f32>,
) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
    if config.backend_kind != GAFIME_BACKEND_CPU {
        return Err(PyBoundaryError::InvalidInput(
            "compile_continuous_cpu_rows requires a CPU backend config".to_string(),
        ));
    }
    compile_continuous_rows(config, rows, cols, features, target)
}

#[cfg(test)]
pub(crate) fn compile_continuous_rows(
    config: EngineConfig,
    rows: u64,
    cols: u32,
    features: Vec<f32>,
    target: Vec<f32>,
) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
    let input = OwnedNumericInput::from_f32(config.precision, features, target)?;
    compile_continuous_input(config, rows, cols, input)
}

pub(crate) fn compile_continuous_input(
    config: EngineConfig,
    rows: u64,
    cols: u32,
    input: OwnedNumericInput,
) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
    validate_shape(rows, cols, input.feature_len(), input.target_len())?;
    let state = build_continuous_state(&config, rows, cols, input)?;
    Ok(continuous_artifact(config, rows, cols, state))
}

pub(crate) fn compile_resident_discovery(
    config: EngineConfig,
    matrix: CpuPrecisionMatrix,
) -> Result<PyCompiledContinuousArtifact, PyBoundaryError> {
    if config.backend_kind != GAFIME_BACKEND_CPU || config.precision != matrix.profile() {
        return Err(PyBoundaryError::InvalidInput(
            "resident discovery backend or precision mismatch".into(),
        ));
    }
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let backend = CompiledContinuousBackend::Cpu { matrix };
    let state = crate::continuous::prepare_continuous_state(&config, rows, cols, backend, None)?;
    Ok(continuous_artifact(config, rows, cols, state))
}

fn continuous_artifact(
    config: EngineConfig,
    rows: u64,
    cols: u32,
    state: ContinuousRunState,
) -> PyCompiledContinuousArtifact {
    let max_arity = state.result_max_arity;
    PyCompiledContinuousArtifact {
        config: config.clone(),
        rows,
        cols,
        max_arity,
        metric_ids: config.metric_ids.clone(),
        significance_top_n: config.significance_top_n,
        state: Some(state),
        #[cfg(feature = "local-cmake-experiment")]
        local_cmake_experiment_state: None,
        runtime_cache_counters: RefCell::new(RuntimeCacheCounters::default()),
        decision_path_params: Vec::new(),
        decision_path_state: None,
        time_series_state: None,
        feature_names: Vec::new(),
        generated_family: false,
        target_updates_supported: true,
        closed: false,
    }
}

pub(crate) fn execute_compiled_artifact(
    artifact: &mut PyCompiledContinuousArtifact,
) -> Result<ContinuousReport, PyBoundaryError> {
    artifact.during_native_call(execute_compiled_inner)
}

fn execute_compiled_inner(
    artifact: &mut PyCompiledContinuousArtifact,
) -> Result<ContinuousReport, PyBoundaryError> {
    if artifact.closed {
        return Err(PyBoundaryError::InvalidInput(
            "compiled artifact is closed".to_string(),
        ));
    }
    let execution_config = if let Some(state) = artifact.time_series_state.as_ref() {
        state.execution_config(&artifact.config)
    } else {
        artifact.decision_path_state.as_ref().map_or_else(
            || artifact.config.clone(),
            |state| state.execution_config(&artifact.config),
        )
    };
    let result = (|| {
        #[cfg(feature = "local-cmake-experiment")]
        if let Some(report) = crate::generated::local_cmake_experiment::execute_compiled(artifact)?
        {
            return Ok(report);
        }
        let state = artifact.state.as_mut().ok_or_else(|| {
            PyBoundaryError::InvalidInput("compiled artifact is closed".to_string())
        })?;
        execute_continuous_state(
            &execution_config,
            artifact.rows,
            artifact.cols,
            &artifact.metric_ids,
            artifact.significance_top_n,
            state,
            &artifact.runtime_cache_counters,
        )
    })()
    .and_then(|mut report| {
        if let Some(state) = artifact.decision_path_state.as_ref() {
            state.apply_significance(&artifact.config, &mut report)?;
        }
        if let Some(state) = artifact.time_series_state.as_ref() {
            state.apply_significance(&artifact.config, &mut report)?;
        }
        Ok(report)
    });
    // A GPU failure may be reported after native resident state was mutated or
    // asynchronous work was queued. The payload cannot prove that its cached
    // descriptors and graph state rolled back, so retire the artifact instead
    // of allowing a later call to reuse potentially partial state.
    if result.is_err() && backend_is_gpu(artifact.backend_kind()) {
        artifact.state = None;
        #[cfg(feature = "local-cmake-experiment")]
        {
            artifact.local_cmake_experiment_state = None;
        }
        artifact.closed = true;
    }
    result
}

fn core_target_for_primary<T: Copy>(target: &mut Vec<T>, has_mirror: bool) -> Vec<T> {
    if has_mirror {
        target.clone()
    } else {
        std::mem::take(target)
    }
}

#[pyclass(name = "CompiledContinuousArtifact", unsendable)]
pub(crate) struct PyCompiledContinuousArtifact {
    pub(crate) config: EngineConfig,
    #[pyo3(get)]
    pub(crate) rows: u64,
    #[pyo3(get)]
    pub(crate) cols: u32,
    #[pyo3(get)]
    pub(crate) max_arity: u32,
    #[pyo3(get)]
    pub(crate) metric_ids: Vec<u32>,
    pub(crate) significance_top_n: u32,
    pub(crate) state: Option<ContinuousRunState>,
    #[cfg(feature = "local-cmake-experiment")]
    pub(crate) local_cmake_experiment_state: Option<CompactDecisionPathState>,
    pub(crate) runtime_cache_counters: RefCell<RuntimeCacheCounters>,
    pub(crate) decision_path_params: Vec<DecisionPathResultParams>,
    pub(crate) decision_path_state: Option<PrecisionDecisionPathCompiledState>,
    pub(crate) time_series_state: Option<PrecisionTimeSeriesCompiledState>,
    pub(crate) feature_names: Vec<String>,
    pub(crate) generated_family: bool,
    pub(crate) target_updates_supported: bool,
    pub(crate) closed: bool,
}

impl PyCompiledContinuousArtifact {
    fn backend_kind(&self) -> u32 {
        self.config.backend_kind
    }

    fn uses_fp64_mi_accumulation(&self) -> bool {
        self.config.precision != PrecisionProfile::Fp32
    }

    // PyO3 can catch a Rust panic and return control to the same owner. A
    // draw may still own the resident target or a rebuild may have taken the
    // generated state. No part of that interrupted transaction is reusable.
    // Normal returns, including explicit errors, keep the operation's own
    // rollback policy (e.g. an invalid target length leaves a usable plan).
    fn during_native_call<T>(&mut self, call: impl FnOnce(&mut Self) -> T) -> T {
        struct InFlight<'a> {
            artifact: &'a mut PyCompiledContinuousArtifact,
            returned: bool,
        }
        impl Drop for InFlight<'_> {
            fn drop(&mut self) {
                if !self.returned {
                    self.artifact.close();
                }
            }
        }

        let mut active = InFlight {
            artifact: self,
            returned: false,
        };
        let output = call(active.artifact);
        active.returned = true;
        output
    }

    fn reseed_plans(&mut self, config: EngineConfig) -> PyResult<()> {
        if let Some(mut decision_state) = self.decision_path_state.take() {
            let rebuild = decision_state.rebuild_current(&config);
            return match rebuild {
                Ok(rebuild) => self
                    .apply_decision_path_rebuild(rebuild, decision_state)
                    .map_err(PyErr::from),
                Err(error) => {
                    self.decision_path_state = Some(decision_state);
                    Err(PyErr::from(error))
                }
            };
        }
        if let Some(mut temporal_state) = self.time_series_state.take() {
            return match temporal_state.rebuild_current(&config) {
                Ok(rebuilt) => {
                    *self = rebuilt;
                    self.time_series_state = Some(temporal_state);
                    Ok(())
                }
                Err(error) => {
                    self.time_series_state = Some(temporal_state);
                    Err(PyErr::from(error))
                }
            };
        }
        #[cfg(feature = "local-cmake-experiment")]
        if self.local_cmake_experiment_state.is_some() {
            // The compact route is admitted only for the complete unary plan,
            // so reseeding cannot alter its candidate order or score rows.
            self.config = config;
            return Ok(());
        }
        let run_result = match self.state.as_ref() {
            Some(state) => {
                prepare_screened_continuous_execution(&config, self.rows, self.cols, &state.backend)
            }
            None => return Err(PyValueError::new_err("compiled artifact is closed")),
        };
        let run = match run_result {
            Ok(run) => run,
            Err(error) => {
                if backend_is_gpu(self.backend_kind()) {
                    self.state = None;
                    self.closed = true;
                }
                return Err(PyErr::from(error));
            }
        };
        self.max_arity = run.result_max_arity;
        self.config = config;
        let Some(state) = self.state.as_mut() else {
            return Err(PyValueError::new_err("compiled artifact is closed"));
        };
        state.replace_plans(run);
        Ok(())
    }

    fn replace_target(&mut self, target: PrecisionTarget) -> PyResult<()> {
        self.during_native_call(|artifact| artifact.replace_target_inner(target))
    }

    fn replace_target_inner(&mut self, mut target: PrecisionTarget) -> PyResult<()> {
        if self.closed {
            return Err(PyValueError::new_err("compiled artifact is closed"));
        }
        if !self.target_updates_supported {
            return Err(PyValueError::new_err(
                "update_target is unsupported for compiled target-derived decision-path features; recompile with the new target",
            ));
        }
        if target.len() as u64 != self.rows {
            return Err(PyValueError::new_err(
                "target length must match the compiled matrix rows",
            ));
        }
        if self.decision_path_state.is_some() {
            return self.rebuild_decision_path_target(target);
        }
        if self.time_series_state.is_some() {
            return self.rebuild_time_series_target(target);
        }
        let backend_kind = self.backend_kind();
        let update_result = {
            let Some(state) = self.state.as_mut() else {
                return Err(PyValueError::new_err("compiled artifact is closed"));
            };
            // Core can adopt the acquired target directly when no second
            // resident matrix needs an owned copy of the same values.
            let has_mirror = state.host_significance.is_some();
            match (&mut state.backend, &mut target) {
                (CompiledContinuousBackend::Cpu { matrix }, PrecisionTarget::F32(target)) => matrix
                    .replace_target_f32(core_target_for_primary(target, has_mirror))
                    .map_err(PyBoundaryError::from),
                (CompiledContinuousBackend::Cpu { matrix }, PrecisionTarget::F64(target)) => matrix
                    .replace_target_f64(core_target_for_primary(target, has_mirror))
                    .map_err(PyBoundaryError::from),
                (
                    CompiledContinuousBackend::Cuda { matrix, .. }
                    | CompiledContinuousBackend::Rocm { matrix, .. }
                    | CompiledContinuousBackend::Metal { matrix, .. },
                    PrecisionTarget::F32(target),
                ) => matrix
                    .update_target_f32_v2(target)
                    .map_err(PyBoundaryError::from),
                (
                    CompiledContinuousBackend::Cuda { matrix, .. }
                    | CompiledContinuousBackend::Rocm { matrix, .. }
                    | CompiledContinuousBackend::Metal { matrix, .. },
                    PrecisionTarget::F64(target),
                ) => matrix
                    .update_target_f64_v2(target)
                    .map_err(PyBoundaryError::from),
            }
        };
        if let Err(error) = update_result {
            // Native target replacement has no rollback contract. A failed GPU
            // update therefore poisons the resident artifact for future reuse.
            if backend_is_gpu(backend_kind) {
                self.state = None;
                self.closed = true;
            }
            return Err(PyErr::from(error));
        }
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("compiled artifact is closed"))?;
        if let Some(host) = &mut state.host_significance {
            let replacement = match target {
                PrecisionTarget::F32(target) => CpuPrecisionValues::F32(target),
                PrecisionTarget::F64(target) => CpuPrecisionValues::F64(target),
            };
            if let Err(error) = host.replace_target(replacement) {
                // The primary matrix has committed. Never reuse a stale host
                // target for permutations or a stale bootstrap matrix.
                self.state = None;
                self.closed = true;
                return Err(PyErr::from(error));
            }
        }
        let run = match prepare_screened_continuous_execution(
            &self.config,
            self.rows,
            self.cols,
            &state.backend,
        ) {
            Ok(value) => value,
            Err(error) => {
                // The target changed before plan preparation. Closing prevents
                // the new target from being paired with the artifact's old plans.
                self.state = None;
                self.closed = true;
                return Err(PyErr::from(error));
            }
        };
        self.max_arity = run.result_max_arity;
        state.replace_plans(run);
        Ok(())
    }

    fn rebuild_time_series_target(&mut self, target: PrecisionTarget) -> PyResult<()> {
        let mut temporal_state = self
            .time_series_state
            .take()
            .ok_or_else(|| PyValueError::new_err("time-series rebuild state is missing"))?;
        let target = match target {
            PrecisionTarget::F32(values) => CpuPrecisionValues::F32(values),
            PrecisionTarget::F64(values) => CpuPrecisionValues::F64(values),
        };
        match temporal_state.rebuild_target(&self.config, target) {
            Ok(rebuilt) => {
                *self = rebuilt;
                self.time_series_state = Some(temporal_state);
                Ok(())
            }
            Err(error) => {
                // Preparation used new, privately owned native state. Neither
                // original discovery inputs nor the old artifact was changed.
                self.time_series_state = Some(temporal_state);
                Err(PyErr::from(error))
            }
        }
    }

    fn rebuild_decision_path_target(&mut self, target: PrecisionTarget) -> PyResult<()> {
        let mut decision_state = self
            .decision_path_state
            .take()
            .ok_or_else(|| PyValueError::new_err("decision-path rebuild state is missing"))?;
        let current_config = self.config.clone();
        let rebuild = match target {
            PrecisionTarget::F32(target) => {
                decision_state.rebuild_target_f32(&current_config, target)
            }
            PrecisionTarget::F64(target) => {
                decision_state.rebuild_target_f64(&current_config, target)
            }
        };
        match rebuild {
            Ok(rebuild) => self
                .apply_decision_path_rebuild(rebuild, decision_state)
                .map_err(PyErr::from),
            Err(error) => {
                self.decision_path_state = Some(decision_state);
                Err(PyErr::from(error))
            }
        }
    }

    fn apply_decision_path_rebuild(
        &mut self,
        mut rebuild: PrecisionDecisionPathRebuild,
        decision_state: PrecisionDecisionPathCompiledState,
    ) -> Result<(), PyBoundaryError> {
        let rebuilt = &mut rebuild.artifact;
        let decision_path_params = rebuild
            .paths
            .iter()
            .enumerate()
            .map(|(index, path)| {
                DecisionPathResultParams::from_precision_path(
                    (decision_state.base_candidate_cols() + index) as u32,
                    rebuilt.config.precision,
                    path,
                )
            })
            .collect::<Result<Vec<_>, _>>();
        let decision_path_params = match decision_path_params {
            Ok(params) => params,
            Err(error) => {
                // Discovery already committed its new inputs before this
                // conversion. Restoring it beside old executable state would
                // split artifact identity; losing it would silently disable
                // rediscovery. Retire on this internal invariant failure.
                self.close();
                return Err(error);
            }
        };
        self.config = rebuilt.config.clone();
        self.rows = rebuilt.rows;
        self.cols = rebuilt.cols;
        self.max_arity = rebuilt.max_arity;
        self.metric_ids.clone_from(&rebuilt.metric_ids);
        self.significance_top_n = rebuilt.significance_top_n;
        self.state = rebuilt.state.take();
        #[cfg(feature = "local-cmake-experiment")]
        {
            self.local_cmake_experiment_state = rebuilt.local_cmake_experiment_state.take();
        }
        self.decision_path_params = decision_path_params;
        self.feature_names = rebuild.feature_names;
        self.decision_path_state = Some(decision_state);
        self.target_updates_supported = true;
        self.closed = false;
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum PrecisionTarget {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl PrecisionTarget {
    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    fn extract(precision: PrecisionProfile, target: &Bound<'_, PyAny>) -> PyResult<Self> {
        match precision {
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                Ok(Self::F32(target.extract::<Vec<f32>>()?))
            }
            PrecisionProfile::Fp64 => Ok(Self::F64(target.extract::<Vec<f64>>()?)),
        }
    }

    fn decode(precision: PrecisionProfile, bytes: &[u8]) -> PyResult<Self> {
        match precision {
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                Ok(Self::F32(decode_f32_le(bytes, "target")?))
            }
            PrecisionProfile::Fp64 => Ok(Self::F64(decode_f64_le(bytes, "target")?)),
        }
    }
}

#[pymethods]
impl PyCompiledContinuousArtifact {
    #[getter]
    fn backend_name(&self) -> &'static str {
        backend_name_for_kind(self.backend_kind())
    }

    #[cfg(all(feature = "local-cuda-recipe-dlpack", target_os = "linux"))]
    fn _apply_local_cuda_recipe_dlpack(
        &mut self,
        descriptor: &Bound<'_, PyTuple>,
        centers: &Bound<'_, PyTuple>,
    ) -> PyResult<crate::cuda_recipe_dlpack::PyCudaRecipeDLPack> {
        crate::resident_recipe::cuda_dlpack(self, descriptor, centers)
    }

    #[getter]
    fn device(&self) -> &'static str {
        backend_device_for_kind(self.backend_kind())
    }

    #[getter]
    fn is_gpu(&self) -> bool {
        backend_is_gpu(self.backend_kind())
    }

    #[getter]
    fn selected_backend(&self) -> &'static str {
        backend_capability_name_for_kind(self.backend_kind())
    }

    #[getter]
    fn execution_placement(&self) -> &'static str {
        execution_placement_for_kind(self.backend_kind())
    }

    #[getter]
    fn precision(&self) -> &'static str {
        precision_name(self.config.precision)
    }

    fn _apply_fitted_resident_recipe<'py>(
        &mut self,
        py: Python<'py>,
        descriptor: &Bound<'_, PyTuple>,
        centers: &Bound<'_, PyTuple>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        crate::resident_recipe::apply(self, py, descriptor, centers)
    }

    fn _score_fitted_resident_recipe_pearson(
        &mut self,
        py: Python<'_>,
        descriptor: &Bound<'_, PyTuple>,
        centers: &Bound<'_, PyTuple>,
    ) -> PyResult<f64> {
        crate::resident_recipe::pearson(self, py, descriptor, centers)
    }

    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.feature_names.clone()
    }

    #[getter]
    fn generated_feature_start(&self) -> Option<usize> {
        self.decision_path_state
            .as_ref()
            .map(PrecisionDecisionPathCompiledState::base_candidate_cols)
            .or_else(|| {
                self.time_series_state
                    .as_ref()
                    .map(PrecisionTimeSeriesCompiledState::base_candidate_cols)
                    .filter(|&start| start != 0 && self.feature_names.len() > start)
            })
    }

    #[getter]
    fn storage_dtype(&self) -> &'static str {
        if self.config.precision == PrecisionProfile::Fp64 {
            "float64"
        } else {
            "float32"
        }
    }

    #[getter]
    fn interaction_arithmetic(&self) -> &'static str {
        self.storage_dtype()
    }

    #[getter]
    fn result_dtype(&self) -> &'static str {
        if self.config.precision == PrecisionProfile::Fp32 {
            "float32"
        } else {
            "float64"
        }
    }

    #[getter]
    fn mi_accumulation_dtype(&self) -> &'static str {
        if self.uses_fp64_mi_accumulation() {
            "float64"
        } else {
            "float32"
        }
    }

    #[getter]
    fn closed(&self) -> bool {
        self.closed
    }

    #[getter]
    fn graph_requested(&self) -> bool {
        self.state
            .as_ref()
            .and_then(|state| state.primary.as_ref())
            .is_some_and(|prepared| prepared.schedule().decision().graph_requested)
    }

    fn analyze(&mut self) -> PyResult<PyContinuousReport> {
        let report = execute_compiled_artifact(self).map_err(PyErr::from)?;
        let mut report = PyContinuousReport::from(report);
        report
            .decision_path_params
            .clone_from(&self.decision_path_params);
        Ok(report)
    }

    #[getter]
    fn continuous_metric_cache_hits(&self) -> u64 {
        self.runtime_cache_counters.borrow().metric_hits
    }

    #[getter]
    fn continuous_metric_cache_builds(&self) -> u64 {
        self.runtime_cache_counters.borrow().metric_builds
    }

    #[getter]
    fn candidate_table_cache_hits(&self) -> u64 {
        self.runtime_cache_counters.borrow().candidate_table_hits
    }

    /// Refresh stochastic planning and significance streams without uploading
    /// the resident feature matrix again. The Python wrapper uses this for
    /// `random_seed=None`, matching the legacy fresh-entropy-per-analysis rule.
    fn reseed(&mut self, seed: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.closed {
            return Err(PyValueError::new_err("compiled artifact is closed"));
        }
        let has_state = self.state.is_some();
        #[cfg(feature = "local-cmake-experiment")]
        let has_state = has_state || self.local_cmake_experiment_state.is_some();
        if !has_state {
            return Err(PyValueError::new_err("compiled artifact is closed"));
        }
        let (random_seed, planning_seed_words) = parse_python_integer_seed(seed)?;
        let mut config = self.config.clone();
        config.random_seed = random_seed;
        config.planning_seed_words = planning_seed_words;
        self.during_native_call(|artifact| artifact.reseed_plans(config))
    }

    /// Resident-session reuse: swap the target in place and re-analyze without
    /// re-uploading the features. On GPU the resident device matrix keeps its
    /// feature buffers and only `y` is refreshed (the permutation/repeat pattern);
    /// on CPU the held matrix's target is replaced. Any retained host target
    /// or bootstrap matrix advances to the same revision before the next run.
    fn update_target(&mut self, target: &Bound<'_, PyAny>) -> PyResult<()> {
        let target = PrecisionTarget::extract(self.config.precision, target)?;
        self.replace_target(target)
    }

    fn update_target_buffer(&mut self, target: &Bound<'_, PyBytes>) -> PyResult<()> {
        let target = PrecisionTarget::decode(self.config.precision, target.as_bytes())?;
        self.replace_target(target)
    }

    /// Consume the target from the same validated acquisition whose fingerprint
    /// the resident cache checked. Keep the existing operation-specific commit
    /// and retirement rules; only the input transport changes.
    fn _update_target_acquired(
        &mut self,
        mut input: PyRefMut<'_, PyAcquiredNumericInput>,
    ) -> PyResult<()> {
        if input.rows != self.rows {
            return Err(PyValueError::new_err(
                "target length must match the compiled matrix rows",
            ));
        }
        let target = match input.take_input(self.config.precision)? {
            OwnedNumericInput::F32 { target, .. } => PrecisionTarget::F32(target),
            OwnedNumericInput::F64 { target, .. } => PrecisionTarget::F64(target),
        };
        self.replace_target(target)
    }

    fn close(&mut self) {
        self.state = None;
        self.decision_path_state = None;
        self.time_series_state = None;
        #[cfg(feature = "local-cmake-experiment")]
        {
            self.local_cmake_experiment_state = None;
        }
        self.closed = true;
    }
}

fn precision_name(precision: PrecisionProfile) -> &'static str {
    match precision {
        PrecisionProfile::Fp32 => "fp32",
        PrecisionProfile::Mixed => "mixed",
        PrecisionProfile::Fp64 => "fp64",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_cpu::precision::CpuPrecisionSlice;
    use gafime_types::{
        GAFIME_BACKEND_CUDA, GAFIME_BACKEND_METAL, GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2,
    };

    use crate::continuous::{continuous_config_for_cpu, HostSignificance};

    fn target_pointer(target: CpuPrecisionSlice<'_>) -> *const () {
        match target {
            CpuPrecisionSlice::F32(target) => target.as_ptr().cast(),
            CpuPrecisionSlice::F64(target) => target.as_ptr().cast(),
        }
    }

    #[test]
    fn compiled_core_target_moves_unless_a_second_matrix_needs_it() {
        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            for has_mirror in [false, true] {
                let mut config =
                    continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON]).unwrap();
                config.precision = precision;
                let input = if precision == PrecisionProfile::Fp64 {
                    OwnedNumericInput::from_f64(precision, vec![1.0, 2.0, 3.0, 4.0], vec![1.0; 4])
                } else {
                    OwnedNumericInput::from_f32(precision, vec![1.0, 2.0, 3.0, 4.0], vec![1.0; 4])
                }
                .unwrap();
                let mut artifact = compile_continuous_input(config, 4, 1, input).unwrap();
                if has_mirror {
                    let state = artifact.state.as_mut().unwrap();
                    let CompiledContinuousBackend::Cpu { matrix } = &state.backend else {
                        panic!("expected a Core resident matrix");
                    };
                    state.host_significance =
                        Some(HostSignificance::Bootstrap(Box::new(matrix.clone())));
                }
                let replacement = if precision == PrecisionProfile::Fp64 {
                    PrecisionTarget::F64(vec![4.0, 3.0, 2.0, 1.0])
                } else {
                    PrecisionTarget::F32(vec![4.0, 3.0, 2.0, 1.0])
                };
                let acquired = match &replacement {
                    PrecisionTarget::F32(target) => target.as_ptr().cast(),
                    PrecisionTarget::F64(target) => target.as_ptr().cast(),
                };
                artifact.replace_target(replacement).unwrap();
                let state = artifact.state.as_ref().unwrap();
                let CompiledContinuousBackend::Cpu { matrix } = &state.backend else {
                    panic!("expected a Core resident matrix");
                };
                if let Some(mirror) = &state.host_significance {
                    assert_ne!(target_pointer(matrix.target()), acquired);
                    assert_eq!(target_pointer(mirror.target()), acquired);
                    match (matrix.target(), mirror.target()) {
                        (CpuPrecisionSlice::F32(a), CpuPrecisionSlice::F32(b)) => assert_eq!(a, b),
                        (CpuPrecisionSlice::F64(a), CpuPrecisionSlice::F64(b)) => assert_eq!(a, b),
                        _ => panic!("Core target widths differ across the resident matrices"),
                    }
                } else {
                    assert_eq!(target_pointer(matrix.target()), acquired);
                }
                let current = target_pointer(matrix.target());
                let wrong_len = if precision == PrecisionProfile::Fp64 {
                    PrecisionTarget::F64(vec![0.0; 3])
                } else {
                    PrecisionTarget::F32(vec![0.0; 3])
                };
                assert!(artifact.replace_target(wrong_len).is_err());
                let live = artifact
                    .state
                    .as_ref()
                    .expect("rejected target retired Core");
                let CompiledContinuousBackend::Cpu { matrix } = &live.backend else {
                    panic!("expected a Core resident matrix");
                };
                assert_eq!(target_pointer(matrix.target()), current);
                if let Some(mirror) = &live.host_significance {
                    assert_eq!(target_pointer(mirror.target()), acquired);
                }
            }
        }
    }

    #[test]
    fn explicit_cuda_requires_configured_cabi_payload() {
        if std::env::var_os(gafime_gpu_sys::CUDA_LIBRARY_ENV).is_some() {
            return;
        }
        let mut config =
            continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2])
                .unwrap();
        config.backend_kind = GAFIME_BACKEND_CUDA;

        let error = match compile_continuous_rows(
            config,
            4,
            2,
            vec![1.0, 3.0, 2.0, 2.0, 3.0, 1.0, 4.0, 0.0],
            vec![1.0, 2.0, 3.0, 4.0],
        ) {
            Ok(_) => panic!("CUDA compile unexpectedly succeeded without a configured payload"),
            Err(error) => error,
        };

        assert!(error.to_string().contains(gafime_gpu_sys::CUDA_LIBRARY_ENV));
    }

    #[test]
    fn explicit_metal_requires_configured_cabi_payload() {
        if std::env::var_os(gafime_gpu_sys::METAL_LIBRARY_ENV).is_some() {
            return;
        }
        let mut config =
            continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2])
                .unwrap();
        config.backend_kind = GAFIME_BACKEND_METAL;
        config.precision = PrecisionProfile::Fp32;

        let error = match compile_continuous_rows(
            config,
            4,
            2,
            vec![1.0, 3.0, 2.0, 2.0, 3.0, 1.0, 4.0, 0.0],
            vec![1.0, 2.0, 3.0, 4.0],
        ) {
            Ok(_) => panic!("Metal compile unexpectedly succeeded without a configured payload"),
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains(gafime_gpu_sys::METAL_LIBRARY_ENV));
    }

    #[test]
    fn explicit_cuda_executes_when_cabi_payload_is_available() {
        if std::env::var_os(gafime_gpu_sys::CUDA_LIBRARY_ENV).is_none() {
            return;
        }
        let mut config =
            continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2])
                .unwrap();
        config.backend_kind = GAFIME_BACKEND_CUDA;
        config.permutation_tests = 0;

        let mut artifact = match compile_continuous_rows(
            config,
            4,
            2,
            vec![1.0, 3.0, 2.0, 2.0, 3.0, 1.0, 4.0, 0.0],
            vec![1.0, 2.0, 3.0, 4.0],
        ) {
            Ok(artifact) => artifact,
            Err(error) => panic!("CUDA compile failed despite configured payload: {error}"),
        };

        assert_eq!(artifact.backend_name(), "v1-cuda-cabi");
        assert_eq!(artifact.device(), "cuda");
        assert!(artifact.is_gpu());
        let report = execute_compiled_artifact(&mut artifact).unwrap();
        assert_eq!(report.len(), 2);
        assert_eq!(report.combo(0).unwrap(), vec![0]);
        assert!((report.metric_values(0).unwrap().as_f64().unwrap()[0] - 1.0).abs() < 1.0e-5);
        assert!((report.metric_values(1).unwrap().as_f64().unwrap()[0] + 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn rust_input_boundary_validates_flat_row_major_dimensions() {
        let config =
            continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2])
                .unwrap();

        let error = match compile_continuous_cpu_rows(config, 4, 2, vec![1.0; 7], vec![1.0; 4]) {
            Ok(_) => panic!("invalid shape unexpectedly compiled"),
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains("feature buffer length does not match rows*cols"));
    }

    #[test]
    fn v047_unranked_power_user_plan_above_one_million_rows_is_admitted() {
        const COLS: u32 = 1_450;
        const PAIR_ROWS: u64 = 1_050_525;
        const EXPECTED_ROWS: u64 = 1_051_975;

        let mut config = EngineConfig {
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            permutation_tests: 0,
            num_repeats: 1,
            ..Default::default()
        };
        config.budget.max_comb_size = 2;
        config.budget.max_combinations_per_k = PAIR_ROWS;
        config.budget.top_features_for_higher_k = COLS;
        let features = (0..4)
            .flat_map(|row| std::iter::repeat_n(row as f32, COLS as usize))
            .collect();

        let artifact =
            compile_continuous_cpu_rows(config, 4, COLS, features, vec![0.0, 1.0, 2.0, 3.0])
                .unwrap();
        let state = artifact.state.as_ref().unwrap();

        assert_eq!(PAIR_ROWS, u64::from(COLS) * u64::from(COLS - 1) / 2);
        assert_eq!(state.result_capacity, EXPECTED_ROWS);
        assert_eq!(state.result_max_arity, 2);
    }

    #[test]
    fn pathological_unranked_plan_still_fails_storage_admission() {
        const COLS: u32 = 20_000;
        let mut config = EngineConfig {
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            permutation_tests: 0,
            num_repeats: 1,
            ..Default::default()
        };
        config.budget.max_comb_size = 2;
        config.budget.max_combinations_per_k = 100_000_000;
        config.budget.top_features_for_higher_k = COLS;
        let features = (0..2)
            .flat_map(|row| std::iter::repeat_n(row as f32, COLS as usize))
            .collect();

        let error = compile_continuous_cpu_rows(config, 2, COLS, features, vec![0.0, 1.0])
            .err()
            .expect("pathological unranked plan must fail storage admission");

        assert!(error
            .to_string()
            .contains("unranked continuous candidate storage exceeds the host-memory budget"));
    }

    #[test]
    fn mirrored_target_replacement_failure_retires_the_primary_artifact() {
        use gafime_cpu::precision::CpuPrecisionMatrix;

        let config = continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON]).unwrap();
        let mirror = CpuPrecisionMatrix::from_row_major_f64(
            config.precision,
            2,
            1,
            vec![1.0, 2.0],
            vec![4.0, 8.0],
        )
        .unwrap();
        for host in [
            HostSignificance::Bootstrap(Box::new(mirror)),
            HostSignificance::Permutation {
                cols: 1,
                target: CpuPrecisionValues::F64(vec![0.0; 4]),
            },
        ] {
            let mut artifact = compile_continuous_cpu_rows(
                config.clone(),
                4,
                1,
                vec![1.0, 2.0, 4.0, 8.0],
                vec![2.0, 3.0, 5.0, 9.0],
            )
            .unwrap();
            artifact.state.as_mut().unwrap().host_significance = Some(host);
            let result = artifact.replace_target(PrecisionTarget::F32(vec![5.0, 2.0, 1.0, 4.0]));
            assert!(result.is_err());
            assert!(artifact.closed);
            assert!(artifact.state.is_none());
        }
    }

    #[test]
    fn unwinding_after_replacing_the_target_retires_the_artifact() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let config = continuous_config_for_cpu(1, 10, vec![GAFIME_METRIC_PEARSON]).unwrap();
        let mut artifact = compile_continuous_cpu_rows(
            config,
            4,
            1,
            vec![1.0, 2.0, 4.0, 8.0],
            vec![2.0, 3.0, 5.0, 9.0],
        )
        .unwrap();
        assert!(execute_compiled_artifact(&mut artifact).is_ok());
        assert!(artifact
            .replace_target(PrecisionTarget::F32(vec![1.0]))
            .is_err());
        assert!(execute_compiled_artifact(&mut artifact).is_ok());

        let panic = catch_unwind(AssertUnwindSafe(|| {
            artifact.during_native_call(|active| {
                active
                    .replace_target_inner(PrecisionTarget::F32(vec![5.0, 2.0, 1.0, 4.0]))
                    .unwrap();
                panic!("interrupted before target restoration");
            });
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"interrupted before target restoration")
        );
        assert!(artifact.closed);
        assert!(artifact.state.is_none());
        assert!(execute_compiled_artifact(&mut artifact).is_err());
    }

    #[test]
    fn close_drops_compiled_native_state_immediately() {
        let mut config = EngineConfig {
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            permutation_tests: 0,
            num_repeats: 1,
            ..Default::default()
        };
        config.budget.max_comb_size = 1;
        let mut artifact =
            compile_continuous_rows(config, 3, 1, vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0])
                .unwrap();

        assert!(artifact.state.is_some());
        artifact.close();

        assert!(artifact.state.is_none());
        assert!(execute_compiled_artifact(&mut artifact).is_err());
    }

    #[test]
    fn decision_path_metadata_failure_retires_advanced_discovery_and_old_execution() {
        use gafime_cpu::decision_path::{
            DecisionPathParams, PrecisionDecisionPath, PrecisionPathNode, SplitSign,
        };
        use gafime_cpu::precision::CpuPrecisionScalar;

        for precision in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            for invalid_threshold in [true, false] {
                let mut config = EngineConfig {
                    precision,
                    metric_ids: vec![GAFIME_METRIC_PEARSON],
                    permutation_tests: 0,
                    num_repeats: 1,
                    ..Default::default()
                };
                config.budget.max_comb_size = 1;
                let input = match precision {
                    PrecisionProfile::Fp32 | PrecisionProfile::Mixed => OwnedNumericInput::F32 {
                        features: vec![0.0, 1.0, 2.0, 3.0],
                        target: vec![0.0, 0.0, 1.0, 1.0],
                    },
                    PrecisionProfile::Fp64 => OwnedNumericInput::F64 {
                        features: vec![0.0, 1.0, 2.0, 3.0],
                        target: vec![0.0, 0.0, 1.0, 1.0],
                    },
                };
                let mut artifact =
                    compile_continuous_input(config.clone(), 4, 1, input.clone()).unwrap();
                artifact.decision_path_state = Some(PrecisionDecisionPathCompiledState::new(
                    input,
                    config.clone(),
                    1,
                    1,
                    vec!["source".to_string()],
                    1,
                    DecisionPathParams {
                        max_depth: 1,
                        rounds: 1,
                        max_paths: 1,
                        max_bins: 4,
                        min_leaf: 1,
                        learning_rate: 1.0,
                    },
                    vec![0],
                    Vec::new(),
                ));
                let mut discovery = artifact.decision_path_state.take().unwrap();
                let mut rebuilt = match precision {
                    PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
                        discovery.rebuild_target_f32(&config, vec![1.0, 1.0, 0.0, 0.0])
                    }
                    PrecisionProfile::Fp64 => {
                        discovery.rebuild_target_f64(&config, vec![1.0, 1.0, 0.0, 0.0])
                    }
                }
                .unwrap();
                // Deliberately break an internal dtype invariant AFTER a real
                // rebuild advanced discovery. This is fault injection, not a
                // claim that supported public input produces such a path.
                let threshold = if (precision == PrecisionProfile::Fp64) != invalid_threshold {
                    CpuPrecisionScalar::F64(1.5)
                } else {
                    CpuPrecisionScalar::F32(1.5)
                };
                let gain = if (precision != PrecisionProfile::Fp32) == invalid_threshold {
                    CpuPrecisionScalar::F64(0.25)
                } else {
                    CpuPrecisionScalar::F32(0.25)
                };
                rebuilt.paths = vec![PrecisionDecisionPath {
                    nodes: vec![PrecisionPathNode {
                        feature: 0,
                        threshold,
                        sign: SplitSign::Le,
                    }],
                    gain,
                    support: 2,
                    round: 0,
                }];
                let error = artifact
                    .apply_decision_path_rebuild(rebuilt, discovery)
                    .unwrap_err();
                assert!(error.to_string().contains(if invalid_threshold {
                    "threshold"
                } else {
                    "gain"
                }));
                assert!(artifact.closed);
                assert!(artifact.state.is_none());
                assert!(artifact.decision_path_state.is_none());
                assert!(execute_compiled_artifact(&mut artifact).is_err());
            }
        }
    }
}
