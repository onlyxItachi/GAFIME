use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, TryLockError,
    },
};

use arrow::{
    array::{Array, ArrayRef, Float32Array, Float64Array, StructArray},
    datatypes::Field,
};

use gafime_cpu::{
    kernels::MetricKernel,
    precision::{CpuPrecisionSlice, CpuPrecisionValues},
    recipes::{
        self, CandidateResult, Combiner, CompiledRecipes, Recipe, Term, Transform, MAX_CANDIDATES,
        MAX_CANDIDATE_ROWS, MAX_TERMS,
    },
};
use gafime_types::PrecisionProfile;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyAny, PyCapsule, PyDict, PyFloat, PyFloatMethods, PyInt, PyString, PyTuple},
};

use crate::{
    acquisition::{
        acquire_recipe_arrow, acquire_recipe_rows, acquire_recipe_target,
        read_paired_arrow_batches, NumericStorage,
    },
    artifact::{compile_continuous_input, PyCompiledContinuousArtifact},
    common::{OwnedNumericInput, PyBoundaryError},
    continuous::cpu_matrix_from_input,
    py_api::export_arrow_array,
    runtime::{parse_engine_config, validate_precision_request},
};

type RecipeResult = (Vec<Option<f64>>, Vec<f64>, Option<usize>);

fn into_python_scores(scores: Vec<CandidateResult>) -> Vec<RecipeResult> {
    scores
        .into_iter()
        .map(|outcome| match outcome {
            Ok((means, scores)) => (means, scores, None),
            Err(row) => (Vec::new(), Vec::new(), Some(row)),
        })
        .collect()
}

fn decode(value: &Bound<'_, PyTuple>) -> PyResult<Recipe> {
    let (terms, combiners, output): (Bound<'_, PyTuple>, Bound<'_, PyTuple>, (String, f64)) =
        value.extract()?;
    if terms.is_empty() || terms.len() > MAX_TERMS || combiners.len() + 1 != terms.len() {
        return Err(PyValueError::new_err("invalid recipe arity"));
    }
    let terms = terms
        .iter()
        .map(|term| {
            let (column, transform, parameter, center): (u32, String, f64, bool) =
                term.extract()?;
            let transform =
                Transform::parse(&transform, parameter).map_err(PyBoundaryError::from)?;
            Ok(Term {
                column,
                transform,
                center,
            })
        })
        .collect::<PyResult<_>>()?;
    let combiners = combiners
        .iter()
        .map(|operator| {
            let operator: &str = operator.extract()?;
            Ok(Combiner::parse(operator).map_err(PyBoundaryError::from)?)
        })
        .collect::<PyResult<_>>()?;
    Ok(Recipe {
        terms,
        combiners,
        output: Transform::parse(&output.0, output.1).map_err(PyBoundaryError::from)?,
    })
}

pub(crate) fn decode_fitted(
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<(Recipe, Vec<Option<f64>>)> {
    let recipe = decode(descriptor)?;
    if centers.len() != recipe.terms.len() {
        return Err(PyValueError::new_err(
            "fitted means do not match recipe arity",
        ));
    }
    let centers = centers
        .iter()
        .map(|mean| {
            if mean.is_none() {
                Ok(None)
            } else {
                Ok(Some(mean.cast::<PyFloat>()?.value()))
            }
        })
        .collect::<PyResult<_>>()?;
    Ok((recipe, centers))
}

fn parse_metric(name: &str) -> PyResult<MetricKernel> {
    Ok(match name {
        "pearson" => MetricKernel::Pearson,
        "r2" => MetricKernel::R2,
        "spearman" => MetricKernel::Spearman,
        "mutual_info" => MetricKernel::MutualInfo,
        _ => return Err(PyValueError::new_err("unknown recipe metric")),
    })
}

#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "flat private Python boundary passes the numeric inputs and scoring declaration"
)]
pub(crate) fn _score_recipes(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cols: u32,
    descriptors: &Bound<'_, PyTuple>,
    metrics: &Bound<'_, PyTuple>,
    mi_bins: u32,
    precision: &str,
) -> PyResult<Vec<RecipeResult>> {
    let (descriptors, metrics) = decode_scoring(descriptors, metrics, mi_bins)?;
    let profile = validate_precision_request(precision)?;
    let (input, rows, cols) =
        acquire_scoring_input(py, features, target, cols, profile, descriptors.len())?;
    let scores = py.detach(move || {
        let matrix = cpu_matrix_from_input(profile, rows, cols, input)?;
        recipes::score(&matrix, &descriptors, &metrics, mi_bins).map_err(PyBoundaryError::from)
    })?;
    Ok(into_python_scores(scores))
}

fn decode_recipes(
    descriptors: &Bound<'_, PyTuple>,
    max_candidates: usize,
) -> PyResult<Vec<Recipe>> {
    if descriptors.is_empty() || descriptors.len() > max_candidates {
        return Err(PyValueError::new_err(
            "invalid recipe scoring shape or bounds",
        ));
    }
    descriptors
        .iter()
        .map(|value| decode(value.cast::<PyTuple>()?))
        .collect()
}

fn decode_scoring(
    descriptors: &Bound<'_, PyTuple>,
    metrics: &Bound<'_, PyTuple>,
    mi_bins: u32,
) -> PyResult<(Vec<Recipe>, Vec<MetricKernel>)> {
    if metrics.is_empty() || metrics.len() > 4 || !(2..=96).contains(&mi_bins) {
        return Err(PyValueError::new_err(
            "invalid recipe scoring shape or bounds",
        ));
    }
    let descriptors = decode_recipes(descriptors, MAX_CANDIDATES)?;
    let metrics = metrics
        .iter()
        .map(|name| parse_metric(name.extract()?))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((descriptors, metrics))
}

type FitMetadata = (Vec<Option<f64>>, Option<usize>);

#[pyfunction]
#[pyo3(signature = (config, features, target, cols, descriptors, arrow_names, use_backend_projection, *, projection_bytes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat private boundary keeps the projection choice explicit"
)]
pub(crate) fn _compile_recipe_discovery(
    py: Python<'_>,
    config: &Bound<'_, PyDict>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cols: u32,
    descriptors: &Bound<'_, PyTuple>,
    arrow_names: Option<&Bound<'_, PyTuple>>,
    use_backend_projection: bool,
    projection_bytes: Option<&Bound<'_, PyAny>>,
) -> PyResult<(PyCompiledContinuousArtifact, Vec<FitMetadata>)> {
    if use_backend_projection {
        let backend = config
            .get_item("backend")?
            .map(|name| name.extract::<String>())
            .transpose()?;
        if !matches!(
            backend
                .as_deref()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "cuda" | "rocm" | "hip" | "metal"
        ) {
            return Err(PyValueError::new_err(
                "backend projection requires explicit CUDA, ROCm or Metal",
            ));
        }
        #[cfg(not(all(feature = "local-resident-recipe-experiment", any(target_os = "linux", target_os = "macos"))))]
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "backend projection requires a local-resident-recipe-experiment build on Linux or macOS",
        ));
    }
    let config = parse_engine_config(config)?;
    let profile = config.precision;
    let budget = match projection_bytes {
        Some(value) => recipes::DiscoveryBudget::new(value.cast_exact::<PyInt>()?.extract()?)
            .map_err(PyBoundaryError::from)?,
        None => recipes::DiscoveryBudget::default(),
    };
    let (max_rows, reason) = budget
        .row_limit(profile, cols, descriptors.len())
        .map_err(PyBoundaryError::from)?;
    let count = descriptors.len() as u32; // validated against budget.max_candidates()
    if config.budget.max_comb_size != 1
        || config.effective_feature_candidate_count(count) != count
        || config.budget.max_combinations_per_k < u64::from(count)
    {
        return Err(PyValueError::new_err(
            "recipe discovery requires max_comb_size=1 and a budget covering every recipe",
        ));
    }
    let recipes = decode_recipes(descriptors, budget.max_candidates())?;
    let (input, rows, cols) = if let Some(names) = arrow_names {
        if cols == 0 || names.len() != cols as usize {
            return Err(PyValueError::new_err(
                "recipe feature names must match the input width",
            ));
        }
        let mut columns: Vec<String> = names.extract()?;
        columns.push(target.extract()?);
        read_paired_arrow_batches(profile, features, &columns, |rows, batch| {
            let total = rows
                .checked_add(batch)
                .ok_or_else(|| PyValueError::new_err("recipe row count overflow"))?;
            if total > max_rows {
                return Err(PyValueError::new_err(reason));
            }
            Ok(())
        })?
    } else {
        acquire_recipe_rows(
            py,
            features,
            Some(target),
            cols,
            profile,
            Some((max_rows, reason)),
        )?
    };
    let no_valid_recipes = || {
        PyValueError::new_err(
            "no valid recipes for discovery (domain or overflow error in every candidate)",
        )
    };
    // Core already evaluates a whole column at a time. Keep that layout
    // through ordinary compilation, with no scatter or second full matrix.
    if !use_backend_projection && config.backend_kind == gafime_types::GAFIME_BACKEND_CPU {
        let resident = py
            .detach(|| -> Result<_, PyBoundaryError> {
                let matrix = cpu_matrix_from_input(profile, rows, cols, input)?;
                Ok(recipes::project_resident_discovery(
                    matrix, &recipes, budget,
                )?)
            })?
            .ok_or_else(no_valid_recipes)?;
        let handle = crate::artifact::compile_resident_discovery(config, resident.matrix)?;
        return Ok((handle, fit_metadata(resident.fits)));
    }
    // detach releases the interpreter on this same OS thread. The temporary
    // source matrix is gone before compiling the compact scoring matrix.
    let projection = py.detach(|| -> PyResult<_> {
        #[cfg(all(
            feature = "local-resident-recipe-experiment",
            any(target_os = "linux", target_os = "macos")
        ))]
        if use_backend_projection {
            return crate::resident_recipe::project_discovery(
                &config, rows, cols, input, &recipes, budget,
            );
        }
        let matrix = cpu_matrix_from_input(profile, rows, cols, input)?;
        Ok(
            recipes::project_discovery_with_budget(matrix, &recipes, budget)
                .map_err(PyBoundaryError::from)?,
        )
    })?;
    let width = projection.fits.iter().filter(|fit| fit.is_ok()).count() as u32;
    if width == 0 {
        return Err(no_valid_recipes());
    }
    let input = match (projection.features, projection.target) {
        (CpuPrecisionValues::F32(x), CpuPrecisionValues::F32(y)) => {
            OwnedNumericInput::from_f32(profile, x, y)?
        }
        (CpuPrecisionValues::F64(x), CpuPrecisionValues::F64(y)) => {
            OwnedNumericInput::from_f64(profile, x, y)?
        }
        _ => {
            return Err(PyRuntimeError::new_err(
                "recipe projection precision mismatch",
            ))
        }
    };
    // Keep backend compilation and device resources on the artifact's owner thread.
    let handle = compile_continuous_input(config, rows, width, input)?;
    Ok((handle, fit_metadata(projection.fits)))
}

fn fit_metadata(fits: Vec<recipes::RecipeFit>) -> Vec<FitMetadata> {
    fits.into_iter()
        .map(|fit| match fit {
            Ok(means) => (means, None),
            Err(row) => (Vec::new(), Some(row)),
        })
        .collect()
}

fn acquire_scoring_input(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cols: u32,
    profile: PrecisionProfile,
    candidate_count: usize,
) -> PyResult<(OwnedNumericInput, u64, u32)> {
    acquire_recipe_rows(
        py,
        features,
        Some(target),
        cols,
        profile,
        Some((
            MAX_CANDIDATE_ROWS / candidate_count,
            "recipe scoring budget exceeded",
        )),
    )
}

struct RecipeSession {
    compiled: CompiledRecipes,
    generation: usize,
}

#[pyclass(name = "_CompiledRecipes", frozen)]
pub(crate) struct PyCompiledRecipes {
    // The guarded state owns only Send Core buffers. Python callbacks and
    // conversion run outside the lock. Each operation has one native owner.
    state: Mutex<Option<RecipeSession>>,
    profile: PrecisionProfile,
    rows: usize,
    candidate_rows: usize,
    admission: Option<Arc<RecipeWorkBudget>>,
}

struct RecipeWorkBudget {
    max_candidate_rows: usize,
    active_candidate_rows: AtomicUsize,
}

impl RecipeWorkBudget {
    fn try_reserve(&self, count: usize) -> Option<RecipeWorkPermit<'_>> {
        let mut active = self.active_candidate_rows.load(Ordering::Relaxed);
        loop {
            let next = active
                .checked_add(count)
                .filter(|&next| next <= self.max_candidate_rows)?;
            match self.active_candidate_rows.compare_exchange_weak(
                active,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(RecipeWorkPermit {
                        budget: self,
                        count,
                    });
                }
                Err(observed) => active = observed,
            }
        }
    }
}

struct RecipeWorkPermit<'a> {
    budget: &'a RecipeWorkBudget,
    count: usize,
}

impl Drop for RecipeWorkPermit<'_> {
    fn drop(&mut self) {
        self.budget
            .active_candidate_rows
            .fetch_sub(self.count, Ordering::Relaxed);
    }
}

#[pyclass(name = "_RecipeAdmission", frozen)]
pub(crate) struct PyRecipeAdmission(Arc<RecipeWorkBudget>);

#[pymethods]
impl PyRecipeAdmission {
    #[new]
    fn new(max_candidate_rows: usize) -> PyResult<Self> {
        if max_candidate_rows == 0 {
            return Err(PyValueError::new_err(
                "recipe admission budget must be positive",
            ));
        }
        Ok(Self(Arc::new(RecipeWorkBudget {
            max_candidate_rows,
            active_candidate_rows: AtomicUsize::new(0),
        })))
    }

    #[getter]
    fn max_candidate_rows(&self) -> usize {
        self.0.max_candidate_rows
    }

    #[getter]
    fn active_candidate_rows(&self) -> usize {
        self.0.active_candidate_rows.load(Ordering::Relaxed)
    }
}

impl PyCompiledRecipes {
    fn try_state(&self) -> PyResult<MutexGuard<'_, Option<RecipeSession>>> {
        self.state.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => {
                PyRuntimeError::new_err("compiled recipe operation is busy")
            }
            TryLockError::Poisoned(_) => {
                PyRuntimeError::new_err("compiled recipe state is unavailable")
            }
        })
    }

    fn reserve(&self, work: usize) -> PyResult<Option<RecipeWorkPermit<'_>>> {
        self.admission
            .as_ref()
            .map(|budget| {
                budget.try_reserve(work).ok_or_else(|| {
                    PyRuntimeError::new_err("shared recipe admission budget is busy")
                })
            })
            .transpose()
    }
}

fn require_open(state: &mut Option<RecipeSession>) -> PyResult<&mut RecipeSession> {
    state
        .as_mut()
        .ok_or_else(|| PyRuntimeError::new_err("compiled recipes are closed"))
}

#[pymethods]
impl PyCompiledRecipes {
    #[getter]
    fn closed(&self) -> PyResult<bool> {
        Ok(self.try_state()?.is_none())
    }

    fn analyze(&self, py: Python<'_>) -> PyResult<Vec<RecipeResult>> {
        let scores = py.detach(|| -> PyResult<_> {
            let mut state = self.try_state()?;
            let session = require_open(&mut state)?;
            let _permit = self.reserve(self.candidate_rows)?;
            session
                .compiled
                .analyze()
                .map_err(|error| PyBoundaryError::from(error).into())
        })?;
        Ok(into_python_scores(scores))
    }

    fn generation(&self) -> PyResult<usize> {
        let mut state = self.try_state()?;
        Ok(require_open(&mut state)?.generation)
    }

    fn batch(
        &self,
        py: Python<'_>,
        generation: usize,
        first: usize,
        limit: usize,
    ) -> PyResult<Vec<RecipeResult>> {
        let scores = py.detach(|| -> PyResult<_> {
            let mut state = self.try_state()?;
            let session = require_open(&mut state)?;
            if session.generation != generation {
                return Err(PyRuntimeError::new_err(
                    "compiled recipe target changed during iteration",
                ));
            }
            // Reserve the requested prefix only. The product cannot exceed
            // the already validated candidate_rows of this compilation.
            let remaining = (self.candidate_rows / self.rows).saturating_sub(first);
            let _permit = self.reserve(limit.min(remaining) * self.rows)?;
            Ok(session
                .compiled
                .batch_at(first, limit)
                .map_err(PyBoundaryError::from)?
                .results)
        })?;
        Ok(into_python_scores(scores))
    }

    fn replace_target(&self, py: Python<'_>, target: &Bound<'_, PyAny>) -> PyResult<()> {
        {
            let mut state = self.try_state()?;
            require_open(&mut state)?;
        }
        let input = acquire_recipe_target(py, Some(target), self.rows, self.profile)?;
        py.detach(|| -> PyResult<()> {
            let mut state = self.try_state()?;
            let session = require_open(&mut state)?;
            let next = session.generation.checked_add(1).ok_or_else(|| {
                PyRuntimeError::new_err("compiled recipe target generation exhausted")
            })?;
            match input {
                NumericStorage::F32(target) => session.compiled.replace_target_f32(target),
                NumericStorage::F64(target) => session.compiled.replace_target_f64(target),
            }
            .map_err(PyBoundaryError::from)?;
            session.generation = next;
            Ok(())
        })
    }

    fn close(&self) -> PyResult<()> {
        let old = self.try_state()?.take();
        drop(old);
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (features, target, cols, descriptors, metrics, mi_bins, precision, admission=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat private Python boundary passes the numeric inputs and scoring declaration"
)]
pub(crate) fn _compile_recipes(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cols: u32,
    descriptors: &Bound<'_, PyTuple>,
    metrics: &Bound<'_, PyTuple>,
    mi_bins: u32,
    precision: &str,
    admission: Option<PyRef<'_, PyRecipeAdmission>>,
) -> PyResult<PyCompiledRecipes> {
    let (descriptors, metrics) = decode_scoring(descriptors, metrics, mi_bins)?;
    let profile = validate_precision_request(precision)?;
    let (input, rows, cols) =
        acquire_scoring_input(py, features, target, cols, profile, descriptors.len())?;
    let declared_rows =
        usize::try_from(rows).map_err(|_| PyValueError::new_err("recipe row count overflow"))?;
    // acquire_scoring_input already proved this product against MAX_CANDIDATE_ROWS.
    let candidate_rows = declared_rows * descriptors.len();
    let admission = admission.map(|admission| Arc::clone(&admission.0));
    if admission
        .as_ref()
        .is_some_and(|budget| candidate_rows > budget.max_candidate_rows)
    {
        return Err(PyValueError::new_err(
            "compiled recipe work exceeds its shared admission budget",
        ));
    }
    let state = py.detach(move || {
        let matrix = cpu_matrix_from_input(profile, rows, cols, input)?;
        CompiledRecipes::new(matrix, descriptors, metrics, mi_bins).map_err(PyBoundaryError::from)
    })?;
    Ok(PyCompiledRecipes {
        state: Mutex::new(Some(RecipeSession {
            compiled: state,
            generation: 0,
        })),
        profile,
        rows: declared_rows,
        candidate_rows,
        admission,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_work_is_bounded_and_capacity_recovers_after_unwind() {
        let budget = RecipeWorkBudget {
            max_candidate_rows: 10,
            active_candidate_rows: AtomicUsize::new(0),
        };
        let first = budget.try_reserve(6).unwrap();
        std::thread::scope(|threads| {
            threads.spawn(|| {
                assert!(budget.try_reserve(5).is_none());
                let _second = budget.try_reserve(4).unwrap();
                assert!(budget.try_reserve(1).is_none());
            });
        });
        assert_eq!(budget.active_candidate_rows.load(Ordering::Relaxed), 6);
        drop(first);
        let failed = std::panic::catch_unwind(|| {
            let _permit = budget.try_reserve(10).unwrap();
            panic!("simulated aborted native analysis");
        });
        assert!(failed.is_err());
        assert_eq!(budget.active_candidate_rows.load(Ordering::Relaxed), 0);
        assert!(budget.try_reserve(10).is_some());
    }
}

#[pyfunction]
pub(crate) fn _apply_recipe(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    cols: u32,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
    precision: &str,
) -> PyResult<Vec<f64>> {
    let (descriptor, centers) = decode_fitted(descriptor, centers)?;
    let profile = validate_precision_request(precision)?;
    let (input, _, cols) = acquire_recipe_rows(py, features, None, cols, profile, None)?;
    let signal = py
        .detach(move || recipes::apply(recipe_features(&input), cols, &descriptor, &centers))
        .map_err(PyBoundaryError::from)?;
    signal.map_err(|row| {
        PyValueError::new_err(format!("recipe domain or overflow error at row {row}"))
    })
}

fn recipe_features(input: &OwnedNumericInput) -> CpuPrecisionSlice<'_> {
    match input {
        OwnedNumericInput::F32 { features, .. } => CpuPrecisionSlice::F32(features),
        OwnedNumericInput::F64 { features, .. } => CpuPrecisionSlice::F64(features),
    }
}

/// Fixed-schema Arrow C Data owner, independent of the acquired feature rows.
#[pyclass(name = "_RecipeArrowBatch", frozen)]
pub(crate) struct PyRecipeArrowBatch(StructArray);

#[pymethods]
impl PyRecipeArrowBatch {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let _ = requested_schema; // The fitted precision fixes the public column dtype.
        export_arrow_array(py, &self.0.to_data())
    }
}

#[pyfunction]
#[pyo3(signature = (features, cols, entries, precision, arrow_names=None))]
pub(crate) fn _materialize_recipes(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    cols: u32,
    entries: &Bound<'_, PyTuple>,
    precision: &str,
    arrow_names: Option<&Bound<'_, PyTuple>>,
) -> PyResult<PyRecipeArrowBatch> {
    const MAX_NAME_LENGTH: usize = 256;
    if entries.is_empty() || entries.len() > MAX_CANDIDATES {
        return Err(PyValueError::new_err("invalid fitted recipe batch count"));
    }
    let profile = validate_precision_request(precision)?;
    let mut names = Vec::with_capacity(entries.len());
    let mut fitted = Vec::with_capacity(entries.len());
    for entry in entries.iter() {
        let (name, descriptor, centers): (
            Bound<'_, PyString>,
            Bound<'_, PyTuple>,
            Bound<'_, PyTuple>,
        ) = entry.extract()?;
        let name = name.to_str()?;
        if name.is_empty() || name.contains('\0') || name.chars().count() > MAX_NAME_LENGTH {
            return Err(PyValueError::new_err("invalid Arrow output column name"));
        }
        names.push(name.to_owned());
        fitted.push(decode_fitted(&descriptor, &centers)?);
    }
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return Err(PyValueError::new_err("duplicate Arrow output column name"));
    }

    let max_rows = MAX_CANDIDATE_ROWS / fitted.len();
    let input = match arrow_names {
        Some(names) => acquire_recipe_arrow(features, names, cols, profile, max_rows)?,
        None => {
            let (input, _, _) = acquire_recipe_rows(
                py,
                features,
                None,
                cols,
                profile,
                Some((max_rows, "recipe materialization budget exceeded")),
            )?;
            input
        }
    };
    py.detach(move || {
        let columns = recipes::apply_batch(recipe_features(&input), cols, &fitted)
            .map_err(PyBoundaryError::from)?
            .map_err(|rejection| {
                PyValueError::new_err(format!(
                    "recipe {:?} domain or overflow error at row {}",
                    names[rejection.recipe], rejection.row
                ))
            })?;
        let arrays: Vec<ArrayRef> = columns
            .into_iter()
            .map(|values| match values {
                CpuPrecisionValues::F32(values) => Arc::new(Float32Array::from(values)) as ArrayRef,
                CpuPrecisionValues::F64(values) => Arc::new(Float64Array::from(values)) as ArrayRef,
            })
            .collect();
        let fields: Vec<_> = names
            .into_iter()
            .zip(&arrays)
            .map(|(name, array)| Field::new(name, array.data_type().clone(), false))
            .collect();
        StructArray::try_new(fields.into(), arrays, None)
            .map(PyRecipeArrowBatch)
            .map_err(|error| {
                PyValueError::new_err(format!("could not build recipe Arrow batch: {error}"))
            })
    })
}
