//! Source-build adapters for the optional resident CUDA, ROCm and Metal queries.

use gafime_cpu::recipes as core_recipes;
use gafime_gpu_sys::{
    resident_recipe::{Combiner, Operation, PearsonOutcome, Recipe, Term, Transform},
    GpuSysError, OwnedGpuMatrix,
};
use gafime_types::{
    PrecisionProfile, GAFIME_STATUS_INVALID_ARGUMENT, GAFIME_STATUS_UNSUPPORTED_BACKEND,
};
use pyo3::{
    exceptions::{PyMemoryError, PyNotImplementedError, PyValueError},
    prelude::*,
    types::{PyBytes, PyTuple},
};

mod discovery;
pub(crate) use discovery::project_discovery;

use super::{output_bytes, unsupported_backend};
use crate::{
    artifact::PyCompiledContinuousArtifact, common::PyBoundaryError,
    continuous::CompiledContinuousBackend, recipes::decode_fitted,
};

fn operation(transform: core_recipes::Transform) -> Operation {
    use core_recipes::Transform as Core;
    let (transform, parameter) = match transform {
        Core::Identity => (Transform::Identity, 0.0),
        Core::Log => (Transform::Log, 0.0),
        Core::Exp => (Transform::Exp, 0.0),
        Core::Sqrt => (Transform::Sqrt, 0.0),
        Core::Tanh => (Transform::Tanh, 0.0),
        Core::Sigmoid => (Transform::Sigmoid, 0.0),
        Core::Square => (Transform::Square, 0.0),
        Core::Negate => (Transform::Negate, 0.0),
        Core::Abs => (Transform::Abs, 0.0),
        Core::Inverse => (Transform::Inverse, 0.0),
        Core::Cube => (Transform::Cube, 0.0),
        Core::Relu => (Transform::Relu, 0.0),
        Core::LeakyRelu(slope) => (Transform::LeakyRelu, slope),
        Core::GeluTanh => (Transform::GeluTanh, 0.0),
        Core::Silu => (Transform::Silu, 0.0),
        Core::Softplus => (Transform::Softplus, 0.0),
    };
    Operation {
        transform,
        parameter,
    }
}

fn combiner(operator: core_recipes::Combiner) -> Combiner {
    use core_recipes::Combiner as Core;
    match operator {
        Core::Multiply => Combiner::Multiply,
        Core::Add => Combiner::Add,
        Core::Subtract => Combiner::Subtract,
        Core::Divide => Combiner::Divide,
        Core::Maximum => Combiner::Maximum,
        Core::Minimum => Combiner::Minimum,
    }
}

pub(super) fn apply<'py>(
    artifact: &mut PyCompiledContinuousArtifact,
    py: Python<'py>,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<Bound<'py, PyBytes>> {
    with_resident_recipe(artifact, descriptor, centers, |matrix, recipe| {
        let rows = match matrix.local_recipe_output_len() {
            Ok(rows) => rows,
            Err(error) => return Ok(Err(error)),
        };
        if matrix.precision() == PrecisionProfile::Fp64 {
            materialize(
                py,
                matrix,
                recipe,
                rows,
                OwnedGpuMatrix::apply_local_recipe_f64,
                f64::to_le_bytes,
            )
        } else {
            materialize(
                py,
                matrix,
                recipe,
                rows,
                OwnedGpuMatrix::apply_local_recipe_f32,
                f32::to_le_bytes,
            )
        }
    })
}

pub(super) fn pearson(
    artifact: &mut PyCompiledContinuousArtifact,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<f64> {
    with_resident_recipe(artifact, descriptor, centers, |matrix, recipe| {
        let result = match matrix.score_local_recipe_pearson(recipe) {
            Ok(PearsonOutcome::F32(value)) => Ok(f64::from(value)),
            Ok(PearsonOutcome::F64(value)) => Ok(value),
            Ok(PearsonOutcome::InvalidRow(row)) => return Err(rejected_row(row)),
            Err(error) => Err(error),
        };
        Ok(result)
    })
}

#[cfg(all(feature = "local-cuda-recipe-dlpack", target_os = "linux"))]
pub(crate) fn cuda_dlpack(
    artifact: &mut PyCompiledContinuousArtifact,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<crate::cuda_recipe_dlpack::PyCudaRecipeDLPack> {
    use gafime_gpu_sys::resident_recipe::CudaRecipeOutcome;

    // This method is callable directly and shares the continuous-route guard.
    super::core_matrix(artifact)?;
    with_resident_recipe(artifact, descriptor, centers, |matrix, recipe| {
        let result = match matrix.materialize_local_cuda_recipe(recipe) {
            Ok(CudaRecipeOutcome::Signal(signal)) => Ok(signal.into()),
            Ok(CudaRecipeOutcome::InvalidRow(row)) => return Err(rejected_row(row)),
            Err(error) => Err(error),
        };
        Ok(result)
    })
}

/// Both discovery and fitted replay lower the same validated bounded
/// declaration. The synchronous consumer cannot retain descriptor slices.
fn with_descriptor<T>(
    recipe: &core_recipes::Recipe,
    centers: &[Option<f64>],
    execute: impl FnOnce(Recipe<'_>) -> T,
) -> Result<T, PyBoundaryError> {
    let count = recipe.terms.len();
    if !(1..=core_recipes::MAX_TERMS).contains(&count)
        || centers.len() != count
        || recipe.combiners.len() != count - 1
    {
        return Err(PyBoundaryError::InvalidInput(
            "invalid fitted recipe arity".into(),
        ));
    }
    let mut terms = [Term {
        column: 0,
        operation: operation(core_recipes::Transform::Identity),
        fitted_mean: None,
    }; core_recipes::MAX_TERMS];
    for ((slot, term), &fitted_mean) in terms.iter_mut().zip(&recipe.terms).zip(centers) {
        if term.center != fitted_mean.is_some() {
            return Err(PyBoundaryError::InvalidInput(
                "fitted mean does not match recipe centering".into(),
            ));
        }
        *slot = Term {
            column: term.column,
            operation: operation(term.transform),
            fitted_mean,
        };
    }
    let mut combiners = [Combiner::Multiply; core_recipes::MAX_TERMS - 1];
    for (slot, &operator) in combiners.iter_mut().zip(&recipe.combiners) {
        *slot = combiner(operator);
    }
    Ok(execute(Recipe {
        terms: &terms[..count],
        combiners: &combiners[..count - 1],
        output: operation(recipe.output),
    }))
}

fn with_resident_recipe<T>(
    artifact: &mut PyCompiledContinuousArtifact,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
    execute: impl FnOnce(&mut OwnedGpuMatrix, Recipe<'_>) -> PyResult<Result<T, GpuSysError>>,
) -> PyResult<T> {
    let matrix = match artifact.state.as_mut().map(|state| &mut state.backend) {
        Some(
            CompiledContinuousBackend::Cuda { matrix, .. }
            | CompiledContinuousBackend::Rocm { matrix, .. }
            | CompiledContinuousBackend::Metal { matrix, .. },
        ) => matrix,
        _ => return Err(unsupported_backend()),
    };
    let (recipe, centers) = decode_fitted(descriptor, centers)?;
    let result = with_descriptor(&recipe, &centers, |recipe| execute(matrix, recipe))??;
    // Keep the exclusive borrow of the thread-affine artifact until synchronous
    // native execution completes. The returned signal never borrows that matrix.
    match result {
        Ok(result) => Ok(result),
        Err(
            error @ (GpuSysError::MissingFunction(_)
            | GpuSysError::BackendStatus {
                status: GAFIME_STATUS_UNSUPPORTED_BACKEND,
                ..
            }),
        ) => Err(PyNotImplementedError::new_err(error.to_string())),
        Err(error) => {
            // Native request validation runs before touching resident data;
            // a caller can replace a nonfinite target and try again.
            if matches!(error, GpuSysError::BackendStatus { status, .. }
                if status != GAFIME_STATUS_INVALID_ARGUMENT)
            {
                artifact.state = None;
                artifact.closed = true;
            }
            Err(PyBoundaryError::from(error).into())
        }
    }
}

fn rejected_row(row: u32) -> PyErr {
    PyValueError::new_err(format!("local recipe rejected row {row}"))
}

fn materialize<'py, T, const WIDTH: usize>(
    py: Python<'py>,
    matrix: &mut OwnedGpuMatrix,
    recipe: Recipe<'_>,
    rows: usize,
    apply: impl FnOnce(&mut OwnedGpuMatrix, Recipe<'_>, &mut [T]) -> Result<Option<u32>, GpuSysError>,
    to_bytes: impl Fn(T) -> [u8; WIDTH],
) -> PyResult<Result<Bound<'py, PyBytes>, GpuSysError>>
where
    T: Copy + Default,
{
    let mut values = Vec::new();
    values.try_reserve_exact(rows).map_err(|error| {
        PyMemoryError::new_err(format!("could not allocate local recipe output: {error}"))
    })?;
    values.resize(rows, T::default());
    match apply(matrix, recipe, &mut values) {
        Ok(None) => output_bytes(py, &values, to_bytes).map(Ok),
        Ok(Some(row)) => Err(rejected_row(row)),
        Err(error) => Ok(Err(error)),
    }
}
