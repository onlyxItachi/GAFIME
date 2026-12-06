//! Source-build-only adapter between a Python-owned compiled artifact and its
//! resident CUDA/ROCm recipe capability. Normal wheels omit this method.

use gafime_gpu_sys::{
    resident_recipe::{Combiner, Operation, PearsonOutcome, Recipe, Term, Transform},
    GpuSysError, OwnedGpuMatrix,
};
use gafime_types::PrecisionProfile;
use pyo3::{
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
    types::{PyBytes, PyTuple},
};

use crate::{
    artifact::PyCompiledContinuousArtifact, common::PyBoundaryError,
    continuous::CompiledContinuousBackend,
};

const TRANSFORMS: [(&str, Transform); 16] = [
    ("identity", Transform::Identity),
    ("log", Transform::Log),
    ("exp", Transform::Exp),
    ("sqrt", Transform::Sqrt),
    ("tanh", Transform::Tanh),
    ("sigmoid", Transform::Sigmoid),
    ("square", Transform::Square),
    ("negate", Transform::Negate),
    ("abs", Transform::Abs),
    ("inverse", Transform::Inverse),
    ("cube", Transform::Cube),
    ("relu", Transform::Relu),
    ("leaky_relu", Transform::LeakyRelu),
    ("gelu_tanh", Transform::GeluTanh),
    ("silu", Transform::Silu),
    ("softplus", Transform::Softplus),
];

const COMBINERS: [(&str, Combiner); 6] = [
    ("multiply", Combiner::Multiply),
    ("add", Combiner::Add),
    ("subtract", Combiner::Subtract),
    ("divide", Combiner::Divide),
    ("maximum", Combiner::Maximum),
    ("minimum", Combiner::Minimum),
];

fn operation(name: &str, parameter: f64) -> PyResult<Operation> {
    let transform = TRANSFORMS
        .iter()
        .find_map(|&(key, transform)| (key == name).then_some(transform))
        .ok_or_else(|| PyValueError::new_err("unknown local recipe transform"))?;
    Ok(Operation {
        transform,
        parameter,
    })
}

pub(crate) fn apply<'py>(
    artifact: &mut PyCompiledContinuousArtifact,
    py: Python<'py>,
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
) -> PyResult<Bound<'py, PyBytes>> {
    with_resident_recipe(artifact, terms, combiners, output, |matrix, recipe| {
        let rows = matrix
            .local_recipe_output_len()
            .map_err(PyBoundaryError::from)?;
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

pub(crate) fn pearson(
    artifact: &mut PyCompiledContinuousArtifact,
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
) -> PyResult<f64> {
    with_resident_recipe(artifact, terms, combiners, output, |matrix, recipe| {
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
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
) -> PyResult<crate::cuda_recipe_dlpack::PyCudaRecipeDLPack> {
    use gafime_gpu_sys::resident_recipe::CudaRecipeOutcome;

    with_resident_recipe(artifact, terms, combiners, output, |matrix, recipe| {
        let result = match matrix.materialize_local_cuda_recipe(recipe) {
            Ok(CudaRecipeOutcome::Signal(signal)) => Ok(signal.into()),
            Ok(CudaRecipeOutcome::InvalidRow(row)) => return Err(rejected_row(row)),
            Err(error) => Err(error),
        };
        Ok(result)
    })
}

fn with_resident_recipe<T>(
    artifact: &mut PyCompiledContinuousArtifact,
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
    execute: impl FnOnce(&mut OwnedGpuMatrix, Recipe<'_>) -> PyResult<Result<T, GpuSysError>>,
) -> PyResult<T> {
    if artifact.closed {
        return Err(PyValueError::new_err("compiled artifact is closed"));
    }
    if artifact.time_series_state.is_some() || artifact.decision_path_state.is_some() {
        return Err(PyValueError::new_err(
            "local resident recipes require a continuous artifact",
        ));
    }
    if !(1..=5).contains(&terms.len()) || combiners.len() != terms.len() - 1 {
        return Err(PyValueError::new_err("invalid local recipe arity"));
    }
    let terms = terms
        .iter()
        .map(|item| {
            let (column, name, parameter, fitted_mean) =
                item.extract::<(u32, String, f64, Option<f64>)>()?;
            Ok(Term {
                column,
                operation: operation(&name, parameter)?,
                fitted_mean,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let combiners = combiners
        .iter()
        .map(|item| {
            let name = item.extract::<String>()?;
            COMBINERS
                .iter()
                .find_map(|&(key, combiner)| (key == name).then_some(combiner))
                .ok_or_else(|| PyValueError::new_err("unknown local recipe combiner"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let recipe = Recipe {
        terms: &terms,
        combiners: &combiners,
        output: operation(output.0, output.1)?,
    };
    let matrix = match artifact.state.as_mut().map(|state| &mut state.backend) {
        Some(
            CompiledContinuousBackend::Cuda { matrix, .. }
            | CompiledContinuousBackend::Rocm { matrix, .. }
            | CompiledContinuousBackend::Metal { matrix, .. },
        ) => matrix,
        _ => {
            return Err(PyValueError::new_err(
                "local resident recipe backend is unavailable",
            ))
        }
    };
    // The artifact is thread-affine. Keep its exclusive Python borrow for the
    // synchronous native call. The returned object never borrows that matrix.
    let result = execute(matrix, recipe);
    if matches!(&result, Ok(Err(GpuSysError::BackendStatus { .. }))) {
        artifact.state = None;
        artifact.closed = true;
    }
    result?.map_err(|error| PyBoundaryError::from(error).into())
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
        Ok(None) => PyBytes::new_with(py, rows * WIDTH, |bytes| {
            for (value, destination) in values.into_iter().zip(bytes.chunks_exact_mut(WIDTH)) {
                destination.copy_from_slice(&to_bytes(value));
            }
            Ok(())
        })
        .map(Ok),
        Ok(Some(row)) => Err(rejected_row(row)),
        Err(error) => Ok(Err(error)),
    }
}
