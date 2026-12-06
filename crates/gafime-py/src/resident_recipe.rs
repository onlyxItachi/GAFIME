//! Source-build-only adapter for fitted recipes on existing compiled artifacts.
//! Normal wheels omit these methods.

use gafime_cpu::{
    precision::{CpuPrecisionMatrix, CpuPrecisionSlice},
    recipes as core_recipes,
};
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
    validate_request(artifact, terms, combiners)?;
    if let Some(matrix) = core_matrix(artifact) {
        let (recipe, means) = decode_core_recipe(terms, combiners, output)?;
        return core_recipes::with_resident_fitted_signal(matrix, &recipe, &means, |signal| {
            match signal {
                CpuPrecisionSlice::F32(values) => output_bytes(py, values, f32::to_le_bytes),
                CpuPrecisionSlice::F64(values) => output_bytes(py, values, f64::to_le_bytes),
            }
        })
        .map_err(PyBoundaryError::from)?
        .map_err(rejected_row)?;
    }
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
    validate_request(artifact, terms, combiners)?;
    if let Some(matrix) = core_matrix(artifact) {
        let (recipe, means) = decode_core_recipe(terms, combiners, output)?;
        return core_recipes::score_resident_fitted_pearson(matrix, &recipe, &means)
            .map_err(PyBoundaryError::from)?
            .map_err(rejected_row);
    }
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

fn validate_request(
    artifact: &PyCompiledContinuousArtifact,
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
) -> PyResult<()> {
    if artifact.closed {
        return Err(PyValueError::new_err("compiled artifact is closed"));
    }
    if artifact.time_series_state.is_some() || artifact.decision_path_state.is_some() {
        return Err(PyValueError::new_err(
            "local resident recipes require a continuous artifact",
        ));
    }
    if !(1..=core_recipes::MAX_TERMS).contains(&terms.len()) || combiners.len() != terms.len() - 1 {
        return Err(PyValueError::new_err("invalid local recipe arity"));
    }
    Ok(())
}

fn core_matrix(artifact: &PyCompiledContinuousArtifact) -> Option<&CpuPrecisionMatrix> {
    match &artifact.state.as_ref()?.backend {
        CompiledContinuousBackend::Cpu { matrix } => Some(matrix),
        _ => None,
    }
}

fn decode_core_recipe(
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
) -> PyResult<(core_recipes::Recipe, Vec<Option<f64>>)> {
    let mut native_terms = Vec::with_capacity(terms.len());
    let mut means = Vec::with_capacity(terms.len());
    for value in terms.iter() {
        let (column, name, parameter, mean) = value.extract::<(u32, &str, f64, Option<f64>)>()?;
        native_terms.push(core_recipes::Term {
            column,
            transform: core_recipes::Transform::parse(name, parameter)
                .map_err(PyBoundaryError::from)?,
            center: mean.is_some(),
        });
        means.push(mean);
    }
    let native_combiners = combiners
        .iter()
        .map(|value| {
            core_recipes::Combiner::parse(value.extract::<&str>()?)
                .map_err(|error| PyBoundaryError::from(error).into())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let recipe = core_recipes::Recipe {
        terms: native_terms,
        combiners: native_combiners,
        output: core_recipes::Transform::parse(output.0, output.1)
            .map_err(PyBoundaryError::from)?,
    };
    Ok((recipe, means))
}

fn with_resident_recipe<T>(
    artifact: &mut PyCompiledContinuousArtifact,
    terms: &Bound<'_, PyTuple>,
    combiners: &Bound<'_, PyTuple>,
    output: (&str, f64),
    execute: impl FnOnce(&mut OwnedGpuMatrix, Recipe<'_>) -> PyResult<Result<T, GpuSysError>>,
) -> PyResult<T> {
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
            | CompiledContinuousBackend::Rocm { matrix, .. },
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

fn rejected_row(row: impl std::fmt::Display) -> PyErr {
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

fn output_bytes<'py, T: Copy, const WIDTH: usize>(
    py: Python<'py>,
    values: &[T],
    to_bytes: impl Fn(T) -> [u8; WIDTH],
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes_len = values
        .len()
        .checked_mul(WIDTH)
        .ok_or_else(|| PyValueError::new_err("local recipe byte size overflow"))?;
    PyBytes::new_with(py, bytes_len, |bytes| {
        for (&value, destination) in values.iter().zip(bytes.chunks_exact_mut(WIDTH)) {
            destination.copy_from_slice(&to_bytes(value));
        }
        Ok(())
    })
}
