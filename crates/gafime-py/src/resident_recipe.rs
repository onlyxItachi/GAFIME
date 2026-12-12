//! Fitted recipe operations on the existing continuous artifact.

use gafime_cpu::{
    precision::{CpuPrecisionMatrix, CpuPrecisionSlice},
    recipes as core_recipes,
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::{PyBytes, PyTuple},
};

use crate::{
    artifact::PyCompiledContinuousArtifact, common::PyBoundaryError,
    continuous::CompiledContinuousBackend, recipes::decode_fitted,
};

#[cfg(all(
    feature = "local-resident-recipe-experiment",
    any(target_os = "linux", target_os = "macos")
))]
mod gpu;

#[cfg(all(
    feature = "local-resident-recipe-experiment",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) use gpu::project_discovery;

#[cfg(all(feature = "local-cuda-recipe-dlpack", target_os = "linux"))]
pub(crate) use gpu::cuda_dlpack;

pub(crate) fn apply<'py>(
    artifact: &mut PyCompiledContinuousArtifact,
    py: Python<'py>,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<Bound<'py, PyBytes>> {
    if let Some(matrix) = core_matrix(artifact)? {
        let (recipe, centers) = decode_fitted(descriptor, centers)?;
        return core_recipes::with_resident_fitted_signal(matrix, &recipe, &centers, |signal| {
            match signal {
                CpuPrecisionSlice::F32(values) => output_bytes(py, values, f32::to_le_bytes),
                CpuPrecisionSlice::F64(values) => output_bytes(py, values, f64::to_le_bytes),
            }
        })
        .map_err(PyBoundaryError::from)?
        .map_err(rejected_row)?;
    }
    #[cfg(all(
        feature = "local-resident-recipe-experiment",
        any(target_os = "linux", target_os = "macos")
    ))]
    {
        gpu::apply(artifact, py, descriptor, centers)
    }
    #[cfg(not(all(
        feature = "local-resident-recipe-experiment",
        any(target_os = "linux", target_os = "macos")
    )))]
    {
        Err(unsupported_backend())
    }
}

pub(crate) fn pearson(
    artifact: &mut PyCompiledContinuousArtifact,
    py: Python<'_>,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<f64> {
    if let Some(matrix) = core_matrix(artifact)? {
        let (recipe, centers) = decode_fitted(descriptor, centers)?;
        return py
            .detach(|| core_recipes::score_resident_fitted_pearson(matrix, &recipe, &centers))
            .map_err(PyBoundaryError::from)?
            .map_err(rejected_row);
    }
    #[cfg(all(
        feature = "local-resident-recipe-experiment",
        any(target_os = "linux", target_os = "macos")
    ))]
    {
        gpu::pearson(artifact, descriptor, centers)
    }
    #[cfg(not(all(
        feature = "local-resident-recipe-experiment",
        any(target_os = "linux", target_os = "macos")
    )))]
    {
        Err(unsupported_backend())
    }
}

fn core_matrix(artifact: &PyCompiledContinuousArtifact) -> PyResult<Option<&CpuPrecisionMatrix>> {
    if artifact.closed {
        return Err(PyValueError::new_err("compiled artifact is closed"));
    }
    if artifact.generated_family {
        return Err(PyValueError::new_err(
            "fitted resident recipes require a continuous artifact",
        ));
    }
    match artifact.state.as_ref().map(|state| &state.backend) {
        Some(CompiledContinuousBackend::Cpu { matrix }) => Ok(Some(matrix)),
        Some(_) => Ok(None),
        None => Err(PyValueError::new_err("compiled artifact is closed")),
    }
}

fn unsupported_backend() -> PyErr {
    PyNotImplementedError::new_err("fitted resident recipes require a supported backend")
}

fn rejected_row(row: usize) -> PyErr {
    PyValueError::new_err(format!("recipe domain or overflow error at row {row}"))
}

fn output_bytes<'py, T: Copy, const WIDTH: usize>(
    py: Python<'py>,
    values: &[T],
    to_bytes: impl Fn(T) -> [u8; WIDTH],
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes_len = values
        .len()
        .checked_mul(WIDTH)
        .ok_or_else(|| PyValueError::new_err("recipe byte size overflow"))?;
    PyBytes::new_with(py, bytes_len, |bytes| {
        let (destinations, _) = bytes.as_chunks_mut::<WIDTH>();
        for (&value, destination) in values.iter().zip(destinations) {
            *destination = to_bytes(value);
        }
        Ok(())
    })
}
