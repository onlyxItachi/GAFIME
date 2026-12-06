use gafime_cpu::{
    kernels::MetricKernel,
    precision::CpuPrecisionMatrix,
    recipes::{
        self, Combiner, Recipe, Term, Transform, MAX_CANDIDATES, MAX_CANDIDATE_ROWS, MAX_TERMS,
    },
};
use gafime_types::PrecisionProfile;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyAny, PyTuple},
};

use crate::{acquisition::acquire_fp64_recipe_rows, common::PyBoundaryError};

type RecipeResult = (Vec<Option<f64>>, Vec<f64>, Option<usize>);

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
pub(crate) fn _score_recipes_fp64(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cols: u32,
    descriptors: &Bound<'_, PyTuple>,
    metrics: &Bound<'_, PyTuple>,
    mi_bins: u32,
) -> PyResult<Vec<RecipeResult>> {
    if descriptors.is_empty()
        || descriptors.len() > MAX_CANDIDATES
        || metrics.is_empty()
        || metrics.len() > 4
        || !(2..=96).contains(&mi_bins)
    {
        return Err(PyValueError::new_err(
            "invalid recipe scoring shape or bounds",
        ));
    }
    let descriptors = descriptors
        .iter()
        .map(|value| decode(value.cast::<PyTuple>()?))
        .collect::<PyResult<Vec<_>>>()?;
    let metrics = metrics
        .iter()
        .map(|name| parse_metric(name.extract()?))
        .collect::<PyResult<Vec<_>>>()?;
    let (features, target, rows, cols) =
        acquire_fp64_recipe_rows(py, features, Some(target), cols)?;
    if rows > (MAX_CANDIDATE_ROWS / descriptors.len()) as u64 {
        return Err(PyValueError::new_err("recipe scoring budget exceeded"));
    }
    let scores = py
        .detach(move || {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                PrecisionProfile::Fp64,
                rows,
                cols,
                features,
                target,
            )?;
            recipes::score(&matrix, &descriptors, &metrics, mi_bins)
        })
        .map_err(PyBoundaryError::from)?;
    Ok(scores
        .into_iter()
        .map(|outcome| match outcome {
            Ok((means, scores)) => (means, scores, None),
            Err(row) => (Vec::new(), Vec::new(), Some(row)),
        })
        .collect())
}

#[pyfunction]
pub(crate) fn _apply_recipe_fp64(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    cols: u32,
    descriptor: &Bound<'_, PyTuple>,
    centers: &Bound<'_, PyTuple>,
) -> PyResult<Vec<f64>> {
    let descriptor = decode(descriptor)?;
    if centers.len() != descriptor.terms.len() {
        return Err(PyValueError::new_err(
            "fitted means do not match recipe arity",
        ));
    }
    let centers = centers.extract::<Vec<Option<f64>>>()?;
    let (features, _, _, cols) = acquire_fp64_recipe_rows(py, features, None, cols)?;
    let signal = py
        .detach(move || recipes::apply(&features, cols, &descriptor, &centers))
        .map_err(PyBoundaryError::from)?;
    signal.map_err(|row| {
        PyValueError::new_err(format!("recipe domain or overflow error at row {row}"))
    })
}
