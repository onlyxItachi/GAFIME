use gafime_cpu::{
    kernels::MetricKernel,
    precision::CpuPrecisionSlice,
    recipes::{
        self, Combiner, Recipe, Term, Transform, MAX_CANDIDATES, MAX_CANDIDATE_ROWS, MAX_TERMS,
    },
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyAny, PyTuple},
};

use crate::{
    acquisition::acquire_recipe_rows,
    common::{OwnedNumericInput, PyBoundaryError},
    continuous::cpu_matrix_from_input,
    runtime::validate_precision_request,
};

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
    let profile = validate_precision_request(precision)?;
    let (input, rows, cols) = acquire_recipe_rows(py, features, Some(target), cols, profile)?;
    if rows > (MAX_CANDIDATE_ROWS / descriptors.len()) as u64 {
        return Err(PyValueError::new_err("recipe scoring budget exceeded"));
    }
    let scores = py.detach(move || {
        let matrix = cpu_matrix_from_input(profile, rows, cols, input)?;
        recipes::score(&matrix, &descriptors, &metrics, mi_bins).map_err(PyBoundaryError::from)
    })?;
    Ok(scores
        .into_iter()
        .map(|outcome| match outcome {
            Ok((means, scores)) => (means, scores, None),
            Err(row) => (Vec::new(), Vec::new(), Some(row)),
        })
        .collect())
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
    let descriptor = decode(descriptor)?;
    if centers.len() != descriptor.terms.len() {
        return Err(PyValueError::new_err(
            "fitted means do not match recipe arity",
        ));
    }
    let centers = centers.extract::<Vec<Option<f64>>>()?;
    let profile = validate_precision_request(precision)?;
    let (input, _, cols) = acquire_recipe_rows(py, features, None, cols, profile)?;
    let signal = py
        .detach(move || {
            let features = match &input {
                OwnedNumericInput::F32 { features, .. } => CpuPrecisionSlice::F32(features),
                OwnedNumericInput::F64 { features, .. } => CpuPrecisionSlice::F64(features),
            };
            recipes::apply(features, cols, &descriptor, &centers)
        })
        .map_err(PyBoundaryError::from)?;
    signal.map_err(|row| {
        PyValueError::new_err(format!("recipe domain or overflow error at row {row}"))
    })
}
