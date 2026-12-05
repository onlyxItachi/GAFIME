use gafime_cpu::{
    kernels::{precision::score_precision_signal, MetricKernel},
    precision::CpuPrecisionSlice,
};
use gafime_orchestrator::plan::combos::select_adaptive_mi_bins_for_backend;
use gafime_types::{PrecisionProfile, GAFIME_BACKEND_CPU};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyBytesMethods},
};

use crate::common::{
    decode_precision_input, precision_scalar_to_python, OwnedNumericInput, PyBoundaryError,
};
use crate::runtime::validate_precision_request;

// The standalone route caps the initial decoded pair at 16 MiB even at binary64.
const MAX_PAIRS: usize = 16 * 1024 * 1024 / (2 * size_of::<f64>());

/// Score two aligned immutable little-endian CPU signals with Core's native MI.
#[pyfunction]
#[pyo3(signature = (signal, target, *, rows, precision, mi_bins=96, mi_approximate=false))]
pub(crate) fn core_mutual_info(
    py: Python<'_>,
    signal: &Bound<'_, PyBytes>,
    target: &Bound<'_, PyBytes>,
    rows: usize,
    precision: &str,
    mi_bins: u32,
    mi_approximate: bool,
) -> PyResult<Py<PyAny>> {
    let profile = validate_precision_request(precision)?;
    if !(1..=MAX_PAIRS).contains(&rows) {
        return Err(PyValueError::new_err(format!(
            "rows must be in 1..={MAX_PAIRS}"
        )));
    }
    if mi_bins < 2 {
        return Err(PyValueError::new_err("mi_bins must be at least 2"));
    }
    let (signal, target) = (signal.as_bytes(), target.as_bytes());
    let width = if profile == PrecisionProfile::Fp64 {
        size_of::<f64>()
    } else {
        size_of::<f32>()
    };
    let expected = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("signal byte length exceeds host address space"))?;
    if signal.len() != expected || target.len() != expected {
        return Err(PyValueError::new_err(
            "signal and target byte lengths must match rows and precision",
        ));
    }
    let mi_bins = select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CPU, rows as u64, mi_bins);

    // Bound<PyBytes> keeps both immutable sources alive for the detached decode.
    // The estimator reads only the owned, profile-typed results of that decode.
    let score = py.detach(move || {
        let input = decode_precision_input(profile, signal, target)?;
        let (signal, target) = match &input {
            OwnedNumericInput::F32 { features, target } => (
                CpuPrecisionSlice::F32(features),
                CpuPrecisionSlice::F32(target),
            ),
            OwnedNumericInput::F64 { features, target } => (
                CpuPrecisionSlice::F64(features),
                CpuPrecisionSlice::F64(target),
            ),
        };
        score_precision_signal(
            profile,
            signal,
            target,
            MetricKernel::MutualInfo,
            mi_bins,
            mi_approximate,
        )
        .map_err(PyBoundaryError::from)
    })?;
    precision_scalar_to_python(py, score)
}
