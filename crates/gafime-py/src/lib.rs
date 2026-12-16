#![allow(
    clippy::useless_conversion,
    reason = "PyO3 macros generate identity PyErr conversions around required PyResult boundary signatures"
)]

mod acquisition;
mod artifact;
mod common;
mod continuous;
#[cfg(all(feature = "local-cuda-recipe-dlpack", target_os = "linux"))]
mod cuda_recipe_dlpack;
mod generated;
mod py_api;
mod recipes;
mod resident_recipe;
mod runtime;
mod subfunctions;

use pyo3::prelude::*;

use acquisition::{
    acquire_arrow_input, acquire_contiguous_float_buffers, acquire_paired_arrow_batches,
    acquire_rows_input, compile_acquired_continuous, compile_acquired_decision_path,
    compile_acquired_time_series, PyAcquiredNumericInput,
};
use artifact::PyCompiledContinuousArtifact;
use common::native_version;
use generated::{
    analyze_decision_path, analyze_time_series, compile_decision_path, compile_time_series,
};
use py_api::{
    analyze_continuous, analyze_continuous_arrow, analyze_continuous_buffers,
    analyze_continuous_cpu, analyze_continuous_nested, compile_continuous,
    compile_continuous_buffers, compile_continuous_nested, PyContinuousRecord, PyContinuousReport,
};
use runtime::runtime_capabilities;
use subfunctions::{core_mutual_info, PyDataQualityAnalyzer, PyOTSEncoder};

pub use common::{
    boundary_name, public_package_version, result_table_to_arrow, ContinuousRecord,
    ContinuousReport, InteractionPrecisionDiagnostic, PyBoundaryError, SignificanceEntry,
    BOUNDARY_NAME,
};
pub use continuous::{
    analyze_continuous_cpu_rows, analyze_continuous_cpu_rows_with_precision, ContinuousCpuInput,
};

#[pymodule]
fn gafime_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", public_package_version())?;
    m.add("BOUNDARY_NAME", BOUNDARY_NAME)?;
    m.add_class::<PyCompiledContinuousArtifact>()?;
    m.add_class::<PyAcquiredNumericInput>()?;
    m.add_class::<recipes::PyCompiledRecipes>()?;
    m.add_class::<recipes::PyRecipeAdmission>()?;
    m.add_class::<PyContinuousRecord>()?;
    m.add_class::<PyContinuousReport>()?;
    m.add_class::<PyOTSEncoder>()?;
    m.add_class::<PyDataQualityAnalyzer>()?;
    m.add_function(wrap_pyfunction!(core_mutual_info, m)?)?;
    m.add_function(wrap_pyfunction!(compile_continuous, m)?)?;
    m.add_function(wrap_pyfunction!(compile_continuous_nested, m)?)?;
    m.add_function(wrap_pyfunction!(compile_continuous_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_continuous, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_continuous_nested, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_continuous_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_continuous_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_continuous_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_arrow_input, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_contiguous_float_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_paired_arrow_batches, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_rows_input, m)?)?;
    m.add_function(wrap_pyfunction!(compile_acquired_continuous, m)?)?;
    m.add_function(wrap_pyfunction!(compile_acquired_time_series, m)?)?;
    m.add_function(wrap_pyfunction!(compile_acquired_decision_path, m)?)?;
    m.add_function(wrap_pyfunction!(compile_time_series, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_time_series, m)?)?;
    m.add_function(wrap_pyfunction!(compile_decision_path, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_decision_path, m)?)?;
    m.add_function(wrap_pyfunction!(recipes::_score_recipes, m)?)?;
    m.add_function(wrap_pyfunction!(recipes::_compile_recipe_discovery, m)?)?;
    m.add_function(wrap_pyfunction!(recipes::_compile_recipes, m)?)?;
    m.add_function(wrap_pyfunction!(recipes::_apply_recipe, m)?)?;
    m.add_function(wrap_pyfunction!(recipes::_materialize_recipes, m)?)?;
    m.add_function(wrap_pyfunction!(native_version, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_capabilities, m)?)?;
    Ok(())
}
