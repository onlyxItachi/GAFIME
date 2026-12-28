//! Project fitted declarations on the source matrix before ordinary discovery.
//! No continuous candidate plan or scoring scratch is needed for that matrix.

use gafime_cpu::{
    precision::CpuPrecisionValues,
    recipes::{self as core_recipes, DeviceSignal, DiscoveryProjection},
};
use gafime_gpu_sys::{resident_recipe::MAX_INPUT_VALUES, GpuSysError};
use gafime_orchestrator::{
    config::EngineConfig, continuous::continuous_matrix_device_footprint_bytes,
};
use gafime_types::{
    PrecisionProfile, GAFIME_BACKEND_CUDA, GAFIME_BACKEND_ROCM, GAFIME_STATUS_UNSUPPORTED_BACKEND,
};
use pyo3::{exceptions::PyNotImplementedError, prelude::*};

use super::with_descriptor;
use crate::{
    common::{validate_shape, OwnedNumericInput, PyBoundaryError},
    continuous::{allocate_gpu_matrix, cpu_matrix_from_input, upload_precision_matrix},
};

fn preflight(config: &EngineConfig, rows: u64, cols: u32) -> Result<(), PyBoundaryError> {
    // The source-only CUDA/HIP pointwise descriptor also limits the width.
    // Metal has only the total-value bound. Check before allocating on device.
    if rows == 0
        || cols == 0
        || rows > MAX_INPUT_VALUES / u64::from(cols)
        || (matches!(
            config.backend_kind,
            GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM
        ) && cols > 100_000)
    {
        return Err(PyBoundaryError::InvalidInput(
            "local recipe matrix exceeds its supported shape".into(),
        ));
    }
    let budget = config.budget.vram_budget_mb;
    if budget != 0 {
        let matrix = continuous_matrix_device_footprint_bytes(
            config.backend_kind,
            config.precision,
            rows,
            cols,
        );
        // One synchronous apply at a time. Descriptor<double> is the largest
        // CUDA/HIP descriptor (8 + 5*40 + 8 + 16 bytes); Metal uses 128 + 12
        // bytes for descriptor and shape. All routes add a u32 invalid row.
        let width = if config.precision == PrecisionProfile::Fp64 {
            8
        } else {
            4
        };
        let scratch = rows * width + 232 + 4;
        if matrix.saturating_add(scratch) > budget.saturating_mul(1024 * 1024) {
            return Err(PyBoundaryError::InvalidInput(
                "recipe projection device footprint exceeds budget.vram_budget_mb".into(),
            ));
        }
    }
    Ok(())
}

fn projection_error(error: PyBoundaryError) -> PyErr {
    match error {
        PyBoundaryError::Gpu(
            error @ (GpuSysError::MissingFunction(_)
            | GpuSysError::BackendStatus {
                status: GAFIME_STATUS_UNSUPPORTED_BACKEND,
                ..
            }),
        ) => PyNotImplementedError::new_err(format!("backend projection unsupported: {error}")),
        other => other.into(),
    }
}

enum FitInput {
    Centered(OwnedNumericInput),
    Uncentered(CpuPrecisionValues),
}

// Called only after the synchronous upload. Device evaluation reads its own
// copy even for invalid or nonlinear source values. Keep the full host input
// if any declaration needs a fitted mean, including a later operand.
fn fit_input(input: OwnedNumericInput, recipes: &[core_recipes::Recipe]) -> FitInput {
    if recipes
        .iter()
        .any(core_recipes::Recipe::needs_training_means)
    {
        return FitInput::Centered(input);
    }
    FitInput::Uncentered(match input {
        OwnedNumericInput::F32 { target, .. } => CpuPrecisionValues::F32(target),
        OwnedNumericInput::F64 { target, .. } => CpuPrecisionValues::F64(target),
    })
}

pub(crate) fn project_discovery(
    config: &EngineConfig,
    rows: u64,
    cols: u32,
    input: OwnedNumericInput,
    recipes: &[core_recipes::Recipe],
    budget: core_recipes::DiscoveryBudget,
) -> PyResult<DiscoveryProjection> {
    validate_shape(rows, cols, input.feature_len(), input.target_len())?;
    preflight(config, rows, cols)?;
    let (_owner, mut matrix) = allocate_gpu_matrix(config, rows, cols).map_err(projection_error)?;
    // Require the right query and precision even when every fitted mean would
    // reject its recipe before dispatch. Never silently switch to Core.
    matrix
        .local_recipe_output_len()
        .map_err(|e| projection_error(e.into()))?;
    upload_precision_matrix(&matrix, &input).map_err(projection_error)?;
    let evaluate = |recipe: &core_recipes::Recipe,
                    centers: &[Option<f64>],
                    signal: DeviceSignal<'_>|
     -> Result<Option<usize>, PyBoundaryError> {
        let invalid = with_descriptor(recipe, centers, |descriptor| match signal {
            DeviceSignal::F32(values) => matrix.apply_local_recipe_f32(descriptor, values),
            DeviceSignal::F64(values) => matrix.apply_local_recipe_f64(descriptor, values),
        })??;
        Ok(invalid.map(|row| row as usize))
    };
    // Release the temporary device owner on this thread before scoring.
    match fit_input(input, recipes) {
        FitInput::Centered(input) => {
            let host = cpu_matrix_from_input(config.precision, rows, cols, input)?;
            core_recipes::project_with_device_budget(host, recipes, budget, evaluate)
        }
        FitInput::Uncentered(target) => core_recipes::project_uncentered_with_device_budget(
            config.precision,
            rows,
            cols,
            target,
            recipes,
            budget,
            evaluate,
        ),
    }
    .map_err(projection_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_types::GAFIME_BACKEND_METAL;

    #[test]
    fn only_families_with_centered_terms_keep_host_features() {
        use core_recipes::{Combiner, Recipe, Term, Transform};
        let term = Term {
            column: 0,
            transform: Transform::Square,
            center: false,
        };
        let mut family = [
            Recipe {
                terms: vec![term],
                combiners: vec![],
                output: Transform::Relu,
            },
            Recipe {
                terms: vec![term, term],
                combiners: vec![Combiner::Multiply],
                output: Transform::Abs,
            },
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let input = if profile == PrecisionProfile::Fp64 {
                OwnedNumericInput::from_f64(profile, vec![1., 2.], vec![-0., 1.]).unwrap()
            } else {
                OwnedNumericInput::from_f32(profile, vec![1., 2.], vec![-0., 1.]).unwrap()
            };
            family[1].terms[1].center = true;
            let FitInput::Centered(kept) = fit_input(input.clone(), &family) else {
                panic!("lost a centered operand")
            };
            assert_eq!(kept, input);
            family[1].terms[1].center = false;
            let target_address = match &input {
                OwnedNumericInput::F32 { target, .. } => target.as_ptr().cast::<()>(),
                OwnedNumericInput::F64 { target, .. } => target.as_ptr().cast::<()>(),
            };
            let FitInput::Uncentered(target) = fit_input(input, &family) else {
                panic!("retained unneeded features")
            };
            let moved_address = match &target {
                CpuPrecisionValues::F32(y) => y.as_ptr().cast::<()>(),
                CpuPrecisionValues::F64(y) => y.as_ptr().cast::<()>(),
            };
            assert_eq!(target_address, moved_address);
        }
    }

    #[test]
    fn source_and_single_signal_must_fit_before_payload_loading() {
        for backend_kind in [
            GAFIME_BACKEND_CUDA,
            GAFIME_BACKEND_ROCM,
            GAFIME_BACKEND_METAL,
        ] {
            let mut config = EngineConfig {
                backend_kind,
                precision: PrecisionProfile::Fp32,
                ..Default::default()
            };
            config.budget.vram_budget_mb = 1;
            // The matrix alone fits in 1 MiB, with the signal it does not.
            assert!(
                continuous_matrix_device_footprint_bytes(
                    backend_kind,
                    config.precision,
                    100_000,
                    1
                ) < 1024 * 1024
            );
            let error = preflight(&config, 100_000, 1).unwrap_err();
            assert!(error.to_string().contains("budget.vram_budget_mb"));
            preflight(&config, 80_000, 1).unwrap();
            if backend_kind != GAFIME_BACKEND_METAL {
                config.precision = PrecisionProfile::Fp64;
                assert!(preflight(&config, 80_000, 1).is_err());
            }
        }
    }

    #[test]
    fn rocm_source_projection_budgets_the_optional_target_ranks_before_allocation() {
        // At each boundary, the matrix and projection scratch would fit
        // within 1 MiB if the optional rank vector were omitted.
        for (precision, cols) in [
            (PrecisionProfile::Fp32, 61),
            (PrecisionProfile::Mixed, 60),
            (PrecisionProfile::Fp64, 29),
        ] {
            let mut config = EngineConfig {
                backend_kind: GAFIME_BACKEND_ROCM,
                precision,
                ..Default::default()
            };
            config.budget.vram_budget_mb = 1;
            preflight(&config, 4_096, cols - 1).unwrap();
            let error = preflight(&config, 4_096, cols).unwrap_err();
            assert!(error.to_string().contains("budget.vram_budget_mb"));
            // Just above the allocation window, the same width fits again.
            preflight(&config, 4_097, cols).unwrap();
            config.budget.vram_budget_mb = 0;
            preflight(&config, 4_096, cols).unwrap();
        }
    }

    #[test]
    fn unlimited_vram_does_not_disable_kernel_shape_checks() {
        let mut config = EngineConfig {
            backend_kind: GAFIME_BACKEND_CUDA,
            ..Default::default()
        };
        config.budget.vram_budget_mb = 0;
        for shape in [(0, 1), (1, 0), (1, 100_001), (u64::MAX, 2), (100_001, 100)] {
            assert!(preflight(&config, shape.0, shape.1).is_err());
        }
        preflight(&config, 100_000, 100).unwrap();
        config.backend_kind = GAFIME_BACKEND_ROCM;
        assert!(preflight(&config, 1, 100_001).is_err());
    }
}
