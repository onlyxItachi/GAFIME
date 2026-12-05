#![cfg(all(feature = "local-resident-recipe-experiment", target_os = "linux"))]

use gafime_gpu_sys::{
    resident_recipe::{Combiner, Operation, Recipe, Term, Transform},
    GpuBackend,
};
use gafime_types::PrecisionProfile;

fn operation(transform: Transform) -> Operation {
    Operation {
        transform,
        parameter: 0.0,
    }
}

#[test]
#[ignore = "requires trusted local CUDA build, default payload control, and a CUDA device"]
fn cuda_rust_owner_applies_opt_in_recipe_without_reupload() {
    let with_recipe = std::env::var_os("GAFIME_TEST_CUDA_RECIPE_DSO").unwrap();
    let default = std::env::var_os("GAFIME_TEST_CUDA_DEFAULT_DSO").unwrap();
    // SAFETY: the explicitly provided local test libraries must be the trusted
    // CMake builds for the matching CUDA ABI. This test never probes arbitrary DSOs.
    let backend = unsafe { GpuBackend::load_cuda_from_path(with_recipe, 0) }.unwrap();
    // SAFETY: the default comparison DSO has the same trusted local ABI contract.
    let default = unsafe { GpuBackend::load_cuda_from_path(default, 0) }.unwrap();
    check_recipe_lane(&backend, &default);
}

#[test]
#[ignore = "requires trusted local ROCm build, default payload control, and a ROCm device"]
fn rocm_rust_owner_applies_opt_in_recipe_without_reupload() {
    let with_recipe = std::env::var_os("GAFIME_TEST_ROCM_RECIPE_DSO").unwrap();
    let default = std::env::var_os("GAFIME_TEST_ROCM_DEFAULT_DSO").unwrap();
    // SAFETY: the opt-in test DSO is a trusted local ROCm ABI build.
    let backend = unsafe { GpuBackend::load_rocm_from_path(with_recipe, 0) }.unwrap();
    // SAFETY: the default comparison DSO has the same trusted local ABI contract.
    let default = unsafe { GpuBackend::load_rocm_from_path(default, 0) }.unwrap();
    check_recipe_lane(&backend, &default);
}

fn check_recipe_lane(backend: &GpuBackend, default: &GpuBackend) {
    let terms = [
        Term {
            column: 0,
            operation: operation(Transform::Square),
            fitted_mean: None,
        },
        Term {
            column: 1,
            operation: operation(Transform::Identity),
            fitted_mean: Some(3.0),
        },
    ];
    let recipe = Recipe {
        terms: &terms,
        combiners: &[Combiner::Add],
        output: operation(Transform::Identity),
    };
    let invalid_terms = [Term {
        column: 1,
        operation: operation(Transform::Log),
        fitted_mean: Some(3.0),
    }];
    let invalid = Recipe {
        terms: &invalid_terms,
        combiners: &[],
        output: operation(Transform::Identity),
    };
    for profile in [
        PrecisionProfile::Fp32,
        PrecisionProfile::Mixed,
        PrecisionProfile::Fp64,
    ] {
        let mut matrix = backend.alloc_matrix_for_profile(profile, 3, 2).unwrap();
        let control = default.alloc_matrix_for_profile(profile, 3, 2).unwrap();
        assert!(!control.supports_local_recipe_apply());
        assert!(matrix.supports_local_recipe_apply());
        if profile == PrecisionProfile::Fp64 {
            matrix
                .upload_f64_v2(&[2.0, 5.0, 3.0, 7.0, 4.0, 1.0], &[0.0; 3])
                .unwrap();
            let mut output = [-7.0; 3];
            assert!(matrix
                .apply_local_recipe_f32(recipe, &mut [-7.0; 3])
                .is_err());
            assert_eq!(
                matrix.apply_local_recipe_f64(invalid, &mut output).unwrap(),
                Some(2)
            );
            assert_eq!(output, [-7.0; 3]);
            assert_eq!(
                matrix.apply_local_recipe_f64(recipe, &mut output).unwrap(),
                None
            );
            assert_eq!(output, [6.0, 13.0, 14.0]);
        } else {
            matrix
                .upload_f32_v2(&[2.0, 5.0, 3.0, 7.0, 4.0, 1.0], &[0.0; 3])
                .unwrap();
            let mut output = [-7.0; 3];
            assert!(matrix
                .apply_local_recipe_f64(recipe, &mut [-7.0; 3])
                .is_err());
            assert_eq!(
                matrix.apply_local_recipe_f32(invalid, &mut output).unwrap(),
                Some(2)
            );
            assert_eq!(output, [-7.0; 3]);
            assert_eq!(
                matrix.apply_local_recipe_f32(recipe, &mut output).unwrap(),
                None
            );
            assert_eq!(output, [6.0, 13.0, 14.0]);
        }
    }
}
