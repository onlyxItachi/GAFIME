//! Host-only checks for the fitted snapshot consumed after synchronous upload.

use gafime_cpu::{
    precision::{CpuPrecisionMatrix, CpuPrecisionValues},
    recipes::{
        project_discovery, project_uploaded_with_device_budget, DeviceSignal, DiscoveryBudget,
        Recipe, Term, Transform,
    },
};
use gafime_orchestrator::OrchestratorError;
use gafime_types::PrecisionProfile;

fn identity(column: u32, center: bool) -> Recipe {
    Recipe {
        terms: vec![Term {
            column,
            center,
            transform: Transform::Identity,
        }],
        combiners: vec![],
        output: Transform::Identity,
    }
}

#[test]
fn finite_inputs_can_overflow_a_sum_or_fit_a_negative_zero() {
    use PrecisionProfile::{Fp32, Fp64, Mixed};

    let family = [
        identity(3, true),
        identity(0, true),
        identity(1, true),
        identity(2, true),
        identity(0, false),
    ];
    for profile in [Fp32, Mixed, Fp64] {
        let (large, tiny) = if profile == Fp64 {
            (f64::MAX, f64::from_bits(1))
        } else {
            (f64::from(f32::MAX), f64::from(f32::from_bits(1)))
        };
        // The first two rows overflow the storage lane when added. Only
        // mixed can recover a zero mean here. Column 1 averages to -tiny/4.
        let rows = [
            [large, -tiny, 3., 12.],
            [large, -0., 1., 16.],
            [-large, 0., -1., 20.],
            [-large, 0., -3., 24.],
        ];
        let source = rows.as_flattened();
        let target = [-0., 2., 1., 4.];
        let stored = |v: &[f64]| match profile {
            Fp64 => CpuPrecisionValues::F64(v.to_vec()),
            _ => CpuPrecisionValues::F32(v.iter().map(|&x| x as f32).collect()),
        };
        // Only equal width permits overwriting the source. The first
        // accepted column would overwrite the large values before use.
        for width in [3, 4, 5] {
            let recipes = &family[..width];
            let mut calls = 0usize;
            let projected = project_uploaded_with_device_budget::<OrchestratorError>(
                profile,
                4,
                4,
                (stored(source), stored(&target)),
                recipes,
                DiscoveryBudget::default(),
                |recipe, centers, out| {
                    calls += 1;
                    let term = recipe.terms[0];
                    let col = term.column as usize;
                    assert!(col != 0 || !term.center || profile == Mixed);
                    let mean = term.center.then_some([0.0_f64, -0., 0., 18.][col]);
                    assert_eq!(centers[0].map(f64::to_bits), mean.map(f64::to_bits));
                    // Simulate a separate owner reading the original upload.
                    let values = rows.map(|row| mean.map_or(row[col], |m| row[col] - m));
                    match out {
                        DeviceSignal::F32(dst) => dst.copy_from_slice(&values.map(|v| v as f32)),
                        DeviceSignal::F64(dst) => dst.copy_from_slice(&values),
                    }
                    Ok(None)
                },
            )
            .unwrap();
            assert_eq!(calls, width - usize::from(profile != Mixed));
            if profile != Mixed {
                assert_eq!(projected.fits[1], Err(0));
            }
            let resident = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                4,
                4,
                source.to_vec(),
                target.to_vec(),
            )
            .unwrap();
            let core = project_discovery(resident, recipes).unwrap();
            for fit in [&projected.fits[2], &core.fits[2]] {
                assert_eq!(
                    fit.as_ref().unwrap()[0].map(f64::to_bits),
                    Some((-0.0_f64).to_bits())
                );
            }
            assert_eq!(projected.fits, core.fits);
            assert_eq!(projected.features, core.features);
            assert_eq!(projected.target, stored(&target));
        }
    }
}
