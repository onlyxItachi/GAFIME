//! Reuse must agree with the full projection, including column summaries.
use super::*;
use PrecisionProfile::{Fp32, Fp64, Mixed};

fn identity(column: u32) -> Recipe {
    Recipe {
        terms: vec![Term {
            column,
            transform: Transform::Identity,
            center: false,
        }],
        combiners: vec![],
        output: Transform::Identity,
    }
}

fn address(v: CpuPrecisionSlice<'_>) -> usize {
    match v {
        CpuPrecisionSlice::F32(x) => x.as_ptr() as usize,
        CpuPrecisionSlice::F64(x) => x.as_ptr() as usize,
    }
}

fn bits(v: CpuPrecisionSlice<'_>) -> Vec<u64> {
    match v {
        CpuPrecisionSlice::F32(x) => x.iter().map(|v| u64::from(v.to_bits())).collect(),
        CpuPrecisionSlice::F64(x) => x.iter().map(|v| v.to_bits()).collect(),
    }
}

fn compare(x: &CpuPrecisionMatrix, rebuilt: &CpuPrecisionMatrix) {
    assert_eq!(x, rebuilt);
    assert_eq!(bits(x.target()), bits(rebuilt.target()));
    for j in 0..x.cols() as usize {
        assert_eq!(bits(x.column(j)), bits(rebuilt.column(j)));
        let facts = |m: &CpuPrecisionMatrix| {
            (
                m.column_mean_f32(j).map(f32::to_bits),
                m.column_mean_f64(j).map(f64::to_bits),
                m.column_centered_abs_max_f32(j).map(f32::to_bits),
                m.column_centered_abs_max_f64(j).map(f64::to_bits),
                m.column_facts(j)
                    .unwrap()
                    .finite_range
                    .unwrap()
                    .map(f64::to_bits),
            )
        };
        assert_eq!(facts(x), facts(rebuilt));
    }
}

#[test]
fn identity_adopts_compact_columns_and_keeps_rebuild_bits() {
    let declarations: Vec<_> = (0..5).map(identity).collect();
    for p in [Fp32, Mixed, Fp64] {
        let max = if p == Fp64 { f64::MAX } else { f32::MAX as f64 };
        let x = vec![
            -0.,
            0.,
            max,
            16777216.,
            1.0 + f64::EPSILON,
            0.,
            -0.,
            max,
            1.,
            1.,
            0.,
            -0.,
            max,
            -16777216.,
            -1.,
        ];
        let matrix = CpuPrecisionMatrix::from_row_major_f64(p, 3, 5, x, vec![3., -0., 1.]).unwrap();
        let feature = address(matrix.column(0));
        let target = address(matrix.target());
        // Rebuild the same input via the incumbent fitter and layout.
        let features = if p == Fp64 {
            CpuPrecisionValues::F64(
                resident_columns::<f64>(&matrix, &declarations, 3)
                    .unwrap()
                    .0,
            )
        } else {
            CpuPrecisionValues::F32(
                resident_columns::<f32>(&matrix, &declarations, 3)
                    .unwrap()
                    .0,
            )
        };
        let rebuilt = CpuPrecisionMatrix::from_projected_columns(
            p,
            3,
            5,
            features,
            matrix.clone().into_target(),
        )
        .unwrap();
        let n = if p == Fp64 { 120 } else { 60 };
        let result =
            project_resident_discovery(matrix, &declarations, DiscoveryBudget::new(n).unwrap())
                .unwrap()
                .unwrap();
        assert_eq!(result.fits, vec![Ok(vec![None]); 5]);
        assert_eq!(address(result.matrix.column(0)), feature);
        assert_eq!(address(result.matrix.target()), target);
        compare(&result.matrix, &rebuilt);
    }
}

fn matrix(p: PrecisionProfile) -> CpuPrecisionMatrix {
    CpuPrecisionMatrix::from_row_major_f64(
        p,
        4,
        2,
        vec![1., -2., 3., 4., 5., 6., 7., 8.],
        vec![2., 3., 1., 4.],
    )
    .unwrap()
}

fn copied(input: CpuPrecisionMatrix, recipes: &[Recipe]) -> ResidentDiscovery {
    let feature = address(input.column(0));
    let result = project_resident_discovery(input, recipes, DiscoveryBudget::default())
        .unwrap()
        .unwrap();
    assert_ne!(address(result.matrix.column(0)), feature);
    if result.fits.iter().all(Result::is_ok) {
        assert!(result.matrix.can_reuse_projection());
    }
    result
}

#[test]
fn structural_changes_or_invalid_rows_go_through_fitting() {
    for p in [Fp32, Mixed, Fp64] {
        let mut centered = identity(1);
        centered.terms[0].center = true;
        let mut squared = identity(1);
        squared.output = Transform::Square;
        let mut rooted = identity(1);
        rooted.terms[0].transform = Transform::Sqrt;
        copied(matrix(p), &[identity(1), identity(0)]);
        copied(matrix(p), &[identity(0), identity(0)]);
        copied(matrix(p), &[identity(0)]);
        copied(matrix(p), &[identity(0), squared]);
        let x = copied(matrix(p), &[identity(0), centered]);
        assert_eq!(x.fits[1], Ok(vec![Some(4.)]));
        // A partially rejected family retains the original reservation.
        let x = copied(matrix(p), &[identity(0), rooted]);
        assert_eq!(x.fits[1], Err(0));
        assert!(!x.matrix.can_reuse_projection());
        copied(x.matrix, &[identity(0)]);
        let invalid = CpuPrecisionMatrix::from_row_major_f64(
            p,
            2,
            2,
            vec![1., 2., f64::INFINITY, -0.],
            vec![1., 2.],
        )
        .unwrap();
        let x = copied(invalid, &[identity(0), identity(1)]);
        assert_eq!(x.fits, [Err(1), Ok(vec![None])]);
    }
}

#[test]
fn preserve_cold_target_state_and_validation_precedence() {
    let family = [identity(0), identity(1)];
    for p in [Fp32, Mixed, Fp64] {
        let m = matrix(p);
        if p == Fp64 {
            m.finite_unary_ranges_f64(0).unwrap();
        } else {
            m.finite_unary_ranges_f32(0).unwrap();
        }
        assert!(!m.can_reuse_projection());
        copied(m, &family);
        let m = matrix(p);
        score(&m, &family, &[MetricKernel::MutualInfo], 8).unwrap();
        assert!(m.adaptive_target().get().is_some());
        assert!(!m.can_reuse_projection());
        let mut m = copied(m, &family).matrix;
        assert!(m.adaptive_target().get().is_none());
        m.replace_target_f64(vec![0., f64::NAN, 2., 3.]).unwrap();
        let n = if p == Fp64 { 64 } else { 32 };
        assert!(matches!(
            project_resident_discovery(m.clone(), &family, DiscoveryBudget::new(n - 1).unwrap()),
            Err(OrchestratorError::InvalidPlan(
                "recipe projection_bytes budget exceeded"
            ))
        ));
        assert!(matches!(
            project_resident_discovery(m, &family, DiscoveryBudget::new(n).unwrap()),
            Err(OrchestratorError::InvalidPlan(
                "recipe scoring requires a finite target"
            ))
        ));
    }
}
