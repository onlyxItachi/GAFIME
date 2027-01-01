use super::*;
use crate::recipes::{self, Recipe, Term, Transform};
use MetricKernel::{MutualInfo, Spearman};
use PrecisionProfile::{Fp32, Fp64, Mixed};

// Independent population: 32 low-low and 32 high-high, no other cells.
fn expected_mi(profile: PrecisionProfile) -> f64 {
    let counts = [32u32, 0, 0, 32];
    match profile {
        Fp32 => f64::from(corrected_mi_f32(&counts, 2, 2, false)),
        Mixed | Fp64 => corrected_mi_f64(&counts, 2, 2, false),
    }
}

#[test]
fn accepted_fits_keep_their_own_ties_and_leave_resident_ranges_cold() {
    let unary = |column, transform| Recipe {
        terms: vec![Term {
            column,
            transform,
            center: false,
        }],
        combiners: vec![],
        output: Transform::Identity,
    };
    let metrics = &[Spearman, MutualInfo, MutualInfo, Spearman];
    for profile in [Fp32, Mixed, Fp64] {
        let mut m = CpuPrecisionMatrix::from_row_major_f64(
            profile,
            64,
            2,
            [-1., -1., 1., 0., -1., 1., 1., -0.].repeat(16),
            [1., -1.].repeat(32),
        )
        .unwrap();
        // The first square is constant despite both source signs.
        let constant = unary(0, Transform::Square);
        let rejected = unary(1, Transform::Log);
        let cold = recipes::score(&m, &[constant, rejected], metrics, 4).unwrap();
        assert!(cold[0].as_ref().unwrap().1.iter().all(|x| x.to_bits() == 0));
        assert_eq!(cold[1], Err(0));
        assert!(m.can_reuse_projection());

        let square = [unary(1, Transform::Square)];
        let first = recipes::score(&m, &square, metrics, 4).unwrap();
        let mi = expected_mi(profile);
        assert!(mi > 0.);
        assert_eq!(first[0].as_ref().unwrap().1, [1., mi, mi, 1.]);
        assert!(m.adaptive_target().get().is_some());
        m.replace_target_f64(vec![2.; 64]).unwrap();
        let updated = recipes::score(&m, &square, metrics, 4).unwrap();
        assert!(updated[0]
            .as_ref()
            .unwrap()
            .1
            .iter()
            .all(|x| x.to_bits() == 0));
        assert!(m.can_reuse_projection());
    }
}

#[test]
fn typed_prefix_order_and_current_target_control_product_membership() {
    for profile in [Fp32, Mixed, Fp64] {
        let big = 2.0f64.powi(if profile == Fp64 { 600 } else { 80 });
        let small = big.recip();
        // Exact zero means in every profile. In the first two rows only,
        // (big * big) * small overflows; (big * small) * big is finite.
        let mut x = vec![big, big, small, -big, -big, -small];
        x.extend([1., 1., small, -1., -1., -small].repeat(32));
        let mut y = [1., -1.].repeat(33);
        y[..2].reverse();
        let mut m = CpuPrecisionMatrix::from_row_major_f64(profile, 66, 3, x, y.clone()).unwrap();
        let overflow = [0, 1, 2];
        let bounded = [0, 2, 1];
        assert!(!normal_product_bound(&m, &overflow));
        assert!(normal_product_bound(&m, &bounded));
        let score =
            |matrix: &CpuPrecisionMatrix, combo: &[u32]| match score_precision_continuous_combo(
                matrix,
                combo,
                &[MutualInfo, Spearman],
                4,
                false,
            )
            .unwrap()
            {
                CpuPrecisionValues::F32(v) => [f64::from(v[0]), f64::from(v[1])],
                CpuPrecisionValues::F64(v) => [v[0], v[1]],
            };
        let paired = [expected_mi(profile), 1.];
        assert_eq!(score(&m, &overflow), paired);
        assert!(m.can_reuse_projection());
        assert_ne!(score(&m, &bounded), paired);
        assert!(m.adaptive_target().get().is_some());
        assert_eq!(score(&m, &overflow), paired);
        y[..2].fill(f64::NAN);
        m.replace_target_f64(y).unwrap();
        assert_eq!(score(&m, &bounded), paired);
        assert!(m.can_reuse_projection());
    }
}

#[test]
fn an_arbitrary_observed_slice_does_not_inherit_a_finite_proof() {
    let y = [1., -1.].repeat(33);
    let mut x = y.clone();
    x[0] = f64::INFINITY;
    x[1] = f64::NAN;
    let m = CpuPrecisionMatrix::from_row_major_f64(Fp64, 66, 1, y.clone(), y).unwrap();
    let scorer = ObservedScorer::new(&m, &[MutualInfo, Spearman], false, true);
    let mut scratch = PrecisionScoreScratch::new(Fp64);
    let scores = scorer
        .score_signal(CpuPrecisionSlice::F64(&x), 4, &mut scratch)
        .unwrap();
    assert_eq!(scores.as_f64().unwrap(), &[expected_mi(Fp64), 1.]);
    assert!(m.can_reuse_projection());

    let owner = Some(TargetOwner::Resident {
        matrix: &m,
        ranks: None,
        finite_signal: true,
    });
    let y = m.target_f64().unwrap();
    assert!(!complete_adaptive_pair(owner, y.len() - 1));
    let stats = adaptive_scores::<f64, f64>(
        y,
        y,
        4,
        None,
        |_, _| panic!("copied complete pairs"),
        true,
        owner,
    );
    assert_eq!(stats.spearman, Some(1.));
    assert!(stats.mi > 0.);
}
