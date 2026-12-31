use gafime_orchestrator::{OrchestratorError, OrchestratorResult};

use crate::{
    matrix::CpuMatrix,
    precision::{CpuPrecisionMatrix, PrecisionProfile},
};

pub const MAX_INTERACTION_ARITY: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InteractionDiagnostic {
    pub overflow_row_count: u64,
    pub source_nonfinite: bool,
}

pub fn interaction_diagnostics(
    matrix: &CpuMatrix,
    combo_indices: &[u32],
    max_arity: usize,
    row_count: usize,
) -> OrchestratorResult<Vec<InteractionDiagnostic>> {
    if max_arity == 0 || max_arity > MAX_INTERACTION_ARITY {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostics require max_arity in 1..=5",
        ));
    }
    let expected = row_count
        .checked_mul(max_arity)
        .ok_or(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo shape overflows",
        ))?;
    if combo_indices.len() != expected {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo buffer has invalid length",
        ));
    }

    combo_indices
        .chunks_exact(max_arity)
        .map(|padded_combo| diagnose_combo(matrix, padded_combo))
        .collect()
}

/// Profile-aware interaction diagnostics for ABI 1.1 resident matrices.
///
/// The diagnostic follows the same pointwise lane as materialized interaction
/// arithmetic: fp32 and mixed multiply centered f32 storage, while fp64
/// multiplies f64 storage without a narrowing staging buffer. Candidate ids,
/// arity padding, and overflow counts remain integer structural metadata.
pub fn interaction_diagnostics_precision(
    matrix: &CpuPrecisionMatrix,
    combo_indices: &[u32],
    max_arity: usize,
    row_count: usize,
) -> OrchestratorResult<Vec<InteractionDiagnostic>> {
    validate_diagnostic_combo_shape(combo_indices, max_arity, row_count)?;
    // Profile dispatch occurs once for the batch. The row loops in the typed
    // helpers contain no profile/dtype branch.
    match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => combo_indices
            .chunks_exact(max_arity)
            .map(|padded_combo| diagnose_precision_combo_f32(matrix, padded_combo))
            .collect(),
        PrecisionProfile::Fp64 => combo_indices
            .chunks_exact(max_arity)
            .map(|padded_combo| diagnose_precision_combo_f64(matrix, padded_combo))
            .collect(),
    }
}

fn validate_diagnostic_combo_shape(
    combo_indices: &[u32],
    max_arity: usize,
    row_count: usize,
) -> OrchestratorResult<()> {
    if max_arity == 0 || max_arity > MAX_INTERACTION_ARITY {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostics require max_arity in 1..=5",
        ));
    }
    let expected = row_count
        .checked_mul(max_arity)
        .ok_or(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo shape overflows",
        ))?;
    if combo_indices.len() != expected {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo buffer has invalid length",
        ));
    }
    Ok(())
}

fn precision_combo_arity<'a>(
    matrix: &CpuPrecisionMatrix,
    padded_combo: &'a [u32],
) -> OrchestratorResult<&'a [u32]> {
    let arity = padded_combo
        .iter()
        .position(|&feature| feature == u32::MAX)
        .unwrap_or(padded_combo.len());
    if arity == 0
        || arity > MAX_INTERACTION_ARITY
        || padded_combo[arity..]
            .iter()
            .any(|&feature| feature != u32::MAX)
    {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo padding is malformed",
        ));
    }
    let combo = &padded_combo[..arity];
    if combo.iter().any(|&feature| feature >= matrix.cols()) {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic feature index is out of bounds",
        ));
    }
    Ok(combo)
}

fn diagnose_precision_combo_f32(
    matrix: &CpuPrecisionMatrix,
    padded_combo: &[u32],
) -> OrchestratorResult<InteractionDiagnostic> {
    let combo = precision_combo_arity(matrix, padded_combo)?;
    // The raw column can be entirely finite while its sum overflows. Use
    // the mean stored by this profile, including mixed's wider sum.
    let mut bad_feature = false;
    for &feature in combo {
        let col = feature as usize;
        let mean = matrix
            .column_mean_f32(col)
            .ok_or(OrchestratorError::InvalidPlan(
                "f32 interaction diagnostics received fp64 resident means",
            ))?;
        bad_feature |= matrix.column_has_nonfinite(col) || !mean.is_finite();
    }
    let source_nonfinite = matrix.target_has_nonfinite() || bad_feature;
    if combo.len() == 1 || bad_feature || prefix_product_bound_f32(matrix, combo)?.is_finite() {
        return Ok(InteractionDiagnostic {
            overflow_row_count: 0,
            source_nonfinite,
        });
    }
    let mut overflow_row_count = 0u64;
    for row in 0..matrix.rows() as usize {
        let mut product = 1.0f32;
        for &feature in combo {
            let feature = feature as usize;
            let column = matrix
                .column_f32(feature)
                .ok_or(OrchestratorError::InvalidPlan(
                    "f32 interaction diagnostics received fp64 resident storage",
                ))?;
            let mean = matrix
                .column_mean_f32(feature)
                .ok_or(OrchestratorError::InvalidPlan(
                    "f32 interaction diagnostics received fp64 resident means",
                ))?;
            product *= column[row] - mean;
            if !product.is_finite() {
                overflow_row_count += 1;
                break;
            }
        }
    }
    Ok(InteractionDiagnostic {
        overflow_row_count,
        source_nonfinite,
    })
}

fn diagnose_precision_combo_f64(
    matrix: &CpuPrecisionMatrix,
    padded_combo: &[u32],
) -> OrchestratorResult<InteractionDiagnostic> {
    let combo = precision_combo_arity(matrix, padded_combo)?;
    let mut bad_feature = false;
    for &feature in combo {
        let col = feature as usize;
        let mean = matrix
            .column_mean_f64(col)
            .ok_or(OrchestratorError::InvalidPlan(
                "fp64 interaction diagnostics received f32 resident means",
            ))?;
        bad_feature |= matrix.column_has_nonfinite(col) || !mean.is_finite();
    }
    let source_nonfinite = matrix.target_has_nonfinite() || bad_feature;
    if combo.len() == 1 || bad_feature || prefix_product_bound_f64(matrix, combo)?.is_finite() {
        return Ok(InteractionDiagnostic {
            overflow_row_count: 0,
            source_nonfinite,
        });
    }
    let mut overflow_row_count = 0u64;
    for row in 0..matrix.rows() as usize {
        let mut product = 1.0f64;
        for &feature in combo {
            let feature = feature as usize;
            let column = matrix
                .column_f64(feature)
                .ok_or(OrchestratorError::InvalidPlan(
                    "fp64 interaction diagnostics received f32 resident storage",
                ))?;
            let mean = matrix
                .column_mean_f64(feature)
                .ok_or(OrchestratorError::InvalidPlan(
                    "fp64 interaction diagnostics received f32 resident means",
                ))?;
            product *= column[row] - mean;
            if !product.is_finite() {
                overflow_row_count += 1;
                break;
            }
        }
    }
    Ok(InteractionDiagnostic {
        overflow_row_count,
        source_nonfinite,
    })
}

// Return the first nonfinite prefix, or the final absolute upper bound.
// Each factor uses the stored mean and rounded pointwise subtraction.
// Multiplication of magnitudes is monotone in the same precision. Preserve
// descriptor order and rounding at every step, including for mixed.
pub(crate) fn prefix_product_bound_f32(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
) -> OrchestratorResult<f32> {
    let mut bound = 1.0f32;
    for &feature in combo {
        let bound_component = matrix.column_centered_abs_max_f32(feature as usize).ok_or(
            OrchestratorError::InvalidPlan(
                "f32 interaction diagnostics received fp64 centered bounds",
            ),
        )?;
        bound *= bound_component;
        if !bound.is_finite() {
            break;
        }
    }
    Ok(bound)
}

pub(crate) fn prefix_product_bound_f64(
    matrix: &CpuPrecisionMatrix,
    combo: &[u32],
) -> OrchestratorResult<f64> {
    let mut bound = 1.0f64;
    for &feature in combo {
        let bound_component = matrix.column_centered_abs_max_f64(feature as usize).ok_or(
            OrchestratorError::InvalidPlan(
                "fp64 interaction diagnostics received f32 centered bounds",
            ),
        )?;
        bound *= bound_component;
        if !bound.is_finite() {
            break;
        }
    }
    Ok(bound)
}

fn diagnose_combo(
    matrix: &CpuMatrix,
    padded_combo: &[u32],
) -> OrchestratorResult<InteractionDiagnostic> {
    let arity = padded_combo
        .iter()
        .position(|&feature| feature == u32::MAX)
        .unwrap_or(padded_combo.len());
    if arity == 0
        || arity > MAX_INTERACTION_ARITY
        || padded_combo[arity..]
            .iter()
            .any(|&feature| feature != u32::MAX)
    {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic combo padding is malformed",
        ));
    }
    let combo = &padded_combo[..arity];
    if combo.iter().any(|&feature| feature >= matrix.cols()) {
        return Err(OrchestratorError::InvalidPlan(
            "interaction diagnostic feature index is out of bounds",
        ));
    }

    let bad_feature = combo.iter().any(|&feature| {
        let col = feature as usize;
        matrix.column_has_nonfinite(col) || !matrix.column_mean(col).is_finite()
    });
    let source_nonfinite = matrix.target_has_nonfinite() || bad_feature;
    if arity == 1 || bad_feature || prefix_product_is_f32_bounded(matrix, combo) {
        return Ok(InteractionDiagnostic {
            overflow_row_count: 0,
            source_nonfinite,
        });
    }

    let mut overflow_row_count = 0u64;
    for row in 0..matrix.rows() as usize {
        let mut product = 1.0f32;
        for &feature in combo {
            let feature = feature as usize;
            let centered = matrix.value(row, feature) - matrix.column_mean(feature);
            product *= centered;
            if !product.is_finite() {
                overflow_row_count += 1;
                break;
            }
        }
    }
    Ok(InteractionDiagnostic {
        overflow_row_count,
        source_nonfinite,
    })
}

fn prefix_product_is_f32_bounded(matrix: &CpuMatrix, combo: &[u32]) -> bool {
    // Match each rounding in the pointwise recurrence. For nonnegative
    // magnitudes the same-lane multiply is monotone. A wider bound can miss
    // an upward-rounded intermediate followed by overflow.
    let mut bound = 1.0f32;
    for &feature in combo {
        bound *= matrix.column_centered_abs_max(feature as usize);
        if !bound.is_finite() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix_from_columns(columns: &[Vec<f32>], target: Vec<f32>) -> CpuMatrix {
        let rows = target.len();
        let cols = columns.len();
        let features = (0..rows)
            .flat_map(|row| columns.iter().map(move |column| column[row]))
            .collect();
        CpuMatrix::from_row_major(rows as u64, cols as u32, features, target).unwrap()
    }

    fn padded_combo(arity: usize) -> Vec<u32> {
        (0..arity as u32)
            .chain(std::iter::repeat_n(u32::MAX, MAX_INTERACTION_ARITY - arity))
            .collect()
    }

    #[test]
    fn safe_arity_one_through_five_prove_zero_overflow() {
        let values = vec![-10_000.0, -100.0, 100.0, 10_000.0];
        let matrix = matrix_from_columns(
            &std::iter::repeat_n(values, MAX_INTERACTION_ARITY).collect::<Vec<_>>(),
            vec![0.0, 1.0, 2.0, 3.0],
        );
        for arity in 1..=MAX_INTERACTION_ARITY {
            let actual = interaction_diagnostics(&matrix, &padded_combo(arity), 5, 1).unwrap()[0];
            assert_eq!(actual, InteractionDiagnostic::default(), "arity={arity}");
        }
    }

    #[test]
    fn risky_arity_two_through_five_count_partial_and_all_overflow_exactly() {
        for (arity, scale) in [(2, 1.0e20), (3, 1.0e13), (4, 1.0e10), (5, 1.0e8)] {
            let partial = vec![-scale, -1.0, 1.0, scale];
            let matrix = matrix_from_columns(
                &std::iter::repeat_n(partial, arity).collect::<Vec<_>>(),
                vec![0.0; 4],
            );
            assert_eq!(
                interaction_diagnostics(&matrix, &padded_combo(arity), 5, 1).unwrap()[0],
                InteractionDiagnostic {
                    overflow_row_count: 2,
                    source_nonfinite: false,
                },
                "partial overflow arity={arity}"
            );

            let all = vec![-scale, scale];
            let matrix = matrix_from_columns(
                &std::iter::repeat_n(all, arity).collect::<Vec<_>>(),
                vec![0.0; 2],
            );
            assert_eq!(
                interaction_diagnostics(&matrix, &padded_combo(arity), 5, 1).unwrap()[0]
                    .overflow_row_count,
                2,
                "all overflow arity={arity}"
            );
        }
    }

    #[test]
    fn zero_prefix_does_not_hide_later_centered_subtraction_overflow() {
        let matrix = matrix_from_columns(
            &[vec![0.0, 0.0, 0.0], vec![f32::MAX, -f32::MAX, -f32::MAX]],
            vec![0.0; 3],
        );
        assert_eq!(
            interaction_diagnostics(&matrix, &[0, 1], 2, 1).unwrap()[0],
            InteractionDiagnostic {
                overflow_row_count: 1,
                source_nonfinite: false,
            }
        );
    }

    #[test]
    fn source_nonfinite_is_separate_from_finite_input_overflow() {
        let mut source = vec![-1.0e8, 1.0e8];
        source[0] = f32::NAN;
        let matrix = matrix_from_columns(
            &std::iter::repeat_n(source, MAX_INTERACTION_ARITY).collect::<Vec<_>>(),
            vec![0.0, 1.0],
        );
        assert_eq!(
            interaction_diagnostics(&matrix, &padded_combo(5), 5, 1).unwrap()[0],
            InteractionDiagnostic {
                overflow_row_count: 0,
                source_nonfinite: true,
            }
        );

        let finite = vec![-1.0e8, 1.0e8];
        let matrix = matrix_from_columns(
            &std::iter::repeat_n(finite, MAX_INTERACTION_ARITY).collect::<Vec<_>>(),
            vec![f32::NAN, 1.0],
        );
        assert_eq!(
            interaction_diagnostics(&matrix, &padded_combo(5), 5, 1).unwrap()[0],
            InteractionDiagnostic {
                overflow_row_count: 2,
                source_nonfinite: true,
            }
        );
    }

    #[test]
    fn precision_diagnostics_follow_the_profile_pointwise_lane() {
        // The centered product is 1e40: it overflows binary32 but is finite in
        // binary64. Mixed is intentionally f32 pointwise/storage, whereas
        // fp64 must not be quantized into that f32 overflow path.
        let features = vec![1.0e20f64, 1.0e20, -1.0e20, -1.0e20];
        let target = vec![0.0f64, 1.0];
        let mixed = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Mixed,
            2,
            2,
            features.clone(),
            target.clone(),
        )
        .unwrap();
        let fp64 =
            CpuPrecisionMatrix::from_row_major_f64(PrecisionProfile::Fp64, 2, 2, features, target)
                .unwrap();
        let combo = [0, 1];
        assert_eq!(
            interaction_diagnostics_precision(&mixed, &combo, 2, 1).unwrap()[0].overflow_row_count,
            2
        );
        assert_eq!(
            interaction_diagnostics_precision(&fp64, &combo, 2, 1).unwrap()[0].overflow_row_count,
            0
        );
    }

    #[test]
    fn prefix_bound_includes_pointwise_rounding() {
        let [a, b, c] = [0x5480_0800, 0x5480_0801, 0x557f_e000].map(f32::from_bits);
        assert!(f64::from(a) * f64::from(b) * f64::from(c) < f64::from(f32::MAX));
        assert!((a * b).is_finite() && (a * b * c).is_infinite());
        let features = vec![a, b, c, -a, -b, -c];
        let legacy = CpuMatrix::from_row_major(2, 3, features.clone(), vec![0., 1.]).unwrap();
        let expected = [InteractionDiagnostic {
            source_nonfinite: false,
            overflow_row_count: 2,
        }];
        assert_eq!(
            interaction_diagnostics(&legacy, &[0, 1, 2], 3, 1).unwrap(),
            expected
        );
        for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed] {
            let matrix = CpuPrecisionMatrix::from_row_major_f32(
                profile,
                2,
                3,
                features.clone(),
                vec![0., 1.],
            )
            .unwrap();
            assert_eq!(
                interaction_diagnostics_precision(&matrix, &[0, 1, 2], 3, 1).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn empty_batches_keep_the_descriptor_width_contract() {
        let legacy = matrix_from_columns(&[vec![1., 2.]], vec![0., 1.]);
        let typed = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            2,
            1,
            vec![1., 2.],
            vec![0., 1.],
        )
        .unwrap();
        assert!(interaction_diagnostics(&legacy, &[], 1, 0)
            .unwrap()
            .is_empty());
        assert!(interaction_diagnostics_precision(&typed, &[], 1, 0)
            .unwrap()
            .is_empty());
        for width in [0, MAX_INTERACTION_ARITY + 1] {
            assert!(interaction_diagnostics(&legacy, &[], width, 0).is_err());
            assert!(interaction_diagnostics_precision(&typed, &[], width, 0).is_err());
        }
        assert!(interaction_diagnostics(&legacy, &[0], 1, 0).is_err());
        assert!(interaction_diagnostics_precision(&typed, &[0], 1, 0).is_err());
    }

    #[test]
    fn overflowed_mean_is_a_source_even_for_finite_unaries() {
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let max = if profile == PrecisionProfile::Fp64 {
                f64::MAX
            } else {
                f64::from(f32::MAX)
            };
            let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                2,
                2,
                vec![max, 1.0, max, -1.0],
                vec![1., 2.],
            )
            .unwrap();
            let combos = [0, u32::MAX, 1, u32::MAX, 0, 1, 1, 0];
            let affected = InteractionDiagnostic {
                overflow_row_count: 0,
                source_nonfinite: profile != PrecisionProfile::Mixed,
            };
            assert!(!matrix.column_has_nonfinite(0));
            assert!(!matrix.column_facts(0).unwrap().has_nonfinite);
            assert_eq!(
                interaction_diagnostics_precision(&matrix, &combos, 2, 4).unwrap(),
                [
                    affected,
                    InteractionDiagnostic::default(),
                    affected,
                    affected
                ]
            );
            matrix.replace_target_f64(vec![f64::NAN, 0.]).unwrap();
            assert_eq!(
                interaction_diagnostics_precision(&matrix, &combos, 2, 4).unwrap(),
                [InteractionDiagnostic {
                    source_nonfinite: true,
                    overflow_row_count: 0
                }; 4],
            );
        }
    }

    #[test]
    fn target_flag_keeps_real_finite_mean_overflow_counts() {
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let max = if profile == PrecisionProfile::Fp64 {
                f64::MAX
            } else {
                f64::from(f32::MAX)
            };
            let m = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                3,
                2,
                vec![max, 1., -max, -1., -max, 0.],
                vec![f64::NAN, 1., 2.],
            )
            .unwrap();
            assert_eq!(
                interaction_diagnostics_precision(&m, &[0, 1], 2, 1).unwrap(),
                [InteractionDiagnostic {
                    source_nonfinite: true,
                    overflow_row_count: 1
                }]
            );
        }
    }

    #[test]
    fn fp64_diagnostics_accept_adjacent_values_without_an_f32_staging_buffer() {
        let base = 1.0f64;
        let next = f64::from_bits(base.to_bits() + 1);
        assert_eq!(base as f32, next as f32);
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            2,
            2,
            vec![base, next, next, base],
            vec![0.0, 1.0],
        )
        .unwrap();
        let diagnostic = interaction_diagnostics_precision(&matrix, &[0, 1], 2, 1).unwrap()[0];
        assert_eq!(diagnostic.overflow_row_count, 0);
        assert!(!diagnostic.source_nonfinite);
    }
}
