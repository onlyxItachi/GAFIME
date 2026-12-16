//! Exact labels matter even when the correction clips both scores to zero.
use super::*;
use gafime_orchestrator::plan::combos::select_adaptive_mi_bins_for_backend;

#[test]
fn exact_labels_keep_rare_values_and_both_signs_of_zero() {
    let next = f64::from_bits(1.0f64.to_bits() + 1);
    let values = [next, -0.0, 1.0, 0.0, -0.0, 0.0, -0.0, 0.0];
    assert_eq!(
        adaptive_bin_indices(&values, 4),
        (vec![2, 0, 1, 0, 0, 0, 0, 0], 3)
    );
    assert_eq!(adaptive_bin_indices(&[0.0, -0.0], 2), (vec![0, 0], 1));
    assert_eq!(adaptive_bin_indices::<f32>(&[], 2), (vec![], 0));
}

#[test]
fn midrank_keeps_crossing_ties_whole_and_compacts_skipped_bins() {
    // With four bins, the eleven threes occupy positions 3..=13. Their
    // midpoint 8 falls exactly in raw bin 2. Raw bin 1 stays empty.
    let mut values = [3.0; 16];
    values[..5].copy_from_slice(&[5.0, 2.0, 0.0, 1.0, 4.0]);
    let mut expected = vec![1; 16];
    expected[..5].copy_from_slice(&[2, 0, 0, 0, 2]);
    assert_eq!(adaptive_bin_indices(&values, 4), (expected, 3));
}

// The separate legacy Core helper retains the original sort/dedup, binary
// search and stable (value, row) ordering. Compare its labels directly and
// use the precision estimators below, since legacy reduction widths differ.
fn original_labels(values: &[f32], bins: u32) -> (Vec<usize>, usize) {
    crate::kernels::adaptive_bin_indices(values, bins, true)
}

#[test]
fn labels_match_original_on_both_sides_of_each_template() {
    for &bins in MI_TEMPLATE_BIN_LEVELS {
        for cardinality in [1, bins - 1, bins, bins + 1, bins * 5 + 1] {
            let mut x: Vec<_> = (0..cardinality).rev().map(|i| i as f32).collect();
            x.extend((0..257).map(|i| ((i * 73) % cardinality) as f32));
            x.extend([-0.0, 0.0, -0.0]);
            let (labels, count) = original_labels(&x, bins);
            let expected = (
                labels.into_iter().map(|v| v as u8).collect::<Vec<_>>(),
                count,
            );
            assert_eq!(adaptive_bin_indices(&x, bins), expected);
            let wide: Vec<_> = x.iter().copied().map(f64::from).collect();
            assert_eq!(adaptive_bin_indices(&wide, bins), expected);
        }
    }
}

#[test]
fn public_scores_match_original_bits_after_joint_filtering() {
    // A missing pair can cross the 8 * bins^2 density boundary. The
    // requested ceiling is a u32 even though the largest template is 96.
    for (rows, requested) in [
        (0, 0),
        (1, 2),
        (127, 4),
        (128, 4),
        (2049, 20),
        (73728, u32::MAX),
    ] {
        let mut x: Vec<_> = (0..rows).map(|i| ((i * 53) % 257) as f32).collect();
        let mut y: Vec<_> = x.iter().map(|v| (v / 4.0).floor()).collect();
        let bins = select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CPU, rows as u64, requested);
        let (a, nx) = original_labels(&x, bins);
        let (b, ny) = original_labels(&y, bins);
        let mut joint = vec![0u32; nx * ny];
        for (a, b) in a.into_iter().zip(b) {
            joint[a * ny + b] += 1;
        }
        let narrow = corrected_mi_f32(&joint, nx, ny, false);
        let wide = corrected_mi_f64(&joint, nx, ny, false);
        if rows > 1 {
            assert!(narrow > 0.0 && wide > 0.0);
        }
        x.extend([f32::MAX, f32::NEG_INFINITY, f32::NAN]);
        y.extend([f32::INFINITY, f32::MIN, 0.0]);
        let x64: Vec<_> = x.iter().copied().map(f64::from).collect();
        let y64: Vec<_> = y.iter().copied().map(f64::from).collect();
        assert_eq!(
            mutual_info_f32(&x, &y, requested).to_bits(),
            narrow.to_bits()
        );
        assert_eq!(
            mutual_info_mixed(&x, &y, requested).to_bits(),
            wide.to_bits()
        );
        assert_eq!(
            mutual_info_f64(&x64, &y64, requested).to_bits(),
            wide.to_bits()
        );
    }
}
