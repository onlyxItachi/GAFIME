use super::*;
use crate::common::MetricValuesRef;

// Repeated metric IDs and candidate IDs are deliberate. A requested metric
// is a column index, and a candidate ID need not break the last tie.
const METRICS: [u32; 4] = [
    GAFIME_METRIC_PEARSON,
    GAFIME_METRIC_R2,
    GAFIME_METRIC_SPEARMAN,
    GAFIME_METRIC_PEARSON,
];

struct Rows<'a> {
    ids: &'a [u64],
    values: MetricValuesRef<'a>,
}

impl ResultTableView for Rows<'_> {
    fn row_count(&self) -> usize {
        self.ids.len()
    }

    fn metric_count(&self) -> usize {
        METRICS.len()
    }

    fn metric_values(&self) -> MetricValuesRef<'_> {
        self.values
    }

    fn candidate_ids(&self) -> &[u64] {
        self.ids
    }

    fn max_arity(&self) -> usize {
        1
    }

    fn combo_indices(&self) -> &[u32] {
        unreachable!()
    }

    fn ranks(&self) -> &[u32] {
        unreachable!()
    }

    fn flags(&self) -> u32 {
        unreachable!()
    }
}

fn check_all_prefixes(scores: &[[f64; 4]], ids: &[u64]) {
    let limits: Vec<_> = (0..=ids.len()).chain([usize::MAX]).collect();
    check_prefixes(scores, ids, &limits);
}

fn check_prefixes(scores: &[[f64; 4]], ids: &[u64], limits: &[usize]) {
    let narrow: Vec<f32> = scores.as_flattened().iter().map(|&v| v as f32).collect();
    for values in [
        MetricValuesRef::F32(&narrow),
        MetricValuesRef::F64(scores.as_flattened()),
    ] {
        let table = Rows { ids, values };
        // Widen only after rounding to the public score lane. This oracle
        // sorts complete keys without using either production comparator.
        let visible: Vec<f64> = match values {
            MetricValuesRef::F32(v) => v.iter().copied().map(f64::from).collect(),
            MetricValuesRef::F64(v) => v.to_vec(),
        };
        for metric in [None, Some(0usize), Some(1), Some(2), Some(3)] {
            let mut ranked = Vec::new();
            for (row, m) in visible.as_chunks::<4>().0.iter().enumerate() {
                let score = match metric {
                    None => [m[0].abs(), m[1], m[2].abs(), m[3].abs()]
                        .into_iter()
                        .filter(|v| v.is_finite())
                        .reduce(f64::max),
                    Some(column) => Some(m[column]).filter(|v| v.is_finite()),
                };
                if let Some(score) = score {
                    ranked.push((score, ids[row], row));
                }
            }
            for descending in [false, true] {
                ranked.sort_by(|a, b| {
                    let order = a.0.partial_cmp(&b.0).unwrap();
                    let order = if descending { order.reverse() } else { order };
                    order.then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
                });
                let full: Vec<usize> = ranked.iter().map(|item| item.2).collect();
                for &limit in limits {
                    let selected =
                        bounded_ranked_indices(&table, &METRICS, metric, descending, limit);
                    assert_eq!(
                        selected,
                        full[..limit.min(full.len())],
                        "metric={metric:?}, descending={descending}, limit={limit}"
                    );
                }
            }
        }
    }
}

#[test]
fn finite_ties_and_mixed_validity_match_independent_full_sort() {
    let invalid = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    check_all_prefixes(&[], &[]);
    check_all_prefixes(&[invalid; 9], &[0; 9]);

    let mut scores = Vec::new();
    let mut ids = Vec::new();
    for i in 0u64..137 {
        let v = ((i * 73) % 19) as f64 / 16.0 - 0.5;
        scores.push(match i % 9 {
            0 => invalid,
            1 => [-0.0, 0.0, -0.0, 0.0],
            2 => [0.0, -0.0, 0.0, -0.0],
            3 => [f64::NAN, v, f64::INFINITY, -v],
            4 => [0.5, f64::NAN, -v, f64::NEG_INFINITY],
            5 => [0.5 + f64::EPSILON, v, 0.0, v],
            _ => [v, v * v, -v, 0.25],
        });
        ids.push(u64::MAX - (i * 23 % 13));
    }
    check_all_prefixes(&scores, &ids);
}

#[test]
fn increasing_decreasing_and_equal_scores_match_every_prefix() {
    let ids: Vec<_> = (0u64..65).rev().collect();
    let ordered: Vec<_> = (0..65).map(|i| [f64::from(i) / 64.0; 4]).collect();
    check_all_prefixes(&ordered, &ids);
    check_all_prefixes(&[[0.0; 4]; 65], &ids);
}

#[test]
fn full_population_requires_disjoint_ordered_runs_to_rotate() {
    let compare = |a: usize, b: usize| a.cmp(&b);
    let mut rotated = [3, 4, 5, 0, 1, 2];
    assert!(order_ranked_runs(&mut rotated, &compare));
    assert_eq!(rotated, [0, 1, 2, 3, 4, 5]);
    for original in [[2, 3, 5, 0, 1, 4], [3, 4, 5, 1, 0, 2]] {
        let mut overlapping = original;
        assert!(!order_ranked_runs(&mut overlapping, &compare));
        assert_eq!(overlapping, original);
    }
}

#[test]
fn interrupted_runs_reconsider_the_first_break_after_wraps_and_skips() {
    let ids = [7; 241];
    let limits = [65, 67, 96];
    let mut scores: Vec<_> = (0..241).map(|i| [f64::from(i) / 256.0; 4]).collect();
    for i in [3, 86, 172] {
        scores[i] = [f64::NAN; 4];
    }
    check_prefixes(&scores, &ids, &limits);
    // Descending, the last row beats the cutoff but is no new best.
    scores[240] = [230.5 / 256.0; 4];
    check_prefixes(&scores, &ids, &limits);
    // Ascending, a late improvement interrupts a long series of rejects.
    scores[233] = [1.5 / 256.0; 4];
    check_prefixes(&scores, &ids, &limits);
}

#[test]
fn near_full_prefixes_straddle_the_logarithmic_tail_budget() {
    let ids = [0; 72];
    let mut scores = [[0.0; 4]; 72];
    scores[..19].fill([1.0; 4]);
    scores[65..].fill([0.5; 4]);
    // K=65 leaves 5, 6 or 7 replacements. Ascending order requires
    // rotating the two initial runs before inserting the middle scores.
    for n in 70..=72 {
        check_prefixes(&scores[..n], &ids[..n], &[64, 65, 66]);
    }
}

#[test]
fn cutoff_and_large_prefixes_match_full_order_for_runs_and_ties() {
    const N: usize = 1025;
    let limits = [63, 64, 65, N / 2, N - 1, N, N + 1];
    let ids: Vec<_> = (0..N as u64).collect();
    let increasing: Vec<_> = ids.iter().map(|&i| [i as f64 / 1024.0; 4]).collect();
    check_prefixes(&increasing, &ids, &limits);
    // Unary then pair rows, in opposite orders for signed ascending
    // Pearson and the descending default. Equal IDs reach the row tie.
    let mut scores = vec![[0.0; 4]; N];
    scores[..71].fill([1.0; 4]);
    check_prefixes(&scores, &[0; N], &limits);
    // The second run now overlaps the first. A score-only rotation
    // would put some of the equal rows in the wrong order.
    scores[N - 3] = [f64::NAN; 4];
    scores[N - 2..].fill([1.0; 4]);
    check_prefixes(&scores, &[0; N], &limits);
}
