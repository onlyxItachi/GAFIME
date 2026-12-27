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
                for limit in (0..=ids.len()).chain([usize::MAX]) {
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
