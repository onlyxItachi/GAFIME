//! One private test. A single Rayon worker owns the log and all draws.
use super::*;
use gafime_types::{
    GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2, GAFIME_METRIC_SPEARMAN,
};
use std::cell::RefCell;

#[derive(Default)]
struct Draw {
    index: u32,
    seed: u64,
    slots: usize,
    columns: Vec<u32>,
    events: Vec<[usize; 3]>, // directed physical key, entry state, executed sites
    maxima: Vec<u64>,
    active: bool,
}

thread_local! {
    static LOG: RefCell<Option<Vec<Draw>>> = const { RefCell::new(None) };
}

pub(crate) fn start(index: u32, seed: u64) {
    LOG.with_borrow_mut(|log| {
        if let Some(rows) = log {
            assert!(rows.last().is_none_or(|d| !d.maxima.is_empty()));
            rows.push(Draw { index, seed, ..Draw::default() });
        }
    });
}

fn current(f: impl FnOnce(&mut Draw)) {
    LOG.with_borrow_mut(|log| {
        if let Some(rows) = log {
            f(rows.last_mut().unwrap());
        }
    });
}

pub(crate) struct Pair;

pub(crate) fn pair(combo: &[u32], slots: usize, ids: &[u32], warm: Option<bool>) -> Pair {
    current(|d| {
        let &[a, b] = combo else { panic!("expected pair") };
        assert!(a < 128 && b < 128 && a != b && !d.active && d.maxima.is_empty());
        if d.events.is_empty() {
            d.slots = slots;
            d.columns = ids.to_vec();
        }
        assert_eq!((d.slots, d.columns.as_slice()), (slots, ids));
        let key = (127 * a + b - u32::from(a < b)) as usize;
        d.events.push([key, warm.map_or(0, |v| 1 + usize::from(v)), 0]);
        d.active = true;
    });
    Pair
}

impl Drop for Pair {
    fn drop(&mut self) {
        current(|d| {
            assert!(d.active);
            d.active = false;
        });
    }
}

pub(crate) fn hit(site: usize) {
    current(|d| {
        if d.active {
            let flags = &mut d.events.last_mut().unwrap()[2];
            assert_eq!(*flags & site, 0, "duplicate site in one pair");
            *flags |= site;
        }
    });
}

pub(crate) fn finish(maxima: &[f64]) {
    current(|d| {
        assert!(!d.active && d.events.len() == 6 && d.maxima.is_empty());
        assert!(maxima.iter().all(|v| v.is_finite()));
        d.maxima = maxima.iter().map(|v| v.to_bits()).collect();
    });
}

fn run(name: &str, bytes: &[u8], prefix: bool, width: usize, draws: u32) {
    let n = bytes.len() / (129 * 4);
    assert_eq!(bytes.len(), 129 * 4 * n);
    let mut words = bytes.chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().unwrap()));
    let x = words.by_ref().take(n * 128).collect();
    let matrix = CpuPrecisionMatrix::from_row_major_f32(
        PrecisionProfile::Mixed, n as u64, 128, x, words.collect(),
    ).unwrap();
    let pool = if prefix { [0, 1, 2, 3, 4, 5] } else { [38, 42, 47, 68, 87, 125] };
    let search = AdaptiveSearchSpec {
        unary_features: &pool, candidate_feature_count: if prefix { 6 } else { 128 },
        max_arity: 2, max_combinations_per_arity: 6, top_features_for_higher_arity: 4,
        planning_seed_words: &[62],
    };
    let params = SignificanceParams {
        permutation_tests: draws, num_repeats: 1, random_seed: 62,
        mi_bins: 96, mi_approximate: width == 4, backend_kind: GAFIME_BACKEND_CPU,
    };
    use MetricKernel::*;
    let metrics = &[Spearman, MutualInfo, Pearson, R2][..width];
    let metric_ids = [GAFIME_METRIC_SPEARMAN, GAFIME_METRIC_MUTUAL_INFO,
                      GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2];
    // A single observed row is sufficient to run all adaptive null draws.
    let combo = vec![pool[0]];
    let observed = precision::score_precision_continuous_combo(
        &matrix, &combo, metrics, params.mi_bins, params.mi_approximate,
    ).unwrap();
    let plan = CompiledPlan::single_chunk(
        GAFIME_BACKEND_CPU, n as u64, 128, GAFIME_FAMILY_CONTINUOUS,
        1, combo.clone(), metric_ids[..width].to_vec(),
    );
    assert!(LOG.replace(Some(Vec::new())).is_none());
    let output = evaluate_precision_with_adaptive_search(
        &matrix, &[combo], &[observed], &[0], &plan, metrics, &params, &search,
    ).unwrap();
    let rows = LOG.take().unwrap();
    assert_eq!(rows.len(), draws as usize);
    let p: Vec<_> = output[0].pvalues.as_f64().unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(p.len(), width);
    for d in rows {
        assert_eq!(d.seed, permutation_seed(62, d.index));
        assert_eq!(d.maxima.len(), width);
        println!(concat!("P98 {{\"case\":{:?},\"draw\":{},\"seed\":{},\"slots\":{},",
                         "\"index\":{:?},\"events\":{:?},\"max\":{:?},\"p\":{:?}}}"),
                 name, d.index, d.seed, d.slots, d.columns, d.events, d.maxima, p);
    }
}

#[test]
fn census() {
    println!("P98 {}", include_str!("p98.json"));
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        assert_eq!(rayon::current_num_threads(), 1);
        let raw = include_bytes!("raw.f32");
        let zeros = include_bytes!("zero.f32");
        run("prefix", raw, true, 3, 25);
        run("outside", raw, false, 3, 25);
        run("rank", include_bytes!("rank.f32"), false, 1, 33);
        run("masked", include_bytes!("masked.f32"), false, 3, 25);
        run("zero_prefix", zeros, true, 3, 25);
        run("zero", zeros, false, 3, 25);
        run("zero_fixed", zeros, false, 4, 25);
    });
}
