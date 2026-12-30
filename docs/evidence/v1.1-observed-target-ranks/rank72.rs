//! Disposable Core typed-executor probe. See rank72.py for hook placement.
//! The standalone ranker orders both local slices on the same worker. Bind
//! their addresses after filtering and classify actual rank_axis entries.
use crate::kernels::{precision::score_precision_continuous_combo, MetricKernel};
use crate::precision::CpuPrecisionMatrix;
use crate::result::{OwnedResultTable, OwnedResultTableF64};
use gafime_orchestrator::{plan::shapes::default_shape_hint, CompiledPlan};
use gafime_types::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

const ROWS: usize = 1025;
thread_local! {
    static PAIR: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}
// Complete X, complete Y, filtered X, filtered Y, adaptive label sorts.
static CALLS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
static WORKERS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn bind<T>(x: &[T], y: &[T]) {
    assert_eq!(x.len(), y.len());
    assert!(!x.is_empty() && x.as_ptr() != y.as_ptr());
    PAIR.set((x.as_ptr() as usize, y.as_ptr() as usize, x.len()));
}

pub(crate) struct RankCall;

impl Drop for RankCall {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, SeqCst);
    }
}

pub(crate) fn enter<T>(values: &[T]) -> RankCall {
    let (x, y, n) = PAIR.get();
    let p = values.as_ptr() as usize;
    assert_eq!(n, values.len());
    assert!(p == x || p == y);
    CALLS[2 * usize::from(n != ROWS) + usize::from(p == y)].fetch_add(1, SeqCst);
    WORKERS.fetch_or(1 << rayon::current_thread_index().unwrap(), SeqCst);
    PEAK.fetch_max(ACTIVE.fetch_add(1, SeqCst) + 1, SeqCst);
    RankCall
}

pub(crate) fn adaptive_sort() {
    CALLS[4].fetch_add(1, SeqCst);
}

fn fixture(profile: PrecisionProfile, case: &str) -> CpuPrecisionMatrix {
    use MetricKernel::{MutualInfo, Spearman};
    let huge = if profile == PrecisionProfile::Fp64 { 1e200 } else { 1e21 };
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..ROWS {
        let z = match i {
            0 => -0.0,
            1 => 0.0,
            _ => ((i * 17) % 67) as f64 - 33.0,
        };
        let mut row = [z, z, -z, (i % 83) as f64, (i % 19) as f64,
                       (i % 23) as f64, (i % 59) as f64, (i % 79) as f64];
        if case == "filtered" {
            if i == 15 { row[6] = f64::NAN; }
            if i == 311 { row[7] = f64::INFINITY; }
            if i < 2 {
                // Only [4,5] can overflow. Its two means stay finite.
                row[4] = if i == 0 { huge } else { -huge };
                row[5] = row[4];
            }
        }
        x.extend(row);
        y.push(if case == "bad-y" && i == 47 { f64::NAN } else { z });
    }
    let mut m = CpuPrecisionMatrix::from_row_major_f64(
        profile, ROWS as u64, 8, x, y.clone(),
    ).unwrap();
    if matches!(case, "warm" | "labels" | "replaced") {
        let metrics: &[_] = if case == "labels" { &[MutualInfo] } else { &[Spearman, MutualInfo] };
        score_precision_continuous_combo(&m, &[0], metrics, 8, false).unwrap();
        assert!(m.adaptive_target().get().is_some());
        if case == "replaced" {
            m.replace_target_f64(y.into_iter().map(|v| -v).collect()).unwrap();
            assert!(m.adaptive_target().get().is_none());
        }
    }
    m
}

fn plan(case: &str, ranked: bool) -> CompiledPlan {
    let metrics = match case {
        "fixed" => vec![GAFIME_METRIC_SPEARMAN, GAFIME_METRIC_MUTUAL_INFO],
        "adaptive" => vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN,
                           GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_R2],
        "plain" => vec![GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2],
        _ => vec![GAFIME_METRIC_SPEARMAN],
    };
    let single = case == "single";
    let unaries = if single { 1 } else { 8 };
    let mut ids: Vec<u32> = (0..unaries).collect();
    let mut chunks = vec![GafimeArityChunk {
        family: GAFIME_FAMILY_CONTINUOUS, arity: 1,
        combo_count: unaries.into(), descriptor_count: unaries.into(),
        ..Default::default()
    }];
    if !single {
        for i in 0..6 {
            for j in i + 1..6 {
                ids.extend([i, j]);
            }
        }
        chunks.push(GafimeArityChunk {
            family: GAFIME_FAMILY_CONTINUOUS, arity: 2, local_chunk_id: 1,
            descriptor_offset: 8, combo_row_offset: 8, combo_count: 15, descriptor_count: 15,
            ..Default::default()
        });
    }
    let mut shape = default_shape_hint(GAFIME_BACKEND_CPU, 1);
    shape.vendor_hint = 8;
    let rank = GafimeRankSpec {
        top_k: if !ranked { 0 } else if single { 1 } else { 5 },
        primary_metric: metrics[0], descending: 1, ..Default::default()
    };
    let p = CompiledPlan::from_parts(
        GAFIME_BACKEND_CPU, ROWS as u64, 8, if single { 1 } else { 2 }, ids, metrics,
        chunks, vec![shape], rank, Default::default(),
    ).with_flags(if case == "fixed" { GAFIME_LAUNCH_FLAG_MI_APPROX } else { 0 });
    p.validate().unwrap();
    p
}

fn inspect(profile: PrecisionProfile, case: &str, ranked: bool) {
    let matrix = fixture(profile, case);
    let plan = plan(case, ranked);
    let base = plan.materialized_protocol();
    let capacity = if case == "single" { 1 } else if ranked { 5 } else { 23 };
    let width = base.metric_ids.len as u32;
    // Exclude priming. Each case runs synchronously in its dedicated pool.
    assert_eq!(ACTIVE.load(SeqCst), 0);
    for counter in CALLS.iter().chain([&WORKERS, &PEAK]) {
        counter.store(0, SeqCst);
    }
    macro_rules! execute {
        ($table:ty, $entry:ident) => {{
            let mut out = <$table>::new(capacity, base.max_arity, width);
            let stats = crate::$entry(&matrix, &base, out.raw_mut()).unwrap();
            assert_eq!(stats.rows_written, capacity);
            assert_eq!(out.row_count() as u64, capacity);
            let bits: Vec<_> = out.metric_values().iter().map(|v| v.to_bits()).collect();
            format!("[{:?},{:?},{:?},{:?},{:?},{:?}]", bits, out.combo_indices(),
                    out.candidate_ids(), out.ranks(), out.families(), out.row_flags())
        }};
    }
    let result = match profile {
        PrecisionProfile::Fp32 => execute!(OwnedResultTable, execute_precision_fp32),
        _ => execute!(OwnedResultTableF64, execute_precision_f64),
    };
    assert_eq!(ACTIVE.load(SeqCst), 0);
    assert_eq!(matrix.adaptive_target().get().is_some(), matches!(case, "warm" | "labels" | "adaptive"));
    let counts = CALLS.each_ref().map(|a| a.load(SeqCst));
    let workers = WORKERS.load(SeqCst).count_ones();
    let peak = PEAK.load(SeqCst);
    let threads = rayon::current_num_threads();
    println!("{profile:?}\t{threads}\t{case}\t{ranked}\t{counts:?}\t{workers}\t{peak}\t{result}");
}


fn inspect_recipes(profile: PrecisionProfile, case: &str) {
    use crate::recipes::{CompiledRecipes, Recipe, Term, Transform::*};
    let recipes = [Log, Identity, Softplus, Softplus, Negate, Identity,
                   Softplus, Softplus, Square, Sqrt]
        .map(|transform| Recipe {
            terms: vec![Term { column: 0, transform, center: false }],
            combiners: vec![],
            output: Identity,
        });
    let matrix = fixture(profile, "complete");
    let groups = if case == "groups" { 2 } else { 1 };
    let mut compiled = CompiledRecipes::new_with_parallel_groups(
        matrix, Vec::from(recipes), vec![MetricKernel::Spearman], 8, groups,
    ).unwrap();
    assert_eq!(ACTIVE.load(SeqCst), 0);
    for counter in CALLS.iter().chain([&WORKERS, &PEAK]) {
        counter.store(0, SeqCst);
    }
    let rows = if case == "pulls" {
        compiled.batches(4).unwrap().enumerate().flat_map(|(i, batch)| {
            let batch = batch.unwrap();
            assert_eq!(batch.first, 4 * i);
            batch.results
        }).collect::<Vec<_>>()
    } else {
        compiled.analyze().unwrap()
    };
    let result: Vec<[u64; 2]> = rows.into_iter().map(|r| match r {
        Err(invalid) => [0, invalid as u64],
        Ok((means, values)) => {
            assert_eq!(means, vec![None]);
            assert_eq!(values.len(), 1);
            [1, values[0].to_bits()]
        }
    }).collect();
    assert_eq!(ACTIVE.load(SeqCst), 0);
    let counts = CALLS.each_ref().map(|a| a.load(SeqCst));
    let workers = WORKERS.load(SeqCst).count_ones();
    let peak = PEAK.load(SeqCst);
    let threads = rayon::current_num_threads();
    println!("{profile:?}\t{threads}\t{case}\tna\t{counts:?}\t{workers}\t{peak}\t{result:?}");
}

pub fn run() {
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed, PrecisionProfile::Fp64] {
            for case in ["serial", "groups", "pulls"] {
                pool.install(|| inspect_recipes(profile, case));
            }
            for case in ["complete", "filtered", "bad-y", "single", "fixed", "adaptive",
                         "warm", "labels", "plain", "replaced"] {
                for ranked in [false, true] {
                    pool.install(|| inspect(profile, case, ranked));
                }
            }
        }
    }
}
