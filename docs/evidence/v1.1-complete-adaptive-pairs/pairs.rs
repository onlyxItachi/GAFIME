// Insert after the rank counters in rank72.rs. No scheduling inside finite_pairs_into.
thread_local! {
    static COMPACTING: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn adaptive_call() {
    CALLS[5].fetch_add(1, SeqCst);
}

pub(crate) fn compact<T>(gather: impl FnOnce() -> T) -> T {
    assert!(!COMPACTING.replace(true));
    CALLS[6].fetch_add(1, SeqCst);
    let result = gather();
    assert!(COMPACTING.replace(false));
    result
}

pub(crate) fn visit(accepted: bool) {
    let start = if COMPACTING.get() { 7 } else { 9 };
    CALLS[start + usize::from(accepted)].fetch_add(1, SeqCst);
}

fn z(i: usize) -> f64 {
    let v = ((i / 2) % 8) as f64;
    if i % 2 == 0 {
        v
    } else {
        -v
    }
}

fn fixture(profile: PrecisionProfile, case: &str) -> CpuPrecisionMatrix {
    let (name, _) = case.split_once('-').unwrap();
    let huge = 2f64.powi(if profile == PrecisionProfile::Fp64 { 528 } else { 72 });
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..ROWS {
        let v = z(i);
        let mut row = [v, v, -v, v];
        match name {
            "overflow" | "loose" => {
                // Magnitude product of columns 0 and 1 overflows. Only
                // coincident maxima overflow in a row, before the tiny factor.
                let big = huge.copysign(v);
                if i / 2 == 4 {
                    row[0] = big;
                }
                if i / 2 == (if name == "overflow" { 4 } else { 5 }) {
                    row[1] = big;
                }
                row[3] *= 2f64.powi(-96);
            }
            "badx" if i == 47 => row[1] = f64::NAN,
            "fit" if i == 47 => row[1] = f64::INFINITY,
            "fit" if i == 23 => row[3] = huge,
            _ => (),
        }
        x.extend(row);
        y.push(match name {
            "bady" if i == 8 => f64::NAN,
            "constant" => 4.0,
            _ => v,
        });
    }
    CpuPrecisionMatrix::from_row_major_f64(profile, ROWS as u64, 4, x, y).unwrap()
}

fn plan(case: &str, ranked: bool) -> CompiledPlan {
    let (_, mode) = case.split_once('-').unwrap();
    let metrics = match mode {
        "mi" => vec![GAFIME_METRIC_MUTUAL_INFO],
        "rank" => vec![GAFIME_METRIC_SPEARMAN],
        _ => vec![GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_SPEARMAN],
    };
    let ids = vec![0, 1, 0, 2, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3];
    let chunk = |arity, local_chunk_id, descriptor_offset, combo_row_offset| GafimeArityChunk {
        family: GAFIME_FAMILY_CONTINUOUS,
        arity,
        local_chunk_id,
        descriptor_offset,
        combo_row_offset,
        combo_count: 3,
        descriptor_count: 3,
        ..Default::default()
    };
    let mut shape = default_shape_hint(GAFIME_BACKEND_CPU, 1);
    shape.vendor_hint = 8;
    let rank = GafimeRankSpec {
        top_k: if ranked { 3 } else { 0 },
        primary_metric: metrics[0],
        descending: 1,
        ..Default::default()
    };
    let plan = CompiledPlan::from_parts(
        GAFIME_BACKEND_CPU,
        ROWS as u64,
        4,
        3,
        ids,
        metrics,
        vec![chunk(2, 0, 0, 0), chunk(3, 1, 6, 3)],
        vec![shape],
        rank,
        Default::default(),
    )
    .with_flags(if mode == "fixed" { GAFIME_LAUNCH_FLAG_MI_APPROX } else { 0 });
    plan.validate().unwrap();
    plan
}

fn recipes(profile: PrecisionProfile, mode: &str) {
    use crate::recipes::{Combiner, CompiledRecipes, Recipe, Term, Transform::*};
    use MetricKernel::{MutualInfo, Spearman};
    let metrics = match mode {
        "mi" => vec![MutualInfo],
        "rank" => vec![Spearman],
        _ => vec![Spearman, MutualInfo],
    };
    let unary = |column, transform| Recipe {
        terms: vec![Term { column, transform, center: false }],
        combiners: vec![],
        output: Identity,
    };
    let composed = Recipe {
        terms: [0, 2].map(|column| Term { column, transform: Identity, center: true }).to_vec(),
        combiners: vec![Combiner::Multiply],
        output: Negate,
    };
    let batch =
        vec![unary(1, Negate), unary(0, Square), unary(0, Negate), composed, unary(0, Identity), unary(3, Square)];
    let mut model =
        CompiledRecipes::new_with_parallel_groups(fixture(profile, "fit-input"), batch, metrics, 8, 2).unwrap();
    for name in ["fit", "warm", "replace"] {
        if name != "fit" {
            let y = if name == "warm" { vec![f64::NAN; ROWS] } else { (0..ROWS).map(|i| z(i) * z(i)).collect() };
            let update = match profile {
                PrecisionProfile::Fp64 => model.replace_target_f64(y),
                _ => model.replace_target_f32(y.into_iter().map(|v| v as f32).collect()),
            };
            if name == "warm" {
                assert!(matches!(
                    update,
                    Err(gafime_orchestrator::OrchestratorError::InvalidPlan(
                        "recipe scoring requires a finite target"
                    ))
                ));
            } else {
                update.unwrap();
            }
        }
        assert_eq!(ACTIVE.load(SeqCst), 0);
        for counter in CALLS.iter().chain([&WORKERS, &PEAK]) {
            counter.store(0, SeqCst);
        }
        let result: Vec<Vec<u64>> = model
            .analyze()
            .unwrap()
            .into_iter()
            .map(|r| match r {
                Err(row) => vec![0, row as u64],
                Ok((means, values)) => {
                    let mut item = vec![1, means.len() as u64];
                    item.extend(means.into_iter().map(|v| v.map_or(u64::MAX, f64::to_bits)));
                    item.extend(values.into_iter().map(f64::to_bits));
                    item
                }
            })
            .collect();
        assert_eq!(ACTIVE.load(SeqCst), 0);
        let counts = CALLS.each_ref().map(|a| a.load(SeqCst));
        let workers = WORKERS.load(SeqCst).count_ones();
        let peak = PEAK.load(SeqCst);
        let threads = rayon::current_num_threads();
        println!("{profile:?}\t{threads}\t{name}-{mode}\tna\t{counts:?}\t{workers}\t{peak}\t{result:?}");
    }
}

pub fn run() {
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for profile in [PrecisionProfile::Fp32, PrecisionProfile::Mixed, PrecisionProfile::Fp64] {
            for mode in ["mi", "joint", "rank"] {
                pool.install(|| recipes(profile, mode));
            }
            for name in ["complete", "bady", "badx", "overflow", "loose", "constant"] {
                for mode in ["mi", "joint", "rank", "fixed"] {
                    for ranked in [false, true] {
                        pool.install(|| inspect(profile, &format!("{name}-{mode}"), ranked));
                    }
                }
            }
        }
    }
}
