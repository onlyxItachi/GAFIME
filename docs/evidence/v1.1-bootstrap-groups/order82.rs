//! Test-only instrumentation loaded into a disposable source export.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

static WORKERS: AtomicUsize = AtomicUsize::new(0);
static STATS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

pub(crate) fn count(kind: usize, rows: usize) {
    WORKERS.fetch_or(1 << rayon::current_thread_index().unwrap(), Relaxed);
    STATS[2 * kind].fetch_add(1, Relaxed);
    STATS[2 * kind + 1].fetch_add(rows, Relaxed);
}

fn inputs(name: &str, n: usize, k: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let y = (0..n)
        .map(|i| match name {
            "mask" if i % 5 == 1 => f64::NEG_INFINITY,
            "disjoint" if i % 2 != 0 => f64::NAN,
            "flat-y" => -0.0,
            _ => ((i * 127 + 11) % n) as f64,
        })
        .collect();
    let signals = (0..k)
        .map(|j| {
            (0..n)
                .map(|i| match name {
                    "empty" | "above" => f64::NAN,
                    "disjoint" if i % 2 == 0 => f64::INFINITY,
                    "needle" if i != 11 && i != 42 => f64::NAN,
                    "flat-x" => if i % 2 == 0 { -0.0 } else { 0.0 },
                    "narrow" => 1.0 + ((i + j) % 13) as f64 * f64::EPSILON,
                    "sparse" if (i + j) % 31 != 0 => f64::NEG_INFINITY,
                    "mask" if j % 3 == 0 && i % 5 == 1 => f64::NAN,
                    "mask" if j % 3 == 1 && i % 7 == 2 => f64::NAN,
                    "mask" if j % 3 == 2 => 0.0,
                    "dense" => ((i * 37 + j * 139) % n) as f64,
                    _ => ((i * 19 + j * 13) % 103) as f64,
                })
                .collect()
        })
        .collect();
    (signals, y)
}

fn panel(threads: usize) {
    for (name, n, k, repeats) in [
        ("short", 63, 2, 3),
        ("edge", 64, 3, 3),
        ("two", 65, 4, 2),
        ("composite", 257, 4, 5),
        ("ties", 2048, 50, 9),
        ("dense", 8191, 9, 7),
        ("mask", 4099, 15, 5),
        ("flat-x", 4099, 2, 3),
        ("flat-y", 4099, 2, 3),
        ("narrow", 4099, 2, 3),
        ("disjoint", 4096, 2, 3),
        ("sparse", 16384, 6, 5),
        ("needle", 16384, 4, 3),
        ("empty", 524_288, 1, 3),
        ("above", 524_289, 1, 3),
    ] {
        let ids: Vec<_> = (0..k).map(|j| u64::MAX - j as u64 * 593).collect();
        let params = SignificanceParams {
            permutation_tests: 0,
            num_repeats: repeats,
            random_seed: 201,
            mi_bins: 96,
            backend_kind: GAFIME_BACKEND_CPU,
            mi_approximate: false,
        };
        let metrics = if name == "composite" {
            &[MetricKernel::Spearman, MetricKernel::Pearson][..]
        } else {
            &[MetricKernel::Spearman][..]
        };
        let (x, y) = inputs(name, n, k);
        let cast = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<_>>();
        let xs = x.iter().map(|row| cast(row)).collect::<Vec<_>>();
        let ys = cast(&y);
        macro_rules! check {
            ($call:ident, $profile:ident, $signals:expr, $target:expr) => {{
                let profile = PrecisionProfile::$profile;
                let values = $call(profile, &$signals[..], &$target, metrics, &params, &ids).unwrap();
                let workers = WORKERS.swap(0, Relaxed).count_ones();
                let counts = STATS.each_ref().map(|a| a.swap(0, Relaxed));
                let mut words = Vec::<u64>::new();
                for (mean, stddev) in values {
                    for v in mean.iter().chain(&stddev) {
                        words.push(u64::from(v.to_bits()));
                    }
                }
                println!("{threads}\t{profile:?}\t{name}\t{n}\t{k}\t{repeats}\t{workers}\t{counts:?}\t{words:?}");
            }};
        }
        check!(bootstrap_all_f32, Fp32, xs, ys);
        check!(bootstrap_all_f64_from_f32, Mixed, xs, ys);
        check!(bootstrap_all_f64, Fp64, x, y);
    }
}

pub fn run() {
    for threads in [1, 2] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| panel(threads));
    }
}
