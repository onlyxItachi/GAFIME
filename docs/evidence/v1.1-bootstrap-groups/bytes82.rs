//! Private export only. The runner splits this file before the allocator.
use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

const LIMIT: usize = 16_384;
static TRACE: [[AtomicUsize; 5]; LIMIT] = [const { [const { AtomicUsize::new(0) }; 5] }; LIMIT];
static NEXT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static FOREIGN: AtomicBool = AtomicBool::new(false);

thread_local! {
    // Native, const-initialized TLS without a destructor on Linux.
    static OWNER: Cell<bool> = const { Cell::new(false) };
}

// Called from the allocator. No allocation, formatting, locking or panics.
pub fn event(op: usize, p: usize, q: usize, size: usize, extra: usize) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    if !OWNER.try_with(Cell::get).unwrap_or(false) {
        FOREIGN.store(true, Relaxed);
        return;
    }
    let slot = NEXT.fetch_add(1, Relaxed);
    if let Some(row) = TRACE.get(slot) {
        for (cell, field) in row.iter().zip([op, p, q, size, extra]) {
            cell.store(field, Relaxed);
        }
    }
}

pub(crate) fn vector<T>(role: usize, v: &Vec<T>) {
    if v.capacity() != 0 {
        event(
            role,
            v.as_ptr() as usize,
            0,
            v.capacity() * size_of::<T>(),
            v.len() * size_of::<T>(),
        );
    }
}

pub(crate) fn candidate(index: usize) {
    event(5, 0, 0, index, 0);
}

fn begin() {
    assert_eq!(rayon::current_num_threads(), 1);
    assert_eq!(rayon::current_thread_index(), Some(0));
    NEXT.store(0, Relaxed);
    FOREIGN.store(false, Relaxed);
    OWNER.with(|owner| owner.set(true));
    assert!(!ACTIVE.swap(true, Relaxed));
}

fn end() -> Vec<[usize; 5]> {
    assert!(ACTIVE.swap(false, Relaxed));
    OWNER.with(|owner| owner.set(false));
    let count = NEXT.load(Relaxed);
    assert!(count > 0 && count <= LIMIT && !FOREIGN.load(Relaxed));
    TRACE[..count]
        .iter()
        .map(|row| row.each_ref().map(|x| x.load(Relaxed)))
        .collect()
}

// The 15 original case definitions and identities agree with order81.rs.
// Extra cases alternate dense and masked populations in both directions.
fn inputs(name: &str, n: usize, k: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let y = (0..n)
        .map(|i| match name {
            "mask" if i % 5 == 1 => f64::NEG_INFINITY,
            "disjoint" if i % 2 != 0 => f64::NAN,
            "flat-y" => -0.0,
            _ => ((i * 127 + 11) % n) as f64,
        })
        .collect();
    if name == "oversample" {
        // Fixture construction only. Keep exactly the two rows drawn
        // most frequently by the first seeded repeat. Its paired mass
        // must exceed the 2*2 initial hint on both rank axes.
        assert_eq!(k, 1);
        let mut counts = vec![0usize; n];
        let mut state = mix_seed(201, 0xB007_57A9 ^ u64::MAX, 0);
        for _ in 0..n {
            counts[(splitmix64(&mut state) % n as u64) as usize] += 1;
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
        assert!(counts[order[0]] + counts[order[1]] > 4);
        let mut signal = vec![f64::NAN; n];
        signal[order[0]] = 0.0;
        signal[order[1]] = 1.0;
        return (vec![signal], y);
    }
    let signals = (0..k)
        .map(|j| {
            (0..n)
                .map(|i| match name {
                    "mix-ds" if j % 2 == 1 && i % 31 != 0 => f64::NAN,
                    "mix-sd" if j % 2 == 0 && i % 31 != 0 => f64::NAN,
                    "cap-pair" if j % 2 == 1 && i == 1 => f64::NAN,
                    "cap-needle" if i != 11 && i != 42 => f64::NAN,
                    "empty" | "above" => f64::NAN,
                    "disjoint" if i % 2 == 0 => f64::INFINITY,
                    "needle" if i != 11 && i != 42 => f64::NAN,
                    "flat-x" => {
                        if i % 2 == 0 {
                            -0.0
                        } else {
                            0.0
                        }
                    }
                    "narrow" => 1.0 + ((i + j) % 13) as f64 * f64::EPSILON,
                    "sparse" if (i + j) % 31 != 0 => f64::NEG_INFINITY,
                    "mask" if j % 3 == 0 && i % 5 == 1 => f64::NAN,
                    "mask" if j % 3 == 1 && i % 7 == 2 => f64::NAN,
                    "mask" if j % 3 == 2 => 0.0,
                    "dense" | "mix-ds" | "mix-sd" | "cap-pair" | "cap-full" | "above-full" => {
                        ((i * 37 + j * 139) % n) as f64
                    }
                    _ => ((i * 19 + j * 13) % 103) as f64,
                })
                .collect()
        })
        .collect();
    (signals, y)
}

fn panel(profile_name: &str) {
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
        ("oversample", 4099, 1, 3),
        ("mix-ds", 16_384, 8, 3),
        ("mix-sd", 16_384, 8, 3),
        ("cap-needle", 524_288, 1, 3),
        ("cap-full", 524_288, 1, 3),
        ("cap-pair", 524_288, 4, 3),
        ("above-full", 524_289, 1, 3),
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
        macro_rules! measure {
            ($call:ident, $profile:ident, $signals:expr, $target:expr) => {{
                if profile_name == "all" || profile_name == stringify!($profile) {
                    let profile = PrecisionProfile::$profile;
                    let mut words = [0u64; 256];
                    let mut used = 0;
                    begin();
                    let values = std::hint::black_box(
                        $call(profile, &$signals[..], &$target, metrics, &params, &ids).unwrap(),
                    );
                    event(6, 0, 0, 0, 0);
                    vector(30, &values);
                    for (mean, stddev) in &values {
                        vector(31, mean);
                        vector(32, stddev);
                        for v in mean.iter().chain(stddev) {
                            words[used] = u64::from(v.to_bits());
                            used += 1;
                        }
                    }
                    drop(values);
                    let trace = end();
                    assert_eq!(used, 2 * metrics.len() * k);
                    // Consumed by the Python parent, which strips addresses
                    // before persisting the event history.
                    println!(
                        "{profile:?}\t{name}\t{n}\t{k}\t{repeats}\t{:?}\t{trace:?}",
                        &words[..used]
                    );
                }
            }};
        }
        measure!(bootstrap_all_f32, Fp32, xs, ys);
        measure!(bootstrap_all_f64_from_f32, Mixed, xs, ys);
        measure!(bootstrap_all_f64, Fp64, x, y);
    }
}

pub fn run() {
    assert_eq!(size_of::<usize>(), 8);
    assert!(cfg!(target_os = "linux"));
    let profile = std::env::args().nth(1).expect("runner supplies a profile");
    assert!(matches!(
        profile.as_str(),
        "all" | "Fp32" | "Mixed" | "Fp64"
    ));
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            // Prime both reduction ladders and the local Rayon consumer before counting.
            let p = SignificanceParams {
                permutation_tests: 0,
                num_repeats: 3,
                random_seed: 201,
                mi_bins: 96,
                backend_kind: GAFIME_BACKEND_CPU,
                mi_approximate: false,
            };
            let x = [[0.0f32, 1.0, 1.0, 2.0]];
            let m = [MetricKernel::Spearman];
            let ids = [11u64];
            drop(bootstrap_all_f32(PrecisionProfile::Fp32, &x[..], &x[0], &m, &p, &ids).unwrap());
            drop(
                bootstrap_all_f64_from_f32(PrecisionProfile::Mixed, &x[..], &x[0], &m, &p, &ids)
                    .unwrap(),
            );
            panel(&profile);
        });
}

// === EXAMPLE ===
use gafime_cpu::significance::bytes82::{event, run};
use std::alloc::{GlobalAlloc, Layout, System};

struct Census;

#[global_allocator]
static HEAP: Census = Census;

// SAFETY: forward the original pointer, size and alignment to System. The
// bounded event sink uses only static atomics and const native TLS. It cannot
// allocate or unwind. All ownership and allocator return values are preserved.
unsafe impl GlobalAlloc for Census {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forward the caller's valid layout unchanged.
        let p = unsafe { System.alloc(layout) };
        event(1, p as usize, 0, layout.size(), 0);
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as above, retaining zero initialization.
        let p = unsafe { System.alloc_zeroed(layout) };
        event(2, p as usize, 0, layout.size(), 0);
        p
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let original = p as usize;
        // SAFETY: System owns this block and receives the matching layout.
        let q = unsafe { System.realloc(p, layout, size) };
        event(3, original, q as usize, layout.size(), size);
        q
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        event(4, p as usize, 0, layout.size(), 0);
        // SAFETY: the original live block and layout belong to System.
        unsafe { System.dealloc(p, layout) };
    }
}

fn main() {
    run();
}
