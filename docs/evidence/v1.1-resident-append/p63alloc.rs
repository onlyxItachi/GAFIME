//! In each private source copy, run cargo run -p gafime-cpu --example p63alloc --release.
//! Standalone serial probe. Requested Rust heap bytes include the full new size
//! of successful reallocations. No input construction, checking or printing in scope.
//! Compare same-toolchain TSVs. Each transformation family should lose one
//! column request and release, with the same exact checks and bit fingerprint.
use gafime_cpu::precision::{CpuPrecisionMatrix, CpuPrecisionSlice};
use gafime_cpu::recipes::{project_resident_discovery, DiscoveryBudget, Recipe, Term, Transform};
use gafime_orchestrator::OrchestratorError;
use gafime_types::PrecisionProfile::{self, Fp32, Fp64, Mixed};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hash::{DefaultHasher, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Probe;
#[global_allocator]
static HEAP: Probe = Probe;
static COLUMN: AtomicUsize = AtomicUsize::new(0); // zero while disabled
static PROJECTION: AtomicUsize = AtomicUsize::new(0);
static TARGET: AtomicUsize = AtomicUsize::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static COLUMNS: AtomicUsize = AtomicUsize::new(0);
static PROJECTIONS: AtomicUsize = AtomicUsize::new(0);
static FREES: AtomicUsize = AtomicUsize::new(0);

fn record(p: *mut u8, size: usize, resized: bool) -> *mut u8 {
    let column = COLUMN.load(Relaxed);
    if column != 0 && !p.is_null() {
        REQUESTS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
        REALLOCS.fetch_add(resized as usize, Relaxed);
        COLUMNS.fetch_add((size == column) as usize, Relaxed);
        PROJECTIONS.fetch_add((size == PROJECTION.load(Relaxed)) as usize, Relaxed);
    }
    p
}

// SAFETY: System owns all storage. Counters only inspect sizes and addresses,
// never dereference pointers, allocate, panic, or alter allocator results.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: forward the original valid layout.
        record(unsafe { System.alloc(l) }, l.size(), false)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: preserve System's zeroing guarantee and the caller's layout.
        record(unsafe { System.alloc_zeroed(l) }, l.size(), false)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        // SAFETY: forward the System pointer, original layout and valid new size.
        record(unsafe { System.realloc(p, l, n) }, n, true)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // The input target can also be dropped on refusal or total rejection.
        if l.size() == COLUMN.load(Relaxed) && p as usize != TARGET.load(Relaxed) {
            FREES.fetch_add(1, Relaxed);
        }
        // SAFETY: release exactly once using the original System layout.
        unsafe { System.dealloc(p, l) }
    }
}

fn address(x: CpuPrecisionSlice<'_>) -> usize {
    match x {
        CpuPrecisionSlice::F32(v) => v.as_ptr() as usize,
        CpuPrecisionSlice::F64(v) => v.as_ptr() as usize,
    }
}

// Odd heights give a mean of exactly one for a, and keep signal requests
// distinct from metadata. The last zero in c forces a full-prefix rollback.
fn row(i: usize, n: usize) -> [f64; 4] {
    let a = match i {
        0 => 1.0,
        i if i % 2 == 1 => 2.0,
        _ => -0.0,
    };
    let c = if i + 1 == n { 0.0 } else { 1.0 };
    [a, 1.0 + (i % 7) as f64, c, i as f64 + 0.1]
}
fn target(i: usize) -> f64 {
    if i == 0 {
        -0.0
    } else {
        i as f64 - 0.3
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    A,
    C,
    D,
    Centered,
    InvC,
    LogC,
    LogB,
    NegLog,
    SquareLog,
    InverseLog,
}
use Op::*;

fn recipe(op: Op) -> Recipe {
    use Transform::*;
    let (column, transform) = match op {
        A | Centered => (0, Identity),
        C => (2, Identity),
        D => (3, Identity),
        InvC => (2, Inverse),
        LogC => (2, Log),
        _ => (1, Log),
    };
    let output = match op {
        NegLog => Negate,
        SquareLog => Square,
        InverseLog => Inverse,
        _ => Identity,
    };
    Recipe {
        terms: vec![Term {
            column,
            transform,
            center: op == Centered,
        }],
        combiners: vec![],
        output,
    }
}

fn check(
    x: CpuPrecisionSlice<'_>,
    p: PrecisionProfile,
    n: usize,
    h: &mut DefaultHasher,
    expected: impl Fn(usize) -> f64,
) {
    assert_eq!(x.len(), n);
    for i in 0..n {
        let want = expected(i);
        if p == Fp64 {
            let value = x.as_f64().unwrap()[i].to_bits();
            assert_eq!(value, want.to_bits(), "row {i}");
            h.write_u64(value);
        } else {
            let value = x.as_f32().unwrap()[i].to_bits();
            assert_eq!(value, (want as f32).to_bits(), "row {i}");
            h.write_u32(value);
        }
    }
}

fn run(p: PrecisionProfile, n: usize, case: &str, ops: &[Op]) -> usize {
    let x = (0..n).flat_map(|i| row(i, n)).collect();
    let y = (0..n).map(target).collect();
    let input = CpuPrecisionMatrix::from_row_major_f64(p, n as u64, 4, x, y).unwrap();
    let original = address(input.target());
    let recipes: Vec<_> = ops.iter().copied().map(recipe).collect();
    let column = n * if p == Fp64 { 8 } else { 4 };
    let projection = column * ops.len();
    let cap = projection - (case == "cap") as usize;
    let budget = DiscoveryBudget::new(cap).unwrap();

    TARGET.store(original, Relaxed);
    PROJECTION.store(projection, Relaxed);
    COLUMN.store(column, Relaxed);
    let result = std::hint::black_box(project_resident_discovery(input, &recipes, budget));
    COLUMN.store(0, Relaxed);
    let [requests, bytes, reallocs, columns, projections, frees] =
        [&REQUESTS, &BYTES, &REALLOCS, &COLUMNS, &PROJECTIONS, &FREES].map(|c| c.swap(0, Relaxed));

    assert_eq!(reallocs, 0);
    assert_eq!(projections, (case != "cap") as usize);
    assert_eq!(columns, frees);
    let mut h = DefaultHasher::new();
    if case == "cap" {
        assert!(matches!(
            result,
            Err(OrchestratorError::InvalidPlan(
                "recipe projection_bytes budget exceeded"
            ))
        ));
        assert_eq!(requests, 0);
        h.write(b"budget exceeded");
    } else if case == "rejected" {
        assert!(result.unwrap().is_none());
        h.write(b"no accepted columns");
    } else {
        let out = result.unwrap().unwrap();
        assert_eq!(out.matrix.profile(), p);
        assert_eq!(out.matrix.rows(), n as u64);
        assert_eq!(address(out.matrix.target()), original);
        check(out.matrix.target(), p, n, &mut h, target);
        assert_eq!(out.fits.len(), ops.len());
        let mut col = 0;
        for (&op, fit) in ops.iter().zip(out.fits) {
            let bad = match op {
                InvC | LogC => Some(n - 1),
                InverseLog => Some(0),
                _ => None,
            };
            if let Some(i) = bad {
                assert_eq!(fit, Err(i));
                h.write_usize(i);
                continue;
            }
            let means = fit.unwrap();
            assert_eq!(means.len(), 1);
            let bits = means[0].map(f64::to_bits);
            assert_eq!(bits, (op == Centered).then_some(1.0_f64.to_bits()));
            h.write_u64(bits.unwrap_or(0));
            check(out.matrix.column(col), p, n, &mut h, |i| {
                let [a, b, c, d] = row(i, n);
                let log = || {
                    if p == Fp64 {
                        b.ln()
                    } else {
                        (b as f32).ln() as f64
                    }
                };
                match op {
                    A => a,
                    C => c,
                    D => d,
                    Centered => a - 1.0,
                    LogB => log(),
                    NegLog => -log(),
                    SquareLog => log() * log(),
                    _ => unreachable!(),
                }
            });
            col += 1;
        }
        assert_eq!(out.matrix.cols() as usize, col);
    }
    println!("{p:?}\t{n}\t{case}\t{cap}\t{column}\t{requests}\t{bytes}\t{reallocs}\t{columns}\t{projections}\t{frees}\t{:016x}", h.finish());
    columns
}

fn main() {
    println!("profile\trows\tcase\tcap\tcolumn_bytes\trequests\trequested_bytes\treallocs\tcolumns\tprojections\ttemporary_frees\tbits");
    for p in [Fp32, Mixed, Fp64] {
        for n in [257, 8193] {
            let mix = [D, InvC, Centered, A, LogC];
            let scratch = run(p, n, "mixed", &mix);
            assert!(scratch <= 1);
            assert_eq!(run(p, n, "rejected", &[InvC, LogC]), scratch);
            assert_eq!(run(p, n, "identities", &[D, A, C, A]), 0);
            let cached = [LogB, InverseLog, NegLog, SquareLog];
            assert_eq!(run(p, n, "cached", &cached), scratch + 1);
            assert_eq!(run(p, n, "cap", &mix), 0);
        }
    }
}
