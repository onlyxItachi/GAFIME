//! Isolated example for gafime-cpu. Count requests for an entire
//! projection payload in a single call. See the evidence README.
use gafime_cpu::{
    precision::{CpuPrecisionMatrix, CpuPrecisionSlice},
    recipes::{project_resident_discovery, DiscoveryBudget, Recipe, Term, Transform},
};
use gafime_types::PrecisionProfile::{self, Fp32, Fp64, Mixed};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Probe;
#[global_allocator]
static HEAP: Probe = Probe;
static PAYLOAD: AtomicUsize = AtomicUsize::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static RESIZES: AtomicUsize = AtomicUsize::new(0);

fn count(n: usize, p: *mut u8, resize: bool) -> *mut u8 {
    let expected = PAYLOAD.load(Relaxed);
    if expected != 0 && !p.is_null() {
        REQUESTS.fetch_add(usize::from(n == expected), Relaxed);
        RESIZES.fetch_add(usize::from(resize), Relaxed);
    }
    p
}

// SAFETY: delegate all allocator operations to System with unmodified
// arguments. Successful results pass through infallible atomic accounting.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: original valid layout.
        count(layout.size(), unsafe { System.alloc(layout) }, false)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: original valid layout.
        count(layout.size(), unsafe { System.alloc_zeroed(layout) }, false)
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: same pointer, original layout and requested new size.
        count(size, unsafe { System.realloc(p, layout, size) }, true)
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: same backing allocator, pointer and layout.
        unsafe { System.dealloc(p, layout) }
    }
}

fn addr(x: CpuPrecisionSlice<'_>) -> usize {
    match x {
        CpuPrecisionSlice::F32(v) => v.as_ptr() as usize,
        CpuPrecisionSlice::F64(v) => v.as_ptr() as usize,
    }
}

fn datum(i: usize) -> f64 {
    match i % 257 {
        0 => -0.0,
        1 => 1.0 + f64::EPSILON,
        k => (k as f64 - 128.0) / 7.0,
    }
}

fn run(p: PrecisionProfile, n: usize, w: usize, reverse: bool) {
    let data = (0..n * w).map(datum).collect();
    let target = (0..n).map(datum).collect();
    let m = CpuPrecisionMatrix::from_row_major_f64(p, n as u64, w as u32, data, target).unwrap();
    let x = addr(m.column(0));
    let y = addr(m.target());
    let family: Vec<_> = (0..w)
        .map(|j| Recipe {
            terms: vec![Term {
                column: (if reverse { w - 1 - j } else { j }) as u32,
                transform: Transform::Identity,
                center: false,
            }],
            output: Transform::Identity,
            combiners: vec![],
        })
        .collect();
    let payload = n * w * if p == Fp64 { 8 } else { 4 };
    let cap = DiscoveryBudget::new(payload).unwrap();
    PAYLOAD.store(payload, Relaxed);
    let result = std::hint::black_box(project_resident_discovery(m, &family, cap));
    PAYLOAD.store(0, Relaxed);
    let count = REQUESTS.swap(0, Relaxed);
    assert_eq!(RESIZES.swap(0, Relaxed), 0);
    let out = result.unwrap().unwrap();
    assert_eq!(out.fits, vec![Ok(vec![None]); w]);
    let m = out.matrix;
    let reused = x == addr(m.column(0));
    assert_eq!(addr(m.target()), y);
    assert_eq!(count, usize::from(!reused));
    assert!(!reverse || !reused);
    assert_eq!((m.rows(), m.cols(), m.profile()), (n as u64, w as u32, p));
    for (j, r) in family.iter().enumerate() {
        let source = r.terms[0].column as usize;
        for i in 0..n {
            let expected = datum(i * w + source);
            match m.column(j) {
                CpuPrecisionSlice::F32(v) => {
                    assert_eq!(v[i].to_bits(), (expected as f32).to_bits())
                }
                CpuPrecisionSlice::F64(v) => assert_eq!(v[i].to_bits(), expected.to_bits()),
            }
        }
    }
    println!("{p:?}\t{n}\t{w}\t{reverse}\t{payload}\t{count}\t{reused}");
}

fn main() {
    println!("profile\trows\tcols\treversed\tbytes\trequests\treused");
    for p in [Fp32, Mixed, Fp64] {
        for (n, w) in [(2049, 1), (4097, 11), (16_385, 257)] {
            run(p, n, w, false);
            if w > 1 {
                run(p, n, w, true);
            }
        }
    }
}
