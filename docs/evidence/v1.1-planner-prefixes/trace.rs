//! Allocation-only companion to the planner prefix study. No scoring or timers.
//! One Linux process, one explicit order shared by both arity ranges.
use gafime_orchestrator::{
    plan::combos::{build_continuous_plan_for_feature_orders as build, ContinuousPlanRequest},
    OrchestratorError,
};
use gafime_types::{GafimeRankSpec, PrecisionProfile, GAFIME_BACKEND_CPU, GAFIME_METRIC_PEARSON};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

const WIDTH: u32 = 65_536;
const SLOTS: usize = 512;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static OLD: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static NEW: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static OP: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

fn record(op: usize, old: usize, new: usize) {
    if ACTIVE.load(SeqCst) {
        let i = NEXT.fetch_add(1, SeqCst);
        if i < SLOTS {
            OP[i].store(op, SeqCst);
            OLD[i].store(old, SeqCst);
            NEW[i].store(new, SeqCst);
        }
    }
}

#[global_allocator]
static TRACE: Trace = Trace;
struct Trace;

// SAFETY: no layout or pointer transformation. All calls forward once to
// System. Only the request sizes of successful operations reach the fixed,
// nonallocating event buffers. No pointer is retained.
unsafe impl GlobalAlloc for Trace {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller supplies the original nonzero layout.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            record(1, 0, layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same contract as alloc, with zeroing by System.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            record(2, 0, layout.size());
        }
        p
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: original live System allocation and exact requested size.
        let p = unsafe { System.realloc(ptr, layout, size) };
        if !p.is_null() {
            record(3, layout.size(), size);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: caller owns this System allocation and its original layout.
        unsafe { System.dealloc(ptr, layout) };
        record(4, layout.size(), 0);
    }
}

fn main() {
    let ranked: u32 = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!(ranked <= 1);
    let req = ContinuousPlanRequest {
        backend_kind: GAFIME_BACKEND_CPU,
        precision: PrecisionProfile::Mixed,
        n_samples: 64,
        n_features: WIDTH,
        max_arity: WIDTH,
        max_combinations_per_arity: WIDTH.into(),
        metric_ids: vec![GAFIME_METRIC_PEARSON],
        mi_bins: 96,
        rank: GafimeRankSpec {
            top_k: ranked,
            primary_metric: GAFIME_METRIC_PEARSON,
            descending: 1,
            ..Default::default()
        },
    };
    let order: Vec<_> = (0..WIDTH).collect();
    ACTIVE.store(true, SeqCst);
    let out = black_box(build(
        black_box(&req).clone(),
        black_box(&order),
        black_box(&order),
        true,
    ));
    ACTIVE.store(false, SeqCst);
    let count = NEXT.load(SeqCst);
    assert!((1..=SLOTS).contains(&count));
    let n = u64::from(WIDTH);
    if ranked == 0 {
        assert_eq!(
            out.unwrap_err(),
            OrchestratorError::Unsupported(
                "unranked continuous candidate storage exceeds the host-memory budget"
            )
        );
        println!("refused unranked");
    } else {
        let plan = out.unwrap();
        plan.validate().unwrap();
        assert!(plan.uses_generated_descriptors());
        assert_eq!(plan.chunks().len(), n as usize);
        assert_eq!(plan.retained_descriptor_metadata_words(), n as usize);
        assert_eq!(plan.materialized_descriptor_words(), 0);
        assert!(!plan.descriptors_are_materialized());
        let mut rows = 0;
        let mut words = 0;
        for (j, chunk) in plan.chunks().iter().enumerate() {
            let k = j as u64 + 1;
            let c = if k == n { 1 } else { n };
            assert_eq!(u64::from(chunk.arity), k);
            assert_eq!(chunk.combo_count, c);
            assert_eq!(chunk.combo_row_offset, rows);
            assert_eq!(chunk.descriptor_offset, words);
            rows += c;
            words += c * k;
        }
        assert_eq!(plan.planned_row_count(), rows);
        assert_eq!(plan.logical_descriptor_words(), words);
        println!("generated {n} {rows} {words}");
    }
    for i in 0..count {
        println!(
            "{} {} {}",
            OP[i].load(SeqCst),
            OLD[i].load(SeqCst),
            NEW[i].load(SeqCst)
        );
    }
}
