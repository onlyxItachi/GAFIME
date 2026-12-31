// Offline single-thread diagnostic, composed with the pinned planner by replay.py.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static SEEDS: AtomicU64 = AtomicU64::new(0);
static BOUNDS: AtomicU64 = AtomicU64::new(0);
static WORDS: AtomicU64 = AtomicU64::new(0);

fn main() {
    for spec in std::env::args().skip(1) {
        let [width, cap, top, draws] = spec
            .split(',')
            .map(|s| s.parse::<u32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        for paired in [false, true] {
            let mut order = ScreeningOrder::new(width, u64::from(cap), top, &[5, 0, 0, 0, 4]);
            if draws > 1 {
                order = order.for_generated_replay();
            }
            for draw in 0..draws {
                let visit = |unary: &[u32], continuation: Option<ScreeningSelection<'_>>| {
                    // Different ties on each draw, in unary-plan order.
                    let mut strengths = unary
                        .iter()
                        .map(|&id| (id, (id ^ draw) % 5))
                        .collect::<Vec<_>>();
                    let higher = match continuation {
                        Some(s) => s.select(&mut strengths),
                        None => order.select(&mut strengths),
                    };
                    println!("{unary:?}\t{higher:?}");
                };
                if paired {
                    order.with_generated(|ids, sel| visit(ids, Some(sel)));
                } else {
                    visit(&order.unary_features(), None);
                }
            }
            println!(
                "{} {} {}",
                SEEDS.swap(0, Relaxed),
                BOUNDS.swap(0, Relaxed),
                WORDS.swap(0, Relaxed)
            );
        }
    }
}
