//! Compare the two actual Core binary64 reductions on precomputed midranks.
//! Build with rustc --edition=2021 -C opt-level=3 core_midrank_leaf.rs.
//! No sorting, filtering, resampling or report work is timed. The two single
//! modes repeat one arm for external process-level counter collection.

#[allow(dead_code)]
#[path = "../../crates/gafime-cpu/src/simd/covariance_common.rs"]
mod covariance_common;
#[path = "../../crates/gafime-cpu/src/simd/covariance_f64.rs"]
mod covariance_f64;
#[allow(dead_code)]
#[path = "../../crates/gafime-cpu/src/simd/isa.rs"]
mod isa;

use std::hint::black_box;
use std::time::Instant;

type Reduction = fn(&[f64], &[f64]) -> f64;

const ARMS: [(&str, Reduction); 2] = [
    ("ordinary", covariance_f64::pearson_corr_f64),
    ("midrank", covariance_f64::midrank_corr_f64),
];

fn data(rows: usize, constant: bool) -> (Vec<f64>, Vec<f64>) {
    let mut x = (0..rows).map(|i| i as f64).collect::<Vec<_>>();
    let mut y = x.clone();
    // Complete midranks. Include a short final tie group.
    for group in y.chunks_mut(7) {
        group.fill((group[0] + group[group.len() - 1]) * 0.5);
    }
    let mut state = 201u64;
    for i in (1..rows).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        y.swap(i, (state % (i + 1) as u64) as usize);
    }
    if constant {
        x.fill((rows - 1) as f64 * 0.5);
    }
    (x, y)
}

#[inline(never)]
fn trial(x: &[f64], y: &[f64], op: Reduction, count: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..count {
        black_box(op(black_box(x), black_box(y)));
    }
    start.elapsed().as_nanos()
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.is_empty() || args.len() == 2,
        "use [ordinary|midrank rows]"
    );
    println!("isa,rows,constant,bits,block,position,arm,calls,ns");
    let cases = if args.is_empty() {
        vec![257, 4096, 65_537, 186_408, 350_115, 1_048_577, 4_194_305]
    } else {
        vec![args[1].parse::<usize>().unwrap()]
    };
    for rows in cases {
        assert!((2..=4_194_305).contains(&rows));
        for constant in [false, true] {
            if constant && (!args.is_empty() || !matches!(rows, 4096 | 350_115)) {
                continue;
            }
            let (x, y) = data(rows, constant);
            let bits = ARMS[0].1(&x, &y).to_bits();
            assert_eq!(bits, ARMS[1].1(&x, &y).to_bits());
            let isa = isa::detect_isa();
            for (_, op) in ARMS {
                trial(&x, &y, op, 3);
            }
            let measure = |i: usize, block: usize, position: usize, count| {
                let (name, op) = ARMS[i];
                let ns = trial(&x, &y, op, count);
                println!(
                    "{isa:?},{rows},{constant},{bits:016x},{block},{position},{name},{count},{ns}"
                );
            };
            if args.is_empty() {
                for block in 0..12 {
                    let first = usize::from(matches!(block % 4, 1 | 2));
                    for position in 0..2 {
                        measure(first ^ position, block, position, (4_194_304 / rows).max(2));
                    }
                }
            } else {
                let arm = ARMS.iter().position(|(name, _)| *name == args[0]).unwrap();
                measure(arm, 0, 0, (134_217_728 / rows).max(2));
            }
        }
    }
}
