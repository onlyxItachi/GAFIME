//! Scoped host timing of fixed-width MI filtering and bounds preparation.

use std::{hint::black_box, time::Instant};

use super::*;

type Prepare<T> = fn(&[T], &[T], &mut Vec<T>, &mut Vec<T>) -> [(T, T); 2];

fn separate_f32(
    x: &[f32],
    y: &[f32],
    left: &mut Vec<f32>,
    right: &mut Vec<f32>,
) -> [(f32, f32); 2] {
    finite_pairs_f32_into(x, y, left, right, |_, _| {});
    [min_max_f32(left), min_max_f32(right)]
}

fn separate_f64(
    x: &[f64],
    y: &[f64],
    left: &mut Vec<f64>,
    right: &mut Vec<f64>,
) -> [(f64, f64); 2] {
    finite_pairs_f64_into(x, y, left, right, |_, _| {});
    [min_max_f64(left), min_max_f64(right)]
}

fn time<T: Copy>(
    prepare: Prepare<T>,
    loops: usize,
    x: &[T],
    y: &[T],
    scratch: &mut (Vec<T>, Vec<T>),
) -> u128 {
    let start = Instant::now();
    for _ in 0..loops {
        let bounds = black_box(prepare)(black_box(x), black_box(y), &mut scratch.0, &mut scratch.1);
        black_box((&scratch.0, &scratch.1, bounds));
    }
    start.elapsed().as_nanos()
}

fn compare<T: Copy, Bits: PartialEq + std::fmt::Debug>(
    profile: &str,
    prepare: [Prepare<T>; 2],
    cast: impl Fn(f64) -> T,
    bits: fn(T) -> Bits,
) {
    const REPEATS: usize = 30;
    const WARMUPS: usize = 10;
    for rows in [2_048, 4_096, 65_536] {
        for case in ["finite", "sparse_invalid", "dense_invalid"] {
            let mut x = (0..rows)
                .map(|row| cast(((row * 17 % 7919) as f64 - 3051.0) / 127.0))
                .collect::<Vec<_>>();
            let mut y = (0..rows)
                .map(|row| cast(((row * 127 % 8191) as f64 - 1841.0) / 121.0))
                .collect::<Vec<_>>();
            x[2] = cast(-0.0);
            x[3] = cast(0.0);
            if case == "sparse_invalid" {
                x[rows / 4] = cast(f64::INFINITY);
                y[rows - 1] = cast(f64::NAN);
            }
            if case == "dense_invalid" {
                for index in (0..rows).step_by(7) {
                    x[index] = cast(f64::NAN);
                    y[index] = cast(0.25);
                }
            }
            let mut scratch = [
                (Vec::with_capacity(rows), Vec::with_capacity(rows)),
                (Vec::with_capacity(rows), Vec::with_capacity(rows)),
            ];
            let expected = {
                let (left, right) = &mut scratch[0];
                prepare[0](&x, &y, left, right)
            };
            let actual = {
                let (left, right) = &mut scratch[1];
                prepare[1](&x, &y, left, right)
            };
            assert_eq!(
                actual.map(|(lo, hi)| (bits(lo), bits(hi))),
                expected.map(|(lo, hi)| (bits(lo), bits(hi)))
            );
            assert!(scratch[0].0.iter().copied().map(bits).eq(scratch[1]
                .0
                .iter()
                .copied()
                .map(bits)));
            assert!(scratch[0].1.iter().copied().map(bits).eq(scratch[1]
                .1
                .iter()
                .copied()
                .map(bits)));
            for slot in 0..2 {
                time(prepare[slot], WARMUPS, &x, &y, &mut scratch[slot]);
            }
            let loops = 524_288 / rows;
            let mut order: Vec<_> = (0..REPEATS).map(|trial| trial % 2).collect();
            let mut seed = 128_761_034u64;
            for index in (1..order.len()).rev() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                order.swap(index, (seed >> 32) as usize % (index + 1));
            }
            for (trial, first) in order.into_iter().enumerate() {
                let mut sample = [0; 2];
                for slot in [first, 1 - first] {
                    sample[slot] = time(prepare[slot], loops, &x, &y, &mut scratch[slot]);
                }
                println!(
                    "prep\t{profile}\t{rows}\t{case}\t{trial}\t{first}\t{loops}\t{}\t{}",
                    sample[0], sample[1]
                );
            }
        }
    }
}

#[test]
#[ignore = "paired preparation-only timing diagnostic"]
fn fixed_mi_preparation_paired_probe() {
    println!("kind\twidth\trows\tcase\ttrial\tfirst\tloops\tseparate_ns\tfused_ns");
    compare(
        "f32",
        [separate_f32, fixed_pair_ranges_f32],
        |value| value as f32,
        f32::to_bits,
    );
    compare(
        "f64",
        [separate_f64, fixed_pair_ranges_f64],
        std::convert::identity,
        f64::to_bits,
    );
}
