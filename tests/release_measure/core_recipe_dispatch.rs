// Included by run_core_recipe_dispatch.py in a private child module of an
// archived recipes.rs. No public hook, Cargo feature or shipped code changes.
use super::{Recipe, Term, Transform};
use std::hint::black_box;
use std::time::Instant;

const ROWS: usize = 131_072;
const PASSES: usize = 8;
// Each arm follows each other arm once and occupies each position once.
const ORDERS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];

macro_rules! lane {
    ($lane:ident, $t:ty) => {
        mod $lane {
            use super::*;
            use crate::recipes::RecipeValue;

            type Arm = fn(&Recipe, &[$t], &mut [$t]) -> Result<(), usize>;

            // No black boxes inside row loops. Inputs, descriptor and output
            // storage cross the optimization barrier once per whole traversal.
            #[inline(never)]
            fn recipe(r: &Recipe, input: &[$t], out: &mut [$t]) -> Result<(), usize> {
                let centers = [None; super::super::MAX_TERMS];
                for (i, (row, slot)) in input.chunks_exact(1).zip(out).enumerate() {
                    *slot = r.evaluate_row(row, &centers).ok_or(i)?;
                }
                Ok(())
            }

            #[inline(always)]
            fn term(t: Term, input: &[$t], out: &mut [$t]) -> Result<(), usize> {
                for (i, (&x, slot)) in input.iter().zip(out).enumerate() {
                    *slot = t.evaluate(x, None).ok_or(i)?.transform(Transform::Identity).ok_or(i)?;
                }
                Ok(())
            }

            #[inline(never)]
            fn unary(r: &Recipe, input: &[$t], out: &mut [$t]) -> Result<(), usize> {
                term(r.terms[0], input, out)
            }

            #[inline(never)]
            fn hoisted(r: &Recipe, input: &[$t], out: &mut [$t]) -> Result<(), usize> {
                let mut run = |transform| term(Term { column: 0, transform, center: false }, input, out);
                match r.terms[0].transform {
                    Transform::Square => run(Transform::Square),
                    Transform::Softplus => run(Transform::Softplus),
                    _ => unreachable!(),
                }
            }

            // Source-level control for a compiler that leaves a constant
            // descriptor behind an out-of-line transform call.
            #[inline(never)]
            fn literal(r: &Recipe, input: &[$t], out: &mut [$t]) -> Result<(), usize> {
                #[inline(always)]
                fn run(input: &[$t], out: &mut [$t], op: impl Fn($t) -> $t) -> Result<(), usize> {
                    for (i, (&x, slot)) in input.iter().zip(out).enumerate() {
                        if !x.is_finite() {
                            return Err(i);
                        }
                        let y = op(x);
                        if !y.is_finite() {
                            return Err(i);
                        }
                        *slot = y;
                    }
                    Ok(())
                }
                match r.terms[0].transform {
                    Transform::Square => run(input, out, |x| x * x),
                    Transform::Softplus => run(input, out, |x| x.max(0.0) + (-x.abs()).exp().ln_1p()),
                    _ => unreachable!(),
                }
            }

            const ARMS: [(&str, Arm); 4] = [
                ("recipe", recipe), ("unary", unary), ("hoisted", hoisted), ("literal", literal)
            ];

            fn check(output: &[$t], reference: &[$t]) -> u64 {
                assert_eq!(output.len(), reference.len());
                let mut hash = 0xcbf29ce484222325_u64;
                for (&got, &expected) in output.iter().zip(reference) {
                    assert_eq!(got.to_bits(), expected.to_bits());
                    hash = (hash ^ u64::from(got.to_bits())).wrapping_mul(0x100000001b3);
                }
                hash
            }

            fn sweep(arm: Arm, r: &Recipe, input: &[$t], out: &mut [$t]) {
                arm(black_box(r), black_box(input), black_box(&mut *out)).unwrap();
                black_box(&*out);
            }

            pub(super) fn measure(name: &str, counter_arm: Option<&str>) {
                let transform = Transform::parse(black_box(name), 0.0).unwrap();
                let r = Recipe {
                    terms: vec![Term { column: 0, transform, center: false }],
                    combiners: vec![],
                    output: Transform::Identity,
                };
                r.validate_fitted_shape(1, &[None]).unwrap();
                let mut input: Vec<$t> = (0..ROWS as u32)
                    .map(|i| ((i.wrapping_mul(2654435761) >> 9) as $t - 4194304.0) / 1048576.0)
                    .collect();
                input[..4].copy_from_slice(&[0.0, -0.0, <$t>::MIN_POSITIVE, -<$t>::MIN_POSITIVE]);
                let mut reference = vec![0.0; ROWS];
                let mut output = vec![0.0; ROWS];
                sweep(recipe, &r, &input, &mut reference);
                for (_, arm) in ARMS {
                    let mut special = [0.0; 4];
                    for invalid in [<$t>::NAN, <$t>::INFINITY, <$t>::NEG_INFINITY] {
                        assert_eq!(arm(&r, &[1.0, -0.0, invalid, <$t>::NAN], &mut special), Err(2));
                    }
                    if name == "square" {
                        assert_eq!(arm(&r, &[1.0, <$t>::MAX, 1.0, 1.0], &mut special), Err(1));
                    }
                    output.fill(<$t>::NAN);
                    sweep(arm, &r, &input, &mut output);
                    check(&output, &reference);
                }
                if let Some(selected) = counter_arm {
                    // Optional whole-process perf stat mode. Keep the parity
                    // preflight, then amortize startup with 512 traversals.
                    let (_, arm) = ARMS.into_iter().find(|(label, _)| *label == selected).unwrap();
                    for _ in 0..512 {
                        sweep(arm, &r, &input, &mut output);
                    }
                    println!("{selected},{:016x}", check(&output, &reference));
                    return;
                }
                for block in 0..12 {
                    for (position, index) in ORDERS[block % 4].into_iter().enumerate() {
                        let (label, arm) = ARMS[index];
                        sweep(arm, &r, &input, &mut output);
                        let start = Instant::now();
                        for _ in 0..PASSES {
                            sweep(arm, &r, &input, &mut output);
                        }
                        let elapsed = start.elapsed().as_nanos();
                        let hash = check(&output, &reference);
                        println!("{},{name},{block},{position},{label},{ROWS},{PASSES},{elapsed},{hash:016x}", stringify!($t));
                    }
                }
            }
        }
    }
}
lane!(single, f32);
lane!(double, f64);

pub fn run() {
    if let Some(arm) = std::env::args().nth(1) {
        return single::measure("square", Some(&arm));
    }
    println!("dtype,operator,block,position,arm,rows,passes,elapsed_ns,word_hash");
    for name in ["square", "softplus"] {
        single::measure(name, None);
        double::measure(name, None);
    }
}
