use std::time::Instant;

use gafime_cpu::{
    kernels::MetricKernel,
    precision::CpuPrecisionMatrix,
    recipes::{CandidateResult, Combiner, CompiledRecipes, Recipe, Term, Transform},
};
use gafime_types::PrecisionProfile;
use rayon::ThreadPoolBuilder;

const PROFILES: [PrecisionProfile; 3] = [
    PrecisionProfile::Fp32,
    PrecisionProfile::Mixed,
    PrecisionProfile::Fp64,
];

fn term(column: u32, transform: Transform, center: bool) -> Term {
    Term {
        column,
        transform,
        center,
    }
}

fn interaction(left: Term, right: Term, output: Transform) -> Recipe {
    Recipe {
        terms: vec![left, right],
        combiners: vec![Combiner::Multiply],
        output,
    }
}

fn unary(term: Term) -> Recipe {
    Recipe {
        terms: vec![term],
        combiners: vec![],
        output: Transform::Identity,
    }
}

fn parity_recipes() -> Vec<Recipe> {
    let shared = term(0, Transform::Log, false);
    vec![
        unary(term(0, Transform::Identity, false)),
        interaction(shared, term(1, Transform::Sqrt, false), Transform::Identity),
        interaction(
            shared,
            term(2, Transform::Identity, true),
            Transform::Negate,
        ),
        unary(term(2, Transform::Tanh, true)),
        interaction(
            shared,
            term(0, Transform::Identity, false),
            Transform::Square,
        ),
        unary(term(1, Transform::Identity, true)),
        unary(shared),
    ]
}

fn target(rows: usize) -> Vec<f64> {
    (0..rows)
        .map(|row| ((row * 29 + row / 7) % 107) as f64 / 16.0 - 2.0)
        .collect()
}

fn matrix(
    profile: PrecisionProfile,
    rows: usize,
    cols: usize,
    invalid: bool,
) -> CpuPrecisionMatrix {
    let mut features: Vec<f64> = (0..rows)
        .flat_map(|row| {
            (0..cols)
                .map(move |col| ((row * 19 + col * 23 + (row / 3) * col) % 103 + 1) as f64 / 32.0)
        })
        .collect();
    if invalid {
        features[2 * cols + 1] = -1.0;
        features[6 * cols] = -0.0;
    }
    CpuPrecisionMatrix::from_row_major_f64(
        profile,
        rows as u64,
        cols as u32,
        features,
        target(rows),
    )
    .unwrap()
}

type CandidateBits = Result<(Vec<Option<u64>>, Vec<u64>), usize>;

fn bits(results: Vec<CandidateResult>) -> Vec<CandidateBits> {
    results
        .into_iter()
        .map(|candidate| {
            candidate.map(|(means, scores)| {
                (
                    means
                        .into_iter()
                        .map(|mean| mean.map(f64::to_bits))
                        .collect(),
                    scores.into_iter().map(f64::to_bits).collect(),
                )
            })
        })
        .collect()
}

#[test]
fn ordered_groups_preserve_score_bits_and_rejection_across_target_replacement() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let rows = 17;
    let metrics = [
        MetricKernel::Pearson,
        MetricKernel::R2,
        MetricKernel::Spearman,
        MetricKernel::MutualInfo,
    ];
    pool.install(|| {
        for profile in PROFILES {
            let build = |groups| {
                CompiledRecipes::new_with_parallel_groups(
                    matrix(profile, rows, 3, true),
                    parity_recipes(),
                    metrics.to_vec(),
                    8,
                    groups,
                )
            };
            assert!(build(0).is_err());
            assert!(build(5).is_err());
            let mut serial = CompiledRecipes::new(
                matrix(profile, rows, 3, true),
                parity_recipes(),
                metrics.to_vec(),
                8,
            )
            .unwrap();
            let original = bits(serial.analyze().unwrap());
            assert_eq!(original[1], Err(2));
            assert_eq!(original[2], Err(6));
            assert_eq!(original[6], Err(6));
            let updated_target: Vec<f64> = target(rows).into_iter().map(|y| -y).collect();
            let replace = |compiled: &mut CompiledRecipes| {
                let replacement = updated_target.clone();
                if profile == PrecisionProfile::Fp64 {
                    compiled.replace_target_f64(replacement).unwrap();
                } else {
                    compiled
                        .replace_target_f32(replacement.into_iter().map(|y| y as f32).collect())
                        .unwrap();
                }
            };
            replace(&mut serial);
            let updated = bits(serial.analyze().unwrap());
            assert_ne!(original[0], updated[0]);
            assert_eq!(
                original[3].as_ref().unwrap().0,
                updated[3].as_ref().unwrap().0
            );
            for groups in [1, 2, 3, 4] {
                let mut compiled = build(groups).unwrap();
                assert_eq!(bits(compiled.analyze().unwrap()), original);
                replace(&mut compiled);
                assert_eq!(bits(compiled.analyze().unwrap()), updated);
            }
        }
    });
}

#[test]
#[ignore = "paired release-mode CPU measurement"]
fn measure_parallel_recipe_groups() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    println!("rows,candidates,profile,pair,parallel_first,serial_ns,parallel_ns");
    pool.install(|| {
        for (rows, candidates) in [(48, 4), (131_072, 24)] {
            for profile in PROFILES {
                let build = |groups| {
                    let recipes = (0..candidates)
                        .map(|candidate| {
                            interaction(
                                term(0, Transform::Softplus, true),
                                term(candidate % 12 + 1, Transform::Identity, false),
                                if candidate < 12 {
                                    Transform::Identity
                                } else {
                                    Transform::Tanh
                                },
                            )
                        })
                        .collect();
                    CompiledRecipes::new_with_parallel_groups(
                        matrix(profile, rows, 13, false),
                        recipes,
                        vec![MetricKernel::Pearson],
                        8,
                        groups,
                    )
                    .unwrap()
                };
                let mut serial = build(1);
                let mut parallel = build(4);
                let expected = bits(serial.analyze().unwrap());
                for _ in 0..3 {
                    assert_eq!(bits(serial.analyze().unwrap()), expected);
                    assert_eq!(bits(parallel.analyze().unwrap()), expected);
                }
                let sample = |compiled: &mut CompiledRecipes| {
                    let start = Instant::now();
                    let values = compiled.analyze().unwrap();
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(bits(values), expected);
                    elapsed
                };
                for pair in 0..16 {
                    let parallel_first = pair % 2 == 1;
                    let (serial_ns, parallel_ns) = if parallel_first {
                        let parallel_ns = sample(&mut parallel);
                        (sample(&mut serial), parallel_ns)
                    } else {
                        (sample(&mut serial), sample(&mut parallel))
                    };
                    println!("{rows},{candidates},{profile:?},{pair},{parallel_first},{serial_ns},{parallel_ns}");
                }
            }
        }
    });
}
