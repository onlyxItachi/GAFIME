# One scoring pass per Core temporal null draw

In a 2,049-row public time-series analysis with seven permutations, the
median warm report time fell from **48.20 ms to 14.33 ms**. The new build
won all 16 matched process pairs. The improvement depends on the requested
work. The Pearson-only and zero-permutation differences were smaller than
their respective same-build variation.

## What changes

Every draw still generates its own temporal features and selects the
eligible family against its shuffled target. Previously, ranking that
family once for each metric and direction meant six ranked queries for
Pearson, Spearman, MI and R². Null draws need the extreme **values**.
They do not report the row that attained each value.

For a validated, materialized, unranked Core plan, the
[reducer](../../../crates/gafime-py/src/continuous/temporal_maxima.rs)
scores the descriptors once using the ordinary typed scorer. A screened
plan contributes its already evaluated unaries and the reducer visits the
remaining family. It keeps one maximum per metric in each parallel fold.
The maximum of absolute finite correlations equals the larger magnitude
of the two signed extremes. MI and R² retain their one-sided rule.
An all-invalid lane keeps its sentinel. A repeated maximum contributes
one hit for the draw, regardless of how many rows attain it.

The change preserves the full-family rank admission checks. It leaves
observed ranking, public results, shuffled targets, bootstrap resampling
and native accelerator ranking in place. Streamed descriptors and ranked
plans retain the previous route. No timing here covers accelerator execution.

## Measured scope

- **A** · [d991a61b](https://github.com/onlyxItachi/GAFIME/commit/d991a61bc962007780048a1d6ff792f67e2a6cb0), installed wheel SHA-256
  `ecc7ba80f796d8cde6e17e8e24d49e071d7e525f696904862ce037a9feadce96`.
- **B** · [9bf815b1](https://github.com/onlyxItachi/GAFIME/commit/9bf815b16133adb4b815299153e1d728a61e349e), installed wheel SHA-256
  `16fc78f2bc81c4a6e7623c4b9552b8744cf2abd74967fe07b1f56197dfa6663c`.
- Both are development builds. Linux x86-64, Ryzen AI 9 HX 370, CPU 2,
  one Rayon worker, CPython 3.15.3, NumPy 2.5.5, Polars 2.2.0. The local
  analysis cache size was one. The worker makes no assumption about hits.

The clock covers `GafimeEngine.analyze(x, y)` through return of the report,
including public input handling, generation, screening, observed analysis
and permutations. It excludes process startup, fixture and engine creation,
warmup, client-side consumption and oracle checks. A fresh process for each
arm ran one warmup and three measured calls per cell. Each process reused
the engine and arrays. The comparison includes unary reuse and the single
pass together. It cannot attribute the savings to either in isolation.

The primary mixed case uses six raw features, one lag-1 feature, arities
one and two, the four metrics above, adaptive MI with ceiling 96 (template
16), seed 201 and seven permutations. Each family includes seven unaries,
15 raw pairs and six pairs with a generated column. The target includes
a centered product, two linear terms and noise. The minimum possible
p-value is 1/8, so this workload exercises the null search but cannot
produce a discovery at 0.05. Separate controls exercise actual crossings.

| Change from primary case | A (ms) | B (ms) | Paired saving | Median absolute A/A change | B wins / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 48.199 | 14.334 | 70.23% | 0.46% | 16 |
| Fixed-width MI | 62.005 | 17.105 | 72.48% | 0.33% | 16 |
| FP32 | 50.472 | 14.690 | 70.86% | 0.82% | 16 |
| FP64 | 47.360 | 13.915 | 70.29% | 0.39% | 16 |
| 12 generated columns from three sources | 83.628 | 20.797 | 75.21% | 1.39% | 16 |
| Only unaries | 15.684 | 8.466 | 45.26% | 2.34% | 16 |
| Only Pearson | 4.680 | 4.406 | 5.02% | 6.39% | 13 |
| No permutations | 4.974 | 4.971 | 0.45% | 1.58% | 10 |

A and B are medians of per-process median elapsed times. Paired savings
use one minus the geometric mean B/A ratio across both orders for each
input, then the median over eight input seeds. Four additional A/A pairs
estimate noise. For the primary case, order medians were 69.76% and 70.79%
and paired CPU time fell 70.22%. One preflight rejected swap-ins before
either arm started. All completed pairs are included. Six trial pairs
had zero system swap-ins (`pswpin`) throughout preflight and both processes. Their
median paired elapsed saving was 70.22%. No trial pair qualified for the
zero-involuntary-switch subset when counting all worker threads. This is
a shared workstation study with one processor and synthetic inputs.

## Two boundaries that affect interpretation

**Lag padding and centering.** A lag column begins with a missing value.
Its unary score can use the surviving pairs. Under the existing
[whole-column centering rule](../../precision-contract.md), a nonfinite
center can leave a higher-order product without a single finite row.
The timed workload includes processing these candidates. It is not a
dense product throughput measurement. The 12-column variant includes
138 pairs involving generated columns.

For example, take `x = [-1, -1, 1, 1, -1]` and `y = [0, 1, -1, 1, -1]`.
The four product scores for x and its lag-1 feature were positive zero,
with a nonfinite source flag and no finite-input overflow. If both columns
are first restricted to the four common rows, the product has Pearson
correlation 1 with the target. Separately centering each column over its
own finite values gives R² of 25/26. A second fixture separates these
rules again (1 versus 1682/3835 for R²). Changing the centering population
would change the mathematics. The optimization keeps existing behavior.

The packet includes 144 public analyses across A and B, Core, CUDA and ROCm,
FP32, mixed and FP64, two five-row inputs and four representations.
The operator used the local RTX 4060 Laptop and Radeon 890M. The center
records verify backend, precision and placement, with payload hashes in
`t42-center/probe.py`. They do not independently enumerate the hardware.
The checks compare generated and
explicitly padded inputs and distinguish the two finite controls. They
establish this limited behavior on both builds, without extending the
Core timing result to a GPU.

**Ties across the whole family.** For an eight-row input and seed 381,
the first 32 draws can miss every hit. The 33rd draw reaches the observed
absolute correlation through a raw interaction. Counting the tie changes
the probability from 1/33 to 2/34 and reverses the 0.05 decision.
With lag six the same draw has two maxima with opposite signs and still
counts once. The signed transcript covers 30 cases and 990 expanded draws
per arm across both target signs and all three profiles.

The other 67 cases per arm record 476 regenerated targets, 10,380
selected-row × metric × draw comparisons, 42 prefix checks, 15 replacement
checks and 39 refusals. They include separate bootstrap checks. Public
shuffle replay shares scoring code. Scalar references and the signed
integer schedule provide independent controls. The export contains
canonical recorded results and hashes, not a trace of private native draws.

## Inspect and replay offline

[The packet](witness.json.xz) contains 132 UTF-8 files in a single XZ
compressed JSON object. SHA-256
`6b4a233351fa77aa174d277d02fb1eb86d1caac39bdb0e47b7307186e847cbc6`.
The [reader](inspect_record.py) checks the outer digest and every member
before exporting to a new directory. Review the exported scripts before
running them. These checks use Python 3.11+ on Linux and require no wheels,
hardware counters or network access.

```bash
python3 -IB inspect_record.py --export temporal-record
cd temporal-record
python3 -IB t42-proof/replay.py
manifest=8922ecb215f0e02d599c809e84d5ce608144e9f19c0bf1b3f900de242e72201b
arms=77c8da0115f22f5eec2548ad7fdf2fc09e8f13c2f60c61492764fe422f364c1b
summary=458a9743a32a4bef0686e1c9b8499b30585c69df97393acbae4334626143b875
last=b1e32014c9440603e02e308500ae98075afe3dea4b17e57f04582f2a63b93972
python3 -IB t42-panel/study.py replay "$manifest" t42a1 "$arms" "$summary"
python3 -IB t42-monitor/monitor.py audit "$manifest" t42a1 "$arms" "$last"
```

The first script checks the canonical oracle and signed-tie records.
Original compressed hashes are historical identifiers. The exported oracle
manifest also records the hash of its private run instructions, which are
omitted. The second script validates the timing records and recomputes the
summary. The last audits the monitor decisions and event chain. Inspect
`t42-panel/README.md` for the protocol, `t42-panel/t42a1/` for individual
measurements and `t42-center/` for the separate centering probes. The
checks replay evidence from A and B. They do not rebuild or benchmark a
different revision.
