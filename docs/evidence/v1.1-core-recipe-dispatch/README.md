# Core recipe dispatch on a fixed unary signal

**One match per signal is worth testing in Core.** On a Ryzen AI 9 HX 370,
selecting a constant transform outside the row loop reduced the measured
Square evaluation time by a factor of 3.27 (f32) or 3.83 (f64). The same
change gave 1.13 and 1.18 for Softplus. This is a single-thread row-loop
diagnostic. No production route changed, and these factors cannot be applied
to scoring, materialization, Python workflows or accelerators.

## What changed between measurements

The [Rust probe](../../../tests/release_measure/core_recipe_dispatch.rs)
calls the private [Core evaluator](../../../crates/gafime-cpu/src/recipes.rs)
in an isolated build of `3fdbb7418f143d7d857044121a5790b2907cee7c`. All arms
evaluate one uncentered column, no combiners, identity output, same typed
input and output slices. Each arm writes one value per row, rejecting the
first invalid input or nonfinite result. Timing starts after preparation.

| Arm | Work in the measured region |
|---|---|
| recipe | Generic `Recipe::evaluate_row`, with a runtime recipe and no fitted means |
| unary | Known unary shape and identity output, runtime transform via `Term::evaluate` |
| hoisted | Select Square or Softplus once per traversal, then pass the constant transform to the same `Term::evaluate` loop |
| literal | Select once and inline the checked equations directly, as a diagnostic control only |

The **unary / hoisted** comparison isolates the effect of exposing the
transform to the compiler. This includes any resulting inlining and
simplification. The gap from **recipe** also includes shape, bounds, and
the dynamic output transform. The literal control tests whether a second
implementation of the math would buy anything material.

## Results

Elapsed nanoseconds per row, median of three process medians. Ratios use
unrounded medians. The final column shows the range of ratios computed
inside each process, without pooling or dropping samples.

| Pointwise type | Operator | recipe | unary | hoisted | literal | unary / hoisted | Range |
|---|---|---:|---:|---:|---:|---:|---:|
| f32 | Square | 3.013 | 1.330 | 0.407 | 0.390 | 3.27× | 3.26–3.32× |
| f64 | Square | 2.626 | 1.617 | 0.422 | 0.423 | 3.83× | 3.71–3.83× |
| f32 | Softplus | 6.534 | 5.389 | 4.771 | 4.803 | 1.13× | 1.13–1.13× |
| f64 | Softplus | 10.203 | 7.897 | 6.715 | 6.724 | 1.18× | 1.17–1.19× |

- The [576 raw timings](samples.csv) cover three fresh processes pinned to
  logical CPU 2 with niceness 10. Each process runs 12 blocks per case.
  Four balanced orders repeat three times, so each arm occupies each
  position equally. There is one untimed warm traversal before each region.
  The elapsed time covers eight traversals of 131,072 rows, including
  per-traversal selection and writes. Compiler barriers surround each
  traversal. No allocation, hashing, random generation or timing call
  occurs inside a row loop.
- Input values are deterministic dyadic fractions in `[-4,4)` plus signed
  zeros and signed minimum normal values. Storage comprises an input,
  output and reference vector, totaling 1.5 MiB for f32 or 3 MiB for f64.
  These are warm, contiguous, cache-sized signals. Frequency and sibling
  thread activity were uncontrolled.
- Every output bit matched the generic evaluator in preflight and after
  each timed region. The word hashes use XOR followed by wrapping multiply
  over native float bits. All arms agreed on first-error indices for NaN,
  both infinities and Square overflow. The f32 lane covers the pointwise
  width shared by fp32 and mixed. No fitted means or reductions were timed.

## What the machine executed

The [receipt](receipt.json) identifies the source, harness, binary, samples,
toolchain and machine. The portable x86-64 release profile used Rust 1.100.1
with fat LTO and one codegen unit. These offsets and mnemonics come from
`objdump -dC` on that exact executable.

| Location | f32 | f64 |
|---|---|---|
| Generic recipe, first term and final transform calls on the unary path | `1aa52`, `1adeb` | `1a142`, `1a51b` |
| Known unary shape, transform call inside the loop | `1af12 call 184f0` | `1a642 call 18740` |
| Transform jump table | `18527 jmp *%rdx` | `1877e jmp *%rcx` |
| Hoisted descriptor comparisons before the two loops | `1af99`, `1afa3` | `1a6d9`, `1a6e3` |
| Hoisted Square | `1b076 mulss` | `1a7ce mulsd` |
| Hoisted Softplus | `1b009 expf`, `1b00f` calls the loaded `log1pf` | `1a753 exp`, `1a759` calls the loaded `log1p` |

Hoisting removed the per-row transform call and indirect jump. Square
remained scalar in both lanes. Softplus still pays for two scalar math
library calls. The literal and hoisted functions even have matching code
sizes within each width (356 and 381 bytes respectively).

### Are the branches unpredictable?

[Linux perf 7.0.14 counters](counters.csv) for f32 Square include process
startup, data generation, correctness preflight across all arms, 512
traversals of the selected arm and final verification. Each row below is
the median of four pinned processes. The counts are normalized by the
67,108,864 selected evaluations. The miss percentage divides branch
misses by branches within each process before taking the median. All
groups reported 100% running time. These are separate runs from the
wall-time samples.

| Arm | Cycles / evaluation | Instructions / evaluation | Branches / evaluation | Branch miss rate |
|---|---:|---:|---:|---:|
| recipe | 16.65 | 73.51 | 16.11 | 0.00080% |
| unary | 7.65 | 40.51 | 8.11 | 0.00116% |
| hoisted | 2.15 | 13.51 | 3.11 | 0.00285% |
| literal | 2.20 | 13.51 | 3.11 | 0.00289% |

For this fixed transform, misprediction was rare even in the dynamic
loop. The evidence points toward fewer retired instructions, calls and
branches as the main opportunity. A sequence of different operators or
interleaved candidates could behave differently.

## Reproduction

From a checkout containing this harness, the
[runner](../../../tests/release_measure/run_core_recipe_dispatch.py)
takes the product sources from Git HEAD. For this measurement the
`crates` tree is `9cfdc95020677ff7f659e9e6cddff66604e4f76c`; check the
tree and root Cargo files before comparing revisions. The runner appends
a probe module declaration only in a temporary snapshot and builds an
example there with an empty target directory. A pilot with a reused target
directory retained an earlier executable and was discarded. No pilot
samples enter this dataset.

```bash
runner=tests/release_measure/run_core_recipe_dispatch.py
python3 "$runner" docs/evidence/v1.1-core-recipe-dispatch --summarize
export RUSTUP_TOOLCHAIN=1.100.1
out=$(mktemp -d)/probe
nice -n 10 python3 "$runner" "$out" --cpu 2
grep -E 'dispatch_probe::(single|double)::(unary|hoisted)>:|RecipeValue>::transform>' "$out/disassembly.txt"
```

Use a permitted Linux CPU with `taskset`, GNU `objdump`, Git, tar, Python
3.11+ and Cargo available. Keep other builds and measurements separate.
The generated executable and full disassembly stay in the output directory.

To repeat the optional counter measurement in Bash with user-mode perf
events available, use the freshly produced binary. Check its SHA-256
against the receipt before and after. Each process prints the selected arm
and f32 Square hash `fa67f2e779b3c6b1`. The archived CSV has SHA-256
`42676967a48d4800bc1a7063ff0c9fefce1a2cb826f0220caa6c23d418e6eed5`.

```bash
(
  set -euo pipefail
  cd "$out"
  export LC_ALL=C
  sha256sum dispatch_probe
  echo "round,arm,count,unit,event,running_ns,running_pct,metric,metric_unit" > counters.csv
  arms=(recipe unary hoisted literal)
  for round in 0 1 2 3; do
    for offset in 0 1 3 2; do
      arm=${arms[(round+offset)%4]}
      nice -n 10 taskset -c 2 perf stat -x, -o perf.tmp \
        -e '{cycles:u,instructions:u,branches:u,branch-misses:u}' ./dispatch_probe "$arm"
      awk -v prefix="$round,$arm," '/^[0-9]/{ print prefix $0 }' perf.tmp >> counters.csv
    done
  done
  sha256sum dispatch_probe counters.csv
)
```

## Decision

Test a narrow fast path on already validated, single-signal materialization
or scoring. Select the transform outside the row loop and reuse the typed
production math. Preserve domain checks and first-error ordering. Keep
the existing generic fallback for other shapes. Row-major batch application
has its own rejection order. Reordering that traversal would need separate
proof. Compare actual compiled signal generation and public calls before
promotion, including small signals and combinations with existing term reuse.
These measurements provide no reason to specialize all combinations,
change arithmetic, or infer a universal advantage for any instruction set.
