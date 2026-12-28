# Core permutation order reuse and paired bootstrap

On the measured Linux host, all four installed builds agreed on the raw
metric table, ordered public report, warnings and off-clock replay for
each case. With 16,387 rows and the default Core analysis settings,
the median warm compiled call fell from **233.291 to 137.337 ms** with
both changes. Permutation reuse alone took 144.393 ms. Adding paired
bootstrap to that build won two of the four paired rounds. The evidence
for faster permutation analysis is stronger than the evidence for an
additional bootstrap speedup.

## Builds and workloads

These four development wheels used the same filename. The [receipt](receipt.json)
binds their separate source trees, wheel and installed extension SHA-256
digests, build tools, package versions and measurement sources.

| Arm | Change from A | Source commit |
|---|---|---|
| A | Baseline | `4c087046a780a9cc8c4ed417f79b52405a7aa1dd` |
| B | Reuse the complete target order within one permutation | `63700aa2de155191008710ef87e6bd0c5e382725` |
| C | Gather signal and target together for each bootstrap sample | `88868ac3d7164b135e37c30b08d87c779715e468` |
| D | Both changes | `b0e93b0f828b80d5da6d8c0abec17a94beb4632d` |

The [installed runner](../../../tests/release_measure/time_draw_axes.py),
[helper](../../../tests/release_measure/time_core_statistics.py) and
[historical comparator](../../../tests/release_measure/compare_draw_axes.py)
came from `5ed7b95ca41174b0245eacfb81ebe62f91e42131` for every wheel.
All cases explicitly requested Core. Each starts with six standard normal
columns from NumPy seed 201, stored as binary32. The target is column two
divided by eight minus column zero, using zero-based indices. The analysis
seed is 7. Mixed keeps binary32 inputs and binary64 results. The default
metric order is Pearson, Spearman, adaptive mutual information and R².
The MI ceiling is 96. The significance limit of 50 covers every candidate.

The default family has six unary and fifteen pair candidates. Screen
selects four of the six columns for pairs, giving twelve candidates.
Masked additionally sets 61, 34 and 24 entries in columns 1, 3 and 5 to
NaN. A missing unary row leaves a smaller paired population. A nonfinite
mean can invalidate a whole centered product. Fixed uses six unary
candidates. In the table, shapes omit the runner's `signal-` prefix.

| Group | Rows | Precision | Shapes in forward order | Metric sets | Permutations | Bootstrap repeats | Warm calls | Resident |
|---|---:|---|---|---|---:|---:|---:|---|
| sm | 1,025 | mixed | default, screen, fixed, masked | default | 25 | 3 | 3 | yes |
| no | 1,025 | mixed | screen, fixed | default | 0 | 3 | 3 | yes |
| ctl | 1,025 | fp32 | fixed | fixed-mi, pearson | 25 | 1 | 3 | yes |
| lg | 16,387 | mixed | default | default | 25 | 3 | 3 | yes |
| lo | 74,565 | mixed | fixed | default | 25 | 1 | 1 | no |
| hi | 74,566 | mixed | fixed | default | 25 | 1 | 1 | no |

One bootstrap repeat disables bootstrap here. The [draw order](../../../crates/gafime-cpu/src/kernels/precision/draw.rs)
uses eight bytes per rank and one per adaptive MI label in mixed precision.
The policy budgets for 25 draw slots even with only two Rayon workers.
The modeled payload crosses 16 MiB from 16,777,125 to 16,777,350 bytes
between lo and hi. The runner reports eligibility for the changed code.
Within an eligible draw, only full-length paired populations can reuse
the order. The three public counters are continuous metric cache hits,
continuous metric cache builds and candidate table cache hits. They
cannot reveal actual order reuse or measure allocation.

## Paired results

Columns A through D show warm compiled times in milliseconds.
Each process contributes its median
post-warmup time. Each arm then contributes the median over four fresh
processes. A/B is the baseline median divided by the median for B. A ratio
above one favors the denominator. Parentheses count the rounds in which
that arm was faster. The final column uses the separately timed resident
public call. Comparisons use the original nanoseconds.

| Case | A | B | C | D | Warm A/B | Warm A/C | Warm B/D | Warm C/D | Warm A/D | Resident A/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sm default | 10.483 | 8.083 | 10.140 | 8.055 | 1.297 (3) | 1.034 (4) | 1.003 (3) | 1.259 (3) | 1.301 (4) | 1.417 (4) |
| sm screen | 5.734 | 4.482 | 5.734 | 4.026 | 1.279 (4) | 1.000 (2) | 1.113 (4) | 1.424 (4) | 1.424 (4) | 1.460 (4) |
| sm fixed | 2.452 | 1.865 | 2.461 | 1.790 | 1.315 (4) | 0.996 (2) | 1.042 (4) | 1.375 (4) | 1.370 (4) | 1.513 (4) |
| sm masked | 4.108 | 3.533 | 4.739 | 3.492 | 1.163 (4) | 0.867 (0) | 1.011 (3) | 1.357 (4) | 1.176 (4) | 1.206 (4) |
| no screen | 1.034 | 1.036 | 1.107 | 1.008 | 0.998 (2) | 0.934 (2) | 1.028 (3) | 1.098 (4) | 1.026 (4) | 1.033 (2) |
| no fixed | 0.572 | 0.650 | 0.591 | 0.580 | 0.879 (0) | 0.967 (1) | 1.122 (4) | 1.019 (2) | 0.986 (2) | 0.977 (2) |
| ctl fixed-mi | 0.307 | 0.292 | 0.284 | 0.409 | 1.051 (3) | 1.082 (1) | 0.713 (1) | 0.693 (1) | 0.750 (1) | 0.894 (2) |
| ctl pearson | 0.131 | 0.129 | 0.135 | 0.127 | 1.011 (3) | 0.970 (3) | 1.017 (2) | 1.061 (3) | 1.029 (3) | 0.955 (2) |
| lg default | 233.291 | 144.393 | 232.316 | 137.337 | 1.616 (4) | 1.004 (3) | 1.051 (2) | 1.692 (4) | 1.699 (4) | 1.615 (4) |
| lo fixed | 307.479 | 177.852 | 294.499 | 184.560 | 1.729 (4) | 1.044 (3) | 0.964 (2) | 1.596 (4) | 1.666 (4) | — |
| hi fixed | 284.082 | 312.060 | 285.903 | 287.099 | 0.910 (2) | 0.994 (1) | 1.087 (2) | 0.996 (1) | 0.989 (2) | — |

Across sm and lg the combined build won all 20 paired warm and 20 paired
resident comparisons against A. B beat A and D beat C in 19 of 20 warm
comparisons each. Several controls moved adversely.

- In masked analysis C lost all four warm comparisons against A.
  The [separate bootstrap study](../v1.1-core-paired-bootstrap/README.md)
  compared these same A and C artifacts under different workloads, calling
  them A and B in that study.
- Without permutations the fixed B median rose from 0.572 to 0.650 ms.
  B lost all four rounds even with the optimized draw code idle.
- With fixed-width MI alone neither optimization is eligible. D lost
  three warm rounds against A and its median rose from 0.307 to 0.409 ms.
  Its resident median rose from 0.411 to 0.459 ms. Pearson alone had a
  lower warm median but a higher resident median for D.
- At 74,565 rows, B and D each beat A in four of four rounds. Adding
  one row exceeds the payload cap. At 74,566 rows the B median rose
  9.8% above A, and the D median rose 1.1% above A. Both split the
  four rounds with A. The benefit disappears above the modeled cap in
  these samples. The two sizes use distinct inputs, and the baseline
  median itself dropped from 307.479 to 284.082 ms.

These are local observations. Four processes per arm, correlated cases
within workers and a single warm sample per edge worker limit inference.
The comparison does not establish a general latency bound or isolate
time inside either loop. No GPU, other backend, release or broad
statistical qualification follows from these timings.

## Timing and correctness boundaries

The first eager call includes input acquisition and analysis with the
ordinary resident-cache policy. Compilation is separate. The compiled
handle runs once, then once for warmup, then the measured warm calls.
The warmup result was checked and its duration discarded. Replacement
and the first analysis of the reversed target have separate clocks.
The original target is restored and checked. Resident
calls include acquisition and hashing. Their first call may reuse the
entry left by eager analysis. The runner mutates the target in place and
checks both the changed and restored results. Report traversal, validation,
hashing of output and handle close occur outside the call clocks.

Each worker compares digests of the raw score bytes and of the ordered
candidates, diagnostics, bootstrap, permutation results, decision and
precision against its own eager call. Warnings have a separate digest.
It checks replacement against a fresh uncached analysis. The off-clock
maxT reference independently shuffles each target, re-screens the family
through a no-significance handle and counts inclusive exceedances. The
bootstrap reference rebuilds interactions before resampling by candidate ID
and repeat, scores each paired draw through a unary call, and reconstructs
the mean and population standard deviation. Both references share the
installed metric kernels. The archive retains count matrices and hashes of
the replayed maxima and bootstrap samples. Offline replay checks this
evidence without recomputing the hidden native draws.

All eleven planted cases detected a signal. Where permutations ran, the
anchor `interaction:0` had zero hits and p = 1/26 in each metric's result
precision. Stability-only cases have no permutation p-values. The runner
checks the 0.05 permutation and 0.1 stability cutoffs on the same
candidate and metric when both apply. These measurements provide no
negative-decision control.

## Recover the original records

[Cases](cases.jsonl) stores the common input and output digests, counters,
seed, budget, decisions and oracle evidence once per matched workload.
[Samples](samples.csv) stores every recorded call time in nanoseconds and
the process high-water marks in KiB. Blank fields are absent measurements.
[Workers](workers.csv) preserves launch order, process IDs, UTC start and
finish surrounding the timed command, guard elapsed seconds, starting
one-minute load, minimum observed available GiB, exit status and the
original JSONL hashes. The process timing fields are elapsed, user and
system seconds, maximum RSS in KiB, involuntary and voluntary context
switches. They include Python startup and off-clock work. The runner's
pre-oracle and final RSS values include prior cases in the same process.
Only lg, lo and hi have one case per process.

Median high-water marks in KiB before and after the reference work, each
in A, B, C, D order, were as follows.

| Group | Pre-oracle | Final |
|---|---|---|
| lg | 77856, 77818, 77354, 77610 | 77856, 77984, 77476, 77724 |
| lo | 93214, 93664, 93218, 93856 | 93214, 93722, 93436, 93952 |
| hi | 92682, 93010, 93926, 92608 | 92778, 93106, 93926, 92678 |

The allocator, interpreter and fixture also contribute to these marks.
The measurements do not isolate the temporary order buffers.

From this checkout use Python 3.11 or later. The [replay](replay.py)
uses the standard library. It checks the archived tables and script
hashes, validates all cells and their chronology, reconstructs all 96
worker streams and independently reproduces both historical summaries
for each group. The [tests](../../../tests/release_measure/test_draw_four.py)
also regenerate the input hashes when NumPy is installed.

```bash
d=docs/evidence/v1.1-draw-four
python3 -I "$d/replay.py"
python3 -I "$d/replay.py" --worker sm-2C
python3 -I "$d/replay.py" --time sm-2C
python3 -I "$d/replay.py" --first lo
python3 -I "$d/replay.py" --summary lg
python3 -I "$d/replay.py" --chronological | sha256sum
python3 -m pytest -q tests/release_measure/test_draw_four.py
```

The chronological stream has 176 lines and SHA-256
`beff6cf0d022cc1beefbf35f5ca5f5a59e6ea3c98e0dfc2c12a4e388456070d9`.
The receipt includes the hashes of the original first-round and full
comparisons. To run the historical comparator directly, use a checkout
with LF line endings and recover one group in launch order.

```bash
out=$(mktemp -d)
for id in 1A 1B 1D 1C 2B 2C 2A 2D 3C 3D 3B 3A 4D 4A 4C 4B; do
  python3 -I "$d/replay.py" --worker "lg-$id" > "$out/$id.jsonl"
done
python3 -I tests/release_measure/compare_draw_axes.py \
  "$out"/{1A,1B,1D,1C,2B,2C,2A,2D,3C,3D,3B,3A,4D,4A,4C,4B}.jsonl | sha256sum
```

## Repeat the installed comparison

For each source above use a clean Git archive, a fresh Cargo target
directory, `CARGO_INCREMENTAL=0` and
`maturin build --locked --offline --release --interpreter "$python"`.
Use the default feature set and a separate environment per wheel.
The recorded Linux x86-64 builds used Maturin 1.16.0, rustc 1.100.1,
LLVM 23.1.5, CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. At launch
the wrapper verified the Git tree, wheel SHA-256 and measurement script.
The runner compared the installed Python sources and extension to the
wheel. Supply the exact build source SHA, its absolute wheel and
interpreter paths, and the absolute path to the shared runner.
For example, a forward lg worker outside both source trees used the
following settings.

```bash
unset GAFIME_V1_BOUNDARY_MODULE
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1 \
  nice -n 12 taskset -c 2,3 /usr/bin/time -f '%e %U %S %M %c %w' \
  "$wheel_python" -I -B "$runner" "$source_sha" "$wheel" \
  --precision mixed --rows 16387 --shape signal-default --metrics default \
  --draws 25 --bootstrap 3 --repeats 3 --resident
```

Use the workload table for the other groups. Pass all listed shapes
or metric sets in one process. Use `--reverse` in rounds two and four.
Each group runs ABDC, BCAD, CDBA and DACB. The first four groups ran
in table order. Edge rounds alternated lo/hi, hi/lo, hi/lo and lo/hi.
A guard serialized each worker with the campaign and workstation locks.
The recorded commands ran on 2026-12-28 from 00:35 to 00:57 UTC. A
601-second gap separated lg and lo. Within rounds, hi-2A to hi-2D had
a 136-second gap and lo-3B to lo-3A had a 379-second gap. Each gap is
from the end of the first command to the start of the second. No other
gap exceeded three seconds. The order balances positions and adjacent
arm pairs, but cannot control changes in host state across those waits.
