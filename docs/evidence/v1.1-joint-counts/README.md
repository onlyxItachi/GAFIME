# Recovering fixed-width MI marginals from joint counts

On one x86-64 CPU, accumulating just the joint table and then deriving
both marginals (C) beat direct counting with a cheap total (B) in all
four processes for 107 selected fp32 and mixed cases. The selection used
a **post-hoc** bound on retained pairs. Six of the other 16 fp32 and
mixed cases favored B by median. Nine of 43 fp64 cases **inside** the
bound also favored B.

This standalone experiment measures a warm histogram and score calculation.
It establishes neither a production dispatch threshold nor an installed
workflow speedup. No engine, estimator, public API or package changes here.

## Comparison

The source is GAFIME `643df649080eee62635798d4a78779ce35b0520c`, tree
`345d2fa4f4c4688616d6884bc308f4b400e2cc16`. The driver extracts the
fixed-width fills, scalar and AVX2 mapping, stripe helpers and score loops.
It passes the result of a range lookup directly and adapts module visibility.

| Arm | Per retained pair | Total for the unchanged floating-point reduction |
| --- | --- | --- |
| A | Increment X, Y and joint counts | Original scorer checks dimensions and scans the joint |
| B | Same counting function as A | Sum the X marginal |
| C | Increment joint only | Recover X, Y and total in one pass after the last stripe |

For b bins and N valid pairs, C removes 2N data-dependent increments.
It visits b² cells, writes each X row sum once, adds to a pre-cleared Y
and adds each row sum to the total. All these u32 sums are bounded by N
on the timed inputs. The captured diff deletes four pairs of marginal
increments across the typed counting paths. The common finalizer retains
the original order, correction and normalization. B and C pass a known
total to it. C always does the recovery, including on sparse cases.
The cost of choosing an arm or tracking paired density in a new
implementation was never measured.

* `known` starts with complete finite columns and extrema. It uses a single
  stripe through 16,384 rows and bounded stripes above that size.
* `scan` includes finding paired bounds, compacting pairs through 16,384
  rows, or scanning and then counting in stripes above that size. Both
  typed paths use f32 mapping for fp32 and mixed, f64 for fp64. The
  reduction is f32 for fp32 and f64 for mixed and fp64.
* `counts` and `labels` start with prefiltered byte IDs. The first returns
  the integer total, the second includes mixed scoring. These synthetic
  controls exclude mapping and supply no adaptive-estimator measurement.

The three arms share warm scratch and repeated input in each case.
The timer includes resizing, clearing, counting, the indicated finalizer
and checking every returned word. Table checks run after each interval.
The joint and both marginals at 96 bins occupy 37,632 bytes of u32
storage. In a 16,384-row scan at 32 bins, recorded vector capacity
including compacted pairs was 135,424 bytes for f32 inputs and 266,496
for f64. At 16,385 rows it was 4,352 bytes for either. This measures
scratch capacity only. There are no peak RSS, allocation or CPU-time
comparisons. Inputs, resident lookup, planning, dispatch outside the
leaf, permutations, target changes and reporting are outside the clock.

## Recorded checks and timing design

Linux x86-64, AMD Ryzen AI 9 HX 370, logical CPU 2, Rust 1.100.1,
LLVM 23.1.5, 2026-12-28 UTC. The six guarded jobs comprised one build,
one verification and four separate timing processes. Affinity and
low priority did not isolate the host or fix CPU frequency. The assembly
index records emitted AVX2 routines. Runtime instruction counts and the
selected ISA per call were not logged.

The native check reported 15,550 route checks over ten bin levels.
A separate two-pass scalar oracle found paired bounds and built u64 joint
and marginal counts. The driver compared successful fills to all three
tables and required matching result bits or integer totals. The oracle
used the same generic score reduction, with a separate analytical check
on one narrow range. Controls included nonfinite pairs, bin edges, tiny
and extreme ranges, degenerate inputs and stripe boundaries. Early exits
required zero without promising scratch contents. Wide merge checks used
groups of 7 or 8,191 rows. A constructed table exercised a u32 maximum
total. No population above that limit was physically processed.

Each process visited all 245 cases, in original order, reverse order,
rotated left by 122 or reversed after that rotation. Every case used
all six arm permutations once per process, cycling from an offset based
on process and position. Each interval timed
`clamp(floor(131072 / (rows + b²)), 1, 256)` calls. The four CSVs
retain 5,880 paired triples and 17,640 integer nanosecond durations.
No trials were removed.

Each case time is the median of four process medians per call. Each
ratio is the median of four process medians of **paired trial ratios**.
An A/C or B/C above one favors C. The table gives each case equal weight.
The two win columns count cases with a ratio above one in every process.
The last column counts cases whose median B/C is below one.

## Results by retained population

The exploratory rule is `pairs >= max(512, 8 * b²)`. The smallest dense
typed input had 512 pairs. The original planner's density constant is
eight per cell, applied to declared rows for shape selection. CSV
`density_ok` records that row inequality alone. Replaying the rule uses
the actual finite pair count and leaves the shape unchanged. The grid
cannot isolate the value of the 512 floor or establish an optimal crossover.

| Input | Meets rule | Cases | Median A/B | Median A/C | Median B/C | Min B/C | C over A in 4/4 | C over B in 4/4 | B/C < 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 + mixed | yes | 107 | 1.00722 | 1.29418 | 1.27182 | 1.08766 | 107 | 107 | 0 |
| fp32 + mixed | no | 16 | 1.01674 | 1.07614 | 1.02232 | 0.80295 | 16 | 10 | 6 |
| fp64 | yes | 43 | 1.00421 | 1.06122 | 1.05302 | 0.91961 | 30 | 29 | 9 |
| fp64 | no | 3 | 1.00832 | 1.00945 | 0.99431 | 0.93144 | 1 | 0 | 2 |
| counts | yes | 28 | 1.00093 | 1.27730 | 1.27221 | 1.01358 | 28 | 28 | 0 |
| counts | no | 10 | 1.14424 | 1.27345 | 0.98491 | 0.27504 | 8 | 4 | 5 |
| labels | yes | 28 | 1.00149 | 1.23466 | 1.22844 | 1.01249 | 28 | 28 | 0 |
| labels | no | 10 | 1.04339 | 1.06038 | 0.98927 | 0.81096 | 9 | 5 | 5 |

Of the 107 selected f32-input cases, median B/C was 1.29946 for 22 known
fp32 cases and 1.36585 for 43 known mixed cases. It was 1.13630 and
1.12037 respectively for 21 scans each. C won 2,564 of 2,568 individual
trials against B. The four exceptions were broad scans at 1,048,583 rows.
Fixtures include broad, one or both axes concentrated near zero, binary,
diagonal and missing data. The case mix is uneven and includes repeated
populations across profiles. The ratios are descriptive.

| Example | Rows | Pairs | Bins | A µs | B µs | C µs | B/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 scan, both hot | 512 | 512 | 8 | 1.262 | 1.244 | 1.145 | 1.08766 |
| mixed known, broad | 131,077 | 131,077 | 96 | 143.543 | 142.223 | 113.888 | 1.25134 |
| mixed scan, broad | 131,077 | 131,077 | 96 | 227.470 | 226.988 | 198.180 | 1.14565 |
| mixed known, both hot | 127 | 127 | 96 | 3.243 | 2.349 | 2.932 | 0.80295 |
| fp32 scan, thin | 16,384 | 121 | 32 | 10.802 | 10.620 | 10.680 | 0.99393 |
| fp64 known, both hot | 1,048,583 | 1,048,583 | 96 | 1509.337 | 1507.437 | 1674.425 | 0.91961 |

The four short mixed losses to B used forced 96-bin tables with 127 or
1,025 rows. The other two losses were thin fp32 and mixed scans with 121
pairs, both faster than A. The thin scans at 16,385 and 131,077 rows
retained 122 and 964 pairs and favored C over B for both f32-input profiles.
At 73,727 rows the forced broad mixed known case also favored C despite
missing the 96-bin threshold by one. For fp64, eight of the nine losses
inside the rule had both axes hot and one was binary. In the last example
C lost all 24 trials to both alternatives. Below the bound fp64 B/C fell
to 0.93144 at 16,385 rows. These results warrant independent checks of
short, sparse and fp64 costs before considering integration. An integrated
scorer that sums X separately after recovery also differs from C.

## Offline verification

From the repository root with Python 3.11+ and the standard library, run

```sh
python3 -IB docs/evidence/v1.1-joint-counts/replay.py
python3 -IB tests/release_measure/test_joint_counts.py
python3 -IB docs/evidence/v1.1-joint-counts/replay.py --cells --extract recovered-joint
```

[raw.json.xz](raw.json.xz) has SHA-256
`494928870e9c094234895e14aed5ff22a3e50a2335642373aab382f0a39d921d`.
The [replay](replay.py) checks the pinned manifest, Git blob IDs,
generated Rust files and diff, six guard stamps, recorded outputs,
CSV digests, schedules, clock bounds, retained pairs, capacity,
occupancy bounds and compatible answers. It runs no archived code.
The guard excerpts include start and finish, elapsed seconds, exit
status, output and original log digests. The native assertion results
survive as successful exits and summary output. Individual oracle tables
were never logged, so offline validation cannot repeat those comparisons.

`--cells` includes each case, per-call microseconds in A/B/C order and
paired process ratios. `--extract` requires a fresh directory and restores
25 text files. `--source PATH` compares the four Rust inputs in a historical
checkout byte for byte. `--against PATH` checks the original capture,
including the launcher, plan, executable and assembly retained by digest
only. `--logs PATH` compares original guard log digests.

To build a **new** standalone run after reviewing the recovered source,
use a matching Linux host from the recovered directory. Preserve any
new outputs separately from the original CSVs.

```sh
rustc --edition=2021 -Dwarnings -C opt-level=3 -C codegen-units=1 --emit link=probe,asm=probe.s generated.rs
nice -n 12 taskset -c 2 ./probe check
for p in 1 2 3 4; do nice -n 12 taskset -c 2 ./probe "$p"; done
```
