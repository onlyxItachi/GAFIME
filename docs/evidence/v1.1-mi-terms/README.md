# Reusing exact terms in adaptive CPU mutual information

At 73,728 paired rows and 96 bins, a tagged table of previously evaluated
terms reduced the median time from **77.421 to 37.687 µs** for one planted
association. Those binary64 timings start with the two byte-label arrays.
Precomputing marginal and small joint probabilities alone took 63.072 µs.
On a four-bin diagonal, the tagged version took 0.137 µs against 0.103 µs
for the original.

This is a standalone experiment on one CPU at GAFIME
`33bca97818923b6eeef213357bcf24612301e52c`, tree
`d3beeff7aaba12eac38d9c5ea48db05281fc5582`. All 348 jobs are included.
The tagged version lost to the original by paired median on 39 of them.
The experiment covers the adaptive estimator after ordering. It establishes
no installed speedup, production cutoff or change to the fixed-width path.

## Why identical terms occur

For N finite pairs, a nonzero joint count k and marginal populations x and y,
the scorer forms p = k/N, a = x/N and b = y/N. It adds
`p * ln(p / (a * b))`. Each integer converts directly to the reduction
type. Within a table, the ordered triple (x, y, k) determines all operands.
Reusing the value of that expression still gives each nonzero cell one
addition in the original row-major order. There is no multiplication by
the frequency of a term. The same finite-sample correction and clamp follow
the sum. Core adaptive MI does not normalize this score.

For untied values the original midpoint rule maps rank j to floor(j B / N)
at B bins. Population i is the difference between ceil((i+1) N / B) and
ceil(i N / B). Each axis has at most two populations and the joint table
has at most four ordered population pairs. When N is divisible by B, one
pair suffices. Tie blocks, compacted bins and discrete labels change the
populations. All memoized values in this study expire at the end of each
table, even if a later permutation preserves both marginals.

| Arm | Work after the common marginal count |
| --- | --- |
| A | Use the pinned adaptive estimator unchanged |
| P | Compute a column probability vector and hoist the row probability |
| Q | Add the probabilities 1/N through 64/N to P and divide directly for larger counts |
| T | Add a lazy memo of complete terms for counts 1 through 64 to P |
| U | Add a lazy memo of complete terms for arbitrary counts to P, verifying an integer count tag on every lookup |
| S | Use A below 256 cells or when fewer than 16 of the first 32 cells are occupied. Otherwise use U |

T and U try to classify each marginal into at most three distinct integer
populations. A fourth value on either axis sends the table to P. Each
ordered class pair owns 64 slots. T uses a validity mask and computes large
terms directly. U indexes by the low six bits of k−1. A mismatched tag
causes a fresh evaluation and replacement. The initial zero tag cannot
match a nonzero cell. These choices bound the extra classification work
to three comparisons per marginal and the memo to 576 slots per call.
The number of logarithms removed equals the full-term hit count.

## Observations

A **joint** job starts at the completed u32 joint table and includes
marginal allocation, counting and scoring. A **labels** job also allocates,
clears and fills that table using the original label loop, shared by all
arms through a non-inlined adapter. Inputs are warm and repeated. No
pair filtering, sorting, materialization, permutation, ranking, target
replacement or reporting is timed. The binary32 reduction covers fp32.
Binary64 covers the shared arithmetic of mixed and fp64 on these identical
labels. It is a single measurement for that reduction width.

The following 24 dense tables are the independent, planted balanced and
planted offset fixtures at 16, 24, 32, 48, 64 and 96 bins. The first two
families use 8 B² rows and the offset adds B/2. Seeds 2131 and 6823 both
appear for balanced and offset at 16, 48 and 96 bins. Other entries use
2131. The split at 16 is exploratory. For every job in this group each of
T, U and S beat A, P and Q on all four process medians. The final column
counts individual rounds where U beat A.

| Boundary | Reduction | A/T | A/U | P/U | Q/U | U wins out of 576 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Joint | binary32 | 2.33973 | 2.24282 | 1.86887 | 1.85971 | 576 |
| Joint | binary64 | 3.20698 | 3.17356 | 2.66517 | 2.40437 | 576 |
| Labels | binary32 | 1.48161 | 1.45966 | 1.33256 | 1.31609 | 575 |
| Labels | binary64 | 1.82505 | 1.84022 | 1.64300 | 1.53989 | 576 |

The 96-bin balanced fixture at seed 2131 has 9,204 occupied cells and 54
distinct ordered triples. U avoids 9,138 logarithms and T avoids 9,090.
The four labels binary64 A/U process medians were 2.139, 2.052, 2.051
and 2.065. At 1,048,579 rows, only two of 9,216 cells are eligible for
T and neither repeats. U avoids 8,819 logarithms. Its joint binary64
ratio is 3.7075, but including label counting gives 1.1109. The cost of
visiting every pair grows while the number of table cells stays fixed.

Selected medians in microseconds per call, all at seed 2131. IDs refer to
the archived grid. Results below one in the last column favor A.

| ID and fixture | Boundary | Bits | A | P | Q | T | U | S | A/U |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 balanced | Joint | 32 | 31.750 | 25.937 | 26.016 | 12.217 | 12.986 | 12.952 | 2.4418 |
| 73 balanced | Labels | 32 | 56.324 | 50.564 | 50.632 | 36.843 | 37.692 | 37.612 | 1.4949 |
| 73 balanced | Joint | 64 | 52.978 | 44.624 | 38.297 | 13.746 | 13.077 | 13.140 | 4.0523 |
| 73 balanced | Labels | 64 | 77.421 | 69.374 | 63.072 | 38.069 | 37.687 | 37.554 | 2.0585 |
| 76 offset | Labels | 64 | 78.202 | 69.882 | 64.624 | 38.557 | 38.200 | 38.212 | 2.0393 |
| 85 large | Joint | 64 | 55.397 | 47.317 | 49.002 | 51.751 | 14.858 | 14.876 | 3.7075 |
| 85 large | Labels | 64 | 403.640 | 395.700 | 398.698 | 399.803 | 363.123 | 362.286 | 1.1109 |
| 78 rare | Joint | 64 | 52.374 | 43.908 | 38.202 | 43.984 | 43.937 | 43.911 | 1.1932 |
| 35 collision | Joint | 64 | 1.352 | 1.153 | 1.180 | 1.203 | 1.320 | 1.351 | 1.0107 |
| 35 collision | Labels | 64 | 43.175 | 42.937 | 43.080 | 43.090 | 43.230 | 43.164 | 0.9986 |
| 2 diagonal | Joint | 64 | 0.045 | 0.050 | 0.073 | 0.072 | 0.077 | 0.047 | 0.5833 |
| 2 diagonal | Labels | 64 | 0.103 | 0.107 | 0.131 | 0.128 | 0.137 | 0.104 | 0.7747 |

### When cardinality misleads

* Among the 39 tables with a single population per axis, U's fraction of
  occupied cells served by memo hits ranged from zero to 99.79%. On the
  16-bin collision control, every count is 1 + 64 × ((i + j) mod 16).
  The 16 distinct triples imply 240 possible reuses out of 256 cells.
  U's direct mapping loses all of them. T reuses 15 terms. P/U is 0.85173
  for joint binary64, even though A/U is slightly above one.
* At most three populations per axis admitted 68 tables. Their median U
  hit fraction was 92.57%. Looking at rows alone happened to select the
  same set. There is no independent test of a row-only decision here.
  At most nine occupied ordered population pairs selected 75 tables.
  In the five rare fixtures, moving only three observations produced
  five row populations. Their median theoretical reuse was 91.98%,
  but T and U both took P. Among all 19 tables sent to P, no U job beat
  all three controls on all process medians.
* S skipped U on 69 jobs where U beat all three controls in every process.
  Its early test protects some very small tables. It can also miss useful
  reuse on sparsely occupied tables and the dense 8- and 12-bin cases.
  All dense four-bin jobs favored A over U.
* A **post-hoc** shape filter requiring at least 16 occupied bins on
  each axis and at most three marginal populations per axis admits 47
  tables. U beat A, P and Q in every process for 173 of their 188 jobs.
  Three paired medians favored A, the 16-bin diagonal in labels binary32
  and the collision case in both label widths. The other 12 missed at
  least one process comparison. This filter was evaluated on existing
  results. Its own dispatch and fallback cost were never measured.

Across the entire grid T, U and S respectively beat all three controls
on every process median for 175, 209 and 141 jobs. The 39 U losses to A
include 9 joint binary32, 9 joint binary64, 11 labels binary32 and 10
labels binary64 jobs. The grid is deliberately uneven. A real adaptive
implementation would need separate installed measurements with filtered
pairs, ties, target changes, ordinary high-cardinality inputs and full
permutation decisions before adopting a dispatch rule.

## Arithmetic checks, work and placement

The harness used the pinned template selector, finite ordering and
adaptive label assignment on 87 generated inputs spanning 4 through
96 bins. Grid values are finite integers exactly representable in both
storage widths. Independent frequency counts checked label assignments,
and a transposed u64 histogram checked the u32 joint table. The unmodified
from-labels function checked the adapter at both count widths. Additional
inputs include spikes, rounded ties, skewed categories, nearly diagonal
associations, binary targets, high counts and cyclic counts.

Before timing, 308 separate counter fixtures challenged degenerate shapes,
signed-zero ties, adjacent binary64 values, counts near 64, 128, 2²⁴ and
2⁵³, double rounding, collisions and the u32 and u64 limits. Large counts
were constructed directly. No billion-row input was processed. The
driver used independent u128 sums, checked every changed term against
the original expression before the clamp and required exact final bits
in both instrumented and ordinary calls. These comparisons apply to this
build and math library. Offline replay checks the recorded result words
and reconstructs hit counts. A separate count-ratio logarithm and accurate
sum give maximum absolute differences of 3.07 × 10⁻⁵ for binary32 and
7.82 × 10⁻¹⁴ for binary64. This diagnostic uses different rounding.

The build used Rust 1.100.1 and LLVM 23.1.5 on Linux x86-64. The probe ran
on logical CPU 2 of an AMD Ryzen AI 9 HX 370 on 2026-12-28 UTC. Low priority
and affinity did not isolate the host or fix its clocks. In each of four
fresh processes, cases ran in original, reverse, half-rotated or reversed
half-rotated order. The four combinations of boundary and reduction
rotated within each case. Six arm orders balanced all positions and each
ordered adjacent pair once per job per process. An untimed warm call of
the same arm preceded each batch. Every timed call checked score bits.

For C cells and N pairs each interval used floor(24576/C) calls for joint,
or floor(131072/(N+8C)) for labels, clamped to [1, 1024]. The raw CSVs
retain 8,352 paired rounds and 50,112 integer batch durations in ns.
Each reported time is the median of four process medians per call. Each
ratio is the median of four process medians of paired round ratios.
An A/U above one favors U. Group summaries weight jobs equally. The
repeated workloads share inputs and process state. No confidence bounds
or population-weighted speedups are inferred.

The compiler assembly shows the following stack usage in bytes for the
**uninstrumented summation body alone**. Add the explicit stack-pointer
subtractions and six saved registers. The recorded call-frame offset is
eight bytes higher because it includes the return address. These figures
exclude callers, including the two class maps, and callees such as the
logarithm routine. They are neither thread peaks nor RSS measurements.

| Reduction | Counter | P | Q | T | U |
| --- | --- | ---: | ---: | ---: | ---: |
| binary32 | u32 timed | 520 | 776 | 2,920 | 5,144 |
| binary64 | u32 timed | 904 | 1,416 | 5,624 | 7,832 |
| binary32 | u64 checks only | 520 | 776 | 2,920 | 7,448 |
| binary64 | u64 checks only | 920 | 1,432 | 5,640 | 10,152 |

## Offline replay and reproduction

With Python 3.11+ and the standard library, run from the repository root.

```sh
python3 -IB docs/evidence/v1.1-mi-terms/replay.py
python3 -IB tests/release_measure/test_mi_terms.py
python3 -IB docs/evidence/v1.1-mi-terms/replay.py --cells --extract recovered-terms
```

[raw.json.xz](raw.json.xz) has SHA-256
`fd8a20ad386e176856d3f7099eeac788d63a3dc15fc1c894ba6291b11133b9cb`.
[Replay](replay.py) executes no archived code. It checks the manifest and
three historical Git blobs, independently regenerates the exact Rust
control, term trace and driver, and restores the 197,792 little-endian
u32 joint cells. It checks all schedules, durations against the enclosing
guard time, label fingerprints across processes, score words, hit counts
and every derived CSV field. Guard summaries retain UTC times, status,
elapsed seconds and digests of output and original logs. The raw labels,
individual term traces and separate challenge outputs were never saved.
Rerunning the Rust harness is required to repeat those assertions.

`--cells` includes per-job and per-process comparisons. `--extract` restores
30 files to a new directory. `--source PATH` compares the three input
files against a historical checkout. For maintainers with the original
capture, `--against PATH` compares the original artifacts including the
executable and assembly digests, and re-derives the stack measurements.
`--logs PATH` checks the seven original guard log digests. The archive
excludes workstation scripts, executables, raw assembly and ambient
machine telemetry.

After inspecting the recovered source, use a **fresh directory** on
a matching host for a new run. Keep its timings separate from the
original measurements.

```sh
set -euC
cd recovered-terms
mkdir rerun
cd rerun
rustc --edition=2021 -Dwarnings -C opt-level=3 -C codegen-units=1 --emit link=probe,asm=probe.s ../probe.rs
nice -n 12 taskset -c 2 ./probe check >grid.csv
cmp grid.csv ../grid.csv
cmp joints.bin ../joints.bin
for p in 1 2 3 4; do nice -n 12 taskset -c 2 ./probe "$p" >"process$p.csv" || exit 1; done
```
