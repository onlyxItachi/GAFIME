# Dense unary mutual information on Core

On one Ryzen AI 9 HX 370, a warm compiled call scoring six ordinary mixed
unaries took **750.07 → 562.09 µs** at 131,079 rows and 96 bins. The
predeclared paired median saving was **25.00%**, with 12 wins in 12 trials.
Target replacement alone sometimes cost more. In the one case that met
the adverse screen, replacement plus its next analysis still saved 17.15%.
The comparison is local to these installed builds, input distributions and
one worker. It measures the public call, including its reporting work.

## Why this shape

A finite pair selects one joint cell. With three scatter increments per row,
a skewed marginal can turn into a long chain of updates to one counter. The
alternative increments only the joint cell, then reduces rows and columns
of the completed table. This trades two indirect increments per observation
for a sequential traversal of the cells. The correction still uses the
same joint table and both marginals.

* Dispatch is limited to complete paired ranges from the existing unary
  range provider, FP32 storage (including mixed), the narrow striped path
  above 16,384 rows, at least eight rows per **effective** joint cell on
  average, and the actual x86-64 AVX2 bin mapper. Density here measures
  work per allocated cell. It says nothing about how many cells are occupied.
* Use the original paired bounds, bin scaling, saturating bin conversion
  and tail handling. Zero one joint table before the stripes. Recover both
  axes once after the last stripe, overwriting old scratch values, including
  empty rows and columns. There is no extra table, row copy or allocation.
* For each counted pair the row and column projections of the joint
  increment equal the two omitted increments. All partial sums are
  nonnegative integers bounded by the narrow population, at most
  `u32::MAX`. Summing one recovered axis therefore gives exactly the old
  joint total, even at the narrow limit. This argument does not reorder
  floating-point entropy, normalization or bias correction. Finite values
  can overflow during scaling, so matching the actual mapper matters.
* Rebuild the joint counts for each eligible draw. No stale count reuse,
  change to the maximum family, significance comparator or ranking.
  Unknown ranges, filtered inputs, generated products, FP64 storage,
  adaptive MI, wide counts, short populations and scalar dispatch retain
  their previous routes. The compatibility condition applies to each
  scoring call, including when a public analysis also screens unaries.

See [the bounds and stripes](../../../crates/gafime-cpu/src/kernels/precision/fixed_mi_stripes.rs),
[mapper](../../../crates/gafime-cpu/src/simd/histogram.rs),
[scoring](../../../crates/gafime-cpu/src/kernels/precision.rs) and
[boundary tests](../../../crates/gafime-cpu/src/kernels/precision/fixed_mi_stripes/tests.rs).
The layout diagnostic inventories selected calls. Rust tests compare
actual cells, axes and score words and exercise the last narrow total.

## Source identity

| Arm | Revision | Role |
|---|---|---|
| A | `d991a61bc962007780048a1d6ff792f67e2a6cb0` | Three increments per observation, total from joint |
| B | `278bc0eef7c6b150240e457f1290d566c2779d07` | Total from one marginal on the eligible shape |
| C | `24f931fd00ee89e0cb6a3399f411f849be24f68a` | B plus joint-only counting, including scalar |
| D | `3eb01c68099dfe05b42f2d9979f40df0884cd055` | Both changes limited to the AVX2 mapper, integrated with the newer planner and temporal execution |

D tree `26d3502e70b42a11ddb484ec64883a82fefe7e67`. The installed
witnesses identify the actual wheels, native modules, interpreter and
versions. These are development builds, even where package metadata still
reads 1.0.0. The A/D comparison includes unrelated instruction layout and
intervening source changes. The A/B/C panel and matched isolated kernels
below help separate the hypotheses. Do not pool them.

## Installed confirmation (A/D)

Linux x86-64, CPython 3.15.3, one pinned CPU (2), one worker, cache size
one. Each trial runs fresh sequential processes on the same fixture.
Twelve new seeds (4301–4312), six orders each way, rotate all twelve cases
through every position. Four interleaved A/A pairs give a noise control.
The two worker times in each row are medians of within-worker warm
medians, in µs. Savings are medians of **paired** percentages
`100 × (left − right) / left`, so they need not equal ratios of the
displayed times. Positive favors D. Wins count strictly faster D calls
across the 12 paired warm medians.

Each worker measures eager analysis, fresh-handle compilation, first
analysis, nine warm calls after a discarded warmup, a reversed target
update and its next analysis. Compilation follows eager execution in
the same process. Combined intervals sum the two measurements within
each worker and exclude intervening validation. No process startup or
input generation enters the comparison.

| Case | A warm µs | D warm µs | Warm | Wins | Eager | Compile + first | Update | Update + next |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b64 | 399.38 | 293.48 | +26.91% | 12 | +11.88% | +9.90% | +8.96% | +20.29% |
| binary | 767.33 | 482.25 | +36.85% | 12 | +6.98% | +10.26% | -12.00% | +29.51% |
| draws | 5299.95 | 4430.31 | +16.12% | 12 | +14.59% | +16.00% | -6.34% | +12.44% |
| fp32 | 672.70 | 489.18 | +27.41% | 12 | +6.90% | +8.55% | -14.83% | +19.51% |
| hot | 954.97 | 490.82 | +48.65% | 12 | +14.05% | +20.21% | +6.04% | +41.41% |
| m131079 | 750.07 | 562.09 | +25.00% | 12 | +9.58% | +10.32% | -11.66% | +17.22% |
| m16384 | 104.55 | 104.73 | +0.21% | 7 | +0.41% | +3.42% | +5.80% | +4.69% |
| m16385 | 105.07 | 80.84 | +23.09% | 11 | +9.99% | +8.80% | +4.42% | +18.29% |
| m73727 | 397.31 | 292.14 | +26.26% | 12 | +7.46% | +7.37% | -20.61% | +17.15% |
| m73728 | 485.86 | 379.73 | +21.78% | 12 | +3.86% | +8.04% | +11.36% | +18.30% |
| pairs | 1345.10 | 1350.60 | -0.33% | 3 | +3.21% | +1.89% | +17.35% | +7.00% |
| yhole | 1400.25 | 1391.39 | +0.37% | 8 | -3.27% | +5.48% | +5.58% | +0.10% |

The primary is `m131079` (mixed, six unaries, seven-row tail, one repeat,
no permutations). The same size has FP32, ~99% zero target, two-bin
occupancy and missing-target controls. `pairs` exercises six products over
four selected columns after cached screening. `m16384` / `m16385` cross
the stripe boundary at 32 bins. `m73727` / `m73728` use 64 / 96 bins.
Both qualify. `b64` caps the latter at 64. `draws` adds seven permutations
at 73,728 × 6 and 96 bins. `yhole`, `pairs` and `m16384` have zero eligible
warm unaries. Eligibility counts follow from the fixtures and source,
without instrumenting the timed wheel.

The primary requires ≥5% elapsed saving, ≥10 strict wins, positive median
process CPU saving and positive elapsed savings in each order. The result
meets all four. Process CPU saved 24.98%, the two order medians were
25.20% and 25.00%, and the smallest win was 18.24%. The A/A median
spread of 4.23% was below 5% and less than half the measured saving.
Seven trial pairs without page-ins saved 24.90% with seven wins. The
single pair without sibling activity saved 20.70%. There was no pair
with zero involuntary switches. Shared-host timings have no claim to
interrupt-free operation or generality across CPU families.

**Replacement caveat.** At 73,727 rows update alone rose from 67.52 to
81.72 µs, a 20.61% paired loss in the median with 10 losses in 12 pairs.
Process CPU also lost 20.44%. The same interval showed a 33.82% median
A/A spread (four pairs, descriptive). Update plus the next analysis
fell from 521.31 to 430.09 µs in 12 of 12 pairs. The primary, FP32 and
binary cases also had double-digit update losses. Only the 73,727-row
update passed the symmetric adverse screen across 96 case-intervals.
The univariate update returns before this scoring loop. These data
cannot attribute the replacement cost to histogram traversal or rule
out an independent effect.

The monitor retained 22 events, including 17 accepted blocks (one
untimed correctness block, 12 treatment and four control pairs), four
rejected blocks and one preflight refusal. Rejections include two
attempts of the untimed block and one attempt each at indices 9 and
12. The refusal preceded index 13. The replay checks the event chain,
worker identity and pressure records including these attempts.

## What accounted for the result?

The earlier installed ablation used fresh A/B/C processes, all six
orders twice and three interleaved A/A/A controls. Every case occupied
each position once. Each contrast below has 12 paired trials. Counts
show the number of C wins against A and against B respectively. The
last column is the median of the control spreads, relative to the
fastest arm within each triplet.

| Case | A µs | B µs | C µs | A→C | B→C | Wins A→C / B→C | A/A/A |
|---|---:|---:|---:|---:|---:|---:|---:|
| b64 | 400.71 | 395.18 | 291.98 | 26.86% | 26.02% | 12/12 | 0.78% |
| binary | 775.73 | 760.44 | 477.51 | 38.69% | 37.22% | 12/12 | 0.98% |
| draws | 5302.52 | 5237.10 | 4474.74 | 15.67% | 14.78% | 12/12 | 0.70% |
| fp32 | 677.96 | 670.73 | 491.46 | 27.63% | 27.23% | 12/12 | 2.66% |
| hot | 959.30 | 950.42 | 490.36 | 48.73% | 48.39% | 12/12 | 3.15% |
| m131079 | 766.15 | 749.59 | 565.91 | 24.96% | 24.64% | 12/12 | 6.49% |
| m16384 | 105.72 | 104.83 | 104.06 | 1.44% | 0.17% | 8/9 | 1.73% |
| m16385 | 104.69 | 104.01 | 80.38 | 23.23% | 22.94% | 12/12 | 1.87% |
| m73727 | 399.28 | 398.83 | 296.75 | 25.75% | 25.78% | 12/12 | 3.06% |
| m73728 | 484.68 | 480.88 | 380.76 | 21.66% | 20.56% | 12/12 | 4.19% |
| pairs | 1357.12 | 1354.08 | 1347.17 | 0.64% | 0.39% | 7/10 | 1.21% |
| yhole | 1417.23 | 1404.45 | 1407.74 | 0.46% | -0.28% | 8/5 | 1.29% |

Summing one marginal alone saved just 1.89% in the primary (9/12 wins).
Removing the two scatter increments was the larger difference, even
against B. The 6.49% A/A/A primary spread exceeds the 5% warning threshold.
Four trial triplets without page-ins still favored C. None had zero
involuntary context switches. The ledger retains all 19 events, including
two rejected triplets and one preflight refusal. Outside the primary,
the seven-draw compile interval lost 23.27% against A and 24.57% against
B. Update lost 12.94% / 11.96% on the primary and 13.04% / 23.46% with
a missing target. Other double-digit losses were binary update against
B (12.56%) and B against A on the 16,385 and 73,727 updates (12.66% and
14.84%). No interval met that study's full adverse rule.

### Why scalar dispatch was excluded

The [isolated experiment](compact/inspect_record.py) compared complete
fixed-width scores at the Rust boundary. It compiled a forced scalar
lane on the same AVX2 host. Each group used 144 correctness fixtures,
76 timing inputs and two precision profiles. Route counters came from
a separate instrumented build. Timings kept score and histogram checks
outside the clock, with eight balanced treatment pairs and four control
pairs per stratum. Direction required at least seven agreeing pairs,
agreement across order strata and a median magnitude of at least 5%
and twice the median absolute control difference.

* C hurt all 34 shape-eligible binary strata and four uniform eight-bin
  strata with scalar execution. At 16,385 rows one mixed case went from
  26.61 to 47.30 µs. The unchanged FP32 mapping and identical histograms
  did not ensure that the machine code benefited.
* D kept the old scalar scatter and total. In the first D group, one
  scalar mixed hot stratum at 16,385 rows and eight bins screened
  slower (29.09 → 30.54 µs, 7/8). The independent process repeats
  retained the same workload, with medians of −0.03% and −0.21% saved.
  No scalar stratum cleared a direction in those repeats.
* Dispatched D cleared a positive direction in 136, 135 and 136 of
  136 eligible strata, respectively. In the middle group, a mixed
  uniform 73,735-row stratum won 6/8 with a 15.05% median saving,
  insufficient for the directional rule. The groups are independent
  executions on one host. Do not combine their trials or infer
  performance on a physical non-AVX2 machine.

All four groups are retained. There was no swap-out. C's scalar capture
had four page-ins. The first D dispatch capture saw preflight page-ins.
The two subsequent D groups both meet the strict zero-page-in view.

## Score, rank and decision checks

The installed studies pair exact typed snapshots across wheels, check
identity and ordering, diagnostics, logical counters, eager and compiled
execution, replacement, fresh scoring and restoration. The confirmation
also exercises a partial feature, FP64, adaptive MI and a screened
seven-draw case in its untimed block. It compares fixed mixed unaries
against independent FP32 bin labels, integer tables, direct marginals
and a corrected MI calculation with `math.fsum` (absolute error limit
2e−13 for the independent calculation only). Equality between implementations
is exact. A separate public replay shuffles the target, re-screens, and
compares inclusive permutation maxima with the reported decisions.

Seven draws cannot demonstrate a 5% decision. A five-unary, 73,728-row
mixed control with 39 draws and one visible row retains all explicit null
scores. A hidden tie gives 2/40 and significance. Two hits after reversal
give 3/40 and no significance. Public per-draw replays share the scoring
kernel, so they test assembly of the null family rather than independently
proving the score algorithm. This optimization has no bearing on the
separate floating-point reduction counterexamples.

## Read and replay

The three readers use only the Python standard library and check the
pinned compressed bytes. The default mode reads records without running
their embedded programs. Export requires a fresh directory. The installed
replays recompute summaries and inspect the pressure ledgers offline.
The isolated reader recomputes the direction tables and prints the
three D replay commands for the exported bundle. None of these steps
re-measures performance.

| Witness | Contents | SHA-256 |
|---|---|---|
| [Installed ablation](installed/witness.json.xz) | 123 files, A/B/C and controls | `892822702a0f30296d6d72dcd0f8682d216d9be746ba4074e93cca2eb860d77b` |
| [Isolated scores](compact/witness.json.xz) | 94 files, scalar and AVX2, four groups | `1d679f65a7d0e8b5657d180ccd6c9e0b435547bdd78159ead2a48a10b45f0935` |
| [Installed confirmation](update/witness.json.xz) | 122 files, A/D and A/A | `766d37bb2b40326a46e4e2d4ef835f1fee45192cfa218ce2e0942be05f14941c` |

The compact isolated witness retains raw TSVs, source identities and
measured outputs. The original A/C generator and instructions referenced
private paths and are excluded. Its build record uses a logical compiler
name and two group records present relative paths, raw checksums, elapsed
times, counter changes, margins and the recorded lock assertion. The
original three private records cannot be reconstructed from this export.
The D groups retain their portable replay inputs. Artifact identities
and archived observations support analysis, without proving past physical
host state or supplying the original installed environments.

```bash
# From this evidence directory on Linux, using CPython 3.11 or later
python3 -IB installed/inspect_record.py
python3 -IB compact/inspect_record.py
python3 -IB update/inspect_record.py

# Optional, after reviewing the pinned experiment sources
evidence="$PWD"
work=$(mktemp -d)
cd "$work"
python3 -IB "$evidence/installed/inspect_record.py" --export original
python3 -IB "$evidence/compact/inspect_record.py" --export isolated
python3 -IB "$evidence/update/inspect_record.py" --export confirmation
(
  cd original
  m=9eb89d56e74224ab6b01a691716f05786dbc4ae107e335d01e9740f5b7acb6f3
  a=acdbc307fcb0ffa1580484a3b533b1649d1bf4a0a0b449600c0e1901ada343af
  python3 -IB j41-panel/study.py replay "$m" j41a "$a" c6ffe7240075f906a8578a6d296a0cf32bd441dfb46032e77717bca84f645721
  python3 -IB j41-monitor/monitor.py audit "$m" j41a "$a" d12972800bdd5c8b7466a6608e3ce698043235e5eb765d819ae6d754fa96ec00
)
(
  cd confirmation
  m=4f026a4f0e85d8d3df12ab17b212722c95832039847bc55ac1aae80e16964c6c
  a=85342598212a7b83e18dd134e60c0b742618d0b3b4ac2a934504da3aeb20ff91
  python3 -IB study.py replay "$m" j43a1 "$a" 8fdff6ae487268d6e68a2fdf60c9d9351f6d14cd8f16f699fdf591b279670a3c
  python3 -IB monitor.py audit "$m" j43a1 "$a" 96b015af78d948a4092e3588671966a316879d2fda437582ebc7f08a67486895
)
```
