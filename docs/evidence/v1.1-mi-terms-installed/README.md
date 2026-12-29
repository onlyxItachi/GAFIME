# Adaptive mutual information in installed Core analysis

With 73,761 ranked observations, mixed precision and seven permutations,
J3 took **6.67% less warm wall time** in the initial panel and **9.30% less**
in the follow-up. Each of four pairs and eight follow-up quartets favored
J3. Rounded inputs took **28.89% longer** initially. The follow-up
median loss was 0.38%, with one quartet still 55.99% slower.
The measurements support a benefit on the ranked draw workload. The
fallback cost and small-table performance remain uncertain.

| Wheel | Development source | Change |
| --- | --- | --- |
| J2 | `33bca97818923b6eeef213357bcf24612301e52c` | Original row-major adaptive MI sum |
| J3 | `0e8e9d4beac2d8f0e9939c612f4c517a2da3e17b` | Reuse exact cell terms inside one adaptive table |

The only implementation changes under `crates` and `python` were in
`crates/gafime-cpu/src/kernels/precision.rs` and its new
`precision/adaptive_terms.rs` module. The [isolated estimator experiment](../v1.1-mi-terms/README.md)
tested several candidate policies. Here the measured code runs through
the public API and uses its own narrower admission rule.

## First panel

The 26 cases used four adjacent pairs of fresh processes each. Seeds
4109 and 10133 each saw both arm orders. A case's first wheel alternated
between rounds. Within each of three windows the case list ran in order,
reversed, rotated by half and then reversed after rotation. Every process
could use logical CPUs 2 and 3. The Rayon pool size was one except where
specified below.

Changes are median paired percentages `100 × (1 − J3/J2)`. Positive
favors J3. Warm uses the median within each process. The two absolute times
are separate medians in milliseconds, so their ratio can differ from the
paired change. Wins count strictly shorter J3 warm times. First covers
the initial analysis after compilation. Sum adds compile and first in
each process before pairing. CPU is warm process CPU time. All other
columns use elapsed time.

J3 won **71/104** warm pairs, **57/104** first calls, **55/104** sums,
and **65/104** each for analysis after target update and eager analysis.
Of 26 warm medians, 19 favored J3 and seven favored J2. The grid gives
each case equal weight and reflects no measured production mix.

| Case | Rows | Eligible | J2 → J3 warm ms | Warm % | Wins / 4 | CPU % | First % | Sum % | Eager % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n2047 | 2,047 | 0 | 0.258 → 0.253 | +2.54 | 3 | +2.35 | -13.75 | -10.90 | -7.32 |
| n2048 | 2,048 | 6 | 0.270 → 0.254 | +3.35 | 2 | +2.00 | +30.91 | +26.86 | +16.16 |
| n2049 | 2,049 | 6 | 0.276 → 0.225 | +13.27 | 4 | +14.02 | +16.62 | +11.87 | +17.64 |
| n4609 | 4,609 | 6 | 0.682 → 0.551 | +15.35 | 4 | +13.80 | -13.64 | -14.12 | +11.14 |
| n8192 | 8,192 | 6 | 1.000 → 0.969 | +7.56 | 3 | +7.10 | -4.86 | -3.67 | +3.20 |
| n18439 | 18,439 | 6 | 2.575 → 2.224 | +12.78 | 4 | +3.87 | +6.88 | +4.45 | -14.46 |
| n32768 | 32,768 | 6 | 4.258 → 4.024 | +5.32 | 3 | +5.53 | +4.83 | +4.57 | -5.97 |
| n73727 | 73,727 | 6 | 10.066 → 9.490 | +6.76 | 3 | +6.90 | +1.38 | +0.48 | +5.71 |
| n73728 | 73,728 | 6 | 10.353 → 9.581 | +7.97 | 3 | +6.90 | +2.10 | +1.89 | +10.70 |
| n135193 | 135,193 | 6 | 17.819 → 18.450 | -3.70 | 1 | -2.59 | -1.32 | -6.43 | +5.78 |
| cap17 | 32,768 | 6 | 4.129 → 3.999 | +3.21 | 3 | +2.40 | +0.22 | +0.38 | -5.04 |
| fp32 | 73,761 | 6 | 23.932 → 22.963 | +4.20 | 4 | +4.16 | +1.38 | +1.03 | +3.71 |
| mixed | 73,761 | 6 | 25.022 → 23.556 | +6.67 | 4 | +6.85 | +14.23 | +13.97 | +6.32 |
| fp64 | 73,761 | 6 | 26.584 → 24.021 | +9.76 | 4 | +10.02 | +9.10 | +9.18 | +9.72 |
| joint | 32,787 | 6 | 8.760 → 7.530 | +9.78 | 4 | +11.85 | +3.12 | +1.95 | +12.54 |
| fixed | 32,787 | fixed | 1.471 → 1.409 | +4.17 | 3 | +4.32 | +7.07 | +1.86 | +7.55 |
| gaussian | 32,787 | 6 | 7.683 → 8.449 | -9.96 | 2 | +9.93 | -0.10 | -0.30 | -2.23 |
| balanced | 73,728 | 6 | 3.237 → 2.640 | +9.58 | 4 | +9.65 | +11.20 | +9.63 | +16.14 |
| thirdx | 32,768 | 0 | 1.230 → 1.227 | +0.20 | 2 | +0.45 | -4.82 | -2.09 | -2.15 |
| thirdy | 32,768 | 0 → 6 | 4.191 → 4.167 | +0.06 | 2 | +0.12 | -0.82 | +1.19 | -9.89 |
| narrowx | 32,768 | 0 | 0.874 → 0.856 | +0.80 | 3 | +0.83 | +1.47 | +1.88 | +15.28 |
| narrowy | 32,768 | 0 | 3.961 → 4.377 | -3.20 | 1 | -3.31 | -6.74 | -8.91 | -6.61 |
| rect | 32,768 | 6 | 0.888 → 0.885 | -2.59 | 2 | -1.24 | -6.82 | -13.03 | -26.03 |
| holes16 | 2,049 | 1 | 0.451 → 0.491 | -7.96 | 0 | -7.23 | -45.72 | -33.01 | -1.54 |
| holes96 | 73,729 | 6 | 18.963 → 18.818 | -0.32 | 2 | -0.35 | +3.00 | +3.07 | +4.59 |
| rounded | 32,768 | 0 | 1.321 → 1.678 | -28.89 | 1 | -27.32 | -8.43 | -6.61 | -19.10 |

Eligible counts how many of the six observed feature/target tables meet
the J3 rule. Both seeds gave the same counts. The arrow in `thirdy` indicates
the change on target replacement. The fixed control bypasses the tagged
sum yet still showed a 4.17% paired saving. Short controls also moved in
both directions. Such shifts limit how much of a timing change can be
attributed to reuse.

## Selected follow-up

Six cases were selected after seeing the first panel. New input seeds
6113, 27077, 55411 and 10789 each ran twice in reversed wheel order.
The one-worker cases were restricted to **CPU 2**. Gaussian retained
CPUs 2 and 3 and two Rayon workers. Two separate windows split the four
seeds evenly. The case order rotated across rounds.

Each quartet used four consecutive fresh processes. A and a denote J2,
B and b denote J3. Every case used ABba, BAab, abBA and baAB once each
per window. Each wheel's two process times were averaged before taking
the paired percentage. The table reports medians across eight quartets.
The J2-first and J3-first columns condition on the first wheel of the
quartet. J3 won **31/48** warm quartets, **29/48** first calls and sums,
and **32/48** each after update and eager.

| Case | J2 → J3 warm ms | Warm % | Wins / 8 | CPU % | First % | Sum % | J2-first % | J3-first % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 24.807 → 22.605 | +9.30 | 8 | +9.30 | +8.77 | +9.03 | +10.06 | +9.21 |
| rounded | 1.331 → 1.322 | -0.38 | 3 | -0.39 | -1.83 | -1.52 | +1.15 | -0.93 |
| gaussian | 7.699 → 7.062 | +7.07 | 8 | +9.22 | +10.70 | +10.11 | +7.07 | +7.68 |
| rect | 0.846 → 0.828 | +1.66 | 5 | +1.61 | +1.70 | +1.75 | +1.98 | -2.95 |
| holes16 | 0.437 → 0.442 | -0.82 | 1 | -0.84 | -0.63 | -0.13 | -1.16 | -0.52 |
| n135193 | 17.969 → 17.668 | +1.94 | 6 | +1.93 | +0.75 | +1.16 | +1.68 | +2.23 |

The uppercase and lowercase adjacent pairs give separate warm comparisons
with opposite order in every quartet. The final columns show the median
absolute percentage change from each uppercase process to its same-wheel
lowercase twin. These are correlated checks on run variation. They share
the main observations and supply no independent significance test.

| Case | B vs A % | b vs a % | Absolute J2 % | Absolute J3 % |
| --- | ---: | ---: | ---: | ---: |
| mixed | +10.02 | +9.71 | 1.33 | 0.85 |
| rounded | -0.01 | -0.13 | 0.79 | 1.07 |
| gaussian | +7.45 | +7.30 | 3.12 | 2.88 |
| rect | +2.45 | +0.35 | 1.08 | 2.81 |
| holes16 | -0.48 | -0.75 | 0.97 | 0.89 |
| n135193 | +1.82 | +1.61 | 0.71 | 1.33 |

* **Rounded** missed the gate on every column of both targets. In the
  first panel, warm changes were −54.67% and −102.09% when J3 started,
  +0.37% and −3.11% when J2 started. In follow-up round two, the J3
  processes took 2.837 and 1.333 ms against J2's 1.343 and 1.330 ms.
  The extreme observation stays in the results. Seeds, placement and
  schedule changed together, so the cause remains unresolved.
* **Gaussian** initially showed −31.06% warm wall time change when J2
  started and +9.10% when J3 started. The overall −9.96% wall change
  coexisted with a +9.93% process CPU change. Both orders favored J3 in
  the second panel. **Rect** still changed sign by order and **holes16**
  lost seven of eight warm quartets despite the small median difference.
* **Mixed with draws** gave the clearest repeated result. Its initial
  target tables modeled reuse for 96.79% to 99.21% of occupied cells
  across the six seeds. This is an estimate for those observed tables.
  Shuffling preserves their complete marginals but changes joint counts.
  No internal hit counter or branch trace was collected.

## Workloads and checks

All cases used six unary candidates, Core, one repeat without bootstrap,
and `keep_in_vram=False`. The environment set the analyze cache capacity
to one, with automatic resident analysis disabled by the budget. Polars,
OpenBLAS, MKL and OpenMP thread limits were one. Mixed uses FP32 storage
and FP64 score words. FP32 and FP64 use their respective widths.

* The base has six independent standard normal columns and a noisy target
  with two linear terms and one squared term. Stable integer ranks preserve
  the planted association. Gaussian retains unranked values. Rounded
  floors positive log-normal transforms. The replacement reverses the
  target, with a separate balanced replacement for `thirdy`.
* The first 11 rows exercise the adaptive template boundaries. The maximum
  is 96, except `cap17` which resolves to 16. The largest supported B with
  at least 8 B² rows is selected again after finite-pair filtering.
  In `holes16` and `holes96` one target hole leaves the first feature
  exactly at 2,048 or 73,728 pairs. One to five additional feature holes
  drop the other columns from 16 to 12 bins or from 96 to 64.
* The six cases from `fp32` through `gaussian` used seven maxT permutations
  with seed 201. The first three share rank values across widths. The
  last three use two workers. Joint adds Spearman, fixed uses fixed-width
  MI, and the other cases use adaptive MI alone. All other rows have zero
  draws. The full shortlist and threshold 1/8 make the minimum corrected
  p-value eligible. One replacement passed the draw decision, in
  `joint` at seed 10133.
* Balanced repeats 96 labels uniformly. Moving one observation between
  two bins on X or Y gives three marginal populations. Narrow X has 15
  labels, narrow Y has two. Rect has 16 by 64 occupied bins. J3 requires
  16 through 96 occupied bins and at most two distinct positive integer
  populations **on each axis** with normalization disabled. Each ordered
  population pair owns 64 slots indexed by the low bits of k−1. A tag must
  match the complete joint count k. The sum still visits each nonzero
  cell in row-major order, with unchanged correction and clamp.
* The worker timed compile, first analysis, five warm analyses with draws
  or seven without, target update, the following analysis, and eager
  analysis after closing the handle. One warm-up after first, restoration,
  eager replacement and validation were untimed. Intervals end at API
  return. Imports, fixtures and lazy result traversal fall outside.
* Every process checked inputs, a changed score table, exact restoration,
  public score words and agreement with `core_mutual_info` on both targets.
  A separate no-significance handle scored regenerated shuffles. Inclusive
  family-max counts, p-values and decisions were checked on both targets.
  These routes share installed numerical kernels. The frequency census
  instead checked integer midpoint labels, marginals and ordered table
  counts. Its count-ratio logarithm with accurate summation is a rounding
  diagnostic. All wheels and repetitions agreed exactly within each of
  76 case/seed groups, including report hashes, decisions and cache counters.

## Offline verification

The two development wheels came from separate Git archives and clean,
locked offline release builds on Linux x86-64 with rustc 1.100.1,
LLVM 23.1.5, maturin 1.16.0, Python 3.15.3, Polars 2.2.0 and NumPy 2.5.5.
The five guarded windows ran on an AMD Ryzen AI 9 HX 370 on 2026-12-28 UTC.
Affinity and a shared lock did not isolate the machine or fix CPU clocks.
These results apply to the recorded artifacts on this host.

Run from the repository root with Python 3.10+ and the standard library.

```sh
python3 -IB docs/evidence/v1.1-mi-terms-installed/replay.py
python3 -IB docs/evidence/v1.1-mi-terms-installed/replay.py --json
python3 -IB tests/release_measure/test_mi_terms_installed.py
```

[Replay](replay.py) checks SHA-256 before decompressing
[records.json.xz](records.json.xz), digest
`e0b46894b46fbda0aa1d4092d104cebba879144922e118edab0c0572ee9b5e92`.
The verifier checks worker identities, guard receipts, phase order, sample bounds,
score table hashes, count-derived p-value words, gate conditions and
agreement across replicas. It loads no wheel and executes no captured code.

* `--json` includes all clock summaries, per-process nanoseconds, per-round
  percentages, order splits and seed medians. `--method` prints the
  captured worker and a unified diff for the follow-up. They are inert
  text with generic source and wheel directories.
* `--inputs` additionally uses little-endian NumPy 2.5.5 to regenerate the
  inputs and reconstruct 888 adaptive target/column histograms, including
  the modeled tag hits. `--source J2_PATH J3_PATH` checks the historical
  scorer blobs and both release helpers against two checkouts.
* The UTF-8 JSON archive retains all 400 workers in
  `windows[].records[].worker` in launch order, including 4,576 timed calls
  and 2,576 warm samples. Each `clocks` entry stores wall ns, process CPU
  ns, involuntary and voluntary switches. The two RSS peaks are in KiB
  before and after off-clock oracles. Timestamps are ns from the guard's
  whole-second UTC start. Process IDs became ordinals. Public digests use
  sorted compact JSON with one trailing newline.
* Original hashes bind the capture to its private receipts. The archive
  retains projected guard records, source and binary digests, observed
  score and p-value words, counts, and hashes of reports and shuffled
  maxima. It excludes binaries, private paths, ambient telemetry and full
  shuffled scores. Repeating the installed checks requires the original
  artifacts. Offline replay establishes consistency of the capture.
