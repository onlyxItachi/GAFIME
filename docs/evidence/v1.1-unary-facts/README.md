# Reusing complete unary ranges in Core significance

On the seven planted fixed-width mutual information (MI) workloads, F had
the shorter warm compiled analysis in **27 of 28** matched comparisons.
The median within-round Q/F ratio ranged from **1.226 to 2.255**. All
seven detected the planted signal. Every shuffled maximum and every
reversed-target score in those seven workloads was zero. This leaves
ties between positive observed and shuffled MI scores untested there.
Pearson controls varied with launch order, including a slower F result.

These are historical installed Linux CPU measurements taken on 2026-12-28.
The comparison concerns these two revisions only.

| Arm | Source | Tree |
|---|---|---|
| Q | `a1865700e3764b4a909a60dc12b3c063e67747c7` | `da02f5f4d83f9326455574ebe686be05746d91c2` |
| F | `2151f4b72d6983fba4a859506f81f0c68d1e105f` | `42d2fca2b172189258dad0f8e0288142f005a0b5` |

Q already has the [worker-based permutation order budget](../v1.1-draw-quota/README.md).
Intervening merge `1b894004` changed no crates. F reuses a complete
resident unary column's finite status and ranges when the same finite
target is permuted. A permutation leaves its extrema unchanged. The
identity checks in `kernels/precision/draw.rs` require the original matrix
and column slice. The fixed-width path in `kernels/precision.rs` can use
these ranges without storing any order. For complete known ranges up to
16,384 rows it counts directly in one stripe, including on the observed
route. Above that threshold it can skip rediscovering the bounds for the
existing stripes. F also changes the checks for Spearman and adaptive MI.
The clocks combine these effects. The later range tests in `aeff77bd`
were outside the measured wheels.

## Two stages

Each worker ran in a fresh isolated CPython 3.15.3 process with NumPy
2.5.5, CPU affinity {2, 3}, two Rayon threads except one in group `one`,
one OpenBLAS thread, one Polars thread and an analyze cache size of one.
The plans specify group order. Each pair uses the same cases in the
same order, reversing the within-worker case sequence on even rounds.

| Stage | UTC | Worker pairs | Cases per round | Arm order by round | Warm samples per case |
|---|---|---:|---|---|---:|
| qp, initial | 04:37:52–04:50:05 | 36 | 23 | QF FQ FQ QF | 3 |
| sp, follow-up | 05:00:55–05:01:53 | 28 | 11, then 3 in rounds 5–8 | FQ QF QF FQ QF FQ FQ QF | 7 |

Only `idle` and `short` continued to eight rounds. Each case in a worker
shares its process with the other cases there. The 296 JSONL records
give 148 matched case comparisons, with 64 distinct pairs of processes.
The summary keeps stages and launch orders separate. It includes every
planned worker and retains timing outliers.

One gap between the end of Q and the start of F was 615.205 seconds
(`screen`, round 4). All other within-pair gaps were below 0.308 seconds.
The records do not establish stable clock frequency or thermal conditions.

## Warm compiled analysis

Q and F are medians in milliseconds over the per-process medians of
`handle.analyze()`. The first call and one warmup precede those samples.
Q/F is the median of the paired ratios. Values above one favor F. Wins
count strictly shorter F medians. QF and FQ split the ratios by launch
order. Resident is the paired ratio for repeated public engine calls
including acquisition and content hashing. A dash means unmeasured.

The main comparison uses six complete unary features, 25 permutations,
one repeat (no bootstrap) and fixed-width MI. The nominal 96-bin ceiling
gives 4, 32, 64 and 96 bins in the null scorer at 257, 16,384–16,385,
65,537 and 131,079 rows respectively. The 16,384 to 16,385 transition
changes the stripe schedule at the same bin count.

| Group | Rows | Profile | Q ms | F ms | Q/F | Wins | QF | FQ | Resident |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qp small | 257 | fp32 | 0.1431 | 0.0974 | 1.339 | 4/4 | 1.526 | 1.285 | 1.266 |
| qp small | 257 | mixed | 0.1113 | 0.0902 | 1.254 | 3/4 | 1.615 | 0.927 | 1.224 |
| qp small | 257 | fp64 | 0.2155 | 0.1508 | 1.310 | 4/4 | 1.696 | 1.310 | 1.227 |
| qp bound | 16,384 | fp32 | 3.4411 | 1.8183 | 1.909 | 4/4 | 1.876 | 2.685 | — |
| qp bound | 16,384 | mixed | 3.6366 | 1.9613 | 1.843 | 4/4 | 1.843 | 1.996 | — |
| qp bound | 16,384 | fp64 | 4.8977 | 3.2813 | 1.485 | 3/4 | 1.191 | 1.485 | — |
| qp tail | 16,385 | fp32 | 2.6627 | 2.1235 | 1.299 | 3/4 | 1.364 | 1.107 | — |
| qp tail | 16,385 | mixed | 2.7910 | 1.9665 | 1.418 | 4/4 | 1.443 | 1.325 | — |
| qp tail | 16,385 | fp64 | 4.8751 | 3.2249 | 1.510 | 4/4 | 1.481 | 1.510 | — |
| qp one | 65,537 | mixed | 20.7585 | 14.5293 | 1.429 | 4/4 | 1.410 | 1.452 | — |
| qp large | 131,079 | fp32 | 20.4091 | 14.1952 | 1.451 | 4/4 | 1.390 | 1.514 | — |
| qp large | 131,079 | mixed | 21.7151 | 15.4871 | 1.401 | 4/4 | 2.086 | 1.401 | — |
| qp large | 131,079 | fp64 | 42.2307 | 25.8266 | 1.633 | 4/4 | 1.599 | 2.057 | — |
| sp planted | 16,384 | fp32 | 3.4641 | 1.7692 | 2.000 | 4/4 | 1.830 | 2.786 | 1.863 |
| sp planted | 16,384 | mixed | 3.6504 | 1.9459 | 1.862 | 4/4 | 1.897 | 1.862 | 1.840 |
| sp planted | 16,384 | fp64 | 5.5598 | 3.5510 | 1.559 | 4/4 | 2.092 | 1.559 | 1.503 |
| sp stripe | 16,385 | fp32 | 3.9664 | 1.7598 | 2.255 | 4/4 | 1.683 | 2.884 | — |
| sp stripe | 16,385 | mixed | 2.8701 | 1.9516 | 1.458 | 4/4 | 1.443 | 1.534 | — |
| sp stripe | 16,385 | fp64 | 5.0885 | 4.0821 | 1.226 | 3/4 | 1.411 | 1.084 | — |
| sp end | 131,079 | mixed | 21.8929 | 15.7503 | 1.393 | 4/4 | 1.547 | 1.278 | 1.376 |

The initial stage used seed 201 for the six normally distributed columns
and a noisy target containing a product of columns 0 and 1. Its thirteen
unary fixed-MI cases above favored F in 49/52 warm comparisons. In
`bound`, `tail`, `one` and `large`, the observed and reversed score tables
and the null maximum vectors all hash to arrays of positive zeros. Every
permutation counted for each candidate. The 257-row `small` tables and
null vectors did contain nonzero values. The mixed case lost one round
at Q/F 0.564 and its FQ median fell below one.

The follow-up planted `y = -x[:, 0] + x[:, 2] / 8` and used permutation
seed 7. The positive first-feature MI scores ranged from 0.45288 to
0.52450. The anchor's zero exceedances give a profile-rounded p-value of 1/26
against the 0.05 cutoff. F won every planted fixed-MI warm comparison
except fp64 at 16,385 rows in round four (0.939). All seven medians still
favored F after dropping any one round. Three profiles in a group share
a process, so the 28 comparisons cover just 12 pairs of workers.

The same follow-up subset favored F in 26/28 eager calls, 26/28 first
compiled analyses and 25/28 analyses immediately after target replacement.
The compile call itself favored F in 15/28 and the update itself in 19/28.
Both had losses, down to median ratios of 0.798 and 0.891 respectively.
The four cases with a resident clock favored F in 15/16 warm comparisons
and 11/16 analyses following in-place target mutation.

## Other workloads and adverse results

All use mixed precision. Each row reports the same paired warm Q/F
statistic. The zero-draw controls have no maxT oracle or p-value. They
comprise `ctrl`, `idle` and `short` at 16,384 rows. The remaining cases
use 25 draws except the seven-draw `screen` group.

| Group | Shape | Metric setting | Q ms | F ms | Q/F | Wins | QF | FQ | Resident |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sp end | signal-fixed | pearson | 8.1283 | 8.2113 | 0.988 | 2/4 | 1.465 | 0.741 | 1.003 |
| qp ctrl | fixed | fixed-mi | 0.2160 | 0.0852 | 2.555 | 4/4 | 2.450 | 3.188 | — |
| qp ctrl | fixed | pearson | 0.0434 | 0.0566 | 0.891 | 2/4 | 1.182 | 0.656 | — |
| sp idle | fixed | fixed-mi | 0.1414 | 0.0726 | 2.057 | 7/8 | 1.925 | 2.154 | — |
| sp idle | fixed | pearson | 0.0543 | 0.0408 | 1.043 | 5/8 | 0.832 | 1.352 | — |
| sp short | signal-fixed | pearson | 0.0387 | 0.0538 | 0.816 | 3/8 | 0.681 | 0.948 | 0.998 |
| qp screen | missing | fixed-mi | 2.0302 | 1.9169 | 1.059 | 2/4 | 1.059 | 1.152 | — |
| qp screen | partial | fixed-mi | 0.9750 | 0.8041 | 1.221 | 4/4 | 1.499 | 1.131 | — |
| qp screen | screen | fixed-mi | 1.7163 | 1.4552 | 1.176 | 3/4 | 1.082 | 1.184 | — |
| qp joint | fixed | fixed-joint | 49.7352 | 42.8321 | 1.158 | 4/4 | 1.158 | 1.283 | — |
| qp joint | fixed | joint | 29.4180 | 24.9870 | 1.175 | 4/4 | 1.197 | 1.170 | — |
| qp joint | fixed | rank | 42.6864 | 39.1923 | 1.037 | 2/4 | 0.930 | 1.319 | — |
| qp all | signal-default | default | 27.3150 | 26.7225 | 1.017 | 2/4 | 1.000 | 1.355 | 1.095 |
| qp all | signal-masked | default | 12.6454 | 11.7717 | 1.066 | 4/4 | 1.050 | 1.125 | 1.084 |

* **No permutation.** The duplicate `ctrl` and `idle` cases provide
  stage-specific controls at 16,384 rows. Fixed MI benefited even without
  permutation work, consistent with the changed observed path. The
  Pearson medians change direction between stages. The planted `short`
  Pearson control lost five of eight warm comparisons and its median
  resident ratio was 0.998. At 131,079 rows with 25 draws, Pearson in
  `end` had opposite within-order outcomes and a resident ratio of 1.003.
  Pearson does not use unary MI or rank facts.
* **Masks and screening.** The `screen` group has 16,387 rows and seven
  draws. `partial` omits one row in each of two unary features. The
  other two cases rebuild a screened family of six unary and six pair
  candidates. A nonfinite target in `missing` rules out the reuse of
  complete target ranges. Its individual ratios spanned 0.585–1.719.
  Excluding the long-gap pair for sensitivity alone gives 1.178 for
  `screen`, 1.233 for `partial` and 1.128 for `missing`. All three have zero
  null maxima. Seven draws give a minimum possible p-value of 1/8.
  The two screened cases carry matching nonempty warning hashes.
* **Joint metrics.** At 65,537 rows the `joint` group tests Spearman,
  Spearman with fixed-width MI, and Spearman with adaptive MI. The
  rank-only comparison splits two wins each. No individual cost of
  discovering ranges or assigning ranks can be inferred from this group.
* **Public defaults.** The `all` cases use 4,097 rows, the planted
  target, all four metrics, 25 draws and three bootstrap repeats. The
  full family has 21 candidates. `signal-masked` removes 241, 133 and
  96 rows in columns 1, 3 and 5 and screens to 12 candidates. Both
  detected the signal. The full-family warm comparison split 2/4 and
  F's masked eager and post-update ratios were 0.950 and 0.974.

## Memory and coverage

The Linux process peak from GNU time ranges from 76,416 to 117,500 KiB.
The `.time` fields are elapsed seconds, user seconds, system seconds, peak
RSS in KiB, involuntary and voluntary context switches. Each JSONL
`peak_kib` is a cumulative high-water mark after verification.
`pre_oracle_kib` is available on signal cases after the measured calls
and replacement checks. Previous cases and imported dependencies affect
both. Only two groups isolate one case per process.

| Group | Pairs | Q median KiB | F median KiB | Median paired F−Q KiB | Range of F−Q KiB |
|---|---:|---:|---:|---:|---:|
| one, 65,537 rows, fixed MI | 4 | 82,340 | 82,414 | +74 | −488 to +1,740 |
| short, 16,384 rows, Pearson | 8 | 76,918 | 76,680 | −214 | −420 to −80 |

The isolated fixed-MI data support no memory reduction claim. The
multi-case `large` group had a median paired difference of −2,038 KiB
across its three profiles together. No per-profile RSS or allocation
count follows from it.

All matched invariant fields agree across arms and rounds, including
input hashes, raw table, ordered public report, warnings, reversed
target, counters and oracle. The installed runner checked eager,
compiled, reversed and restored reports. Where requested it also checked
resident mutation and restoration. The off-clock checks used separate
no-significance analyses for every shuffled target and replayed bootstrap
draws for the signal cases. Across 128 workers these cover 5,368 shuffled
targets, 2,544 maxT count cells and 3,168 bootstrap sample cells.
The draw schedule and comparisons have an independent implementation.
Metric kernels are shared. Only digests remain for the complete tables
and maximum vectors. The historical `eligible` flag models storage of
a full draw window. It is false even for complete fixed-MI-only draws
because they need no order. Public counters cannot show range reuse.

## Offline review

Run from the repository root with Python 3.11 or later. The first command
requires only the standard library. Input regeneration additionally uses
NumPy (recorded version 2.5.5). Choose a new directory for restoration.

```sh
study=docs/evidence/v1.1-unary-facts
python3 -IB "$study/replay.py"
python3 -IB "$study/replay.py" --verify-inputs --json > facts-summary.json
python3 -IB "$study/replay.py" --restore facts-raw
python3 -m pytest -q tests/release_measure/test_unary_facts_replay.py
```

`raw.json.xz` is an XZ-compressed JSON map from relative names to UTF-8
text. It includes both plans, the initial plan generator, build and launch
scripts, compilation logs, wheel receipts, all 128 guard logs, process
times, raw worker streams and the three measurement scripts from
`5ed7b95ca41174b0245eacfb81ebe62f91e42131`. Local roots in logs and
receipts are replaced by `$WORK` and `$PYENV`. The job scripts document
the original environment and depend on local setup, wheels and checks
outside this archive. No original wheel or machine identity is needed
for offline replay.

Replay checks the compressed digest, extracts the historical scripts
to a temporary directory and runs only the pinned standard-library
`compare_draw_axes.unpack` logic. It checks both release builds against
their source, tree, wheel and extension receipts, verifies case and
worker order against the two plans, validates process boundaries and
recomputes the paired statistics. The JSON summary includes all clock
scopes, within-round ratios, process RSS, gaps and invariant fields.
The original JSONL files, concatenated in plan order with qp first,
have SHA-256
`6036d89b75551325063d691ad96b901de873e454d2e189f1bb852b4d8475b8e7`.
The installed worker compared the Python package and native extension
bytes against each wheel. The offline checks bind those records without
rerunning a native analysis, independently authenticating the builds or
qualifying another machine.
