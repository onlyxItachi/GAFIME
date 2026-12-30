# Sparse unary rank orders in installed Core analysis

A 16 MiB rank-order budget can cover many unused features while leaving
competing features outside the cache. E assigns slots to a physical column
prefix. I can index the competing unary columns when the projected layout
improves. This study captures two local comparisons of the same builds.

On `wide-tail`, warm compiled analysis fell from 481.94 to 102.45 ms and
whole-process CPU time from 13.43 to 6.55 s. I won all four pairs on both
measures. Process peak RSS increased by 11,734 KiB by paired median.
At 256,000 rows, the earlier `tail` instead lost every warm pair. The
benefit depends on the work avoided, and the memory cost matters.

| Arm | Exact development source | SHA-256 of Git export |
|---|---|---|
| E | `43d8dd1a3607aeadd1e7c8f9024afd67e90d3340` | `db7dbe8ab287d898b1947b065de942f095e032679f767f4c86df1fb9dd8bbc9f` |
| I | `518041e73d1d7421d1a59a6715404445a31f52d6` | `9ab6e8fb47554a4705ae141a5b08cf9cf34bd01dfb79cee36d62493bf6e669c5` |

## Paired measurements

`indexed-i2` ran 23:01:27–23:02:50 UTC on 2026-12-28. `indexed-gap`
followed at 23:08:37–23:14:10 UTC. Each window has four workloads and
four pairs per workload, for 64 fresh processes in all. I started rounds
one and four, E rounds two and three. Each pair ran sequentially under
one workstation guard. The driver reused one fixture seed, 201.

**Ratios are medians of the four within-pair E/I ratios.** Above one
favors I. Warm ms are medians of four process medians. Wins count shorter
I warm medians. The paired ratio can favor I even if its displayed median
is larger, as in `prefix`. Sum uses compile plus first within each process.
Next covers the analysis following a target update.

| Case | E warm ms | I warm ms | Warm E/I | Wins | Eager E/I | Compile E/I | First E/I | Sum E/I | Update E/I | Next E/I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefix | 31.1997 | 32.2223 | 1.0183 | 2/4 | 0.9499 | 0.7866 | 0.9194 | 0.8893 | 0.9247 | 0.9609 |
| tail | 32.5605 | 33.3028 | 0.9771 | 0/4 | 0.9221 | 0.7704 | 0.8827 | 0.8843 | 0.9509 | 1.0145 |
| dense | 58.8578 | 50.3350 | 1.1771 | 3/4 | 1.0161 | 1.2892 | 0.9257 | 0.9624 | 1.1307 | 1.1794 |
| small | 0.2190 | 0.1874 | 1.0900 | 3/4 | 1.0671 | 1.4456 | 1.2806 | 1.3251 | 1.6180 | 1.0966 |
| low-prefix | 48.9311 | 46.5914 | 1.0652 | 3/4 | 0.9505 | 0.9907 | 0.9267 | 0.9861 | 0.7899 | 0.9472 |
| low-tail | 116.3902 | 46.4990 | 2.5039 | 4/4 | 1.8466 | 1.2258 | 2.0925 | 1.9227 | 1.7803 | 2.3443 |
| wide-prefix | 175.6141 | 104.4127 | 1.6689 | 4/4 | 1.6768 | 0.7559 | 1.7386 | 1.6161 | 0.6573 | 1.6695 |
| wide-tail | 481.9406 | 102.4527 | 4.6703 | 4/4 | 4.0896 | 1.1996 | 4.5333 | 4.2490 | 0.7043 | 4.7318 |

The `low-prefix` eager call took longer for I in every pair, with medians
of 68.96 ms for E and 80.26 ms for I. Its first and next analyses also
lost by paired median. `wide-prefix` compilation alone lost all four pairs.
The `dense` and `small` controls are expected to skip indexing, yet their
warm results shifted too. Four rounds on one shared host provide limited
resolution for small differences. Compare within workloads only.

### Process costs

Whole-process CPU is the sum of user and system seconds from GNU time.
It includes imports, wheel checks, fixture generation, all API calls and
validation, including 25 additional shuffle analyses. No individual warm
CPU clock was recorded. RSS is the worker high-water mark in KiB after
the oracle. The last column is the median of paired I minus E changes.
All four gap workloads increased RSS in all four pairs.

| Case | Whole wall E/I | E CPU s | I CPU s | CPU E/I | E RSS | I RSS | RSS change |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefix | 0.9901 | 3.375 | 3.350 | 0.9925 | 166,962 | 179,054 | +11,584 |
| tail | 0.9795 | 3.420 | 3.550 | 0.9714 | 167,752 | 179,050 | +11,424 |
| dense | 1.0087 | 4.260 | 4.185 | 1.0218 | 181,452 | 183,436 | +1,256 |
| small | 0.9545 | 0.195 | 0.205 | 0.9306 | 75,384 | 75,316 | -90 |
| low-prefix | 0.9979 | 4.665 | 4.580 | 1.0036 | 196,902 | 207,404 | +10,738 |
| low-tail | 1.1655 | 5.845 | 4.600 | 1.2723 | 195,620 | 206,358 | +10,878 |
| wide-prefix | 1.1585 | 8.010 | 6.440 | 1.2380 | 198,318 | 207,628 | +9,416 |
| wide-tail | 1.6621 | 13.430 | 6.550 | 2.0387 | 195,726 | 207,510 | +11,734 |

## Work and expected capacity

All cases use installed CPU Core, mixed precision, Spearman alone, twelve
FP32 feature columns and one FP32 target, 25 permutations, no bootstrap,
and the full competing family shortlisted. Both signs of zero occur in
the target. Columns 0, 1, 2 and 3 are copied to 8, 7, 11 and 9 respectively.
Prefix selects the first four. Tail shuffles all twelve with seed 201 and
takes 8, 7, 11 and 9 in that order. Each matched prefix and tail therefore
scores the same vectors in the same order, with different physical IDs.

* `indexed-i2` uses 256,000 rows for `prefix`, `tail` and the twelve-way
  `dense` control. `small` uses the tail selection and 1,024 rows.
  Feature integers range from −3 to 3, target integers from −5 to 5.
* `indexed-gap` repeats prefix and tail with 336,000 rows and the same
  low-cardinality ranges (`low-`). The `wide-` pair uses 336,001 rows and
  integer ranges from −2²² through 2²² for both features and target.
  Cardinality and row count change together. These are two distributions,
  so their difference cannot identify a one-row threshold.

Under successful allocation, the model reserves two live target orders,
then prioritizes covered columns, a source of original target ranks,
typed feature slots and extra target leases in that order. On these
x86-64 builds it assumes a 24-byte table, 80 bytes per slot, four bytes
per compact rank, eight per typed rank and a 40-byte index for four IDs.
`C` denotes compact and `T` typed. Active counts show how many competing
features fit, with prefix then tail when separated by a slash.

| Rows and workload | Arm | Feature slots | Active | Source | Leases | Charged bytes |
|---|---|---|---|---|---:|---:|
| 256,000 prefix / tail | E | 12 C | 4 C / 4 C | no | 2 | 16,384,984 |
| 256,000 prefix / tail | I | 4 T | 4 T / 4 T | yes | 3 | 16,384,464 |
| 256,000 dense | Both | 12 C | 12 C | no | 2 | 16,384,984 |
| 1,024 small | Both | 12 T | 4 T | yes | 25 | 312,360 |
| 336,000 low | E | 8 C | 4 C / 1 C | no | 2 | 16,128,664 |
| 336,000 low | I | 2 T + 2 C | 4 / 4 | yes | 2 | 16,128,464 |
| 336,001 wide | E | 8 C | 4 C / 1 C | no | 2 | 16,128,712 |
| 336,001 wide | I | 2 T + 2 C | 4 / 4 | yes | 2 | 16,128,512 |

**Why the tail gap can be large.** For a complete four-way tail at the
larger sizes, only ID 7 fits E's eight slots. If every draw acquires a
target lease, E can build that feature order once but must rebuild the other
three on 25 draws. That gives 76 feature rank constructions versus four for
I. I can also rank the original target once and replay permutation swaps
on copied ranks. E can instead rank each shuffled target. The earlier
256,000-row E table already covers every active feature, so this particular
feature-saving mechanism is absent. Both arms can read compact ranks
directly above 300,079 rows on matching SIMD paths. Only the fallback
without that grouping expands the codes to FP64 at these sizes. These
workers did not trace the selected instruction set or record expansions.

These are source-based predictions. The public counters do not identify
rank builds, lease failures, index use or allocation sizes. Unscored slots
consume quota without necessarily allocating vectors. A fuller table can
increase actual RSS even with slightly lower modeled charges. The budget
excludes inputs, observed caches, planning temporaries and scoring scratch.

## Identity, correctness and replay

The workers used logical CPUs 2 and 3, two Rayon workers, one thread for
each of BLAS, OpenMP and Polars, and a one-entry analysis cache. Each
isolated interpreter ran outside the checkout. The two development wheels
carry version 1.0.0. Separate temporary Git exports and Cargo workspaces
produced distinct wheels and loaded extensions with rustc 1.100.1,
CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0 on Linux x86-64.

The driver timed eager analysis, compilation, first compiled call, three
warm calls following a discarded warm-up, reversed-target update and
the next analysis. These clocks end at public return. Outside those clocks
it checked physical IDs, eager and compiled agreement, replacement against
fresh analysis and restoration. A separate no-significance handle checked
inclusive maxT p-values against independently shuffled targets using the
same scorer. This provides no independent arithmetic oracle.

Replay checks equal inputs, score bytes by digest, ordered reports, warnings,
counters and maxT results within each case across arms and rounds.
Each mirrored pair must also match score digests before and after replacement
and original-target maxT. Physical IDs and warnings may differ. Dense
duplicates must match counts and adding competitors cannot lower counts.
The historical outer fixture label is shared. The nested `selection`,
driver hashes and input digests distinguish the actual distributions.

From the repository root, use Python 3.11+ with its standard library.

```sh
python3 -IB docs/evidence/v1.1-indexed-installed/replay.py
python3 -IB tests/release_measure/test_indexed_installed.py
```

Add `--inputs` to the replay with little-endian NumPy 2.5.5 to regenerate
all four physical input pairs. The JSON output includes absolute medians,
paired ratios, wins, warm ratios by round and starting arm, process costs,
capacity estimates and verified digests. The [archive](workers.json.xz)
has SHA-256 `a91ae6c48409f513399c7411310b76116bfeaf0bca35528590c558b91055ba91`. It stores both plans, inert driver text,
normalized receipts, guard summaries and all samples. In each
`pairs[job].workers[arm]` the `worker` string contains JSON with
`record.ns` for the three warm samples. `timer` holds process wall, user
and system seconds, peak KiB, involuntary and voluntary context switches.

Receipt hashes bind normalized text. Log hashes cover private originals.
Local prefixes and temporary compilation paths map to logical `$WORK` locations. A host
digest and process ordinals replace machine details and PIDs. Replay
uses pinned repository helpers and executes no archived scripts or wheels.
These records cover the two exact builds. They cannot establish release
qualification, performance on another machine or gains for other metrics.
