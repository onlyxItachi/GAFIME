# Ordered pair reuse in installed Core permutation tests

On a dense six-column fixture with 16,387 rows and 25 permutations, warm
compiled analysis took **109.935 ms for A and 49.504 ms for B** by median.
B was faster in all six paired rounds. Its paired median process peak RSS
increased by 4,768 KiB. With three masked columns the warm ratio was much
smaller, and at 30,555 rows B lost three of four warm comparisons.

| Arm | Exact development source | SHA-256 of Git export |
|---|---|---|
| A, indexed unary orders | `518041e73d1d7421d1a59a6715404445a31f52d6` | `9ab6e8fb47554a4705ae141a5b08cf9cf34bd01dfb79cee36d62493bf6e669c5` |
| B, full ordered pair table when it fits | `557ca4a3504ae5e0b8b446304be7476ffd1ca6a5` | `ada84a2315bdfd289fed885fcca1637175fe44b88ef72c96b9dbd5a5934deaed` |

A has the same production source as `136dd04ad90657620cd8b907a48dd91f2c73c544`.
These measurements cover the two named wheels only. A [separate follow-up](PREFIX.md)
compares B with a later build that can retain a prefix of directed pairs.

## Observed results

Each round paired two fresh processes in the order AB, BA, BA, AB, AB, BA,
using the first two, four or six rounds. Odd zero-based rounds reversed
the case order in both processes. Warm ms are medians of process medians.
**Each ratio is the median of paired A/B values.** Above one favors B.
Wins count strictly shorter B warm times. Ratios and the separate arm
medians can differ in direction, as in the unary-only `fixed` case.

Sum combines compilation and the first compiled call within each process.
Next times the analysis after a target change. Wall covers a whole worker.
RSS change is the paired median of B minus A, in KiB.

| Case | A ms | B ms | Warm A/B | Wins | Eager | Compile | Sum | Next | Resident | Wall | RSS change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 109.935 | 49.504 | 2.2210 | 6/6 | 1.9822 | 0.8919 | 2.0201 | 2.2083 | 2.1645 | 1.5880 | +4,768 |
| screen | 51.399 | 31.196 | 1.6569 | 6/6 | 1.6164 | 0.9514 | 1.5568 | 1.7931 | 1.6959 | 1.3063 | +4,332 |
| fixed | 13.671 | 13.703 | 1.0077 | 5/6 | 1.0046 | 0.7576 | 0.9661 | 1.0108 | 1.0182 | 1.0959 | +310 |
| masked | 54.181 | 50.347 | 1.0774 | 4/6 | 1.1003 | 1.0110 | 1.1188 | 1.0413 | 1.0959 | 1.0570 | +910 |
| fit | 210.703 | 97.901 | 2.1512 | 4/4 | 2.0808 | 0.9201 | 2.0759 | 2.2110 | — | 1.4257 | +7,722 |
| spill | 204.427 | 208.709 | 0.9876 | 1/4 | 0.9873 | 1.0299 | 0.9898 | 1.0366 | — | 0.9994 | −136 |
| typed fp32 | 26.055 | 11.307 | 2.2789 | 4/4 | 2.1470 | 0.8616 | 2.1590 | 2.2885 | 2.2204 | — | — |
| typed fp64 | 25.655 | 12.385 | 2.0522 | 4/4 | 2.0245 | 1.2876 | 2.1193 | 1.7298 | 2.0420 | — | — |
| solo | 97.518 | 45.340 | 2.1514 | 4/4 | 2.0750 | 1.0115 | 2.0983 | 2.1601 | 2.1308 | 1.7154 | +1,876 |

B took longer to compile in all four `fit` pairs, even though its compile
plus first call was shorter in all four. Both `typed` cases share a process,
with combined wall A/B 1.4449 and RSS change +1,358 KiB. Cases sharing a
process are correlated. Replay gives all 69 cases, including the following
controls with paired warm A/B ratios.

* `roll` crossed the 32-draw window. Dense, masked and screened ratios
  were 1.7317, 1.0427 and 1.5042.
* `cover` measured rank 1.4163, adaptive MI 1.2572, fixed MI 0.9958,
  fixed MI plus rank 1.3740 and Pearson 0.9441.
* `cold` had one draw. Its four ratios ranged from 0.9800 to 1.0252.
  The lowest of the 48 small `edge` ratios was 0.7520 for FP32 partial
  rows with fixed MI plus rank. Both groups had just two paired rounds.

## Fixtures and clocks

All fixtures use NumPy generator seed 201. Signal cases use six standard
normal columns and `y = -x[:, 0] + x[:, 2] / 8`. Explicit CPU Core defaults
include Pearson, Spearman, adaptive mutual information (MI, 96-bin limit)
and R², analysis seed 7, 25 shuffles and three bootstrap repeats. All
candidates fit the significance shortlist of 50. Mixed precision stores
FP32 inputs and uses FP64 scores. Unless specified, a separate resident
series follows the compiled calls.

* `dense`, `screen`, `fixed` and `masked` use 16,387 rows and five warm samples.
  Dense scores six unaries and 15 centered products. Screen chooses four
  of six columns for six products, screening again on each draw. Masked
  adds NaNs to columns 1, 3 and 5 starting at rows 0, 1 and 3 with strides
  17, 31 and 43. Affected unary scores omit those rows. A nonfinite mean
  invalidates an entire centered product. Fixed restricts the family to
  unaries while retaining adaptive MI.
* `fit` and `spill` use the dense signal at 30,554 and 30,555 rows with three
  warm samples and no resident series. `typed` uses 4,099 rows with three
  samples. `solo` uses 8,197 rows with five samples and one Rayon worker.
* `roll` uses 1,025 rows, 33 draws and three samples. `cold` uses 257 rows,
  one Rayon worker and one sample for each of the four signal shapes.
* The remaining groups use analysis seed 201, screen four columns for
  up to six pairs and disable bootstrap. `cover` has 2,049 rows, seven
  draws and five samples. `edge` has 129 rows, 33 draws, one sample and
  no resident series. It crosses FP32, mixed and FP64 with rank, adaptive
  MI, both together and fixed MI plus rank. Shapes include ties and signed
  zero, a nonfinite target, two overflowing product rows among four columns,
  and unary-only partial rows around a bin cutoff.

The [runner](../../../tests/release_measure/time_draw_axes.py) uses
`perf_counter_ns` around public calls. It times eager analysis, compilation,
first compiled analysis, warm samples after a discarded warmup, update to
a prepared contiguous reversed target, then the next analysis. Validation,
fresh comparison and restoration are outside these calls. Resident analysis
includes acquisition and content hashing. Its first call may find an
earlier cache entry. The runner times analysis after in-place mutation and
checks restoration. No clock assumes a cold OS cache.

Wall uses the launcher's `time.time_ns` around the subprocess, including imports,
wheel checks, every case, validation and oracle work. No CPU time was
recorded. RSS is Linux `ru_maxrss` through the last case's oracle. Signal
records also give the high-water mark before their oracle. RSS covers the
entire process, including previous cases. Host guard samples describe free
resources. Neither measure isolates pair memory.

## Expected capacity of B

The installed `fit` and `spill` calls both recorded `eligible=true`. This
runner field only estimates full-window **target** capacity. No counter
measured pair slot allocation, order hits or reuse.

Under successful allocation, B's `DrawOrderBudget::pair_capacity` preserves
typed unaries and all target leases before considering a complete directed
table. For these two mixed cases the x86-64 model uses 24 bytes for the
table, eight for the pair count, 80 per slot, and nine per row per order
(FP64 rank plus adaptive MI label). Six unary and 30 directed pair slots
plus 25 targets propose `24 + 8 + 36 × 80 + 61 × 9 × rows` bytes.

| Rows | Proposed bytes | Margin to 16 MiB | Expected pair slots |
|---:|---:|---:|---:|
| 30,554 | 16,777,058 | +158 | 30 |
| 30,555 | 16,777,607 | −391 | 0 |

The 4,096-slot cap also applies. B can fill a slot lazily only for an
encountered eligible pair. Screening or invalid rows can reduce reuse.
A has no pair slots. This quota excludes inputs, observed caches and
scoring scratch. [Separate test builds](PREFIX.md#separately-observed-layouts)
later checked these sizes and slot counts. The two sizes use different
inputs, and the guard records show a 209-second gap between groups.
Compare A and B within each group.
The timings alone cannot identify a one-row causal effect.

## Machine, checks and provenance

All 12 guarded phases exited successfully between 00:36:47 and 00:43:04 UTC
on 2026-12-29 on one shared Linux x86-64 workstation. Workers used logical
CPUs 2 and 3 and two Rayon threads, or CPU 2 for one thread, with nice
increment 12, one thread each for BLAS, OpenMP and Polars, and a one-entry
analysis cache. Separate Git exports and fresh temporary Cargo workspaces
produced release wheels with Maturin 1.16.0, locked offline dependencies and
rustc 1.100.1. Each isolated environment used CPython 3.15.3, NumPy 2.5.5
and Polars 2.2.0. Both development wheels report version 1.0.0. Workers
matched installed Python modules and the loaded extension against the wheel.

The workers checked 9,624 shuffled targets and 11,520 maxT cells. A separate
handle with significance disabled repeated screening and scoring for each
independently generated permutation. Counts use inclusive maxima, absolute
Pearson and Spearman, and `(hits + 1) / (draws + 1)`. Signal cases also
checked 24,192 bootstrap values by rebuilding each original centered product
before paired sampling, rescoring via a unary call and comparing mean and
population deviation. Joint decisions must pass both tests on the same
cell. These checks share Core's metric kernels.

A separate integer check mirrors the additional test at
`c92c3cb856021d0cab92b6764c8d61d7070906b3`. With seed 381, target and column
a equal to `[1, -1] × 4` and b equal to `[1, 1, -1, -1] × 2`, absolute
Spearman reaches one exactly at absolute sign dot product eight. Only the
unreported product ab ties, with +8 on zero-based draw 32. The inclusive
p-value moves from 1/33 to 2/34 across 0.05. This is an arithmetic control
outside the installed timings.

## Offline replay and reproduction

From the repository root, use Python 3.11+ with the standard library.

```sh
packet=docs/evidence/v1.1-pair-orders-installed
python3 -IB "$packet/replay.py"
python3 -IB tests/release_measure/test_pair_orders_installed.py
```

The [archive](workers.json.xz) has SHA-256
`ebf114f68fb9eda0fd1cac6b74cc120a75dd012af3d84278a9c2c7c4a888d3ac`.
XZ decompression yields JSON. For example,
`groups.dense.workers.0A.records[0].ns` contains all retained warm samples.
The archive stores the plan, inert driver text, build receipts, compiler
logs, guard logs and matching budget events. Local paths become `$BUILD`,
`$EXPORT` and `$PYTHON`. Workers omit process IDs after a uniqueness check.
Original digests identify private files. Public record digests cover sorted,
compact JSON arrays. Replay checks the schedule, clocks and receipts, then
uses the pinned repository `compare_draw_axes.py::unpack` to compare inputs,
score bytes, ordered reports, warnings, replacements, counters and oracle
evidence across 104 workers and 360 records. This verifies recorded digests
and counts without running archived code or recomputing the native scores.
To check the [bounded prefix comparison](PREFIX.md), add `--prefix`.

To repeat the worker calls, supply the two exact wheels separately. Set
`dirA` and `dirB` to absolute directories outside the checkout, each with
one wheel under `dist/` and an isolated `env/bin/python` containing that
wheel and its dependencies. Set `out` to a fresh absolute output directory.
On Linux with GNU tools and CPUs 2 and 3 available, review the generated
script before running it.

```sh
export dirA dirB out
export runner="$PWD/tests/release_measure/time_draw_axes.py"
python3 -IB "$packet/replay.py" --commands > "$out/workers.sh"
bash "$out/workers.sh"
```

The script checks wheel and helper hashes and writes one JSONL per process.
It omits the original workstation guard and outer wall timer. New timings
require a separate comparison. A few paired observations on one host and
one fixture seed support descriptive comparisons only. They cannot qualify
a release or establish performance for other workloads.
