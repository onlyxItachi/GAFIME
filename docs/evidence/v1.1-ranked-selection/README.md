# Core ranked selection on installed reports

**Disposition for [performance review](../../governance.md#performance-and-resource-claims).**
On this fixture C improved all 144 public `top_k` medians over B. The middle
cell ratio was 2.890×, with six slower individual round comparisons. The
evidence supports the bounded selector on an existing full report. Warm
analysis was largely neutral. This study leaves end-to-end performance,
other workload distributions, significance timing and release qualification open.

## Sources and workloads

Each letter names one local release wheel. [The manifest](manifest.json)
binds the Git trees, source file hashes, wheel and extension digests, toolchain,
original scripts and external logs. All four carry version 1.0.0.

| Arm | Source | [Selector](../../../crates/gafime-py/src/continuous.rs) |
|---|---|---|
| B | `b16ec65a50a54044c5498bb3d53c4c21af787ba5` | Sorted insertion and pop, up to O(NK) index movement |
| A | `ad54082c59877c213aa7a8d7241d901ea26178b9` | Bounded heap with insertion for K ≤ 64 |
| E | `e51cf24cbf005af69afff29e18ea6155de2c8a37` | Also recognize complete sorted or disjoint ordered runs |
| C | `cb44002fa02b1823949ad2e6c8947b6937b13367` | Also handle near-full prefixes and ordered streams |

C allows sorted insertion for larger K when at most floor(log₂ K) positions
remain. Otherwise it can reject a suffix against the worst selected key or
replace successive worst rows circularly as new bests arrive. An interruption
hands the first breaking row and remaining suffix to the heap. For fixed
metric count, positive K and N rows the selector uses one O(K) index vector
and O(N log(K+1)) worst-case work. These are source bounds. Python results
and [view construction](../../../python/gafime/reporting/report.py) have
additional costs, including feature metadata even for small K.

The [live driver](../../../tests/release_measure/time_ranked_selection.py)
from E, identical at C, ran against **every** wheel. Each process measured
fp32, mixed and fp64 Core on 16 rows with alternating pairs of −1 and +1
targets, Pearson and R², seed 201, one repeat and zero permutation tests.
Each case had 12,880 candidate IDs in source order from 0 through 12,879.

- `pairs` used 160 random integer columns (seed 203), unary rows and all pairs.
- `ties` used 160 copies of the target, yielding 160 ones then 12,720 zeros.
- `increasing` used 12,880 unary columns with strictly increasing Pearson scores.

For each shape and precision the driver checked the full ranking and every
returned prefix against a Python sort of the typed public score snapshot.
D ranks the largest finite value of absolute Pearson and R² descending.
P ranks signed Pearson ascending. Ties use ascending candidate ID then row.
Both queries took K = 1, 50, 63, 64, 65, 6,440, 12,879 and 12,880.
The input, score and reference prefix hashes agreed across all workers.
IDs here coincide with row numbers. Distinct tie breakers, nonfinite values
and interrupted runs need [separate tests](../../../crates/gafime-py/src/continuous/ranked_selection_tests.rs).

## Results

Each campaign ran six fresh processes per arm, one per round. In `r` all six
permutations of (B,A,E) ran in order, then `cmp` used (B,E,C). Even rounds
reversed workload, direction, K and API order within every process. The
workers ran on 2026-12-27 UTC. Pairing is by round. In `cmp3` E ended at
22:59:01 and B began at 23:05:05, a 364 s gap. C followed B without a
comparable gap. The arms share neither a process nor guaranteed machine state.

The public clock ends when `top_k` returns the lazy view. The native clock
ends when `ranked_indices` returns its Python list. Both use a fresh report
after the analyze measurements. Each call type had one warm-up then five
wall-clock samples, excluding equality checks, destruction and traversal.
Per cell take the median of five, then the median of six processes per arm.
Divide left time by right time, so >1 favors the right arm. Ranges below
show minimum / median / maximum across cells, equally weighted. Wins count
strict improvements. Round wins instead compare the two process medians in
each round. All counts retain outliers.

| Campaign | Ratio | Public wins /144 | Public ratios | Native wins /144 | Native ratios | Round wins public, native /864 |
|---|---|---:|---|---:|---|---|
| r | B/A | 126 | 0.540 / 1.753 / 9.796 | 126 | 0.431 / 3.158 / 33.429 | 758, 760 |
| r | B/E | 129 | 0.543 / 1.762 / 10.055 | 129 | 0.427 / 3.763 / 33.286 | 774, 773 |
| cmp | B/E | 129 | 0.540 / 1.754 / 10.051 | 129 | 0.423 / 3.755 / 33.518 | 766, 770 |
| cmp | B/C | 144 | 1.063 / 2.890 / 10.628 | 144 | 1.192 / 5.645 / 38.917 | 858, 861 |
| cmp | E/C | 103 | 0.976 / 1.006 / 5.429 | 103 | 0.956 / 1.009 / 22.772 | 595, 588 |

Taking the median of six paired ratios per cell also favored C over B in
all cells (public 1.061 / 2.908 / 10.737, native 1.191 / 5.680 / 38.872).
Against E, C lost 41 public and 40 native medians with one native tie.

**Why the controls matter.** A lost 18 cells on each clock. E recovered the
full tied P query in all three precisions. The same five remaining query
patterns regressed at every precision in both campaigns, 15 losses per clock.
The table gives their mixed-precision `cmp` medians in µs plus a random control.

| Shape, query, K | Public B / E / C | Native B / E / C |
|---|---|---|
| increasing D 65 | 1096.12 / 1963.23 / 457.07 | 703.34 / 1575.97 / 70.88 |
| increasing P 6440 | 1364.51 / 1393.84 / 581.09 | 861.44 / 893.21 / 83.90 |
| increasing P 12879 | 1525.16 / 2480.03 / 750.71 | 911.24 / 1858.72 / 146.31 |
| ties D 12879 | 1507.83 / 2215.43 / 418.30 | 1264.72 / 1987.50 / 189.55 |
| ties P 12879 | 1263.20 / 1749.54 / 372.28 | 1037.45 / 1534.56 / 151.20 |
| pairs D 65 | 593.82 / 102.02 / 100.89 | 585.04 / 92.98 / 93.08 |

**Every slower C round against B** is listed below. The largest public
slowdown was 991,530 → 1,486,610 ns for fp64 increasing D 63 in round 6.

| Clock | Precision and query | Round and B/C |
|---|---|---|
| Public | fp32 pairs D 1 | 6 at 0.860 |
| Public | fp32 ties P 6440 | 3 at 0.763 |
| Public | fp64 ties P 6440 | 2 at 0.700 and 6 at 0.802 |
| Public | fp64 increasing D 63 | 6 at 0.667 |
| Public | fp64 increasing P 50 | 2 at 0.965 |
| Native | fp32 pairs D 1 | 6 at 0.827 |
| Native | fp32 pairs P 6440 | 6 at 0.975 |
| Native | fp64 pairs P 6440 | 5 at 0.999726 |

## Other clocks and resource limits

Across nine `cmp` cases B/C was 0.940 / 1.033 / 1.159 for `compile`
(8 wins), 0.985 / 1.010 / 1.068 for first `analyze` (7 wins), and
0.974 / 0.994 / 1.052 for warm `analyze` (3 wins, 24/54 rounds).
Compile and first return have one observation per process. Warm return
uses one warm-up then five samples. Snapshot copies and checks follow
the clock. Only these clocks include report generation or compilation.

GNU time covered each complete Python worker including imports, verification
and all workloads. Median elapsed seconds and median peak RSS in KiB were
2.875 and 83,482 (B), 1.845 and 83,558 (A), 1.815 and 83,410 (E) in `r`.
In `cmp` they were 2.915 and 83,826 (B), 1.815 and 83,806 (E), 1.325 and
82,246 (C). Peak ranges overlap. Selector allocations were uninstrumented.
Each worker reported CPU 2 affinity and a Rayon thread limit of one.
The wrapper set Polars, OpenBLAS and OpenMP thread limits to one.
Context switches, load and CPU 2 frequency snapshots survive in the worker
records. These observations cannot isolate contention or attribute outliers.
The records lack a CPU model, continuous frequency trace and exclusivity proof.
The six-round comparisons are descriptive, with no significance threshold.

## Recovery and audit

Run the [standard-library replay](../../../tests/release_measure/replay_ranked_selection.py)
from the repository root with Python 3.10 or newer.

```sh
p=tests/release_measure
python -I "$p/replay_ranked_selection.py" --runner "$p/time_ranked_selection.py"
python -I "$p/replay_ranked_selection.py" --cells
python -I "$p/replay_ranked_selection.py" --raw cmp3-cb44002f.jsonl
python -I "$p/test_replay_ranked_selection.py"
```

[Workers](workers.jsonl) preserve execution order, wrapper timestamps,
exit status and original `.time` and `.meta` text. [Samples](samples.jsonl)
keep all 54,108 integer nanosecond readings in execution order. Each of
324 rows stores compile, first, five warm samples, then 16 queries × two
APIs × five samples. The manifest stores common fields once, with prefix
hashes in forward query order. Replay pins the manifest and both streams,
restores key order and checks all 108 original file SHA-256 values, including
the 36 default `json.dumps` streams with LF terminators. Use `--raw` with
any worker name and `.jsonl`, `.time` or `.meta` to recover its bytes.
`--cells` adds both six-element timing vectors and same-round ratios.

The live checks used SHA-256 of feature bytes followed by target bytes,
the public metric buffer, and each expected ordered prefix as little-endian
uint64. Packaging independently regenerated all nine input hashes using the
driver's `inputs` function. Replay also derives tied score bytes and the 96
prefixes for the two structured shapes. Raw metric buffers and returned
index vectors were never logged. For the random shape replay verifies
agreement with recorded hashes and relies on the driver's original sort
checks for correctness.

The archive audit matched the plans and wrapper start order, each source
tree ID and selected source files, build receipts, wheel extensions and
all 26 package Python files per installation. With the external originals,
`--verify-dir RUN --ops-dir OPS` additionally checks the raw files, build
and run logs, wheels, selected source files, installations and wrapper
scripts. These external artifacts remain outside this package. The recorded
E and C selector unit runs passed 4 and 6 tests. Installed report runtime,
metric snapshot and significance tests passed 48 and 51 respectively, with
50 unconfigured accelerator skips each. C includes the [65 of 96 significance
case](../../../tests/python/test_v1_significance.py). These results apply
only to those exact revisions and suites.

## Live reproduction

Use a fresh `git archive` of each listed source, a separate empty
`CARGO_TARGET_DIR`, `CARGO_INCREMENTAL=0` and `maturin build --locked
--offline --release --interpreter "$PY" --out "$DIST"`. Historical tools
were maturin 1.16.0, rustc 1.100.1 and CPython 3.15.3 on x86-64 Linux.
Install the wheel, NumPy 2.5.5 and Polars 2.2.0 in a separate environment
per source. Run from outside the source tree. Use the same E driver with
the full source SHA and corresponding wheel, setting `REPO` to a checkout
with that driver and `ENV` to the installed environment. Supply `--reverse`
as the sole extra argument on even rounds. The driver checks that the
loaded extension belongs to the environment and matches the wheel.

```sh
unset PYTHONPATH GAFIME_CUDA_V1_LIB GAFIME_ROCM_V1_LIB
export GAFIME_TEST_INSTALLED_PACKAGE=1 RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 2 "$ENV/bin/python" -I "$REPO/tests/release_measure/time_ranked_selection.py" \
    "$SHA" "$WHEEL" --width 160 --precision fp32 mixed fp64 --repeats 5 --cutoffs "$@"
```
