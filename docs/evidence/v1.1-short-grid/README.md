# Short covariance launch grids on SM89 and gfx1150

The 256-row, 64-column mixed case benefited from grouping candidates on
both devices. Small groups had different costs. On the Radeon 890M,
the split build that packed all short chunks took 104.9 µs for six pairs.
Using lane zero for chunks of up to six candidates took 81.1 µs on that
workload. The same rule took 171.2 µs for 2,016 pairs, close to the
all-packed split build's 172.3 µs in that trial. The benefit depends on
shape, precision and device.

These are historical Linux development measurements. The archive covers
90 processes, 198 profile and shape comparisons, and 35,640 individual
wall durations. The checks reproduce the retained measurements offline.
Later integration heads, release wheels and other devices need their own
measurements.

## What changed

Each trial used three builds. The letters below identify the binaries
within a backend. The `old` arm was always A. Read `off` and `on` with
their trial name. Both the CUDA and HIP launchers group independent short
candidates. Above 256 input rows, the generic row reduction uses a whole
block for one candidate.

| Build | Exact payload source | Short generic launch |
|---|---|---|
| A | `06a186ce77ef8ae37bd7e1e958219bc0521c0140` | Lane zero of one block per candidate |
| B | `8ab66188529b46e1b41424675507291d85fdac82` | Eight candidates per block |
| C | `1dee2c5443300ec8b5c5c14bafe8b98fdcc26353` | 32 candidates per block |
| D | `46a06c1ddce14f279c522b14cf0376d2a3890e3d` | Separate HIP packed and block kernels, all short chunks packed by 32 |
| E | `6ccdf958e4acb8e150cb5f1addc238b757b4f9af` | HIP lane zero for up to three candidates per chunk, otherwise packed by 32 |
| F | `145f9eea875f6584a7917aa3720d0f634495bc5c` | HIP lane zero for up to six candidates per chunk, otherwise packed by 32 |

| Receipt | UTC date | old / off / on | Timing driver revision |
|---|---|---|---|
| [geometry-1 CUDA](geometry-1-cuda.json) | 2026-12-17 | A / B / C | `de40baa4696fc304bd9e076985704ae02aabd9aa` |
| [geometry-1 ROCm](geometry-1-rocm.json) | 2026-12-17 | A / B / C | `de40baa4696fc304bd9e076985704ae02aabd9aa` |
| [geometry-iso2 ROCm](geometry-iso2-rocm.json) | 2026-12-27 | A / C / D | `d88c5279381800b548a3e570425c02ca3465fe2a` |
| [geometry-tiny ROCm](geometry-tiny-rocm.json) | 2026-12-27 | A / D / E | `c8fb9f6872ac182148f55c7ce5c9a0389afb6f9b` |
| [geometry-six ROCm](geometry-six-rocm.json) | 2026-12-27 | A / D / F | `56e83067aec16ca1d46e5598c020c395247eded0` |

Each receipt's `artifacts` maps each arm to the full Git commit and the
SHA-256 of the selected shared library. CUDA and ROCm used different
binaries even at a common source revision. The `common` object retains the
timing script hash, wheel and installed extension hashes, interpreter,
NumPy, device, runtime, driver, affinity, thread settings and exact shape
order. All processes used the same CPython 3.15 Core built at
`e1d712fe0156b28891c3ec46bd08e4421da6ecf7`. The devices were an NVIDIA
GeForce RTX 4060 Laptop GPU and AMD Radeon 890M Graphics. See the separate
[gfx1150 resource inspection](../v1.1-rocm-short-covariance.md) for A, C
and D in geometry-iso2 only.

## Measurement boundary

The [driver](../../../tests/release_measure/time_covariance.py) timed
synchronous public calls on an installed wheel after a device probe.
Compilation includes unary screening. Plain resident analysis reuses
the unary table, scores the higher arities and returns a report. The
first analysis includes cold diagnostics. Seven subsequent analyses form
the warm samples. Closing the handle was timed separately. Ranking and
hashing for validation ran outside the intervals. There was no graph
replay, target update, permutation or bootstrap in this comparison.

Each shape is [rows, columns, maximum arity]. Every family is exhaustive
through that arity. For example, `four` has four unary features and six
pairs at 256 rows. `six` has six columns and 15 pairs. `combo_multi`
has six pairs and four triples at 239 rows. The threshold applies per
chunk. `scaled_serial` multiplies the generated target by 2⁶⁵.

The six rounds covered all six arm orders with fresh processes.
For each arm, the table reports the median of six within-process warm
medians in µs. Each ratio is the median of the six matched round ratios.
An `off/on` above one favors `on`. Dividing the displayed medians can
give a different number. Compare arms within a row. Different trial
dates and control builds preclude pooling or chaining these ratios.

## Selected warm results

| Trial | Profile / shape | old µs | off µs | on µs | old/on | off/on |
|---|---|---:|---:|---:|---:|---:|
| geometry-1/cuda | fp32/wide | 745.8 | 124.0 | 131.4 | 5.693 | 0.964 |
| geometry-1/cuda | mixed/wide | 2423.9 | 260.8 | 187.2 | 11.957 | 1.403 |
| geometry-1/cuda | fp64/wide | 4721.4 | 542.9 | 257.3 | 16.497 | 2.132 |
| geometry-1/cuda | fp64/block | 347.5 | 176.2 | 201.9 | 1.582 | 0.873 |
| geometry-1/cuda | mixed/over | 78.6 | 69.4 | 74.2 | 1.000 | 0.924 |
| geometry-1/rocm | mixed/one | 83.2 | 104.5 | 102.3 | 0.817 | 1.020 |
| geometry-1/rocm | mixed/wide | 8253.5 | 504.2 | 165.2 | 49.809 | 3.034 |
| geometry-1/rocm | mixed/over | 155.5 | 193.4 | 196.1 | 0.793 | 0.993 |
| geometry-1/rocm | fp32/over | 93.3 | 145.2 | 146.2 | 0.644 | 0.992 |
| geometry-iso2/rocm | mixed/one | 83.0 | 107.6 | 104.1 | 0.798 | 1.032 |
| geometry-iso2/rocm | mixed/wide | 8206.0 | 177.5 | 166.8 | 49.427 | 1.058 |
| geometry-iso2/rocm | mixed/over | 156.4 | 206.1 | 156.0 | 1.010 | 1.334 |
| geometry-tiny/rocm | mixed/triad | 81.6 | 104.2 | 80.8 | 1.022 | 1.266 |
| geometry-tiny/rocm | mixed/four | 82.4 | 105.1 | 104.5 | 0.777 | 1.001 |
| geometry-tiny/rocm | mixed/generic_pairs | 2884.1 | 2899.4 | 3401.1 | 0.912 | 0.952 |
| geometry-six/rocm | mixed/one | 81.8 | 104.6 | 81.8 | 0.993 | 1.283 |
| geometry-six/rocm | mixed/four | 82.4 | 104.9 | 81.1 | 1.018 | 1.288 |
| geometry-six/rocm | mixed/five | 107.7 | 105.4 | 105.2 | 1.040 | 0.987 |
| geometry-six/rocm | mixed/low_four | 23.7 | 25.8 | 25.4 | 0.974 | 1.003 |
| geometry-six/rocm | mixed/mid_four | 55.3 | 64.8 | 56.4 | 0.959 | 1.148 |
| geometry-six/rocm | mixed/near_four | 83.0 | 101.4 | 83.0 | 1.000 | 1.222 |
| geometry-six/rocm | mixed/combo_multi | 142.9 | 182.8 | 143.3 | 0.992 | 1.279 |
| geometry-six/rocm | mixed/six_generic | 21.6 | 21.1 | 21.4 | 1.016 | 0.988 |
| geometry-six/rocm | mixed/wide | 8196.0 | 172.3 | 171.2 | 47.889 | 0.968 |
| geometry-six/rocm | mixed/over | 156.2 | 156.0 | 157.3 | 0.991 | 0.984 |
| geometry-six/rocm | fp32/six | 64.6 | 71.7 | 73.5 | 0.866 | 0.960 |
| geometry-six/rocm | fp32/tail | 71.4 | 80.7 | 81.5 | 0.902 | 0.983 |
| geometry-six/rocm | fp64/over | 156.7 | 180.4 | 176.2 | 0.896 | 1.064 |
| geometry-six/rocm | fp32/generic_pairs | 1864.0 | 2155.6 | 2372.0 | 0.828 | 0.900 |

On CUDA, C was slower than B by the paired median in 22 of 30 cells.
The lowest B/C ratio was 0.873 for FP64 `block` at 16 columns. The
mixed and FP64 wide cases favored C, while FP32 wide favored B.

On ROCm, C took longer than A on the 257-row `over` control. Splitting the kernels in D
brought its mixed time close to A in geometry-iso2. E helped three pairs
but still lagged A for six. F reduced the six-pair mixed time versus D
in all six rounds at 256 rows. At 32 rows the paired D/F median was
close to one. The A/F ratio was below one in 26 of 63 cells,
including FP32 `tail` and FP64 `over`. The lowest A/F ratio was 0.828
for FP32 `generic_pairs` at 32,771 rows. D/F was below one in 26 of 63
cells as well. The wide mixed D/F ratio of 0.968 illustrates how
paired ratios can differ in direction from the absolute medians.

These counts include small differences. Six rounds give descriptive
comparisons without confidence bounds. The later grids followed inspection
of earlier results. The six-pair choice is workload-specific. The measured
pair counts jump from six to ten at 256 rows, so these data do not locate
a precise seven-candidate crossover. The public times include launch,
synchronization and report costs. They cannot isolate device instructions,
occupancy, clock changes or power effects.

## Offline replay

From the repository root with Python and NumPy installed, run

```sh
python3 -I -B tests/release_measure/replay_short_grid.py
python3 -I -B tests/release_measure/replay_short_grid.py --phase first
python3 -I -B tests/release_measure/replay_short_grid.py --json
python3 -I -B tests/release_measure/test_replay_short_grid.py
```

The default table includes every warm cell. The other phases are
`compile`, `first` and `close`. JSON includes all phases and all six paired
ratios per comparison. If the original directories are available, add
`--against DIR` where `DIR` contains `geometry-1/cuda`, `geometry-1/rocm`
and the three later ROCm directories.

Each receipt stores common metadata and one ordered `proofs` map.
Every worker's `ns` rows follow that map's order. Each row contains
compile, first, seven warm and close durations in integer nanoseconds.
A proof holds the SHA-256 hashes of the feature matrix, target, native
score bytes and report metadata. Metadata includes ordered candidate IDs
and combinations, diagnostics, ranking, decisions and warnings. The
historical driver checked these across repeated analyses and all arms
of each trial. Only hashes are retained for the score arrays and report
metadata. Replay regenerates the inputs and verifies the retained proofs.
It cannot independently establish score accuracy. Cross-device equality
was outside this test. In geometry-1 the two devices had identical input
hashes in all 30 cells, different score hashes in 11 cells and different
metadata hashes for FP32 `wide`.

The [replayer](../../../tests/release_measure/replay_short_grid.py) loads
a fresh instance of the driver per trial and restores its historical
payload and shape tables. All four driver revisions share the same input
generator and comparison function. Replay reconstructs each original
worker line in field order using Python's default JSON separators with
one trailing LF. It verifies each worker's SHA-256, runs the driver's
comparison and checks the reconstructed summary against
`comparison_sha256`. A separate pin covers the concatenation of the 18
worker lines in time order and the final summary line. This protects
samples that do not affect a median. The checks require no GPU, installed
GAFIME package or private build directories.
