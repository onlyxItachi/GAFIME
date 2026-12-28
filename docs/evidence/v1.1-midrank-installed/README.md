# Known midrank means in installed Core analysis

PH had shorter warm compiled calls in **20 of 24** mixed and FP64 pairs.
It won **12 of 24** eager pairs and **7 of 24** target updates. The clearest
warm result came from 12 tied columns at 65,537 rows, where the median
fell from **11.923 to 10.717 ms**. Two-worker mixed at 4,096 rows went
the other way. These are four pairs per workload on a shared Linux host.

| Arm | Installed source | Core rank policy |
|---|---|---|
| P | `902d7aae39db61e7bac5b13df8a4f98618dc6206` | One shuffled order reserved per worker, optional source ranks, two-pass reduction |
| PH | `51529db7509b4986687c4bc6e70589b04a15a4b4` | Same reservation, known binary64 midrank mean through 300,079 paired rows |

The [leaf study](../v1.1-midrank-leaf/README.md) timed prepared vectors.
The [earlier F versus H trial](../v1.1-draw-layout/README.md) gave H
23/44 warm wins on a different reserve policy. Here both arms have P's
order policy. These are distinct development builds, with other source
differences including accelerator changes. Timing alone cannot establish
which SIMD or cache path ran. The [cutoff witness](../v1.1-rank-cutoff/README.md)
separately checks missing pairs and decisions at the boundary.

## Analysis clocks

Each warm observation is the median of three public `handle.analyze()`
calls after first use and one additional warm-up. Times are medians of
four such observations per arm. Ratios throughout are medians of four
**within-pair P/PH** ratios. Values above one favor PH. A win requires
a strictly shorter call. Each workload uses six unary features and two
Rayon workers unless indicated. All include Spearman and 25 permutations.

| Case | Rows | Workload | P ms | PH ms | Paired | PH wins |
|---|---:|---|---:|---:|---:|---:|
| short | 4,096 | Mixed | 1.179 | 1.245 | 0.9695 | 2/4 |
| short1 | 4,096 | Mixed, one worker | 1.836 | 1.745 | 1.0420 | 3/4 |
| float | 65,537 | FP64 | 24.332 | 23.259 | 1.0208 | 3/4 |
| joint | 65,537 | Mixed + adaptive MI | 23.901 | 22.914 | 1.0416 | 4/4 |
| ties12 | 65,537 | Mixed, 12 tied columns | 11.923 | 10.717 | 1.1305 | 4/4 |
| ordered | 186,407 | Mixed | 71.753 | 69.452 | 1.0313 | 4/4 |
| lane32 | 4,096 | FP32 control | 1.140 | 1.198 | 0.9547 | 2/4 |

FP32 does not use the binary64 shortcut. Its warm ratios ranged from
0.6635 to 1.2845 and PH lost all four eager comparisons. FP64 round two
took 27.222 vs 37.110 ms. In ties12, round four took 20.510 vs 12.379 ms,
while the other three ratios ranged from 1.0904 to 1.1413. All rounds
remain in the results. Four pairs cannot separate small effects from
workstation variability.

| Paired P/PH | Eager | Compile | First compiled | Update only | Analyze after update |
|---|---:|---:|---:|---:|---:|
| short | 1.0097 | 0.8211 | 1.1000 | 0.8204 | 1.0218 |
| short1 | 1.1224 | 0.7599 | 1.0411 | 0.8810 | 0.9953 |
| float | 0.9869 | 0.8820 | 1.0194 | 0.8775 | 1.0239 |
| joint | 1.0457 | 1.0372 | 1.0454 | 0.9477 | 1.0134 |
| ties12 | 1.0527 | 1.2184 | 1.1292 | 0.9394 | 1.0795 |
| ordered | 1.0087 | 0.9540 | 1.0100 | 0.8113 | 1.0236 |
| lane32 | 0.9095 | 1.3653 | 1.2144 | 1.2215 | 0.9233 |

Excluding FP32, PH won 8/24 compilations, 19/24 first compiled calls and
17/24 analyses immediately after replacement. For ordered, the median
update rose from 257 to 382 µs. Process peaks across the whole study
reached 128,988 KiB for P and 129,032 KiB for PH, including Python and
independent checks. Process wall time also includes checks.

## Scope and replay

On 2026-12-28 UTC each pair ran under one workstation guard in separate
installed CPython 3.15.3 processes on CPUs 2 and 3. PH went first in
rounds one and four. Workload order varied by round. Gaps between
measurement functions within pairs were 0.196–0.266 s. No frequency lock
or exclusive host was assumed. The wheels carry the development metadata
version 1.0.0. Source, tree, wheel and extension hashes distinguish them
from the published release.

The [driver](../../../tests/release_measure/time_draw_axes.py) and
[clock helper](../../../tests/release_measure/time_core_statistics.py)
use seed 201, one repeat without stability and an analysis cache of one.
Ordered uses the ordinary continuous random fixture. Ties12 draws integer
features in [−3, 3] and targets in [−5, 5] with both signs of zero.
Workers compared eager, compiled and restored reports, checked reversed
targets against eager reanalysis, and independently replayed permutations
with significance disabled. The 432 candidate-metric checks cover the
original targets across all workers. They test agreement with same-engine
maxima, without proving exact real arithmetic.

From the repository root with Python 3.11+ and the standard library, run

```sh
python3 -IB docs/evidence/v1.1-midrank-installed/replay.py
python3 -IB tests/release_measure/test_midrank_installed.py
```

Add `--inputs` to replay to regenerate input hashes with NumPy 2.5.5.
The output gives P and PH medians, paired ratio and PH wins per clock,
plus individual warm ratios, ratios by first arm and gaps in seconds.
The archive holds the plan, inert launch and worker code, selected build
and guard fields, all timings, report hashes, maxima hashes and counts.
Original worker and timer digests were checked against guard output at
capture. The public workers replace host identity and process IDs with
digests. Replay verifies these projections and timer bytes, then checks
all eight workers per case for identical results and oracle records. The
original worker hashes remain references to private originals. Only
hash-pinned checkout helpers run during replay.
