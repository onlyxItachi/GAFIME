# HIP maxT draw policies on gfx1150

**C is the integration candidate.** It removes single-use graph captures while
preserving A's ability to share target ranks within each draw. It won 82 of
84 warm graph-requested comparisons with A. B also avoids recapture and
wins on short multicolumn Spearman calls, but loses every corresponding
2048- and 4096-row warm comparison with both A and C.

| Arm | Measured ROCm DSO source | Copied protocol used for each draw |
| --- | --- | --- |
| A | `aabd148232b8aee71cdeff552d047a0d118a291b` | Clear permutations. Honor graph request. |
| B | `66a87b9bca89317a62e850b7c36544ec7cadda96` | Keep permutations. This excludes both graph and shared ranks. |
| C | `922bff9c8ee3fc5fdd1384331367cf0bee96c56b` | Clear permutations and graph bit. Allow shared ranks. |

In the [launcher](../../../src/rocm/launcher.hip), `precision_permutation_pvalues_host`
installs each target and restores the original at the end. Every installation
invalidates the graph, descriptor state and target ranks. A graph can run
only once before the next update. A and C can build fresh ranks, synchronize
and share them across eligible unary candidates. Eligibility requires
Spearman, finite features and target, 128–4096 rows, at least two unary
candidates across chunks and available rank storage. Without that optional
storage the scorer ranks directly. Both [kernels](../../../src/rocm/kernels.hip)
use the same average-tie ranks on this complete population. Half-integer
ranks are exact throughout this window.

B and C also recheck rank eligibility at launch for legacy ABI 1.0. The
fixture captures a single column **before** warming two columns. After
warmup, A's eager single uses cached ranks while replaying the earlier
capture uses direct ranks. B and C use direct ranks for both singles. Only
the copied draw protocol differs between B and C in `src/rocm` and
`src/common`. Those directories at `8e4e1209` match C. The measurements
belong to the three DSOs above.

## Matched timings

Each entry is a median across six processes in µs for one synchronous
mixed ABI 1.1 call with three draws. Warm entries use the median of four
later calls per request per process. Ratios are medians of the six
within-triplet ratios, computed before rounding. Values above one favor
the denominator. E and G mean eager and graph *requested*.

| Metric | Rows × columns | Request | A | B | C | A/C | B/C |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spearman | 128 × 2 | G | 436.51 | 74.49 | 107.71 | 4.0182 | 0.7002 |
| Spearman | 512 × 8 | E | 435.70 | 389.04 | 444.67 | 0.9798 | 0.8782 |
| Spearman | 512 × 8 | G | 750.26 | 390.16 | 440.35 | 1.6968 | 0.8901 |
| Spearman | 2048 × 8 | G | 3810.22 | 4715.81 | 3591.70 | 1.0633 | 1.3136 |
| Spearman | 4096 × 1 | G | 21353.09 | 21132.55 | 21177.41 | 1.0084 | 0.9984 |
| Spearman | 4096 × 8 | G | 13706.06 | 21015.21 | 13220.88 | 1.0305 | 1.5852 |
| Pearson | 512 × 2 | E | 52.89 | 45.86 | 46.19 | 1.1415 | 0.9918 |
| Pearson | 512 × 2 | G | 398.05 | 46.61 | 46.07 | 8.6730 | 1.0129 |

- C beat A on all 14 warm G median ratios. Both individual losses were
  Spearman 4096 × 1. First G calls favored C in 84/84 comparisons, including
  128 × 2 Spearman at 2430.47 µs for A and 110.36 µs for C.
- Warm E favored C over A in 46/84 pairs and 9/14 median ratios. C lost all
  six at 512 × 8. A and C have the same eager draw policy. E and G share a
  handle, so carryover and noise limit inference even for the Pearson control.
- With 2 or 8 Spearman columns, C beat B in 0/48 warm pairs at 128 and
  512 rows (B/C 0.7002–0.8901) and 48/48 at 2048 and 4096 (1.3092–1.5977).
  This sample does not establish a crossover threshold.

The [worker](../../../tests/gpu/experiments/rocm_replay_pace.cpp) ran in
18 fresh processes ordered ABC BCA CAB CBA ACB BAC. Each ran all 12
Spearman shapes (four row counts × widths 1, 2, 8) and Pearson 512 × 2
and 4096 × 8. Triplets rotated the shapes by 0, 5 and 10, then reversed
each list and swapped the initial request. Each shape used a fresh matrix
and `EGEGGEGEEG` or `GEGEEGEGGE`. First means first per request following
an eager observation that can prime the cache. The 2520 clocks cover
`gafime_gpu_permutation_pvalues_v2`, including host buffers, updates, scoring,
maxT and restoration. Startup, allocation and upload of the matrix,
observation checks and printing are outside.

Float inputs and double accumulation and outputs use balanced four-level
axes X and Z with target −X. Wider shapes include Z last and blockwise
cyclic shifts of Z between them. The three offset bijections give a target
independent of every column, −X and −Z. With observed scores [−1, 0, …],
inclusive absolute maxima and plus-one correction give 0.5 for X alone,
0.75 for X in wider families and 1 elsewhere. The worker poisoned and
checked every p-value each call, checked row metadata and required bitwise
restoration of observed scores. Each record retains the observations and
last p-vector per shape. Individual null scores were not logged.

## Separate activation control

The [probe](../../../tests/gpu/experiments/rocm_replay_dispatch.md) ran 23
cases per DSO including ordinary graph capture and replay, metric changes,
replacement and recovery. Its mixed 512 × 2 draw cases used Pearson, R²,
MI, Spearman, MI, Spearman. Two three-draw schedules gave 0.75 and 1
in every slot. A bad offset in draw two left all outputs at −99 after
one valid draw. The original scores returned after each schedule.

| Draw sections only | Rank builds | Cached / direct Spearman submissions | Graph instantiations / launches |
| --- | ---: | ---: | ---: |
| A | 7 | 14 / 0 | 4 / 4 |
| B | 0 | 0 / 14 | 0 / 0 |
| C | 7 | 14 / 0 | 0 / 0 |

GDB tracked host calls and submission stubs in separate runs. The timed
workers record requests only. All three standalone transcripts and breakpoint
files were byte-identical and are stored once. Each trace preserves every
line from DEVICE through DONE and the normal exit status. The omitted GDB
prologue contained loader diagnostics including libncursesw version warnings,
paths and addresses. The exit line omits the process identifier.

## Reproduction and limits

```bash
python3 -IB docs/evidence/v1.1-hip-permutations/replay.py
python3 -IB docs/evidence/v1.1-hip-permutations/replay.py --first
```

Python 3.11+ replays the six original JSON files, reproduces [the original
report](summary.txt) byte-for-byte, adds B/C from matched clocks and rejects
all six wrong-policy trace assignments. [The manifest](manifest.json)
pins trees, source and binary hashes, guard windows and original file hashes.
Private path lists are represented by role and SHA-256. Optional
`--against RUN_DIR` checks retained originals including the adjacent local
ops scripts and trace projections. The default requires only this checkout.

[Timing commands](../../../tests/gpu/experiments/rocm_replay_pace.md) and C's
probe used `73b6f60e41b445697536c573d7bd1453473d58cb`. A and B used probe
revision `c45d36993bbdb910f20f7b6af9bcf0748620870a` with identical C++.
Linux builds used CMake 4.5.1, Ninja Release, AMD clang 24.0.0git,
`-DCMAKE_HIP_ARCHITECTURES=gfx1150 -DGAFIME_ROCM_BUILD_TESTS=ON` in
`src/rocm`, target `gafime_rocm_v1`, and g++ 15.2 for the probes.
The byte-identical timing workers checked the resolved DSO owner.
Runs used CPUs 2,3, `HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0`, device 0,
wave32 and reported driver/runtime 71726434. Guarded timing batches ran
05:33:16–05:33:40 UTC on 2026-12-28 with AMD busy samples of 0–23% at
start. Continuous isolation was unverified. This result covers one device
and finite offset fixtures. Seeded shuffle, missing values, installed Python
costs and other precision profiles remain outside the timing claim.
