# Core maxT with the observed target order

This Linux CPU study compares two installed builds on the same inputs.
Both builds can already reuse an order within a permutation. We measured
whether applying the shuffle to existing target ranks and adaptive mutual
information (MI) labels saves additional time.

| Arm | Measured source | Work on a complete draw |
|---|---|---|
| L | `aa190d82a008d10e759c6d3b0547499a538bd29b` | Order the shuffled values as needed |
| S | `7aefcaf6a542f91e4af70d57d78babfb58d8fc63` | Copy compatible vectors and apply the target swaps, with L as fallback |

Both use the [same slot policy](../v1.1-draw-limits/README.md). L's
extension hash matches that study's L, but its source, tree and wheel
identities differ. The [receipt](receipt.json) gives both sets of build
identifiers for this study. Later test instrumentation is outside
the measured binaries.

## Observations

On the ten planted-signal cases with 25 draws, S had lower warm
medians in all ten and won 37 of 40 process pairs. At 131,079 rows
the median fell from 340.8 to 305.3 ms. Eager analysis there rose from
337.4 to 347.5 ms. The screened **top** case also lost ground on the
first analysis after replacement.

Across all 30 workloads S had seven higher warm medians. Mixed joint
in **control** rose from 5.61 to 6.98 ms, with losses in rounds two
and four. Tied FP64 MI rose from 1.04 to 1.18 ms. Rank alone lost all
four pairs in both FP32 and FP64. Substantial movement even with draws
disabled suggests caution in attributing differences to the swap path.
All measurements are included. Of the 22 workloads requesting adaptive MI
with permutations, S won 75 of 88 warm pairs. In the six cold controls
S won 8 of 24. With permutations disabled S won 4 of 8.

The [runner](../../../tests/release_measure/time_draw_axes.py) measured
eager analysis, compilation, the first compiled call, three warm calls,
target replacement and the next analysis. It discarded one warmup and
checked reports outside these clocks. Each worker contributes
its median warm time. The table shows the median over four workers per arm
in milliseconds. Ratios divide unrounded L by S medians. Above one favors S.
A win means a lower S process median in the same round. The After column
covers analysis alone. Signal shapes omit the `signal-` prefix below.

| Group | Precision, shape, metrics | L warm | S warm | Warm L/S | S wins | Eager L/S | First L/S | After L/S |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| big | mixed fixed default | 340.8394 | 305.2927 | 1.116 | 4/4 | 0.971 | 1.079 | 1.162 |
| off | mixed screen default | 1.1048 | 1.1495 | 0.961 | 1/4 | 1.062 | 1.008 | 0.878 |
| off | mixed fixed default | 1.2992 | 1.1201 | 1.160 | 3/4 | 0.851 | 1.317 | 1.086 |
| top | mixed screen default | 64.2418 | 60.1500 | 1.068 | 4/4 | 1.097 | 1.072 | 0.983 |
| picked | mixed fixed default | 180.9832 | 165.0453 | 1.097 | 4/4 | 1.139 | 1.064 | 1.197 |
| miss | mixed screen default | 2.9898 | 2.7051 | 1.105 | 4/4 | 0.857 | 1.033 | 1.083 |
| miss | mixed fixed default | 1.6033 | 1.1584 | 1.384 | 3/4 | 1.386 | 1.445 | 1.325 |
| miss | mixed masked default | 2.6870 | 2.3908 | 1.124 | 4/4 | 1.033 | 1.062 | 1.077 |
| control | fp32 fixed mi | 5.4025 | 4.6546 | 1.161 | 4/4 | 1.042 | 1.126 | 1.121 |
| control | fp32 fixed joint | 5.7528 | 5.1350 | 1.120 | 4/4 | 1.105 | 1.111 | 1.107 |
| control | fp32 fixed rank | 5.0785 | 5.1202 | 0.992 | 0/4 | 0.939 | 0.913 | 0.989 |
| control | fp32 fixed fixed-joint | 5.7196 | 5.6120 | 1.019 | 2/4 | 1.021 | 1.041 | 0.997 |
| control | mixed fixed mi | 5.3994 | 4.8691 | 1.109 | 3/4 | 0.888 | 1.121 | 1.184 |
| control | mixed fixed joint | 5.6101 | 6.9801 | 0.804 | 2/4 | 1.024 | 0.890 | 0.809 |
| control | mixed fixed rank | 5.3837 | 5.6103 | 0.960 | 2/4 | 0.813 | 1.033 | 0.741 |
| control | mixed fixed fixed-joint | 5.8261 | 6.1823 | 0.942 | 1/4 | 0.771 | 0.985 | 1.002 |
| control | fp64 fixed mi | 5.4585 | 4.8816 | 1.118 | 4/4 | 1.162 | 1.161 | 1.095 |
| control | fp64 fixed joint | 5.8218 | 5.3286 | 1.093 | 3/4 | 1.220 | 1.076 | 1.117 |
| control | fp64 fixed rank | 5.2650 | 5.7805 | 0.911 | 0/4 | 0.741 | 0.945 | 0.949 |
| control | fp64 fixed fixed-joint | 6.2741 | 6.1165 | 1.026 | 3/4 | 1.182 | 0.900 | 1.020 |
| replace | fp32 fixed default | 9.1123 | 7.6110 | 1.197 | 3/4 | 1.157 | 1.143 | 1.264 |
| replace | mixed fixed default | 7.7860 | 6.6360 | 1.173 | 4/4 | 1.052 | 1.143 | 1.081 |
| replace | fp64 fixed default | 7.5735 | 6.7602 | 1.120 | 4/4 | 1.006 | 1.100 | 1.161 |
| partial | mixed masked default | 278.1026 | 264.3541 | 1.052 | 3/4 | 1.006 | 1.004 | 1.044 |
| tied | fp32 ties joint | 1.0513 | 1.0485 | 1.003 | 2/4 | 0.904 | 0.870 | 1.047 |
| tied | fp32 ties mi | 1.0120 | 0.9913 | 1.021 | 4/4 | 0.735 | 0.965 | 1.046 |
| tied | mixed ties joint | 1.1258 | 1.0822 | 1.040 | 4/4 | 1.048 | 1.024 | 1.022 |
| tied | mixed ties mi | 1.0554 | 1.0240 | 1.031 | 4/4 | 1.149 | 1.133 | 1.018 |
| tied | fp64 ties joint | 1.1188 | 1.1069 | 1.011 | 3/4 | 0.993 | 1.002 | 1.004 |
| tied | fp64 ties mi | 1.0364 | 1.1803 | 0.878 | 1/4 | 0.705 | 0.688 | 0.925 |

For replacement alone, S had a lower median in 11 of 30 workloads and won
45 of 120 pairs. For **partial**, update time rose from 9.29 to 10.79 ms.
In **replace** the separate warm resident call including acquisition gave
L/S ratios of 1.134, 1.140 and 1.078 for FP32, mixed and FP64 respectively.
The first analysis after in-place mutation gave 1.130, 1.117 and 0.948.
FP64 increased from 7.96 to 8.39 ms. Individual samples were variable.
For example, the fourth S worker's compiled FP32 times in **replace**
were 16.50, 7.73 and 6.91 ms.

## Controls and limits

The [draw scorer](../../../crates/gafime-cpu/src/kernels/precision/draw.rs)
copies the requested vectors from the exact finite resident target when
the precision and requested vectors match. Adaptive MI also requires the same
template. The same Fisher–Yates swaps carry tied midranks and labels along
with their values. A shorter paired population needs local scoring.
A missing or incompatible order takes the existing ordering path.
The installed counters report metric cache hits, builds and candidate table
hits. Neither a replay hit nor a denied lease is directly observed.

* **picked** and **big** use 74,566 and 131,079 rows. **partial** has
  74,566 with NaNs in features 1, 3 and 5 at strides 17, 31 and 43 from
  offsets 0, 1 and 3. The historical `eligible` flag is false in all three.
  It asks if a whole window fits. Both arms can retain 24, 14 and 24
  simultaneous orders respectively under 16 MiB at nine bytes per row.
  This bound excludes resident and temporary storage.
* **top** and **off** use 16,391 rows. **off** disables permutations.
  **miss** covers all three signal shapes at 1,025 rows. **replace**
  uses 4,099 rows and also measures a separate engine with repeated
  resident acquisition and in-place target mutation.
* **control** uses 8,193 rows and seven draws. MI alone and joint with
  Spearman use adaptive bins. Rank alone and fixed-joint with fixed-width
  MI provide cold controls. Each case has a fresh engine. Standalone
  Spearman reads available ranks without populating an empty cache.
* **tied** uses 513 rows, integer-valued features and targets, and both
  signs of zero in the target. Its 33 draws cross the 32-draw window.
  The two metric schedules request adaptive MI with or without Spearman.

The fixture seed is 201. All cases use six features. Fixed scores six
unaries. Screened cases also score six pairs after selecting four features
anew for each target. Signal cases use `-x[:, 0] + x[:, 2] / 8`, the ordered
Pearson, Spearman, adaptive MI and R² schedule, and seed 7. They use 25 draws
except for **off**. Other cases use seed 201 for draws. Bootstrap is disabled
everywhere with one repeat. Therefore the timing excludes stability work.

## Result integrity

All eight records per workload agree on the two input digests, counters
and original numerical checks. The score table, ordered report and warning
digests match across arms and rounds for both original and reversed targets.
Reports cover IDs, diagnostics, significance, decision and effective precision.
The runner compared altered results with uncached analysis and checked
restoration. Resident mutation also matched the altered output. A separate
handle with significance disabled replayed the original target shuffles
with Python-generated indices, including re-screening. The runner counted
maxima greater than or equal to the observed strength, using absolute values
for Pearson and Spearman. It checked each typed add-one p-value against
the installed report.
With permutations the planted anchor had zero exceedances in all four
metrics and passed at 0.05. The off controls had no permutation p-values.

The 240 case records cover 4,256 shuffled analyses and 4,416 candidate-metric
p-value checks. These include repeated inputs. The archive preserves the
counts, maxima hashes and signal decisions. The reference shares the installed
metric implementations. Changed targets had equality checks against fresh
analysis without a separate shuffle oracle. This study does not establish
device or release performance.

## Recording and replay

The 72 processes ran under a shared workstation lock on December 28, 2026.
Groups shuffled in place with seed 72918. Within each group the four rounds
used LS, SL, SL, LS. Even rounds also reversed the case list. Cases in a
group shared a process. The [workers](workers.csv) retain UTC boundaries,
process IDs, return codes, initial load, minimum sampled available GiB,
guard duration and GNU time values. Process totals include startup and
verification. RSS is a process high-water mark in KiB. The summary compares
RSS only in single-case workers.

Two pairs had long gaps. In round two **partial** had 141.47 s between
S and L. In round four **big** had 315.59 s between L and S. All other
within-pair gaps were below 0.28 s. Omitting only the delayed pair in
each of these groups gives warm L/S ratios of 1.023 and 1.088 respectively.
The table retains all rounds. The summary gives this sensitivity for each
omitted round under `warm_ns.omit_round`.

Starting one-minute load ranged from 1.65 to 2.51. Minimum sampled available
memory was 9.888 GiB. Median pre-oracle RSS in **big** was 110,886 KiB for
L and 110,994 for S. In **partial** the values were 93,694 and 95,220 KiB.
These marks include earlier work in the interpreter. Four paired rounds
on a shared host give limited evidence about small changes or memory cost.

[Cases](cases.jsonl) hold 24 invariant records. Six identical records from
the [slot study](../v1.1-draw-limits/cases.jsonl) supply picked, partial,
big and miss. All [clock samples](samples.csv) here are new. The standard
library [replay](replay.py) verifies the pinned files and reuses the
[installed result checks](../../../tests/release_measure/compare_draw_axes.py).
It reconstructs the exact JSONL and GNU time bytes, checks individual
worker JSONL hashes and both chronological concatenations, and computes
every clock's medians, paired ratios and wins. Combined JSONL SHA-256
is `dff0c1ecd5882a390133f61320b5b3d9ad126b44eab1be7a44b5c24fd1c88374`.
Only selected supervisor fields are archived.
The [tests](../../../tests/release_measure/test_draw_swaps.py) also reproduce
the launch plan hash and verify each timing row above.

```bash
d=docs/evidence/v1.1-draw-swaps
python3 -I "$d/replay.py"
python3 -I "$d/replay.py" --summary
python3 -I "$d/replay.py" --schedule
python3 -I "$d/replay.py" --restore new-directory
python3 -I "$d/replay.py" --check-raw new-directory
python3 -m pytest -q tests/release_measure/test_draw_swaps.py
```

Use `--check-raw` with an original capture to compare every worker byte.
For a new measurement use the
[same isolated wheel procedure](../v1.1-draw-limits/README.md#replay-and-reproduce)
with the measured sources above. The scripts are from
`5ed7b95ca41174b0245eacfb81ebe62f91e42131`. Use LF checkouts.
The historical wrapper verified tree and wheel identities. The runner
verified installed Python files and the native extension against the wheel.
Use separate environments and run outside the checkout in `--schedule` order.
For example, replace-2S used the S interpreter, absolute runner and wheel paths,
and the following environment.

```bash
unset GAFIME_V1_BOUNDARY_MODULE
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1 \
  nice -n 12 taskset -c 2,3 /usr/bin/time -o 2S.time -f '%e %U %S %M %c %w' \
  "$wheel_python" -I -B "$runner" 7aefcaf6a542f91e4af70d57d78babfb58d8fc63 \
  "$wheel" --reverse --precision fp32 mixed fp64 --rows 4099 --shape signal-fixed \
  --metrics default --draws 25 --bootstrap 1 --repeats 3 --resident > 2S.jsonl
```
