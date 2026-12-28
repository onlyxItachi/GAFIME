# Core maxT with retained unary columns

This historical Linux CPU comparison tests whether caching the order of
a complete input feature across multiple shuffled targets helps the
installed public analysis. S already reuses compatible target orders.
X adds bounded feature orders for original unary columns in Core maxT.
These results apply to the measured commits. They do not time the checkout
containing this record.

| Arm | Measured source | Work per analysis |
|---|---|---|
| S | `7aefcaf6a542f91e4af70d57d78babfb58d8fc63` | [Replay the target swaps](../v1.1-draw-swaps/README.md) |
| X | `ec23252c4e2c38845075dd9abfd6692d15dbe162` | Also reuse compatible feature ranks or adaptive MI labels |

## Admission and negative controls

At X, `crates/gafime-cpu/src/kernels/precision/draw.rs` defines the
storage rule. The draw code and scorer in `kernels/precision.rs` require the
full paired population, correct profile, matching matrix and original
column slice. In `significance.rs` only a resident Core target of the
same generation can furnish the column table. It lasts through maxT and
is released before bootstrap. A constant population can bypass ordering.
Interactions and masked columns take the existing fallback. These are
source bounds. The driver records no sort, slot or hit counts for X.
Its three counters concern continuous metric cache hits, metric cache
builds and candidate table cache hits.

With R rows, one order costs R times the sum of the following widths.

* Spearman ranks use four bytes in FP32 and eight in mixed or FP64.
* Adaptive MI labels use one byte. Fixed-width MI contributes zero.

Reserve one order per draw up to a 32-draw window under 16 MiB. The
historical `eligible` flag requires positive order bytes, a whole window
fitting and a finite target. Even when it is true, X needs multiple
draws and spare room for the table and a column. If the window does
not fit, target slots can be leased individually. No extra columns
are then retained. At 74,565 rows and 25 mixed default draws the window
fits without space for a column, and at 74,566 only 24 target slots fit.
At 65,537 rows, three columns fit for that same schedule. For 32 mixed joint draws the **gap** series
straddles the six-to-five and one-to-zero column boundaries.

The [layout probe](layout.txt) recorded a 24-byte `UnaryOrders` owner and
an 80-byte `OnceLock<AdaptiveTarget>` on x86-64 Linux, rustc 1.100.1.
It used the X definitions of `AdaptiveAxis`, `AdaptiveTarget` and
`UnaryOrders` with an opaque sized stand-in for the matrix behind a
reference. These are toolchain-specific layout measurements. The log
retains the exact standalone source and its hash. Only its absolute
filename in the hash line was reduced to the basename. To repeat, save
the Rust lines from `#![allow(dead_code)]` through `fn main()` inclusive
as `unary-layout.rs` and use `rustc --edition=2021 -O unary-layout.rs`
with the recorded toolchain, then run the resulting executable.

For a whole window of at least two draws, subtract its order bytes and
24 from 16,777,216, floor at zero, then divide by one order plus 80
and round down. X caps this prefix at the number of columns and 4,096.
Masked holes do not move later indices forward. At 49,054 rows six
columns leave 244 bytes. One more row makes six exceed the limit by 98
bytes. At 56,488 rows one column leaves 176 bytes. One more row exceeds
that limit by 121 bytes. The calculation concerns order storage only.
It does not bound process RSS or guarantee successful allocation.

## Reading the clocks

Each table entry uses a separate process median per arm. Warm time is
the median over workers of each worker's median post-warm-up duration.
S/X divides the two arm medians. Paired takes the median of within-round
S/X ratios. A ratio above one favors X. Wins count strict warm wins.
Eager, first compiled analysis and first analysis after target replacement
show S/X ratios of arm medians. The summary includes all clocks,
per-round ratios and warm ratios with each round omitted. “Cols” counts
source-eligible complete columns in X's index prefix. Case labels give
precision, shape and metric schedule, omitting the signal prefix.

### Initial stage

The 96 workers cover 68 cases in four paired rounds. X had lower warm
medians in 54 of 68 cases and won 212 of 272 process pairs.

* With at least one eligible column, X led in 37 of 39 medians and
  141 of 156 pairs. Both median losses occurred at 128 rows with ties,
  in FP32 fixed-joint and FP64 adaptive MI alone.
* With no eligible column, X led in 17 of 29 medians and 71 of 116
  pairs. Mixed fixed-width MI alone in the grouped **components** suite
  had **0/4 wins and 4/4 losses** for X. Median warm time rose from
  1.8063 to 2.7911 ms, a ratio of arm medians of 0.647 and paired
  median of 0.670. No order is retained for this metric.
* In **mask**, warm time fell from 31.1425 to 19.7498 ms while eager
  analysis lost ground. In **some**, three columns fit and median
  process peak RSS rose from 91,188 to 96,096 KiB. Around the full
  target-window limit, X lost three of four warm pairs in each of
  **none** and **flex**. The missing-target controls had no eligible
  columns despite differences in measured time.

**signals** and **one** have 1,025 rows, **eager** 16,387 and **tiny**
128. **repeat** has 4,099, **mask** 8,193, and **components**, **off**
and **all** each 16,391. **some**, **none** and **flex** have 65,537,
74,565 and 74,566 rows respectively. The draw count is 25 except for
**off** (zero), **one** (one), **tiny** (seven) and **components** (15).

| Group | Case | Cols | S warm ms | X warm ms | S/X | Paired | Wins | Eager | First | After |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | mixed fixed default | 0 | 155.5327 | 160.0641 | 0.972 | 0.972 | 1/4 | 1.029 | 0.985 | 0.957 |
| mask | mixed masked default | 3 | 31.1425 | 19.7498 | 1.577 | 1.558 | 4/4 | 0.986 | 1.212 | 1.456 |
| tiny | fp32 fixed rank | 6 | 0.1077 | 0.0804 | 1.339 | 1.353 | 3/4 | 1.107 | 1.463 | 1.334 |
| tiny | fp32 fixed joint | 6 | 0.1054 | 0.0824 | 1.279 | 1.279 | 3/4 | 1.241 | 1.370 | 1.251 |
| tiny | fp32 fixed mi | 6 | 0.0935 | 0.0724 | 1.292 | 1.354 | 4/4 | 1.154 | 1.054 | 1.286 |
| tiny | fp32 fixed fixed-mi | 0 | 0.0601 | 0.0612 | 0.983 | 1.071 | 3/4 | 0.936 | 0.883 | 0.898 |
| tiny | fp32 fixed fixed-joint | 6 | 0.1090 | 0.0995 | 1.095 | 1.057 | 3/4 | 1.114 | 1.040 | 1.049 |
| tiny | fp32 ties rank | 6 | 0.1541 | 0.1401 | 1.100 | 1.064 | 3/4 | 0.979 | 0.974 | 1.008 |
| tiny | fp32 ties joint | 6 | 0.1631 | 0.1524 | 1.070 | 1.071 | 3/4 | 1.014 | 1.112 | 1.093 |
| tiny | fp32 ties mi | 6 | 0.1430 | 0.1266 | 1.130 | 1.120 | 3/4 | 1.101 | 0.991 | 0.980 |
| tiny | fp32 ties fixed-mi | 0 | 0.0964 | 0.0914 | 1.054 | 1.019 | 3/4 | 0.974 | 0.891 | 1.018 |
| tiny | fp32 ties fixed-joint | 6 | 0.1550 | 0.1602 | 0.967 | 0.989 | 2/4 | 0.988 | 0.967 | 1.010 |
| tiny | fp32 missing rank | 0 | 0.2089 | 0.2184 | 0.956 | 0.949 | 2/4 | 0.848 | 1.228 | 1.029 |
| tiny | fp32 missing joint | 0 | 0.2662 | 0.2608 | 1.021 | 0.967 | 1/4 | 1.000 | 0.995 | 0.913 |
| tiny | fp32 missing mi | 0 | 0.2356 | 0.1907 | 1.236 | 1.196 | 4/4 | 0.982 | 1.115 | 1.095 |
| tiny | fp32 missing fixed-mi | 0 | 0.1059 | 0.0994 | 1.066 | 1.087 | 3/4 | 0.970 | 1.024 | 1.019 |
| tiny | fp32 missing fixed-joint | 0 | 0.2538 | 0.2393 | 1.061 | 1.129 | 3/4 | 0.976 | 1.067 | 0.970 |
| tiny | mixed fixed rank | 6 | 0.0869 | 0.0675 | 1.288 | 1.348 | 4/4 | 1.132 | 1.295 | 1.206 |
| tiny | mixed fixed joint | 6 | 0.0912 | 0.0754 | 1.210 | 1.281 | 4/4 | 1.084 | 1.453 | 1.268 |
| tiny | mixed fixed mi | 6 | 0.0894 | 0.0703 | 1.271 | 1.279 | 4/4 | 1.122 | 1.188 | 1.240 |
| tiny | mixed fixed fixed-mi | 0 | 0.0579 | 0.0504 | 1.148 | 1.130 | 4/4 | 0.972 | 0.971 | 1.049 |
| tiny | mixed fixed fixed-joint | 6 | 0.0972 | 0.0843 | 1.153 | 1.182 | 3/4 | 1.117 | 1.243 | 1.267 |
| tiny | mixed ties rank | 6 | 0.1449 | 0.1162 | 1.247 | 1.249 | 4/4 | 1.124 | 1.229 | 1.059 |
| tiny | mixed ties joint | 6 | 0.1530 | 0.1359 | 1.126 | 1.126 | 3/4 | 1.070 | 1.026 | 1.023 |
| tiny | mixed ties mi | 6 | 0.1442 | 0.1342 | 1.075 | 1.088 | 4/4 | 1.054 | 1.067 | 1.081 |
| tiny | mixed ties fixed-mi | 0 | 0.1074 | 0.0978 | 1.098 | 1.083 | 4/4 | 0.933 | 1.033 | 1.072 |
| tiny | mixed ties fixed-joint | 6 | 0.1594 | 0.1408 | 1.132 | 1.155 | 4/4 | 1.002 | 1.047 | 1.079 |
| tiny | mixed missing rank | 0 | 0.2010 | 0.2030 | 0.990 | 1.025 | 3/4 | 1.004 | 1.062 | 1.104 |
| tiny | mixed missing joint | 0 | 0.2380 | 0.2221 | 1.072 | 1.072 | 3/4 | 1.034 | 1.019 | 1.052 |
| tiny | mixed missing mi | 0 | 0.2250 | 0.2108 | 1.067 | 1.108 | 3/4 | 1.008 | 1.065 | 1.049 |
| tiny | mixed missing fixed-mi | 0 | 0.0983 | 0.1075 | 0.914 | 0.909 | 1/4 | 0.962 | 1.041 | 0.914 |
| tiny | mixed missing fixed-joint | 0 | 0.2473 | 0.2391 | 1.034 | 1.041 | 3/4 | 0.992 | 0.955 | 1.021 |
| tiny | fp64 fixed rank | 6 | 0.0827 | 0.0644 | 1.285 | 1.234 | 4/4 | 1.099 | 1.073 | 1.164 |
| tiny | fp64 fixed joint | 6 | 0.0946 | 0.0763 | 1.239 | 1.251 | 4/4 | 1.166 | 0.932 | 1.286 |
| tiny | fp64 fixed mi | 6 | 0.0909 | 0.0682 | 1.333 | 1.392 | 4/4 | 1.145 | 1.226 | 1.297 |
| tiny | fp64 fixed fixed-mi | 0 | 0.0777 | 0.0621 | 1.251 | 1.213 | 3/4 | 1.086 | 1.145 | 1.068 |
| tiny | fp64 fixed fixed-joint | 6 | 0.1041 | 0.0942 | 1.105 | 1.093 | 4/4 | 1.039 | 1.053 | 1.110 |
| tiny | fp64 ties rank | 6 | 0.1271 | 0.1135 | 1.119 | 1.120 | 3/4 | 0.915 | 1.036 | 1.100 |
| tiny | fp64 ties joint | 6 | 0.1460 | 0.1334 | 1.094 | 1.096 | 4/4 | 1.077 | 1.048 | 1.101 |
| tiny | fp64 ties mi | 6 | 0.1434 | 0.1472 | 0.975 | 1.058 | 3/4 | 0.937 | 1.055 | 1.033 |
| tiny | fp64 ties fixed-mi | 0 | 0.1235 | 0.1198 | 1.030 | 1.091 | 2/4 | 1.104 | 0.982 | 0.985 |
| tiny | fp64 ties fixed-joint | 6 | 0.2164 | 0.1702 | 1.271 | 1.307 | 4/4 | 1.146 | 1.232 | 1.106 |
| tiny | fp64 missing rank | 0 | 0.1914 | 0.2130 | 0.898 | 0.890 | 0/4 | 0.893 | 0.956 | 0.987 |
| tiny | fp64 missing joint | 0 | 0.2236 | 0.2266 | 0.987 | 1.008 | 3/4 | 1.053 | 1.033 | 1.002 |
| tiny | fp64 missing mi | 0 | 0.2032 | 0.2033 | 1.000 | 0.982 | 2/4 | 1.023 | 0.981 | 1.073 |
| tiny | fp64 missing fixed-mi | 0 | 0.1142 | 0.1107 | 1.032 | 1.038 | 3/4 | 1.084 | 1.004 | 0.966 |
| tiny | fp64 missing fixed-joint | 0 | 0.2694 | 0.2587 | 1.042 | 1.058 | 3/4 | 1.084 | 1.072 | 1.005 |
| repeat | fp32 fixed default | 6 | 6.8824 | 1.7047 | 4.037 | 4.067 | 4/4 | 3.359 | 4.433 | 3.864 |
| repeat | mixed fixed default | 6 | 6.4635 | 1.9355 | 3.339 | 3.380 | 4/4 | 3.316 | 2.251 | 3.371 |
| repeat | fp64 fixed default | 6 | 7.2116 | 1.8430 | 3.913 | 3.908 | 4/4 | 2.946 | 3.746 | 4.694 |
| some | mixed fixed default | 3 | 134.3069 | 84.2696 | 1.594 | 1.604 | 4/4 | 1.301 | 1.595 | 1.599 |
| components | mixed fixed joint | 6 | 19.5410 | 5.5591 | 3.515 | 3.536 | 4/4 | 2.925 | 2.758 | 3.550 |
| components | mixed fixed rank | 6 | 20.3896 | 9.8794 | 2.064 | 2.097 | 4/4 | 1.848 | 2.277 | 1.867 |
| components | mixed fixed mi | 6 | 18.6975 | 5.4800 | 3.412 | 3.501 | 4/4 | 2.891 | 2.959 | 3.103 |
| components | mixed fixed fixed-joint | 6 | 21.0638 | 8.9736 | 2.347 | 2.333 | 4/4 | 2.180 | 2.255 | 2.327 |
| components | mixed fixed fixed-mi | 0 | 1.8063 | 2.7911 | 0.647 | 0.670 | 0/4 | 0.806 | 0.743 | 0.665 |
| components | mixed fixed pearson | 0 | 0.6938 | 0.6836 | 1.015 | 1.015 | 3/4 | 1.374 | 1.454 | 1.132 |
| off | mixed screen default | 0 | 1.1176 | 1.1349 | 0.985 | 1.002 | 2/4 | 0.958 | 1.003 | 0.924 |
| off | mixed fixed default | 0 | 1.0676 | 1.0523 | 1.014 | 1.006 | 4/4 | 0.963 | 0.945 | 1.002 |
| all | mixed screen default | 6 | 59.7600 | 49.3106 | 1.212 | 1.279 | 3/4 | 1.614 | 1.596 | 1.838 |
| flex | mixed fixed default | 0 | 155.2308 | 157.9904 | 0.983 | 0.983 | 1/4 | 0.963 | 1.002 | 1.009 |
| one | mixed fixed default | 0 | 0.2076 | 0.2211 | 0.939 | 0.990 | 2/4 | 0.823 | 1.033 | 0.930 |
| one | mixed screen default | 0 | 0.3756 | 0.3656 | 1.027 | 1.034 | 2/4 | 0.916 | 0.959 | 1.062 |
| eager | mixed default default | 6 | 140.9656 | 111.8583 | 1.260 | 1.260 | 4/4 | 1.212 | 1.284 | 1.402 |
| signals | mixed fixed default | 6 | 2.3256 | 0.9488 | 2.451 | 2.453 | 3/4 | 1.601 | 1.955 | 2.188 |
| signals | mixed screen default | 6 | 4.0252 | 3.0394 | 1.324 | 1.419 | 4/4 | 1.270 | 1.865 | 1.129 |
| signals | mixed default default | 6 | 7.1541 | 5.5319 | 1.293 | 1.294 | 4/4 | 1.358 | 1.388 | 1.360 |
| signals | mixed masked default | 3 | 3.5898 | 2.8632 | 1.254 | 1.233 | 3/4 | 1.141 | 1.050 | 1.168 |

### Follow-up controls

This second plan used 60 fresh workers in six paired rounds. The five
fixed-width MI controls use 15 draws and a fixed family. **fixedonly**
repeats the same 16,391-row numerical case as the grouped **components**
control in its own process, with seven warm samples. Warm medians were
1.7686 and 1.7769 ms, with 3/6 wins and 3/6 losses for X. Its paired
median rounds to 1.000 (0.99958 before rounding to three decimals).
The individual ratios range from 0.546 to 1.149. The group and sampling
differences preclude pooling the two results. The isolated **narrow**
case at 2,049 rows also lost time. The **f64b** group at 65,537 rows
contains three profiles per worker and a degenerate numerical control.

**par** (24,581 rows) and **high** (131,079 rows) use 25 draws. Only
**par** has room for column orders. In **high**, warm medians favor X
while eager, first compiled and after-replacement medians favor S.
Round six had 790.278 s between high-6X and high-6S. All 32 boundary
workers ran between them. Omitting this pair moves the warm ratio of
medians from 1.058 to 1.018. All other within-pair gaps were below 0.311 s.

| Group | Case | Cols | S warm ms | X warm ms | S/X | Paired | Wins | Eager | First | After |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixedonly | mixed fixed fixed-mi | 0 | 1.7686 | 1.7769 | 0.995 | 1.000 | 3/6 | 1.017 | 1.014 | 0.915 |
| par | mixed fixed default | 6 | 35.7492 | 9.2803 | 3.852 | 3.575 | 6/6 | 2.838 | 2.903 | 4.398 |
| high | mixed fixed default | 0 | 308.5788 | 291.6870 | 1.058 | 1.041 | 5/6 | 0.920 | 0.961 | 0.939 |
| f64b | fp32 fixed fixed-mi | 0 | 6.2445 | 6.3445 | 0.984 | 0.983 | 2/6 | 1.005 | 0.979 | 0.967 |
| f64b | mixed fixed fixed-mi | 0 | 6.6660 | 6.6085 | 1.009 | 1.013 | 5/6 | 1.052 | 1.012 | 1.012 |
| f64b | fp64 fixed fixed-mi | 0 | 11.9995 | 12.1414 | 0.988 | 0.968 | 1/6 | 0.987 | 0.945 | 0.998 |
| narrow | mixed fixed fixed-mi | 0 | 0.3776 | 0.4113 | 0.918 | 0.939 | 2/6 | 1.024 | 0.954 | 0.948 |

### Boundary controls

The third plan used four paired rounds per mixed joint case, with 32
draws and a fixed family. Group suffixes give row counts. At the six-
to five-column boundary, X rose from 23.7564 to 41.0378 ms, with S near
128 ms. At the one-to-zero boundary X rose from 122.5322 to 144.4597 ms.
At zero columns X won 2/4 pairs. Omitting individual rounds gives ratios
of arm medians from 0.991 to 1.075 there. These are different input sizes
and independent pairs. This pattern is consistent with less reuse but
does not isolate a causal cost per column.

| Group | Case | Cols | S warm ms | X warm ms | S/X | Paired | Wins | Eager | First | After |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gap56488 | mixed fixed joint | 1 | 136.8851 | 122.5322 | 1.117 | 1.119 | 3/4 | 1.156 | 1.090 | 1.145 |
| gap49055 | mixed fixed joint | 5 | 127.2883 | 41.0378 | 3.102 | 3.121 | 4/4 | 2.900 | 3.116 | 2.943 |
| gap56489 | mixed fixed joint | 0 | 148.9910 | 144.4597 | 1.031 | 1.033 | 2/4 | 1.115 | 1.002 | 0.981 |
| gap49054 | mixed fixed joint | 6 | 129.2319 | 23.7564 | 5.440 | 5.495 | 4/4 | 4.539 | 4.722 | 4.665 |

## What was measured

The [driver](../../../tests/release_measure/time_draw_axes.py) and its
[timer](../../../tests/release_measure/time_core_statistics.py) are from
`5ed7b95ca41174b0245eacfb81ebe62f91e42131`. Both arms used standard
installed wheels, fresh interpreters per group, two Rayon threads on CPUs
2 and 3 and one analysis cache entry. Only **par** used four Rayon threads
on CPUs 2 through 5. No two-thread run of the same **par** shape was
scheduled, so that comparison measures the code change at four threads,
without establishing thread scaling.

The first clock is an eager public Core call after imports and fixture
setup. A separate compile follows. The first analysis of that handle,
one discarded warm-up, then three warm calls run on the same data. The
**fixedonly**, **narrow** and **f64b** follow-ups use seven warm calls.
The warm-up duration was never logged. Updating to the reversed target
and analyzing after that change have separate clocks. **repeat** and
**signals** also time a resident engine's first, warm and mutated-input
calls including acquisition and hashing. These are wall spans in ns from
`perf_counter_ns`. Output verification and the separate oracle lie outside
the individual calls. GNU time covers the whole interpreter including
startup and verification. Peak RSS is a cumulative process high-water
mark in KiB. Only single-case workers enter the RSS comparisons.

### Workloads

All cases use six input columns and fixture seed 201. A fixed family
scores the six unaries. Screened families add the six pairs of four
selected columns, or all fifteen pairs for the default shape. Selection
runs again for each shuffled target. A masked signal has missing inputs
in columns 1, 3, 5 every 17, 31, 43 rows starting at offsets 0, 1, 3.
Only columns 0, 2, 4 are complete. The planted target is
`-x[:, 0] + x[:, 2] / 8`. The **signals**, **eager**, **repeat**, **some**,
**none**, **flex**, **mask**, **all**, **off**, **one**, **par** and **high**
groups use this target, draw seed 7 and ordered Pearson, Spearman,
adaptive mutual information (MI) and R². Only **signals** and **eager**
request three bootstrap repeats. Other groups use one, disabling stability.

Other fixtures use draw seed 201. **tiny** crosses all three profiles with
a fixed family and screened ties or missing targets. Ties include integer
features and targets and both signs of zero. Missing targets have NaN
and infinity at strides 31 and 43, starting at rows 0 and 1. These cases
still score paired finite rows. The metric labels **rank**, **mi** and
**joint** mean Spearman, adaptive MI and both in that order. **fixed-mi**
and **fixed-joint** select fixed-width MI alone or alongside Spearman.
The “fixed” family describes candidate selection independently of binning.

### Numerical agreement

The driver checked finite typed snapshots and public reports. Recorded
input, score table, report and warning digests, counters and both target
results matched across arms and rounds. A separate uncached analysis
checked the changed target. Restoration matched the original. Resident mutation
also had to match the replacement. Signal controls additionally exercised
indexed access, metric IDs, detached snapshots, significance order and
the decision. One draw gave four anchor probabilities of 0.5 and no
detection. At 25 draws all four were the typed 1/26 and detection was
true. Zero draws produced no p-values and detection was true.

A separate handle with significance disabled scored each original target
shuffle. The runner checked inclusive exceedances against the family
maximum, using absolute Pearson and Spearman strengths, then checked
each add-one probability in the report precision. Bootstrap controls
rebuilt the paired resamples and checked population means and standard
deviations through separate unary calls. The oracle shares the installed
scoring kernels. The archive retains counts and sample or maxima hashes.
Reversed targets have fresh-result comparisons only.
The archive verifies consistency with these historical checks. It cannot
independently reproduce scores from hashes.

The 660 case records include 8,380 original-target shuffled analyses,
11,544 candidate-metric p-value checks and 6,912 bootstrap sample values
counting repeated inputs. Original and reversed score-table and report
hashes differ in 75 of 78 distinct cases. All three **f64b** profiles
have six typed +0 scores on both targets and all-zero null maxima, with
15/15 exceedances on each unary. The fixed-width estimator floors bias-
corrected MI at zero. These controls cannot detect reuse of stale target
results. The 16,391-row mixed fixed-width MI control also has all-zero
original null maxima, but one observed unary has zero exceedances and
the report changes on reversal.

## Audit and reproduction

[Receipt](receipt.json) pins source trees, wheel and extension hashes,
scripts, launch plans and chronological streams. The shared S build,
toolchain, wheel filename, field order and identical case proofs come
from the [target-order archive](../v1.1-draw-swaps/README.md). Eight of
78 invariant cases come from that study. All timing samples are new.
[Cases](cases.jsonl) contains 70 additional invariant proofs.
[Samples](samples.csv) retain every measured span, including resident
ones. [Workers](workers.csv) retain process identities, timestamps, GNU
time fields, guard snapshots and individual JSONL hashes. The 660 case
records comprise 2,220 warm compiled samples and 168 warm resident samples.
The workers reconstruct 1,183,636 JSONL bytes, 5,481 GNU time bytes and
174,904 original wrapper bytes. The 388 selected guard entries include
12 periodic samples. All sizes include the original LF endings.

The 188 processes ran on December 28, 2026 from 02:33:44 to 03:02:46 UTC.
Initial one-minute load ranged from 1.58 to 3.03. Minimum sampled
available memory was 9.683 GiB. Workers and their records are stored in
actual chronological order, with each plan checked separately.
The CPU guard serialized each job with the shared workstation lock and
used nice level 12. It checked memory, disk and memory pressure before
launch and sampled longer processes for resource and time limits. Nominal
disk GiB, memory GiB and timeout seconds were 0.053, 2.83, 129 for the
initial and gap stages, 0.073, 2.99, 123 for the isolated follow-up.
Initial and gap groups shuffled in place with seed 1682789. The follow-up
used 246643. Paired worker order was SX, XS, XS, SX, with SX, XS appended
for six rounds. Even rounds reversed the list of cases inside the worker.
The order is balanced overall and coupled to round number. Grouped
cases share a process, and neither preemption nor background load was
eliminated. These descriptive results do not qualify another build,
machine or device.

The standard-library [replay](replay.py) verifies all streams before
reporting results. The [tests](../../../tests/release_measure/test_draw_columns.py)
also reconstruct each plan's SHA-256 and check timing rows against the raw
samples. Run from a checkout with Python 3.11 or later.

```bash
d=docs/evidence/v1.1-draw-columns
python3 -I -B "$d/replay.py"
python3 -I -B "$d/replay.py" --summary
python3 -I -B "$d/replay.py" --schedule
python3 -I -B "$d/replay.py" --budget > column-budget.jsonl
python3 -I -B "$d/replay.py" --restore new-directory
python3 -I -B "$d/replay.py" --check-raw new-directory
python3 -m pytest -q tests/release_measure/test_draw_columns.py
```

Recovery writes original `draw-columns/GROUP/ROUNDARM.jsonl` and
`.time` bytes. Each seven-line `column-GROUP-ROUNDARM.log` has the private
absolute checkout prefix replaced by literal `$CHECKOUT`. Use
`--check-raw` on either the original parent directory or a restored copy.
The `--budget` option recovers only the chronological guard JSON lines
for these jobs including the periodic resource samples. Raw checking
compares the full wrapper concatenation against the corresponding
original or portable digest, including the runner check and guard lines.
With the exact historical prefix, add `--original-checkout PREFIX` to
`--restore` to recover the original wrapper bytes. A nonmatching prefix
fails before the output directory is created.

For a fresh trial use the [isolated build procedure](../v1.1-draw-limits/README.md#replay-and-reproduce)
at each measured commit and an LF checkout of the driver revision.
Use separate clean target directories and installed environments. The
historical wrappers verified source trees and wheel digests. The driver
checked package Python files and the native extension against wheel
members. Use `--schedule` for the stage, worker, thread count and exact
driver flags. Run outside the checkout. For example, **repeat** in
round 2 on S used the following invocation with absolute paths.

```bash
unset GAFIME_V1_BOUNDARY_MODULE
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1 \
  nice -n 12 taskset -c 2,3 /usr/bin/time -o 2S.time -f '%e %U %S %M %c %w' \
  "$wheel_python" -I -B "$runner" 7aefcaf6a542f91e4af70d57d78babfb58d8fc63 \
  "$wheel" --reverse --precision fp32 mixed fp64 --rows 4099 --shape signal-fixed \
  --metrics default --draws 25 --bootstrap 1 --repeats 3 --resident > 2S.jsonl
```
