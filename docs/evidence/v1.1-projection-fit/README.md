# Installed nonlinear projection and source fitting

In v1 the uncentered CUDA mixed cases with 131,079 rows improved warm compilation
in all 12 matched blocks. ROCm FP64 warm compilation slowed in three of four. The
CUDA case keeping every column also took longer on first use and had a
higher process peak. These measurements support a workload-specific
trade-off on the [opt-in backend projection route](../../feature-recipes.md#experimental-gpu-projection).
They leave the default projector, release wheels and other devices open.

[Stage v2](#stage-v2) measures requested means and host storage reuse
against a fresh run of the original control. Warm compilation favored
the change in 48 of 56 pairs. First analysis favored it in 22 of 56.

## Stage v1

| Role | Git source | Purpose |
|---|---|---|
| A | `d077d26b74717c8f1a73896b766e44f102b84bea` | Control Core wheel and both shared GPU payloads |
| B | `a640d0f22b85708f3fdcde8fe4cda1186bd7b546` | Skip host source fitting when every recipe is uncentered |
| Driver | `f027a054712fd5580f3f3d93c95d96071f202373` | [Installed measurements and pair verifier](../../../tests/gpu/experiments/time_nonlinear_projection.py) |

The [Python boundary](../../../crates/gafime-py/src/resident_recipe/gpu/discovery.rs)
uploads the source matrix synchronously. B can then release its owned host
features and keep the target. A centered term anywhere retains the host
fitter. Both arms evaluate recipes on the device and use ordinary continuous
scoring on the accepted columns. The native GPU source under `src/` was
identical. A single control DSO per backend served both arms. These trials
compare complete wheels and cannot isolate a kernel, allocation or copy.

[The archive](v1.json) binds the source trees, wheel and extension digests,
raw build receipts, runner and per-backend DSO hashes. The live driver
checked the receipt against Git and compared all installed package Python
and native files to the wheel. It required executable mappings for the
installed extension and configured payload. The mapping check establishes
presence and does not inventory all other loaded code. Build targets were
CUDA `89-real` and HIP `gfx1150`. The worker records contain neither a GPU
model nor its driver version.

### Workload and checks

Each process used a deterministic 48-column matrix with integer magnitudes
1–127 and alternating signed zeros on its diagonal. The first column has
exactly canceling pairs. The target is its square divided by 16,384.
For K retained columns, declaration i squares column i if
`(i * K) % 48 < K`. Otherwise it requests the inverse, rejected at row i.
With centering enabled only declaration zero fits a mean, exactly +0.
It yields identical projected values but different fitted state.
The full typed source size was the projection budget, including rejected
columns. FP32 and mixed use binary32 storage. FP64 uses binary64.

The installed configuration used `projection="backend"`, one unary Pearson
family, seed 201, one repeat and no permutations. Each compile and analysis
checked survivor order, rejection indices and rows, the fitted recipes and
means including zero sign, backend, precision, feature names, finite scores,
unique IDs, candidate set and top-ranked column zero. The report digest
covers ordered combinations, IDs and hexadecimal Pearson values. On the
last live artifact the driver also read back every accepted column and
compared its bytes to the typed squares. Input digests were unchanged.

Every matched pair agreed on the workload, input, fitted, report and
projection digests. Each cell repeated those digests in all four blocks.
The two backends also happened to agree on input, fitted, report and
projection digests for all seven fixtures. Workload hashes include backend
configuration. The archive retains hashes of the scores and fitted state,
so replay can check agreement but cannot derive the scores independently.

### Clock and schedule

Each cell has four matched process pairs, A then B on odd blocks and B
then A on even ones. The launcher started one isolated interpreter per
worker with affinity to CPUs 2 and 3, one Rayon thread and one thread
each for Polars, OpenMP, OpenBLAS and MKL. Only affinity and Rayon are
recorded per worker. No PID was recorded. The 112 measured intervals are
strictly disjoint and follow the launch plans. Worker epoch timestamps
begin after extension import, installation checks and initial payload
hashing, before fixture setup. They end after final payload hashing and before
printing. They do not measure interpreter startup. Within-pair timestamp
gaps ranged from 0.192 to 0.447 s.

The guard recorded 56 successful jobs between 01:03:57 and 01:16:40 UTC
on 2026-12-28. The first block of uncentered mixed 131,079/47 on each
backend was a pilot. The next worker started 400.553 s after those two
pairs. Another 199.995 s gap preceded CUDA mixed 131,079/4 in block 3.
All samples remain in the main results. The guards sampled load and GPU
state at the pair boundaries. CUDA utilization at the start of CUDA FP32
block 1 was 43%. Snapshots cannot establish isolation or attribute outliers.

Each worker timed five fresh `compile_discovery` calls and the first
`artifact.analyze()` on each artifact. The first trial measures first use
in that worker with no cache flush. One warm-up follows, then three
samples. Wall time uses `perf_counter_ns`, process CPU uses
`process_time_ns`. Checks, readback, closing the artifact and traversal
of the returned report are outside the timed calls. The combined measure
adds the two spans per trial before taking medians.

### Wall time and peak RSS

Each entry shows A / B. Wall times are milliseconds. First uses one trial
per worker, warm uses the median of its three samples. Each displayed arm
value is the median across four workers. K counts accepted columns. The
centered rows retain the ordinary host fit. Peak RSS is the Linux process
high-water mark in MiB, including setup, checks and readback.

| Backend, profile | Rows | K | Center | First compile | First analyze | Warm compile | Warm analyze | Warm combined | Peak RSS |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CUDA, mixed | 131,079 | 47 | no | 235.915 / 218.655 | 1.235 / 0.909 | 72.218 / 42.451 | 0.803 / 0.760 | 73.019 / 43.222 | 362.393 / 362.393 |
| CUDA, mixed | 131,079 | 47 | yes | 219.436 / 238.699 | 0.903 / 0.973 | 65.724 / 69.038 | 0.786 / 0.782 | 66.511 / 69.831 | 362.422 / 362.365 |
| CUDA, mixed | 131,079 | 48 | no | 206.132 / 242.235 | 0.897 / 0.897 | 68.261 / 39.715 | 0.815 / 0.764 | 69.070 / 40.488 | 362.154 / 385.434 |
| CUDA, mixed | 131,079 | 4 | no | 227.609 / 206.260 | 0.689 / 0.678 | 51.329 / 21.017 | 0.560 / 0.554 | 51.883 / 21.563 | 362.393 / 362.279 |
| CUDA, mixed | 257 | 47 | no | 176.869 / 158.063 | 0.208 / 0.198 | 2.412 / 2.360 | 0.076 / 0.074 | 2.485 / 2.433 | 288.518 / 288.391 |
| CUDA, fp32 | 131,079 | 47 | no | 249.465 / 234.243 | 0.682 / 0.860 | 64.886 / 59.898 | 0.475 / 0.538 | 65.439 / 61.518 | 362.447 / 362.518 |
| CUDA, fp64 | 131,079 | 47 | no | 346.156 / 285.120 | 1.100 / 1.013 | 141.347 / 123.669 | 0.889 / 0.890 | 142.288 / 124.640 | 437.404 / 437.176 |
| ROCm, mixed | 131,079 | 47 | no | 248.604 / 233.565 | 14.406 / 12.463 | 154.688 / 158.932 | 3.481 / 3.310 | 157.849 / 162.261 | 293.371 / 269.293 |
| ROCm, mixed | 131,079 | 47 | yes | 244.734 / 278.406 | 13.062 / 15.227 | 162.583 / 181.696 | 3.304 / 3.650 | 165.872 / 185.636 | 293.211 / 293.205 |
| ROCm, mixed | 131,079 | 48 | no | 238.321 / 206.251 | 12.813 / 13.338 | 141.325 / 139.258 | 3.158 / 3.391 | 144.312 / 142.528 | 293.195 / 268.885 |
| ROCm, mixed | 131,079 | 4 | no | 194.636 / 178.388 | 10.955 / 11.959 | 109.925 / 104.445 | 1.943 / 1.300 | 111.889 / 105.790 | 293.141 / 269.113 |
| ROCm, mixed | 257 | 47 | no | 152.448 / 133.876 | 13.107 / 10.521 | 84.796 / 79.394 | 0.459 / 0.441 | 85.340 / 79.827 | 169.748 / 169.732 |
| ROCm, fp32 | 131,079 | 47 | no | 266.362 / 228.022 | 13.873 / 13.819 | 151.867 / 134.566 | 2.487 / 2.525 | 154.724 / 137.151 | 293.334 / 269.021 |
| ROCm, fp64 | 131,079 | 47 | no | 274.443 / 287.681 | 14.253 / 16.933 | 203.517 / 231.808 | 3.703 / 4.609 | 207.255 / 236.230 | 374.730 / 326.713 |

For matched comparisons take the median of four within-block A/B ratios.
Values above one favor B. Parentheses count blocks where B was faster.
Separate arm medians need not have the same ordering.

| Backend, profile | Rows | K | Center | First compile | First analyze | Warm compile | Warm analyze | Warm combined |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CUDA, mixed | 131,079 | 47 | no | 1.079 (3/4) | 1.362 (3/4) | 1.657 (4/4) | 1.026 (3/4) | 1.647 (4/4) |
| CUDA, mixed | 131,079 | 47 | yes | 0.920 (1/4) | 0.947 (2/4) | 0.956 (2/4) | 1.005 (4/4) | 0.956 (2/4) |
| CUDA, mixed | 131,079 | 48 | no | 0.882 (0/4) | 1.008 (3/4) | 1.588 (4/4) | 1.067 (3/4) | 1.578 (4/4) |
| CUDA, mixed | 131,079 | 4 | no | 1.107 (2/4) | 1.016 (3/4) | 2.462 (4/4) | 1.007 (3/4) | 2.423 (4/4) |
| CUDA, mixed | 257 | 47 | no | 1.147 (3/4) | 1.047 (3/4) | 1.028 (3/4) | 1.040 (3/4) | 1.029 (3/4) |
| CUDA, fp32 | 131,079 | 47 | no | 1.096 (2/4) | 0.819 (0/4) | 1.092 (2/4) | 0.884 (1/4) | 1.076 (2/4) |
| CUDA, fp64 | 131,079 | 47 | no | 1.207 (4/4) | 1.040 (2/4) | 1.143 (4/4) | 0.995 (2/4) | 1.142 (4/4) |
| ROCm, mixed | 131,079 | 47 | no | 1.072 (2/4) | 1.115 (2/4) | 1.049 (3/4) | 1.015 (3/4) | 1.049 (3/4) |
| ROCm, mixed | 131,079 | 47 | yes | 0.891 (2/4) | 0.857 (1/4) | 0.935 (0/4) | 0.899 (1/4) | 0.934 (0/4) |
| ROCm, mixed | 131,079 | 48 | no | 1.159 (3/4) | 0.978 (2/4) | 1.016 (2/4) | 0.925 (1/4) | 1.015 (2/4) |
| ROCm, mixed | 131,079 | 4 | no | 1.106 (4/4) | 0.942 (1/4) | 1.064 (3/4) | 1.512 (4/4) | 1.068 (3/4) |
| ROCm, mixed | 257 | 47 | no | 1.147 (3/4) | 1.208 (4/4) | 1.104 (3/4) | 1.042 (3/4) | 1.104 (3/4) |
| ROCm, fp32 | 131,079 | 47 | no | 1.100 (3/4) | 0.926 (1/4) | 1.138 (4/4) | 0.968 (1/4) | 1.138 (4/4) |
| ROCm, fp64 | 131,079 | 47 | no | 0.954 (1/4) | 0.864 (1/4) | 0.878 (1/4) | 0.828 (0/4) | 0.877 (1/4) |

Warm compilation favored B by the paired median in 11 of 14 cells and
39 of 56 blocks. First compilation favored B in 10 cells and 33 blocks.
For the warm report call alone the counts were eight cells and 32 blocks.
Differences in the centered control show substantial variation even when
the full host fitting route remains active.

- ROCm uncentered mixed 131,079/47 has a matched warm compile ratio of
  1.049, yet the ratio of arm medians is 0.973. Dropping its pilot gives
  1.038 and 0.941. The corresponding CUDA ratios are 1.657 and 1.701,
  or 1.569 and 1.682 without the pilot. Removing the pilots leaves only
  three blocks and unbalanced arm order for those cells.
- ROCm FP64 warm compilation lost three blocks and warm analysis lost
  all four. Median total peak RSS decreased by 48.02 MiB. For large
  uncentered FP32 and mixed ROCm inputs the decrease was about 24 MiB.
- CUDA mixed 131,079/48 lost every first compile comparison, despite
  faster warm compilation in every pair. The first-compile median peaks
  were 361.54 / 361.76 MiB. Before final readback they reached
  362.15 / 385.43 MiB, already the median total peaks. RSS is cumulative
  process memory and does not measure GPU allocation or live buffer size.
- Individual losses include CUDA centered first compile in block 4
  (201.68 / 383.69 ms), centered warm compile in block 3 (55.41 / 83.75 ms)
  and FP32 warm analysis in block 3 (0.480 / 2.807 ms).

Four blocks per cell give descriptive measurements. The control arms were
paired within this stage only. These data cannot establish a generally
faster path or resolve the first-use, centered and FP64 regressions.

## Stage v2

The [v2 archive](v2.json) compares A with
C (`902cbbf007bf5d98eefda3e1684c2c11d74c99ff`). Each arm used
fresh processes. A used the same wheel as v1. Both stages used
the same driver, payloads, workload, clocks and cell order. All 112
v2 worker digests are distinct from the v1 set. The two schedules
provide separate A/B and A/C comparisons. B and C never ran as a
matched pair. These timings cannot isolate a single code change.

C descends from B. After synchronous source upload, the
[host fitter](../../../crates/gafime-cpu/src/recipes.rs) sums only the
distinct columns needed by centered terms. It preserves row order and
the precision profile. The projection can overwrite the owned feature
vector if both length and capacity match the space for all declared
recipes. Otherwise it allocates a new buffer. Accepted columns are
compacted after evaluation. The centered cell now exercises the
changed fitter on each backend. All fixtures have 48 inputs and 48
declarations, including when only four survive. The workers do not
record pointers, allocation counts or which allocation branch ran.

The guard recorded all 58 jobs in `fit.plan` in order on 2026-12-28.
Two installed checks with C ran first. Each reported 83 passing tests
across `test_recipe_discovery.py` and `test_discovery_cuda_delivery.py`
with backend projection requested on CUDA or ROCm. This includes
host fixtures. The [archive](v2.json) keeps check summaries and log
digests. Only the following 56 jobs contributed timing pairs. Every
cell matched its v1 input, workload, partition, fitted state, report
and projection digests. The A and C workers agreed within every pair.

### Wall time and peak RSS for A and C

Values show A / C. As in v1, times are milliseconds and peak RSS is
in MiB. Each warm worker value is the median of three samples. The table
then takes separate medians over four workers per arm.

| Backend, profile | Rows | K | Center | First compile | First analyze | Warm compile | Warm analyze | Warm combined | Peak RSS |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| CUDA, mixed | 131,079 | 47 | no | 232.732 / 226.749 | 0.923 / 1.027 | 65.435 / 61.924 | 0.783 / 0.810 | 66.263 / 62.909 | 362.283 / 361.803 |
| CUDA, mixed | 131,079 | 47 | yes | 254.943 / 208.928 | 0.935 / 0.925 | 71.742 / 48.244 | 0.784 / 0.785 | 72.548 / 49.034 | 362.480 / 361.965 |
| CUDA, mixed | 131,079 | 48 | no | 209.726 / 215.407 | 1.123 / 1.045 | 65.781 / 52.929 | 0.791 / 0.784 | 66.571 / 53.710 | 362.371 / 361.984 |
| CUDA, mixed | 131,079 | 4 | no | 289.696 / 207.444 | 0.734 / 1.878 | 50.111 / 33.272 | 0.604 / 0.561 | 50.754 / 33.880 | 362.457 / 361.867 |
| CUDA, mixed | 257 | 47 | no | 217.922 / 154.713 | 0.258 / 0.208 | 2.486 / 2.344 | 0.088 / 0.076 | 2.563 / 2.419 | 288.498 / 288.531 |
| CUDA, fp32 | 131,079 | 47 | no | 240.257 / 233.283 | 0.600 / 0.641 | 70.582 / 58.931 | 0.509 / 0.491 | 71.091 / 59.452 | 362.451 / 361.934 |
| CUDA, fp64 | 131,079 | 47 | no | 315.794 / 276.844 | 1.087 / 1.228 | 139.947 / 110.993 | 0.907 / 0.944 | 141.148 / 111.937 | 437.230 / 437.318 |
| ROCm, mixed | 131,079 | 47 | no | 249.926 / 228.423 | 13.785 / 13.315 | 162.922 / 139.375 | 3.152 / 3.096 | 166.786 / 142.372 | 293.438 / 253.301 |
| ROCm, mixed | 131,079 | 47 | yes | 246.030 / 269.580 | 14.521 / 17.753 | 155.544 / 144.282 | 3.542 / 3.316 | 159.284 / 148.337 | 293.514 / 253.305 |
| ROCm, mixed | 131,079 | 48 | no | 233.570 / 244.448 | 13.210 / 16.274 | 186.795 / 138.861 | 3.575 / 3.387 | 189.984 / 142.584 | 293.309 / 253.271 |
| ROCm, mixed | 131,079 | 4 | no | 200.610 / 167.106 | 13.616 / 12.668 | 118.970 / 96.690 | 2.112 / 1.226 | 120.818 / 97.959 | 293.293 / 253.297 |
| ROCm, mixed | 257 | 47 | no | 154.249 / 162.514 | 11.115 / 10.969 | 79.603 / 75.631 | 0.438 / 0.439 | 80.033 / 76.050 | 169.754 / 169.951 |
| ROCm, fp32 | 131,079 | 47 | no | 242.715 / 220.528 | 13.001 / 13.718 | 165.976 / 141.256 | 3.298 / 2.502 | 169.732 / 144.055 | 293.312 / 253.289 |
| ROCm, fp64 | 131,079 | 47 | no | 284.189 / 300.809 | 14.074 / 18.045 | 209.551 / 196.344 | 4.534 / 4.110 | 219.050 / 201.111 | 374.904 / 326.818 |

Paired ratios use the median of the four A/C block ratios. Values above
one favor C. Parentheses count blocks where C took less time.

| Backend, profile | Rows | K | Center | First compile | First analyze | Warm compile | Warm analyze | Warm combined |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CUDA, mixed | 131,079 | 47 | no | 1.013 (2/4) | 0.917 (0/4) | 1.053 (2/4) | 0.969 (1/4) | 1.052 (2/4) |
| CUDA, mixed | 131,079 | 47 | yes | 1.162 (3/4) | 1.005 (2/4) | 1.362 (4/4) | 0.988 (1/4) | 1.356 (4/4) |
| CUDA, mixed | 131,079 | 48 | no | 0.963 (2/4) | 1.184 (2/4) | 1.238 (4/4) | 1.012 (3/4) | 1.235 (4/4) |
| CUDA, mixed | 131,079 | 4 | no | 1.291 (3/4) | 0.633 (1/4) | 1.506 (4/4) | 1.048 (2/4) | 1.506 (4/4) |
| CUDA, mixed | 257 | 47 | no | 1.569 (3/4) | 1.222 (4/4) | 1.059 (3/4) | 1.161 (3/4) | 1.058 (3/4) |
| CUDA, fp32 | 131,079 | 47 | no | 1.038 (2/4) | 0.933 (1/4) | 1.160 (3/4) | 1.049 (2/4) | 1.162 (3/4) |
| CUDA, fp64 | 131,079 | 47 | no | 1.195 (4/4) | 0.959 (1/4) | 1.223 (4/4) | 0.961 (1/4) | 1.221 (4/4) |
| ROCm, mixed | 131,079 | 47 | no | 1.166 (4/4) | 1.027 (2/4) | 1.220 (3/4) | 1.044 (3/4) | 1.221 (3/4) |
| ROCm, mixed | 131,079 | 47 | yes | 0.896 (2/4) | 0.902 (0/4) | 1.173 (3/4) | 1.043 (2/4) | 1.168 (3/4) |
| ROCm, mixed | 131,079 | 48 | no | 0.961 (2/4) | 0.876 (1/4) | 1.323 (4/4) | 1.053 (2/4) | 1.312 (4/4) |
| ROCm, mixed | 131,079 | 4 | no | 1.174 (4/4) | 1.070 (4/4) | 1.197 (4/4) | 1.747 (4/4) | 1.200 (4/4) |
| ROCm, mixed | 257 | 47 | no | 0.973 (2/4) | 1.015 (2/4) | 1.037 (3/4) | 1.021 (3/4) | 1.037 (3/4) |
| ROCm, fp32 | 131,079 | 47 | no | 1.092 (3/4) | 0.936 (1/4) | 1.196 (4/4) | 1.194 (3/4) | 1.200 (4/4) |
| ROCm, fp64 | 131,079 | 47 | no | 0.869 (1/4) | 0.766 (1/4) | 1.069 (3/4) | 1.138 (2/4) | 1.093 (3/4) |

Warm compilation and warm combined time each favored C in all 14 cell
medians and 48 of 56 pairs. First compilation favored C in nine cells
and 37 pairs. First analysis favored C in six cells and 22 pairs,
warm analysis in 11 cells and 32 pairs.

- For ROCm FP64, C lost three first compilations and three first
  analyses. For centered ROCm mixed it lost every first analysis.
  Block 2 took 231.35 / 380.24 ms for centered first compilation.
- For CUDA mixed 131,079/47, C lost every first analysis without
  centering. With or without centering it lost three warm analyses.
  At K = 4, block 1 first analysis took 0.670 / 3.009 ms despite
  four warm compilation wins. CUDA FP32 block 1 warm compilation
  took 62.17 / 91.00 ms.
- On large ROCm inputs the median first-compile peak fell by about
  24 MiB for FP32 and mixed, 48 MiB for FP64. The median total peak
  fell by about 40 and 48 MiB respectively. The difference between
  the two snapshots matters when interpreting the effect of storage
  reuse. On CUDA the median total peak changed by under 0.6 MiB in
  either direction. Both small-row cells and CUDA FP64 had slightly
  higher total arm medians with C. These are process high-water marks.

### Pilot, timing gaps and arm order

The 56 timing jobs ran from 01:47:18 to 01:54:45 UTC. Their worker
intervals are strictly disjoint. Within-pair gaps ranged from 0.193
to 0.383 s. The first two pairs, uncentered mixed 131,079/47 block 1
on each backend, have trial job names in the same plan. The next worker
began 1.656 s later. All four blocks contribute to the main tables.

- For the CUDA trial cell the four warm compile ratios in block order
  were 0.878, 0.983, 1.122 and 1.354. Removing block 1 shifts the paired
  median from 1.053 to 1.122. For ROCm the four were 1.395, 1.424, 0.994
  and 1.045. Removing block 1 shifts 1.220 to 1.045. This sensitivity
  check leaves one A-first and two C-first pairs per affected cell.
- A 281.499 s gap after pair 31 preceded CUDA mixed 257/47 block 3.
  Its warm compile ratio was 1.434. The cell median is 1.059 with
  that block and 1.046 without it. The largest other gap between
  pairs was 1.749 s. The guard's CUDA utilization snapshot was 61%
  at the start of CUDA mixed 131,079/48 block 4. These observations
  cannot establish what caused timing variation.
- C won 24 of 28 warm compile pairs in each order, but only two
  observations per order are available in each cell. A-first and
  C-first warm compile medians pointed in opposite directions for
  ROCm centered mixed (1.347 / 0.955), ROCm mixed 257/47
  (1.105 / 0.971) and ROCm FP64 (0.960 / 1.273). The schedule ties
  order to block parity. It cannot separate order from time effects
  or establish a general improvement.

## Offline audit and recovery

Use a Linux checkout with LF source files, Python 3.11+ and NumPy.
The [replay](../../../tests/gpu/experiments/test_projection_replay.py)
requires no installed GAFIME package or accelerator. Run from the repository
root. The last command uses pytest.

```sh
p=tests/gpu/experiments/test_projection_replay.py
python3 -I -B "$p" --stage v1 --fixtures
python3 -I -B "$p" --stage v2 --fixtures
python3 -I -B "$p" --stage v2 --exclude-pilots
python3 -I -B "$p" --stage v2 --first-arm control
python3 -I -B "$p" --stage v2 --first-arm change
python3 -I -B "$p" --exclude-pilots
python3 -I -B "$p" --json
python3 -I -B "$p" --raw cuda-1-mixed-131079-47-no/control.json
python3 -I -B -m pytest -p no:cacheprovider -q "$p"
```

The default stage remains v1. Select `--stage v2` for A/C, including
when retrieving raw files with the same relative name in both stages.
The pilot and first-arm filters affect only the summaries. They apply
after validation of the full stage.

Each archive keeps common fields once and cell proofs once per workload.
Pairs and workers are in actual launch order. Each worker's five `ns`
vectors hold compile wall, compile CPU, analyze wall and analyze CPU.
`peak_kib` captures setup, first compile, pre-readback and final peaks.
Guard entries preserve UTC seconds, exit code, elapsed seconds, endpoint
load, AMD busy percent and CUDA snapshots (GPU utilization, memory used,
power and temperature). Procedure and wrapper log hashes identify local
artifacts that contain machine-specific paths and are excluded here.

Replay checks the pinned archive and runner, reconstructs all sorted-key
JSON lines with the original LF, checks each SHA-256 and the concatenated
stream digest, and runs the driver's `verify_pair` on every pair. It
checks complete block coverage and chronological containment inside each
guard interval. Packaging also matched every worker digest to its wrapper
log and the job order to the original plans. Supply `--against DIR` for
an exact comparison to the original stage directory. `--fixtures`
regenerates the typed inputs and accepted square bytes. `--json` gives
both arm vectors, block ratios, strict wins and both median summaries
for wall, CPU and all four RSS snapshots. Only the raw workers include
the warm-up spans.

## Live reproduction

Use the driver source above and the exact Core commits for the selected
stage (A and B for v1, A and C for v2). From separate
clean `git archive` trees use empty Cargo target directories,
`CARGO_INCREMENTAL=0` and `maturin build --locked --offline --release
--features local-cuda-recipe-dlpack --interpreter "$PY" --out "$BUILD/dist"`.
Install each wheel in its own `$BUILD/env`. Historical tools were CPython
3.15.3, NumPy 2.5.5, Polars 2.2.0, maturin 1.16.0 and rustc 1.100.1
on x86-64 Linux. Each `$BUILD/receipt` contains the full commit and tree,
the wheel SHA-256 and relative filename, version lines and a standalone
installed extension SHA-256, in that order. Use the current build's hashes.

Build each shared payload from A with CMake Release and Ninja, targeting
`gafime_cuda_v1` or `gafime_rocm_v1`. Enable the backend's
`GAFIME_CUDA_` or `GAFIME_ROCM_` options ending in `LOCAL_RECIPE_APPLY`,
`LOCAL_RECIPE_PEARSON` and `LOCAL_RECIPE_PEARSON_PARALLEL`. CUDA used
NVCC 13.5.37, `GAFIME_CUDA_ARCHITECTURES=89-real`,
`GAFIME_CUDA_RT_BUILD_MODE=off`, `GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE=ON`
and `GAFIME_CUDA_LOCAL_RECIPE_DEVICE_EXPORT=ON`. HIP used ROCm 10.2,
AMD clang 24 and `CMAKE_HIP_ARCHITECTURES=gfx1150`.

Set `RUNNER` to the absolute driver path in a checkout containing both
commits and `GAFIME_CUDA_V1_LIB` or `GAFIME_ROCM_V1_LIB` to the matching
payload. In each build directory run one process per recorded arm,
substituting the case variables from the archive and adding `--centered`
only for centered cases. Use new output files for each process. The
driver's `verify` subcommand checks each pair against the two commit IDs
and the payload SHA-256. A rebuilt binary requires a new identity record.

```sh
unset GAFIME_V1_BOUNDARY_MODULE PYTHONPATH
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 2,3 env/bin/python -I -B "$RUNNER" "$backend" \
  --source "$commit" --arm "$arm" --block "$block" --precision "$precision" \
  --rows "$rows" --keep "$keep" --samples 3 > "$out/$arm.json"
```
