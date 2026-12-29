# CUDA binary-target MI across repeated maxT draws

For 131,077 rows, eight features and 15 permutation draws, building
target masks directly on the host lowered the warm interval from
**10,224.4 to 5,046.4 µs** against a batched native float-bank control.
Much of that gain was already available using a byte bank with two
histogram columns at **5,449.5 µs**. The mask arm itself spent
**4,301.0 µs** constructing shuffled targets. Reducing the number of
histogram cells leaves a substantial host cost.

This **isolated mixed-precision experiment** measures one warm
materialized family on a physical RTX 4060 Laptop GPU. It changes no
production route or significance policy. The [complete results](RESULTS.md)
include every arm, adverse shape, process range and extra device
allocation. The [reproduction guide](REPRODUCE.md) covers inspection,
checks and fresh runs.

## Follow the bottleneck

| Study | What changes | What to compare |
|---|---|---|
| [Target banks](RESULTS.md) | Host representation and device histogram traffic | Identical seeds, candidates and inclusive maxT decisions within each shape |
| [Two occupied columns](two-column/README.md) | Keep the lane reduction order while visiting fewer cells | Warm experiment interval, including host preparation |
| [CPU preparation](../v1.1-draw-preparation/README.md) | Isolate the cost of making the same shuffled masks | One CPU thread, with the same permutations and packed output |
| [Host remainder correction](host-correction/README.md) | Return to the CUDA experiment with two implementations of the same exact integer operation | Compare the implementations in the same binary and retain the slower cases |

The later studies change their controls. Compare arms within a study.
Multiplying speedups across studies would count some savings twice.

## Corrected study

Each pair compares the same 96-bin MI statistic, input, unary candidate
order, selected thresholds, seed and shuffle sequence **in one process**.
Each private route includes admission, generation, uploads, significance,
readback and p-values. The eager ABI and its graph control additionally
own their normal setup, temporary work, target restoration and statistics
refresh. The `native` arm batches ordinary MI kernels and uploads an
explicit bank of float targets in one transfer. It controls for the
experiments' preallocated storage and their avoidance of target mutation.
Its difference from the public ABI matters when attributing gains.

| Case | Rows × features | Draws | Positive labels | Native µs | Byte scalar µs | Packed stripe µs | Mask µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 81,923 × 8 | 3 | 40,961 | 1,299.1 | 796.5 | 816.6 | 756.1 |
| narrow | 131,077 × 8 | 15 | 65,538 | 10,224.4 | 5,449.5 | 5,454.6 | 5,046.4 |
| wide | 131,077 × 48 | 3 | 65,538 | 2,310.0 | 1,778.8 | 1,745.1 | 1,728.3 |
| balanced | 81,923 × 48 | 15 | 40,961 | 8,423.8 | 6,174.6 | 6,095.6 | 5,985.7 |
| sparse | 81,923 × 48 | 15 | 320 | 8,448.3 | 6,109.9 | 5,982.2 | 5,739.2 |
| skew | 81,923 × 48 | 15 | 76,803 | 5,814.7 | 3,681.1 | 4,222.5 | 3,426.3 |

- Mask had a lower **median within-round paired time** than the native
  float bank on all 24 case-launch combinations. Across the six cases
  the median native/mask ratios ranged from 1.30 to 2.03. Against the
  packed stripe arm some gains were small. The closest launch on the
  wide cell was just 1.002 in paired stripe/mask time.
- Sparse gathering cost **2,010.8 µs** on short versus **756.1 µs** for
  mask. Emitting a large descending index list dominated the work.
  Even with only 320 positive labels, warm resident gather measured
  5,710.3 µs versus 5,739.2 µs for mask, with two of four paired launch
  medians favoring each. Charging each process for its measured prepack
  once raised the resident estimate to **5,762.7 µs**. There is no
  demonstrated general gather crossover.
- Skew changes both the feature distribution and label count. The
  packed stripe arm lost to scalar there. Shape changes across cells
  preclude attributing the difference to any one source of contention.
- Precomputing per-call X labels or marginals had mixed results.
  The resident trial pays for persistent X tags and counts. Any future
  planner would have to account for invalidation and memory admission.
  The skew and sparse results do not justify automatic route selection.

## Algorithm and checks

The laboratory admits immutable unary features with finite binary32
values, a binary target containing both zero and +1, and mixed-profile
MI with binary64 statistics. It preserves the production bin mapping.
A zero of either sign occupies Y bin 0 and +1 occupies bin 95.
Permuting labels bijectively leaves each X marginal unchanged. An
exact count of one class per X bin and subtraction from the marginal
therefore recover the other class count. This shortcut would be wrong
for arbitrary non-bijective gathers or pairwise missing values.

The scalar and stripe variants both count two columns per X bin.
The latter uses warp-private packed pairs on tiles of at most 8,192
rows, too few increments to carry out of either 16-bit field. Global
counts fit uint32 under the fixture's 262,147-row ceiling. Minority
variants use one counter per X bin. All compact variants expose the
two columns at their original positions through an indexed view.
The extracted native finalizer applies the original binary64 reduction
order, correction and normalization to **global counts**.

A descending Fisher–Yates step finalizes the value at the last position
of the remaining prefix. Emitting that value into a mask word immediately
saves materializing the byte bank and packing it on device. The same
observation generates minority addresses directly. The copy and RNG
work, tail clearing, and transfer all count toward the measured time.

The ten-case gate compared eager and graph prefix results and checked
every private route against the full reference family. In the hidden
tie control, only candidate zero was selected. Another candidate tied
its observed score on one draw. Including that equality yields
**one hit and a corrected p-value of 1/2**. A repeated-offset negative
control instead gives 1/4 under the ordinary API. Both cases matter.
Only the bijective draws are eligible for the experiment.

The worker checked score bits, draw maxima, inclusive hits and corrected
p-values, and verified the compact cell counts and emitted target
representations. A separate count-ratio calculation was within
3.01 × 10⁻¹⁶ absolute error in the corrected gate, below its 2 × 10⁻¹³
limit. That tolerance applies only to the secondary oracle. The device
comparison remained bit-exact. The evidence preserves the scores,
target and count fingerprints, maxima, hit counts and p-values.
The offline replay can reconstruct the decisions from the scores.
It cannot repeat device assertions without CUDA hardware.

## Measurement boundary

The physical run used a GeForce RTX 4060 Laptop GPU, SM 8.9, 24 SMs,
warp size 32, driver 620.70.10, CUDA 13.5.37 and GCC 15.2.0. The guarded
driver was constrained to logical CPUs 2 and 3. Four fresh processes
per group each measured two shapes. Each shape audited the controls,
warmed all arms and used ten balanced rounds. Odd launches reversed
the shape order and within-round schedule. Each arm occupied each
position once and each ordered pair of neighboring arms occurred once
within rounds. Ratios pair arms within rounds and summarize medians
within a launch and then across launches. Absolute times use the same
two-stage median. Ratios need not equal a ratio of aggregate medians.

Wall time begins after input upload, initial observation, private pool
allocation and graph setup. It ends with p-value delivery. Validation
copies and oracle checks run outside that timing. The remainder after
admission and shuffle still includes launch, synchronization, transfers
and host work. It cannot isolate kernel time. No result covers Python,
a full user workflow, arbitrary arities, missing values, adaptive
screening, other hardware or a qualified distribution.

The workstation was shared. The exclusive guard recorded no other
listed compute processes at phase boundaries. GPU utilization samples
around the corrected timing processes ranged from 3% to 56%. They
include activity near successive jobs and cannot establish exclusive
device use or continuous power. The packet retains every sample without
filtering. Treat small differences conservatively.

## Revision history

The experiment started from `4749185335e6c4c42d72e940a3028f11a61ddccd`.

| Revision | Disposition |
| --- | --- |
| `000b9f4ea5e93c5d18542afb7ff5d000f405ea9e` | Original ten controls and four launches across six shapes passed. The [original timings](RESULTS.md#original-study-at-000b9f4ea5) remain separate. |
| `afb29b55d7f469fdad76cd79980b3a772ebb45f4` | Added generation and descriptor-rebind checks. The deliberate order reversal survived into the final canonical observation check. The gate failed during the tie case. No timed samples. |
| `02577656e0bfa4889c400efc51a9fe1ae3717867` | Restored the original order with a fresh generation, challenged the superseded generation and passed the full rerun. The discussion above uses this revision only. |

The later correction covers the fixture's single-owner lifetime.
It does not establish a supported concurrent cache, and the two
successful timing series are never pooled.
