# Exact MI for a constant target on CUDA

On an RTX 4060 Laptop GPU, a warm compiled report for 81,923 rows and
48 unary features in mixed precision took **64.95 µs on the baseline
and 18.19 µs on CM1** with a constant target. With the identical feature
matrix and a varying binary target, the times were 263.87 and 263.77 µs.

This development experiment compares two CUDA libraries behind one
installed client. It measures the time until a public report returns.
The speedup applies to a provably degenerate target. It gives no evidence
of faster general histograms or end-to-end training.

[Complete measurements](RESULTS.md) · [Source identities and offline replay](REPRODUCE.md)

## The exact shortcut

Pairwise filtering can only remove rows. If the stored target is finite
and constant, any retained subset has at most one distinct target value.
The estimator returns positive zero both for insufficient pairs and for
zero target spread. An overflowing product cannot introduce target variation.

The [shared predicate](../../../src/common/covariance_policy.hpp) checks
storage words, allowing only the sign of zero to vary. It rejects common
varying cases with probes and certifies equal prefixes in 4 KiB blocks.
One prefix member suffices for the magnitude maximum and finite flag.
Scanning that representative and the entire remaining suffix preserves
the evidence used for covariance admission. Rounded variance and tolerances
play no part. A nonfinite first word and legacy ABI 1.0 decline the shortcut.

[CM1](../../../src/cuda/precision_launcher.cu) derives the fact from the
saved target, invalidates old state on mutation and includes the fact in
graph matching. Gathering in-range offsets retains constancy, even with
repetition. Observing one constant draw cannot certify the saved target.
The [device fill](../../../src/cuda/precision_kernels.cu) overwrites every
requested MI lane with positive zero, preserving the other metric columns
and prior grid checks. Ranking, permutations and other metrics still run.

## Measured effects

Each line gives host wall time in µs. Brackets span four paired A/B
launch medians. The two baseline vs baseline launches appear in the
[full tables](RESULTS.md). A ratio above one favors CM1.

| Warm report | Baseline | CM1 | Paired A/B [range] |
| --- | ---: | ---: | ---: |
| Constant, FP32 | 65.76 | 18.65 | 3.704 [3.406, 4.552] |
| Constant, mixed | 64.95 | 18.19 | 3.613 [3.432, 4.734] |
| Constant, FP64 | 249.08 | 18.33 | 14.194 [11.281, 18.362] |
| Constant, mixed, graph | 62.61 | 17.53 | 3.560 [3.390, 3.654] |
| Constant, mixed, graph, unary and pairs | 831.18 | 21.95 | 39.958 [36.577, 58.319] |
| Joint metrics, zero draws | 201.23 | 114.13 | 1.762 [1.730, 1.772] |
| Joint metrics, three draws | 1787.88 | 1443.52 | 1.238 [1.230, 1.245] |
| Binary, mixed | 263.87 | 263.77 | 1.002 [0.997, 1.006] |
| Dense, mixed | 435.92 | 432.35 | 1.000 [0.860, 1.020] |

All rows here use 81,923 input rows. The pair workload has 24 unary
candidates and all 276 pairs. The large ratio reflects skipping 300
degenerate histogram evaluations. Joint cases use eight unary features,
request Pearson, MI, R² and MI again, and retain the other work. Other
rows use 48 unary features. The three-draw case includes significance.

### Target replacement and losses

* A single storage ULP at row index `n − 17` breaks constancy. With
  eight mixed unary features, graph requested, the forward update plus
  immediate report took 550.94 → 511.86 µs. Restoring the constant target
  plus the next report took 442.75 → 357.66 µs, paired 1.217 [1.166, 1.245].
* Rotating a dense target seven rows instead gave 632.31 → 662.15 µs
  forward and 631.59 → 659.72 µs on restore, paired 0.956 [0.924, 1.001]
  for restore versus A/A [1.006, 1.048]. Both updates and subsequent
  reports matter. Dense forward update alone within that cycle and the
  report after restore both lost in all four launches.
* With a varying binary target in FP32, the paired report ratio was
  0.994 [0.986, 0.998] despite marginal medians of 139.37 → 139.01 µs.
  Noise and order effects are visible in A/A [1.001, 1.027]. For the
  128-row constant case, A/A ranged from 0.778 to 1.002.
* New-handle construction for `update-dense-fp64` took 4397.43 → 6934.68 µs,
  paired 0.615 [0.524, 0.906] and A/A [0.613, 1.018]. Construction for
  `cycle-dense` and `flat-fp32` also lost in all four paired launches.
  These are four single observations per arm with live contexts. More
  controlled setup measurements are needed before attributing a cause.

CM1 also changes the target upload source from the caller buffer to the
saved host vector. Changes to replacement and setup therefore combine
host scanning, staging, copies and device work. This experiment cannot
separate them or characterize pinned caller buffers. A subsequent upload
variant would need its own comparison.

## Correctness and scope

All 57 paired cases matched across arms, including native score bytes,
candidate identities, ordering, public report fingerprints and available
p-values. The repeated workloads had 33 cases. For their union with the
gate-only cases, including alternate targets, maximum absolute MI errors
against the fixed-histogram reference were 1.194 × 10⁻⁷ in FP32 and
2.776 × 10⁻¹⁶ in mixed and FP64. Limits were 2 × 10⁻⁶ and 5 × 10⁻¹³,
respectively. These tolerances never substitute for an exact tie decision.

Fixtures cover both signs of zero, the smallest positive subnormal,
invalid feature rows, duplicates, arity through five, late and final-row
ULP minorities, graph and ordinary reports, and replacement followed by
restoration. Separate controls alternate finite, all-NaN, one, all-infinite
and zero targets and confirm recovery after a wrong-length update.
One-bin rejection happens at the Python boundary. A reported graph replay
establishes the public flag for that call. It cannot identify a particular
kernel or prove that a previous graph survived a replacement.

The first attempt stopped in the baseline tie control before timing.
It used the Rust host draw to plant a hidden candidate. Fixed-plan CUDA
numeric ABI 1.1 uses a distinct stream. The corrected control keeps the
same threshold, exact equality and strict misses. [Replay details](REPRODUCE.md)
include the old and corrected oracle sources and independent draw reconstruction.

No claim extends to other devices, arbitrary draws, release artifacts,
stability, ABI compatibility tests or statistical decisions outside the
fixtures. See the [focused descriptor fixture](../../../tests/gpu/cuda_descriptor_state_test.cu)
and [native smoke](../../../src/cuda/precision_abi_smoke.cpp) for separate native
boundary checks. Their execution is outside these public-call receipts.
