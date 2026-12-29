# Exact MI for a constant target on ROCm

On one Radeon 890M, repeated mixed-precision reports for 81,923 rows and
48 unary features took **586.98 µs on the baseline and 18.68 µs on HM3**
when the target was constant. Across the four launches the paired ratios
ranged from 21.64× to 39.71×. With the same feature matrix and a varying
binary target, the corresponding times were 1,297.56 and 1,319.56 µs.
The useful case is a target that can be proved constant in storage.

This is an installed development-client pilot. The measured interval is
public compiled report return. It excludes compilation, acquisition, first
use, user iteration and feature materialization. No GPU kernel timer was
used. [All results](RESULTS.md) include adverse and placebo observations.
[Reproduction](REPRODUCE.md) lists source identities, raw records, checks
and the limits of offline verification.

## Why the shortcut is exact

For a finite constant target, every subset of rows surviving pairwise
filtering has at most one target value. The typed estimator already
returns positive zero for too few valid pairs or a target with no positive
range. Excluding invalid features and overflowed products cannot introduce
a second target value. This argument uses the stored target, independently
of its fitted mean, univariate variance or any tolerance.

The HIP launcher still validates chunks and grid limits. In each eligible
chunk it writes positive zero at the requested MI offset in the existing
output buffer, once per requested MI lane. A previous metric or target
can have left nonzero bytes in that buffer. Pearson, R², rank metrics and
diagnostics retain their own paths. The shortcut does not decide
significance, omit requested draws or suppress diagnostic work. ABI 1.0
keeps the original scan and dispatch. The graph predicate includes the
constant flag. Upload and replacement derive it from the owned snapshot,
invalidate state during transfer and publish it on success.

The first implementation (**HM2**) ran the standard finite-magnitude
scan and separately proved equality after cheap probes. This added work
on constant and nearly constant replacements. **HM3** rejects ordinary
variation with raw storage-word probes and certifies equal prefixes in
4 KiB blocks. Adjacent comparisons include the link to the previous
block. A zero prefix ignores only the sign bit. All other bits must agree,
including subnormal payloads. A nonfinite first value declines immediately
to the full magnitude scan.

Repeated observations of a single finite absolute value leave both the
maximum and the finite flag unchanged. One member represents the certified
prefix in the original magnitude scan. The scan then sees the whole
unproved suffix in order, including any larger finite value following a
nonfinite one. This preserves the exponent used by covariance admission.
The first failed comparison block can be read again. There is no extra
row-sized storage.

See [the shared host rule](../../../src/common/covariance_policy.hpp),
[the launcher](../../../src/rocm/launcher.hip),
[the device fill and estimator](../../../src/rocm/kernels.hip) and
[host boundary regressions](../../../tests/gpu/abi_consumers/finite_magnitude_test.cpp).
The exact measured revisions are pinned in [REPRODUCE.md](REPRODUCE.md).

## Matched report comparisons

Each study compared one candidate library with the same baseline
library. HM2 and HM3 were measured separately. The table below shows
HM3. Times are marginal medians in microseconds. The ratio is the
median of paired observations, so it can differ from the quotient of
the two displayed times. Brackets show the range of launch medians.

| Fixture | Baseline µs | HM3 µs | Paired A/B [min, max] | A/A range |
| --- | ---: | ---: | ---: | ---: |
| Constant, FP32 | 674.32 | 16.86 | 37.355 [15.402, 42.439] | 1.011–1.087 |
| Constant, mixed | 586.98 | 18.68 | 31.523 [21.640, 39.713] | 0.967–1.240 |
| Constant, FP64 | 722.50 | 17.84 | 44.095 [41.262, 47.080] | 0.944–1.141 |
| 24 features, unary and pairs, graph | 5140.71 | 22.65 | 229.434 [209.992, 255.230] | 0.771–1.134 |
| Joint metrics, no draws | 590.84 | 328.19 | 1.823 [1.762, 1.864] | 0.915–1.212 |
| Joint metrics, three draws | 5798.36 | 4347.98 | 1.285 [1.272, 1.396] | 0.960–1.006 |
| Varying binary, mixed | 1297.56 | 1319.56 | 0.964 [0.909, 1.055] | 0.893–1.098 |
| Dense varying, mixed | 1614.48 | 1561.48 | 1.013 [0.969, 1.085] | 0.975–1.063 |

The graph case has 24 unary candidates and all 276 pairs. Its large
ratio reflects skipping a full MI pass for 300 degenerate scores.
No inference about varying-target histogram speed follows. Joint cases
use eight unary features and request Pearson, MI, R² and MI again.
The remaining metrics and permutation work reduce the overall gain.

## Replacement cost and adverse results

Each timing below covers one public target update. It excludes the
following analysis and any later graph reconstruction. A one-ULP
change at row index `n − 17` takes a constant target to a nonconstant
one. Restore returns to the constant target.

| Study and target | Direction | Baseline µs | Candidate µs | Paired A/B | A/A range |
| --- | --- | ---: | ---: | ---: | ---: |
| HM2 mixed | Forward | 75.88 | 78.56 | 0.968 | 0.985–1.131 |
| HM2 mixed | Restore | 75.91 | 78.73 | 0.967 | 0.985–1.184 |
| HM3 mixed | Forward | 75.96 | 46.96 | 1.605 | 0.994–1.007 |
| HM3 mixed | Restore | 76.27 | 46.83 | 1.610 | 0.988–1.009 |
| HM2 mixed, 262,147 rows | Forward | 236.08 | 249.34 | 0.946 | 0.970–1.009 |
| HM3 mixed, 262,147 rows | Forward | 237.44 | 140.86 | 1.679 | 0.995–1.105 |

The HM2 forward and restore penalties appeared in all four launches on
each late one-ULP profile. HM3 improved those paths against its own
baseline. These comparisons include copying, checking and updating the
handle. They do not isolate the cost of the equality test.

**Unexplained FP64 observation.** For dense FP64 replacement between
two varying targets, HM3 forward time was 89.33 µs versus 232.25 µs
on the baseline. The paired ratio was 2.603, with launch medians
2.080–2.612 and A/A 0.935–1.089. Restore was 89.41 versus 232.51 µs.
Both targets vary. This result does not establish that the equal-prefix
shortcut caused the change. It needs separate host-code and data-movement
attribution. Dense FP32 and mixed forward ratios were 0.997 and 1.001.

HM2 lost all four varying FP32 report comparisons, with a paired ratio
of 0.939 and an A/A range of 1.020–1.101. HM3 won only two of four
on that control, and only one of four on mixed. The HM3 last-row
outlier had a ratio of 1.005, while the earlier outlier with graph
replay had 1.106. These two cases differ in both placement and graph
mode. They cannot separate those factors. The wide placebo ranges
and shifting baselines preclude a general varying-target acceleration
or no-regression claim.

## Correctness and measurement controls

- Both studies used seed 201, FP32, mixed or FP64 and a single
  integrated Radeon 890M, gfx1150, wave32. The application used a
  development CPython 3.15.3 wheel with the selected development ROCm
  library. Timed work was serialized under a workstation lock and
  restricted to two logical CPUs. This is one shared system.
- Each fresh library pair passed a direct ABI comparison, a 30-case
  installed reference and 50 fixture proofs. Both workers had identical
  ordered candidate IDs, score bytes, rank order, public metadata hashes
  and applicable significance bytes. The earlier reference includes
  graph replacement and restoration, invalid inputs, interaction
  overflow, rank metrics, significance and stability. The new fixtures
  add exact flat, signed-zero, subnormal, missing-feature and one-ULP
  checks through arity five. The 26 timed fixtures are a subset of these 50.
- For the single rare target class, feature zero is a matching
  indicator. With `n = 81923`, normalized corrected MI is
  `((n−1) log(1+1/(n−1)) + log(n) − 1/2) / (n log(2))`.
  The observed score was 0.00020797233446501195 in FP32 and
  0.00020804071679750717 in both mixed and FP64. All matched the
  respective baseline bits. A shortcut based on the wrong samples
  could return zero and erase that signal.
- Four fresh A/B launches per study used process order AB, BA, BA, AB.
  Four separate A/A launches repeated the schedule with two baseline
  processes. Each fixture had four paired rounds with equal first and
  second positions. Warm-up, report checks and sensor reads occurred
  outside the timed calls. Replicates share the same generated inputs.
  Ranges are descriptive, with neither confidence intervals nor
  independent dataset replication implied.
- Across the 16 timing launches there were 42,112 measured report calls
  and 38,656 measured replacements. Peak summed process maximum RSS was
  below 0.72 GiB in each study. That sum is a conservative CPU process
  statistic. It does not measure peak GPU allocation or unified-memory
  traffic. Outside-block sensor samples do not establish utilization,
  energy or clocks during a call.

The timing studies do not establish behavior on other ROCm architectures,
other backends, arbitrary large inputs or a distributed release artifact.
