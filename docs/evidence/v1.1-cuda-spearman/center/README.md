# One rounding is insufficient for ranking

Consider 1,024 distinct increasing values, a perfect feature and another
with its first two values exchanged. Both are finite and both use the
same target. The latter Spearman score is

```text
1 − 12 / (1024 · (1024² − 1)) > 1 − 2⁻²⁵.
```

Both **correctly rounded** binary32 scores are one. If the swapped
descriptor comes first, a stable descending sort selects it instead of
the perfect feature.

For a separate **single-feature** test, retain only the perfect feature.
With an adjacent target swap as one null draw, the inclusive comparison
`(1 + [abs(draw) >= abs(observed)]) / 2` gives 1 from these displayed
values and 1/2 from the strictly ordered mathematical scores. In our
device records the stock fp32 words give 1, while mixed and fp64 give
1/2. These are **inferences** from scores in a two-value example. The
probe does not invoke a public permutation test. If both features instead
compete in the same maxT family, the swapped feature is perfect on that
draw, so even the exact family maximum gives 1.

This experiment asks three different questions. Can we compute the
nearest binary32 value of the mathematical score? Does that match
the current profile's numerical contract? Would exact ordering produce
the same selection? Only the first has a general affirmative answer
under the bounds below. Keep the [kernel](../../../../tests/gpu/experiments/cuda_spearman/centered.cuh)
out of dispatch, ranking, stability and significance.

## Bounded arithmetic

Only complete, finite unary populations with 128 through 4,096 rows
enter the fixture. Sort in the input storage type with ties, including
signed zero, and use doubled zero-based midranks. A tie of length
`t` starting at `s` has centered value `d = 2s + t − n`. Let

```text
A = sum(dx²) = (n³ − n − sum over x ties of (t³ − t)) / 3
B = sum(dy²) with the same identity for y
C = sum(dx · dy)
```

Averaging ranks in each tie removes exactly its within-tie squared
deviation. Both centered vectors sum to zero. Each magnitude is at
most 4,095. A lane covers at most 16 rows so even the sum of absolute
products fits signed 32 bits. Warp and block reductions use signed
64 bits, including partial sums. We have `A,B < 2^36/3` and
`C² <= AB < 2^69`. Return positive zero for `C=0`, including a
constant axis. Otherwise `2^-35 < z = abs(C)/sqrt(AB) <= 1`.

### A fast cast with an exact midpoint test

All three moments convert exactly to binary64. Form the rounded
product, its rounded square root and the rounded signed quotient
`w` with explicit nearest-even instructions. For unit roundoff
`u = 2^-53` the quantities are normal and

```text
(1−u)^(3/2)/(1+u) <= z / abs(w) <= (1+u)^(3/2)/(1−u).
```

The relative departure from 1 is below `4u`. Let `e` be the unbiased
exponent of the magnitude of `w`. It lies in [−35, 0]. The absolute
error is below four units of `2^(e−52)`. A binary32 midpoint has
low-29-bit residue `2^28` in this binade. Even at a power of two the
closest midpoint across the boundary is many units away. Cast directly
outside a conservative inclusive band of eight units about that residue.

Inside the band truncate the magnitude to the 24 leading significand
bits `q`. Compare the true magnitude to `(2q+1)·2^(e−24)` using

```text
C² << (2 · (24−e))    versus    A · B · (2q+1)² .
```

Use unsigned 128-bit arithmetic throughout, widening before multiplying.
The shift is at most 118. The right side is below `2^119` and the
left below `2^121` since `z < 4 · 2^e`. Equal positive norms permit
a linear test of `abs(C) << (24−e)` against `A · (2q+1)`. Both
fit within 61 bits. Break equality toward the even endpoint, carry
into the next exponent if necessary and restore the sign. A separate
device control forces the squared test on every nonzero score. The
[Python oracle](../../../../tests/gpu/experiments/cuda_spearman/check_center.py)
uses integer square roots and compares exact squared magnitudes at
the rounding boundary independently of the device estimate.

## Device results

GeForce RTX 4060 Laptop GPU, sm_89. Full mode checks the 7,056
[prior finite unary scores](../README.md) and 180 constructed cases
(15 frames × 3 profiles × 4 descriptors). Smoke and witness-only
modes overlap the full population. Inputs, descriptor IDs and target
ranks survived byte checks. The candidate rank words and the three
moments matched host reconstruction. The stock words on the prior kit
matched its original score archive. The final binary32 words and the
forced comparison matched the oracle for all 7,236 scores.

| Original 2,352 scores per profile | fp32 | mixed | fp64 |
| --- | ---: | ---: | ---: |
| Stock differs from nearest at its own result width | 1,146 | 349 | 411 |
| Stock sign reversals against nonzero C | 2 | 0 | 0 |
| Stock nonzero on true zero | 14 | 0 | 0 |
| Centered moments converted to float before finalizing, off nearest binary32 | 413 | 413 | 466 |
| Unscaled binary64 estimate differs from scaled binary64 result | 313 | 313 | 347 |
| Direct binary64 cast off nearest binary32 | 0 | 0 | 0 |

For the original fp32 frames the stock signed order split 50 exact
ties and reversed six pairs. In absolute order it split 182 ties and
reversed two pairs. Three stable absolute winners changed. Each order
comparison uses all 17,640 descriptor pairs within corresponding frames,
with earlier slots first on ties. There was no such change on this
original panel for correctly rounded binary32, or for the mixed and
fp64 native scores. Nearest-real differences alone do not establish
a violation of GAFIME's specified arithmetic.

### Why keep the constructed cases?

* The binary 1,980-row example gives 37/99 on two columns with different
  norms. Finalizing float-rounded moments splits that tie. Negated columns
  check sign symmetry.
* In the unequal-norm example the two positive moment triples are
  `(22615687166,22615687170,22615685146)` and
  `(22615687158,22615687170,22615685142)`. Both binary64 estimates have
  magnitude word `3fefffffd0000000`. The exact binary32 words differ,
  `3f7fffff` and `3f7ffffe`. No cast of that common estimate alone
  can return both.
* In each profile's 60 constructed scores a bare cast missed six.
  Two dots were zero, 38 used the guarded fast path, 16 needed a
  linear decision and four used the squared comparison. The inputs
  force both sides of the eight-unit cutoff and the maximum shift.
  Their frequency is intentional and has no workload interpretation.
* Even with correct single rounding, 12 signed and 24 absolute pairs
  out of 90 merged per profile. Six of the 15 winners changed in each
  ordering. No exact ties split and no strict pairs reversed. This
  does not establish statistical interchangeability with native
  scoring or with an exact comparator.

## Scope and cost

Each candidate uses a full 4,096-slot radix workspace, also for short
inputs. Static ptxas resources on this build were 80 registers/thread
and 16,576 shared bytes/block for float storage, 104 and 32,960 for
double. The separate control kernel used 40 registers and no static
shared bytes. A direct smoke run and three Compute Sanitizer smoke
checks returned identical CSVs. Memcheck and synccheck reported zero
errors. Racecheck used the `_ZN4s106` kernel-name filter and reported
zero displayed hazards. Its summary alone cannot establish the number
of kernels instrumented. No timing, graph, package, public workflow
or physical cross-architecture qualification follows.

[Build and replay instructions](../../../../tests/gpu/experiments/cuda_spearman/CENTERED.md)
give the exact boundary and reference dependencies.
