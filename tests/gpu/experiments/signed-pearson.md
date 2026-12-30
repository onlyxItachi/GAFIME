# Preserving CUDA FP64 permutation decisions with signed integer dots

[The oracle](signed_pearson.py) filters comparisons for a fixed family of
unscaled unary Pearson candidates. It can certify a hit or miss without
forming a rounded covariance. Unresolved cells retain the governing reduction.
This CPU model makes no speed, GPU execution or dispatch claim. The previous
warp and DMMA reductions remain excluded from significance.

## Contract and source

The model follows GAFIME commit [18624e9a](https://github.com/onlyxItachi/GAFIME/tree/18624e9a5aa48257295791962ab651b742b9ec90).

* [CUDA launcher](https://github.com/onlyxItachi/GAFIME/blob/18624e9a5aa48257295791962ab651b742b9ec90/src/cuda/precision_launcher.cu#L931-L946)
  selects the finite unscaled unary route. Lines 1631–1665 and 1866–1928
  shuffle the original target, retain its statistics on bijections and
  test every reported observation against the maximum over the whole family.
* [Kernels](https://github.com/onlyxItachi/GAFIME/blob/18624e9a5aa48257295791962ab651b742b9ec90/src/cuda/precision_kernels.cu#L484-L532)
  use the cached means and sums of centered squares (lines 272–404), signed
  correlation and clamp (151–184), finite absolute strength and inclusive
  exceedances (1436–1487).
* [ABI helper](https://github.com/onlyxItachi/GAFIME/blob/18624e9a5aa48257295791962ab651b742b9ec90/src/common/gpu_abi_impl.hpp#L65-L108)
  specifies ABI 1.1 seed mixing, Fisher–Yates and the corrected p-value.

Require original FP64 storage values that already equal integers in
[−128, 127], 3 ≤ n ≤ 262144, and a complete fixed family. Never quantize.
Require finite resident features across the whole matrix, including
unreferenced columns, and a complete finite target. The model only sees
the participating columns. Check this broader condition at the launcher.
Use the exact native 128- or 256-thread lane order, halving tree, cached
original moments, compiled contraction behavior and supplied observations.
The fixtures use seed 201 with no explicit offsets unless labeled synthetic.
Repeated draws count independently. Only full bijections are eligible.

Fall back to the governing implementation for any unproved premise, including
other metrics, screening, scaled covariance, changed moments, stale buffers,
repeated indices within a draw or a different seed schedule. Standalone
fixtures raise on invalid inputs. A device implementation must also retain
generation checks, target restoration, memory limits, graph and stream order,
error propagation and the complete existing ABI validation.

## Decision rule

For one column X and permuted target Z let A = ΣX, B = ΣZ, H = ΣXZ and
K = |nH − AB|. The exact centered dot has magnitude K/n. Keep the actual
D = RN(sqrt(RN(Sxx · Syy))) from the original native moments. Equal support
does not imply equal D. Use a certified constant's score of positive zero
directly. Otherwise require 1/4 ≤ D ≤ 8 · 128² · n.

For supplied observation strength q in [2⁻⁵⁰⁰, 1], precompute the following
per descriptor and threshold. RN means binary64 nearest with ties to even.

~~~text
t = RN(RN(q · D) · n)
b = ceil(t)
G = ceil(n / 128)
K < b − G     certified miss
K ≥ b + G     certified hit
otherwise     unresolved
~~~

Use signed 64-bit arithmetic for both cuts, including b − G when negative.
Zero and nonfinite observations always count as hits for this finite family.
The latter have native strength −∞. A finite magnitude above one misses.
A positive observation below 2⁻⁵⁰⁰ leaves nonconstant competitors unresolved
by the cut. They require the dyadic rule or native replay.

OR all competitors at each threshold. If no certified hit exists, replay
**every** competitor still unresolved after the optional dyadic test,
including unreported descriptors. Share a replay across thresholds only within the same draw.
If subset replay cannot reproduce the exact governing arithmetic, replay
the entire draw. Accumulate each threshold independently and retain
(hits + 1)/(draws + 1). No ranking, signed score or stability result can
be obtained from the decision alone.

## Error and width proof

Set M = 128, u = 2⁻⁵³. Every partial raw sum fits exactly in FP64. A
65,536-row signed dot tile has absolute mass at most 2³⁰, including the
−128 endpoint. Reset each INT32 accumulator between tiles, widen before
merging and never saturate. |H| ≤ 2³² and K ≤ 2 M² n² ≤ 2⁵¹. Cast
ceil(t) to signed INT64 before adding the guard. At the upper bound
t ≤ 2⁵³ but b + G need not be exactly representable in binary64.

The rounded mean has absolute error ≤ Mu. An exact or rounded centered
value has magnitude ≤ 2M and subtraction adds ≤ 2Mu error. Nonzero means
are at least 2⁻¹⁸ in magnitude. RN preserves the resulting 2⁻⁷⁰ lattice
for subtraction, and the 2⁻¹⁴⁰ lattice for products and partial sums.
The D and q gates keep divisions and threshold products normal or zero.

Each centered product changes by at most 12 M²u by telescoping the two
operand errors. A term encounters at most
d = ceil(n/T) + 1 + log₂(T) ≤ 2056 rounding stages. This allows a separate
multiply and add or local FMA. The exact absolute product mass of the
rounded residuals is at most 4 M²n. Expanding the rounding factors on
each term bounds the reduction error by this mass times γ = du/(1−du).

Let V be the absolute value of the native rounded quotient **before**
clamping. Clamping preserves its comparison with q ≤ 1. In integer units,
the combined score and threshold errors satisfy

~~~text
|nDV − K| + |t − nDq|
  ≤ (Mn)² · [12u + 4γ + 4(1+γ)u + 8((1+u)² − 1)]
  ≤ (Mn)² · (4d + 46)u
  ≤ n · 8270 / 2²¹ < n / 128 ≤ G.
~~~

The third term accounts for rounding the division, the fourth for both
threshold multiplies. The second inequality uses γ ≤ (d+1)u. Thus
K − G ≥ t suffices for a hit, and K + G < t for a miss. Integral K and G
give the signed cuts above. For these guarded cuts (positive D and
2⁻⁵⁰⁰ ≤ q ≤ 1), 2G < n leaves at most one unresolved H on each sign
branch of nH − AB per descriptor and threshold. Many competitors or
draws can still land on those H values.

## Exact reconstruction for dyadic centered dots

The integer filter retains the governing denominator D even when an
ambiguous cell's numerator admits a shorter computation. For each signed
integer axis reduce its exact mean A/n to p/L. Require L to be a power
of two. The native mean is then exact, and each centered element is
`(L·x − p)/L` with an integer numerator of magnitude at most 255·L.
The storage, subtraction, products and accumulations remain far above
the subnormal range except for exact zeros.

With Q the raw sum of squares, the squared norm of the integer numerators
is L·W, where W = L·Q − p·A. All terms of W fit in signed 64 bits, since
Q ≤ 2³², |A| ≤ 2²⁵, |p| ≤ 2²⁵ and L ≤ 2¹⁸. To qualify two axes require

~~~text
0 < Wx · Wy ≤ 2^(106 − log₂(Lx) − log₂(Ly)).
~~~

Use a checked wide product or an equivalent proven conservative test.
Wx·Wy can exceed 64 bits. The checker uses Python integers. For any
permutation, Cauchy–Schwarz now bounds the **sum of absolute products**
of the two integer numerator vectors by 2⁵³. Every individual product,
lane prefix and tree partial sum has that same bound. Each is exact in
binary64 after scaling by 1/(Lx·Ly). Neither a split multiply/add nor FMA
can change this dot. Each axis's own rounded variance is still taken
from the native computation.

### A second check for a single draw

If both axes qualify as dyadic but their product bound is too large,
let s = log₂(Lx·Ly) and J = K·2^s/n. In scaled integer units, let P be
the sum of positive products and N the magnitude of the negative sum.
Then |P − N| = J and Cauchy–Schwarz gives P + N ≤ √(2^s·Wx·Wy).
Every individual product, lane prefix and tree partial belongs to
[−N, P]. Thus max(P, N) ≤ (√(2^s·Wx·Wy) + J)/2. Requiring this upper
bound to be at most 2⁵³ certifies exact arithmetic for this draw.

~~~text
J ≤ 2^53    and    Wx · Wy ≤ floor((2^54 − J)² / 2^s).
~~~

Form nH − AB in signed INT64 and take its magnitude before widening and
shifting. Use checked unsigned 128-bit intermediates for K·2^s ≤ 2⁸⁷,
Wx·Wy ≤ 2¹⁰⁰ and the squared right-hand numerator ≤ 2¹⁰⁸. Require exact
division by n and check J before subtraction. A right shift implements
the floor without materializing 2^s·Wx·Wy, which can exceed 128 bits.
The model caches (s, Wx·Wy) per pair and checks an unresolved descriptor
at most once per draw. A declined check proves nothing about rounding
in any particular reduction order.

Under either certificate the absolute governing numerator is exactly K/n. Given a
still-undecided threshold the checker computes `min(1, RN((K/n)/D))`
once per eligible competitor and draw. Keep the shown evaluation order.
Replacing D with the ideal norm can change ties even in this subset.
If an exact result settles a threshold, that threshold needs no further
replays. Unresolved competitors for all other thresholds still use the
stored native reduction. `refine=False` disables both exactness checks.
It keeps the integer cuts and replays any unresolved comparisons.

A sufficient bound for an axis of range R follows from the variance
bound R²/4. Its squared integer norm is at most n·L²·R²/4. Thus for
power-of-two n, all nonconstant signed INT8 pairs through 8192 rows and
all nonconstant range-one integer pairs through 262144 rows qualify.
The test can also accept unequal ranges and reduced denominators for
larger signed examples within the study cap. It makes no claim for
all dyadic data, much less arbitrary FP64 inputs.

## Reproduce and inspect

With the files beside the repository's existing GPU experiment scripts,
run the following from a trusted source checkout using Python 3.11+.
For a separate working directory, put the pinned experiment directory
on PYTHONPATH and use the local checker path. Python 3.13+ provides
native math.fma. The earlier exact-rational emulation is slower.

~~~sh
p=tests/gpu/experiments
python3 -B "$p/check_signed_pearson.py" --smoke
python3 -B "$p/check_signed_pearson.py" --wide --trace
~~~

[The checker](check_signed_pearson.py) verifies LF-canonical SHA-256 pins
for the four governing source files, both imported helpers and the historical
receipt. It reuses the existing permutation generator, ideal comparator and
tree model. It verifies all cell decisions against a full replay, recomputes
K from integer-centered vectors, and bounds both errors with exact rational
arithmetic. The ideal comparator is diagnostic only.

Each JSONL case counts unresolved threshold/descriptor pairs, draws that
need replay, and distinct replayed cells summed over draws. Trace mode
retains raw H, K, all signed modeled scores, per-threshold decision strings
in descriptor order (0, 1 or ?), refined flags, exact and replayed IDs and final hits.
The `eligible` flags describe the all-draw bound. `draw_exact` and
`draw_exact_scores` identify the subset of exact reconstructions that
required the second check. Full audit
also scores all competitors independently of this accounting. The input budget
bounds n × family width × draws at 2²² with at most eight columns and
25 draws. Original scores, replay and independent audit add work.

* At n = 9 with X = (e₀, e₇) and Y = e₀, implicit draw index 1 gives
  both K = 1. The 256-thread FMA model yields magnitudes
  0x1.fffffffffffffp-4 and 0x1.0000000000000p-3. Only the latter reaches
  descriptor 1's observed 1/8. Keeping the first tied maximum loses a hit.
  On draw zero, descriptor 1 alone reaches descriptor 0's threshold.
* For the historical n = 517 one-hot, negative and constant-five fixture,
  K is 345 or 172 on each nonconstant column. The expected 17 certain misses
  leave eight draws and 16 cells to replay. Check the [archived CUDA prefixes](https://github.com/onlyxItachi/GAFIME/blob/18624e9a5aa48257295791962ab651b742b9ec90/docs/evidence/v1.1-pearson-ties/main-cuda.json)
  from 875ee932. Native hits were zero for the one-hot column, ideal hits
  eight. This archival check does not qualify a new device binary.
* The three-row exhaustive, repeated-order and wide identity/reversal cases
  are synthetic bijections. The 32-row control reuses the historical
  ideal_tie support from a8814286. The 521-row controls exercise signed
  nonbinary inputs under both tree widths and both contraction models.

### Synthetic wide controls

* At n = 16384, X has 8193 zeros then 8191 copies of 127. Rotate by 4096
  to obtain Y. The identity draw has 4095 overlapping highs and nH − AB
  equals −127². Each squared integer norm is 127²·2¹⁴·(2²⁶ − 1) > 2⁵³.
  Adding J to that bound gives 127²·2⁴⁰ < 2⁵⁴, so the draw qualifies.
  Realigning Y makes J itself exceed 2⁵³. At the predecessor of one the
  model replays the native reduction.
* At n = 32768, X and Y are −128 except at rows 128j for 0 ≤ j < 255
  where both are 127. Set Y[1] and Y[2] to 127 too. For T = 128,
  lane zero accumulates 255 copies of a = 255²·32513·32511 followed by
  b = 255²·255·257, in units of 2⁻³⁰. Both equal 3 modulo 4.
  Prefix 131 is below 2⁵³. Prefix 132 exceeds it but is divisible by four.
  Each remaining addition rounds up by one. The other lane sums are exact
  multiples of 256 and the tree stays below 2⁵⁴ with exact additions.
  The resulting numerator K/n + 124·2⁻³⁰ retains the identity hit.
  Using K/n unconditionally loses it. T = 256 splits the long lane
  into 128a and 127a + b, both below 2⁵³, and recombines them exactly.
  The geometry-independent checks conservatively replay both cases.
* Keep X and the same Y support, now encoded as zero and one.
  The cross-product qualifies under the all-draw bound. For T = 128
  lane zero's X squares equal 1 modulo 4, reversing all 124 rounding
  directions. Native Sxx is below its ideal value by 124·2⁻³⁰.
  Replacing D with the ideal norm now loses an identity hit even with
  the exact cross-dot.

Before considering dispatch, verify the complete real device path against
the original kernel, including hidden winners, clamp edges, every prefix,
target replacement and restoration, graphs, packing cost and worst-case
all-ambiguous workloads. Neither the proof nor retry counts establish speed.
