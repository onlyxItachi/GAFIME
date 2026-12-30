# Signed integer filters for FP64 permutation decisions

**Isolated research.** The filter applies only to the complete finite,
unscaled unary Pearson family described in
[the decision proof](signed-pearson.md). The ordinary scorer defines the reference decisions. The [recorded experiment](../../../docs/evidence/v1.1-signed-permutation/README.md)
checks those decisions. It supplies no end-to-end speed estimate. There is no product selector,
public ABI entry or package payload for this driver.

## What the GPU computes

The [standalone driver](cuda_signed_counts.cu) compiles the governing
CUDA precision implementation into its own translation unit to read
its private statistics without copying a struct declaration. It launches
the native target and feature statistics tables once, scores the original
columns and retains those moments across all permutations. The FP64
denominator is the rounded square root of the product of those exact
stored variance words. An ideal Pearson norm is not interchangeable
with this value near a tie.

The harness admits one to eight columns, three to 262,144 rows and up to
25 full row permutations with at most 4,194,304 candidate-row visits in
one fixture. Every permutation is checked for length, range and uniqueness
within that draw. Repeating an entire draw is legal. Duplicate report
IDs can carry different observations. Reports may omit competitors,
which still participate in the maximum. Only finite observations and
integer inputs from −128 through 127 are in the wire format. Encoding
a signed zero as zero discards its sign. The test makes no claim about
general floating-point quantization or null data.

The [count kernel](s61_counts.cuh) assigns one warp per column, one
256-thread block per draw. The native scoring kernels keep their own
launch policy. Two methods read the same little-endian words of four
signed bytes. One unpacks into scalar integers and the other uses signed
DP4A. Zero padding is explicit. At most 2,048 words reach a lane.
Its absolute partial is bounded by 2,048 × 4 × 128² = 2²⁷. The first
shuffle already uses 64-bit values. This matters at 262,144 rows where
an all −128 dot reaches 2³². Idle lanes in active warps still participate.

When every axis has at most two distinct levels, the third method stores
one bit per row and counts intersections with AND and population count.
Write the columns as x = a + uX and z = b + vZ with binary upper-level
indicators. With upper counts c and d and intersection I, the signed dot
is n·a·b + u·b·c + v·a·d + u·v·I. This includes constants because their
level difference is zero. A raw count is checked against an independent
row loop even if its coefficient is zero. All available arms must agree on
the full signed H, absolute K, hit masks and per-report unresolved columns.

## Compile each exactness test once

For a pair with dyadic means, let s be the sum of their denominator
shifts, P the product of their two variance weights and
K = |nH − AB|. The normalized magnitude J = 2ˢ K / n is an integer for
every possible bijection. Indeed, J is the magnitude of 2ˢH minus n
times the product of the two reduced mean numerators.

* If P ≤ 2^(106−s), the centered cross sum is exact for every eligible draw.
* If P > 2^(108−s), even J = 0 cannot satisfy the per-draw mass test.
* Between these limits form C = ceil(sqrt(P × 2ˢ)) by integer bisection.
  Now 2⁵³ < C ≤ 2⁵⁴, so J ≤ 2⁵⁴ − C implies J ≤ 2⁵³. The original
  inequality is equivalent to K ≤ floor(n(2⁵⁴ − C)/2ˢ).

The [host cut builder](s61_cut.hpp) computes that last inclusive limit
once per pair. It bounds P before expanding the product, making the
largest intermediate at most 2¹⁰⁸. Constant and non-dyadic pairs use
the ordinary conservative classifier. A zero norm gives the constant
score sentinel and never requires dividing by zero.

For each observation magnitude q, retain the original conservative miss,
hit and ambiguous regions. Within the ambiguous interval, binary search
for the first integer k with RN(RN(k/n)/D) ≥ q. For 0 < q ≤ 1 clamping
the final score cannot change this predicate. Both divisions are monotone
and k fits in 53 bits. The predicate is **only** used for ambiguous pairs
that pass the exactness test. Tiny positive thresholds use the entire
integer search space as ambiguous. A zero threshold is always hit, even
for constant competitors. A threshold exceeding one always misses.

A second GPU kernel combines these tests. A guaranteed hit discharges
that report, including any earlier ambiguity. Union the remaining
missing columns across reports and use the original native FP64 kernel
only for that subset on the original shuffled values. Compare only
against the unresolved cells for each report. The verifier then scores
all competitors through the same native table as an independent full-work
control. It checks every replayed score bit and every reported maxT
decision. A separate [Python oracle](check_signed_counts.py) tests all
signed null score words, denominators, explicit or implicit observations,
replay IDs, counts and corrected p-values against the fixed reduction
model. The ABI probe and the standalone fixture test different layers.
The standalone test does not validate graph dispatch or a production
device-side p-value accumulator.

## Signed features with a frequent level

For one feature choose its most frequent signed byte c. Resolve equal
frequencies by choosing the least byte. The same 256 counters that find
c and its frequency also determine the count of the upper endpoint and
whether the entire column consists of just the endpoints. The resulting
support S contains exactly the row indices where x differs from c.

For a **verified permutation** p of y, let B = Σ y and z[i] = y[p[i]].
The alternative count kernel evaluates

    T = Σ over i in S of (x[i] − c) × z[i]
    H = c × B + T

This is an integer identity. The coefficient on B follows from bijectivity.
Reusing B for a bootstrap sample, a tile with different rows or an
independently filtered target can be wrong. Neither the missing-value
contract nor the set of eligible draws expands. Every comparator still
uses the original cached unscaled FP64 denominator. In particular, equal
H does not imply equal native tie decisions in the ambiguous interval.

The [sparse gather](s61_sparse.cuh) packs a row in 18 bits and
(x − c) + 255 in nine bits. A column with no exceptions needs no target
loads. If the whole family is constant, one unused storage word keeps
the device allocation nonempty. A lane sees at most 8,192 exceptions of
absolute product at most 255 × 128, so even a prefix is bounded by
267,386,880. Widen to signed 64 bits **before** the first shuffle.
The total correction can exceed 2³² in either direction. The affine
offset is at most 2³² in magnitude and the reconstructed signed H is
bounded by 2³².

For s exceptions, each draw reads s four-byte entries and s signed
target bytes in the mathematical loop. This does not model cache lines,
sectors or the cost of an irregular gather. The packed DP4A route reads
two groups of ceil(n/4) words. For binary levels, two arrays of
ceil(n/32) words also suffice. Counts of logical operands do not order
their latencies. Original encoding, order construction and validation,
residency, gather locality, data reuse and fallback all matter. The
functional fixture deliberately runs every applicable method and
compares the signed count, centered magnitude, hit and replay masks
before consulting the same native fallback. It cannot choose a
profitable algorithm from exception count alone.

## Eliminate work across every bijection

The [pair classifier](s65_envelope.hpp) works before the first draw.
For signed bytes x and y, let A and B be the column sums. The extrema of
u = nH − AB occur at opposite and equal sorted orders. Crossing two
assignments changes H by (x₂ − x₁)(y₂ − y₁). Merging counts in the
256-value histograms gives the two extrema without a row sort.

For each nonconstant axis let g be the gcd of the differences from its
least value. Swapping two target assignments changes u by a multiple
of L = n·gₓ·gᵧ. Hence all possible magnitudes lie on two progressions.
Each runs downwards by L from the magnitude of a signed extremum,
stopping at zero or a positive remainder. A progression can contain
unattainable values. We retain the conservative answer in that case.
A constant axis uses magnitude zero.

Let C be the greatest certified K (−1 if none). For one descriptor
and one threshold the ordinary integer test misses below

    M = max(lo, min(exact, C + 1))

and leaves [max(lo, C + 1), hi) for native replay. All other
magnitudes hit. Both endpoints below M prove a universal miss.
For a universal hit both minimum residues must reach M and neither
progression may meet the replay interval. For an endpoint e and
left edge a ≤ e, the first term ≥ a is a + ((e − a) mod L).
A check at just one endpoint could skip a replay band between two
hit regions. [The independent Python model](signed_envelope.py)
checks the arithmetic progression separately on each decision interval.

Any universal hit settles that report. For each remaining report,
discard only universal misses. Form the union of unresolved
descriptors over these reports. A second sparse count arm computes
only that union and skips both kernels when it is empty. The control
run still performs every full dot, verifies sentinel locations for
pruned cells and compares hit masks, requested replays and the complete
native results. No candidate is removed based on a score tolerance.
