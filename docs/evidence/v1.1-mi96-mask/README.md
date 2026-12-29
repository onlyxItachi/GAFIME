# MI96 target masks and exact permutation decisions

[Static kernel comparison](isa/README.md) covers these six binaries.
The [earlier warm timing measurements](../v1.1-mi96-abi-timing/README.md)
used the fixed three-column walk at a different revision. They do not
measure the residue mask.

All six tested builds preserved the default score words and permutation
decisions **within their own backend** across 94 cases per build. A
300-row example shows why that distinction matters. On the RTX 4060
Laptop GPU the exchanged score was two binary64 steps lower. On the
Radeon 890M it tied. After 20 repeats the same inclusive comparison
returned **1/21 on CUDA and 1 on ROCm**.

These permutations are deliberate arithmetic controls. Twenty repetitions
of one map are not independent draws from a null distribution. The reported
fractions carry **no statistical evidence of association**.

The native ABI 1.1 gate `mask96g1` ran on 29 December 2026 at
`cd075088090adb7d467c542f627e9ce7759ac608`. The [raw receipt](mask96g1.json.gz),
[build records](source/pins.json) and [reproduction guide](REPRODUCE.md)
accompany the [offline replay](replay.py). From this directory with
Python 3.11 or newer, run

```sh
python3 -IB replay.py
python3 -IB checks.py
```

## What the mask changes

The experiment shortens the fixed 96-bin mixed-precision MI walk. Each
candidate and draw resolves the finite paired target support afresh.
For 256 threads and at most 2³² − 1 rows, bins 0 and 95 must be
occupied. In addition to residues 0 and 31 modulo 32, the mask allows
at most one more even and one more odd residue. Other supports keep the
ordinary walk. For example, 0, 1, 2, 32, 95 qualifies. Adding bin 4
introduces a second extra even residue and requires fallback.

The original thread `32*g + r` visits flat indices `96*x + y` with
`y mod 32 = r`. A single occupied column of that residue allows stride
768. A collision retains stride 256. The distinction preserves order
inside each thread. In the five-by-five fixture, the nonempty indices
in thread zero are 0, 512, 768. Grouping first by Y would visit
0, 768, 512 instead.

Four slots represent residue zero, the extra odd residue, the extra
even residue and residue 31. CUDA maps them to `8*slot + g`. HIP maps
them to `4*g + slot`. CUDA combines the parity subtrees before the
eight group roots. HIP combines groups first. The [host model](source/oracle.py.txt)
checks the ordered streams over all 96 possible X bins and compares the
resulting symbolic trees for the constructed eligible supports. Empty
leaves are omitted. This address calculation does not measure branch
activity or certify the generated floating-point instructions.

## Three distinct 300-row controls

The [client](source/residue.hpp.txt) gives raw endpoints 0 and 96 on
both axes. FP32 bin scales are exactly one and the upper endpoint
maps to bin 95. The original integer table has X bins down the rows and
Y bins across the columns.

| X bin | Y 0 | Y 1 | Y 2 | Y 32 | Y 95 |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 7 | 24 | 16 | 10 |
| 2 | 3 | 1 | 12 | 41 | 3 |
| 5 | 17 | 16 | 9 | 10 | 8 |
| 8 | 5 | 20 | 6 | 4 | 25 |
| 95 | 14 | 3 | 21 | 13 | 9 |

Each row sums to 60. The columns sum to 42, 47, 72, 84, 55. The
explicit permutation exchanges source blocks `[60, 120)` and
`[120, 180)` and leaves all other offsets fixed. The checker regenerates
each bijection and its gathered FP32 target, including the signs of
zeros. It verifies **every cell** of the joint table against the
opposite orientation.

| Population | Contiguous groups and opposite orientation | Expected mask route | CUDA p pair | ROCm p pair |
|---|---|---|---|---|
| X-major | Group by X, relabel X bins 2 and 5 | Collision | 1/21, 1 | 1, 1 |
| Y-major | Transpose counts within the original bin sets, relabel Y bins 1 and 2 | Collision | 1/21, 1 | 1/21, 1 |
| Axes swapped | Exchange the raw axes, relabel Y bins 2 and 5 | Fallback | 1, 1 | 1, 1 |

The swapped axes give Y support 0, 2, 5, 8, 95. The two extra even
residues force fallback. Each pair above is in original then opposite
orientation order. Each opposite table is a row or column permutation,
so real MI, the correction `8/300`, the zero clamp and the normalizer
`ln(5)` agree exactly. This integer identity is independent of numerical
tolerances.

The [20-draw check](source/threshold.hpp.txt) repeats the identity or
the exchange literally. Every identity draw reproduced the original
word. Every exchanged draw reproduced the opposite word on that build.
The inclusive maxT rule for these one-candidate families counts a hit
when the draw is at least as large as the observation. With zero hits,
`(1 + hits) / (1 + draws)` gives 1/19, 1/20 and 1/21 at 18, 19 and 20
draws. Otherwise all draws hit and the result is 1. A separate
three-draw control uses identity, exchange, identity. Its corrected
prefixes are 1, 2/3, 3/4 for a lower middle word and 1 throughout
otherwise.

## Host hypotheses and physical observations

Each pair contains the original and opposite **unsigned binary64 words**.
The host diagnostic used binary64 logarithms and backend-specific
expressions and reduction order. It predicted the direction of the
X-major difference on CUDA but underestimated its magnitude. Actual
device words alone determine the comparisons.

| Population | Backend | Recorded host calculation | Physical result across all three builds |
|---|---|---|---|
| X-major | CUDA | 4593561206708674301, 4593561206708674300 | 4593561206708674300, 4593561206708674298 |
| X-major | ROCm | 4593561206708674306, 4593561206708674306 | 4593561206708674304, 4593561206708674304 |
| Y-major | CUDA | 4593561206708674301, 4593561206708674299 | 4593561206708674301, 4593561206708674299 |
| Y-major | ROCm | 4593561206708674306, 4593561206708674305 | 4593561206708674306, 4593561206708674305 |
| Axes swapped | CUDA | 4593561206708674300, 4593561206708674300 | 4593561206708674300, 4593561206708674300 |
| Axes swapped | ROCm | 4593561206708674305, 4593561206708674305 | 4593561206708674305, 4593561206708674305 |

The separate **559-row** table uses the same X and Y bin sets as the
X-major example. Its raw counts are in `counts559` in the client.
The single-candidate CUDA host and device words were
`4593568587157738858` and `4593568587157738857`. Both ROCm words were
`4593568587157738855`. A four-candidate version adds a relabeling and
two features that individually exclude row 1 or 2 through infinity.
When an extra 4 or 3 appears at row 1, one candidate still qualifies.
Swapping that row with row 2 changes **which** candidate qualifies
without changing global target counts. The test compares scores,
full-family maxima and decisions before, during and after this swap.

## Boundaries of the evidence

The 94 cases include the earlier 56-case suite, eight distinct-rotation
controls, 20 four-candidate populations, six 300-row orientations, three
precision controls and a target-replacement sequence. They exercise
bins 38, 47, 1 and 94, additional odd and even residues together,
collisions in the endpoint and interior streams, 12 occupied columns
in four residues, excess residues, dense fallback, nonfinite inputs,
masked pairs, repeated offsets, hidden winners, target restoration
and invalid requests.

| Per build | Count |
|---|---:|
| Observation snapshots and score words | 174 and 3,539 |
| Sampled mixed scalar checks | 802 |
| Separately scored draw words | 2,846 |
| Schedule prefixes | 396 |
| Three-draw maxima and checked p-value words | 366 and 2,268 |
| Longer schedules' captured p-value words | 168 |

The largest absolute discrepancy against the sampled long-double
reference was 3.33 × 10⁻¹⁶ on CUDA and 1.11 × 10⁻¹⁶ on ROCm. The
2 × 10⁻¹³ bound applies only to scalar diagnostics. Comparisons within
each backend required exact words. No test uses an epsilon for ties.

Every observation compared eager execution and two graph requests.
A first successful graph launch can already report replay. The
permutation API returns no corresponding flag. HIP clears its graph
request on individual permutation draws. A graph request alone does
not establish a capture count, cache hit or particular kernel path.

This evidence covers these builds and devices through the synchronous
native ABI. It establishes no general cross-device equivalence, timing,
performance gain, installed Python qualification, release readiness or
change to the default.
