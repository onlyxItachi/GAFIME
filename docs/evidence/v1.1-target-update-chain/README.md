# Target updates, cached ranks and implicit draws

On 29 December 2026 UTC, the three native builds on each GPU produced
**byte-identical results within that backend** across nine target states
and two independent schedule tests. All 10,392 matched ABI 1.1 p-value
slots agreed between GPUs. The underlying scores did vary by device.

| Device | Native build order | Recorded score terms | Significance calls | Returned p-values | Rejected offsets |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop · sm_89 | main → CM2 → SW1 | 7,456 | 976 | 13,856 | 72 |
| Radeon 890M · gfx1150 | main → HM3 → SW1 | 5,772 | 732 | 10,392 | 54 |

Counts are per build. Each build ran in a fresh process on device 0.
All six exercised ABI 1.0 and the fp32, mixed and fp64 routes of
ABI 1.1. Each covered 36 resident target states and 36 rejected short
updates. The optional ABI 1.0 significance symbol exists on CUDA only.
HIP legacy coverage ends at scoring, graph replay and target changes.

[Reproduction](REPRODUCE.md) · [Source and artifact digests](manifest.json) ·
[Native client](chain.cpp.txt) · [Row-index generator](draws.py.txt) ·
[Original output](records.xz) · [Reader](replay.py) · [Negative controls](checks.py)

## What the comparisons cover

| Role | Revision | Change under observation |
|---|---|---|
| main | [4749185335](https://github.com/onlyxItachi/GAFIME/commit/4749185335e6c4c42d72e940a3028f11a61ddccd) | Common starting point at capture |
| CM2 | [8741c80b61](https://github.com/onlyxItachi/GAFIME/commit/8741c80b615238910a020ecff42185e94037f9ef) | CUDA constant-target MI fill and direct caller transfer |
| HM3 | [7f7c178c25](https://github.com/onlyxItachi/GAFIME/commit/7f7c178c25e5236e092402dedf4e8697669f9d46) | HIP constant-target MI fill and prefix scan |
| SW1 | [2d0980bd50](https://github.com/onlyxItachi/GAFIME/commit/2d0980bd50dbde79e4856b442b68fc79566ec832) | Direct Fisher–Yates swaps of stored target words |

For related studies see the [CUDA transfer controls](../v1.1-cuda-borrow-mi/README.md),
[HIP target scan](../v1.1-rocm-target-scan/README.md) and
[implicit draws](../v1.1-implicit-draws/README.md). These runs checked
combined behavior. They did not measure latency, installed Python
workflows, other architectures or release artifacts.

## Replacing a target on one handle

Four unary features span 128 rows, the lower bound of the
[Spearman target-rank cache](../../gpu-spearman-target-rank-cache.md).
Three sign columns follow bits 0, 1 and 2 of the zero-based row index.
A fourth feature is one on the final row and signed zero elsewhere.
Candidate order is bit 0, bit 1, final-row indicator, bit 2. The metric
slots are MI96, Spearman, Pearson, MI96 and R². Both MI slots must
have identical bits.

The caller repeatedly uses the same runtime-allocated, page-locked
target buffer. The client checks the pointer attributes and immediately
overwrites the buffer with quiet NaNs after every successful upload or
update. Subsequent scoring and significance must still use the installed
target. The final check reads back the poison. The fixture tests this
caller lifetime for these inputs and synchronous operations.

| Stage | Operation | Target |
|---:|---|---|
| 0 | Upload | One on odd rows, both signs of zero on even rows |
| 1 | Update | Alternating pairs of positive and negative zeros |
| 2 | Update | Negative of feature 1 |
| 3 | Update | Constant seven |
| 4 | Update | One on the final row, signed zeros elsewhere |
| 5 | Update | Twice feature 0 plus feature 1 |
| 6 | Update | Return to stage 0 |
| 7 | Upload | Repeat stage 1 |
| 8 | Upload | Return to stage 0 |

Ordinary eager results must match two graph executions and four fresh,
single-candidate scores. The single-candidate route is ineligible for
rank sharing. A one-row-short update must reject and preserve the
result. Every valid significance prefix is followed by another exact
restoration check. The client also checks row identity, flags, finite
outputs, duplicate slots and positive-zero results for flat targets.
The shape exercises cache eligibility. No internal cache counter was
recorded.

## Testing the null maximum

Only candidates 0–2 receive p-values. All four candidates compete in
each metric's maximum. In order, the six explicit draws gather the
minimum everywhere, choose extremes by row bit 3, choose them in
reverse by bit 2, use the identity, swap adjacent rows, then gather
the maximum everywhere. The first, second, third and last gathers
repeat source indices. These are ABI controls with replacement. Only
the two bijections preserve every source row.

At stage 0, draw three gives the hidden fourth candidate Pearson and
Spearman of −1 and the same MI as the observed first candidate.
The first three candidates all have absolute scores below 0.5 in this
draw. The inclusive result for candidate 0 after three draws is **2/4**
on every metric. Omitting the hidden candidate would give **1/4**.
A separate two-draw control ends with offset 128, beyond the last
valid row. Rejection must leave all 15 p-value sentinels untouched.

Three implicit shuffles and their explicit row-index counterparts
exercise the same handle. For every prefix the reader reconstructs
the full-family maximum from separately uploaded fresh draw scores.
Pearson and Spearman use absolute value. MI and R² are nonnegative.
A hit includes equality. The reader requires the exact result word of
`(hits + 1) / (draws + 1)` in the result precision. This comparison
uses device scores for ties, independently of the host score tolerance.

## A separate integer check at 129 rows

Each of eight binary columns has 64 positive ones and 65 negative ones.
The target has 63 of each sign and three zeros, including a negative
zero. Under bijections every Pearson score has the same mathematical
denominator, `sqrt((129 - 1/129) × 126)`. The signed observed dot
products are `8, −12, 16, −20, 24, −28, 32, −36`. The reader computes
integer numerators from the positive row sets and counts prefix hits
using the maximum absolute numerator, independently of any GPU result.

| Seed mixer | Seven successive integer maxima |
|---|---|
| ABI 1.1 | 14, 18, 14, 18, 14, 26, 22 |
| CUDA ABI 1.0 | 18, 26, 30, 18, 18, 22, 10 |

The seeds were chosen to give varied outcomes and keep the maxima
at least two numerator units from every threshold. Each route checks
every prefix with both implicit shuffles and explicit index gathers.
The 128-row case separately tests equality.

## Numerical scope

The host checks every recorded observation and fresh null term against
integer moments, doubled average ranks or contingency counts. All
distinct labels here occupy distinct bins at 96 bins. MI subtracts
`(active_x − 1)(active_y − 1)/(2n)`, clips at zero and divides by
`ln(min(active_x, active_y))` when both axes vary. The absolute limits
of 2 × 10⁻⁶ for 32-bit results and 2 × 10⁻¹² for 64-bit results allow
small arithmetic and logarithm rounding differences on these bounded
inputs. The limits apply only to analytical score checks. Exact
comparisons of words, inclusive decisions and positive zeros use no
tolerance. See the [precision contract](../../precision-contract.md).

| ABI 1.1 profile | Largest host error, CUDA | Largest host error, HIP | Distinct score words across GPUs | Largest absolute GPU gap | Matching p-value words |
|---|---:|---:|---:|---:|---:|
| fp32 | 4.77 × 10⁻⁸ | 2.61 × 10⁻⁷ | 90 / 1,864 | 2.68 × 10⁻⁷ | 3,464 / 3,464 |
| mixed | 1.39 × 10⁻¹⁷ | 1.11 × 10⁻¹⁵ | 67 / 1,864 | 1.11 × 10⁻¹⁵ | 3,464 / 3,464 |
| fp64 | 1.39 × 10⁻¹⁷ | 1.11 × 10⁻¹⁵ | 67 / 1,864 | 1.11 × 10⁻¹⁵ | 3,464 / 3,464 |

Legacy host errors peaked at 4.77 × 10⁻⁸ on both GPUs. The typed
comparison counts one matching build pair because the three records
within each backend coincide. Counts include repeated targets, related
prefixes, duplicated MI slots and both graph settings. They describe
this fixture only. Other inputs can change a comparison at a numerical
tie. This evidence establishes no general cross-device determinism or
statistical inference for the explicit gathers.
