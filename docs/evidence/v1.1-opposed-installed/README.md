# Installed Core Spearman decisions at a compact column boundary

Both development wheels gave the same eager and compiled decisions in
`mixed` and `fp64`. Only A was on the reported shortlist. The negative
score of B on draw zero supplied the only hit in each of the first two
cases. The third case passed the 0.05 threshold with no hits.

| Observed A | A cutoff | Draw-zero magnitude of B | Hits | Corrected p | Detected |
|---|---|---|---|---|---|
| Strict exceedance | `0x1.fffffffff38aep-1` | `0x1.fffffffff4001p-1` | 1 | 2/21 | No |
| Inclusive tie | `0x1.fffffffff4001p-1` | `0x1.fffffffff4001p-1` | 1 | 2/21 | No |
| Strict miss | `0x1.0000000000000p+0` | `0x1.fffffffff4001p-1` | 0 | 1/21 | Yes |

## Construction

Use n = 524,291 rows, two unary features, Spearman, 20 permutations,
seed 7, one repeat and one reported candidate. Let p be the draw-zero
Fisher–Yates shuffle of the row indices. For each j, scatter k = n−1−j
to A[p[j]] and floor(k/2) to target[p[j]]. Set B[i] = i throughout.
For the strict exceedance exchange the values 0 and 50 in A. The tie
uses A unchanged. For the strict miss copy the target into A, making a
perfect positive control. These are synthetic arithmetic checks.

In doubled centered ranks, untied columns have squared norm
X = n(n²−1)/3. The paired target has Y = X−(n−1). Observed A cross sums
are Y−10,000, Y and Y. Only the last A has squared norm Y. Draw zero
puts descending pairs opposite B, giving cross sum −Y. Its magnitude
is strictly below the perfect cutoff since Y < X. All signed dot
products fit in 64 bits because n(n−1)² < 2⁶³.

The workers computed integer dot products and independently shuffled
each target for a separate public analysis with significance disabled.
All 84 signed cross sums and binary64 scores for the strict and tie
families match the [standalone AVX-512F controls](../v1.1-opposed-rank/README.md).
The checker compares squared correlations by integer cross multiplication
and separately compares both public score magnitudes to the observed
cutoff with inclusive equality. Each count gives (1 + hits)/21.
A coarse score check of 2×10⁻¹⁰ never enters either decision.

## Provenance and scope

The [installed comparison](../v1.1-compact-installed/README.md) identifies
the same wheels, built with rustc 1.100.1.

| Policy | Source | Tree |
|---|---|---|
| PH typed | `51529db7509b4986687c4bc6e70589b04a15a4b4` | `bbffd4ca110044cff0eea8c798625625805b0bae` |
| E ordered compact | `43d8dd1a3607aeadd1e7c8f9024afd67e90d3340` | `c845829880f622b646e4df44b190a6d0ab21d3d1` |

Four fresh Linux x86-64 processes ran on 2026-12-28 UTC with CPython
3.15.3, NumPy 2.5.5, two Rayon workers and AVX-512F available. With
24-byte table and 80-byte slot headers, two target orders and two typed
columns would exceed 16 MiB by 280 bytes. Keeping A typed and B compact
would cost 14,680,332 bytes. This models capacity. The public API exposes
neither slot hits nor the selected ISA or individual internal draw scores.
The public reanalysis uses the same numerical engine. These results do
not qualify other ISAs, bootstrap stability or performance.

## Offline replay

From the repository root with Python 3.11+ and its standard library, run

```sh
python3 -IB docs/evidence/v1.1-opposed-installed/replay.py
python3 -IB tests/release_measure/test_opposed_installed.py
```

[workers.json.xz](workers.json.xz) has SHA-256
`5de6ac1e6d00d0debbf097372a10311b8e8434a74d77117398e138e9c9567edb`.
It includes the fixture function as inert text, script and plan digests,
selected guard fields, original log and worker digests and normalized
records with process and machine identifiers removed. Each identity lists
source, tree, wheel, loaded extension and original build receipt in order.
The last three entries use SHA-256. Replay checks the normalized records
and the two linked archives. It executes no archived code, reads recorded
integer sums and scores, and cannot reconstruct the redacted originals
or independently authenticate earlier execution.
