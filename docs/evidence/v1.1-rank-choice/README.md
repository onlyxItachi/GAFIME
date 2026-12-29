# A Core Spearman rank choice changes a public decision

Three historical installed Core wheels ran the same
[probe](../../../tests/release_measure/core_rank_selection.py) on Linux x86-64.
For both mixed and fp64, **neither reduction meets both checks here**. Q and H
preserve the strict mathematical winner but exceed the [published scalar
regrouping tolerances](../../precision-contract.md). R follows row order here
and loses the strict winner. Its rounded observed cutoff also changes a
separate maxT decision. This is a constructed counterexample.

| Wheel source | Unary top ID | Draw-zero hit | p at 1 draw | p at 20 draws | Signal at 20 |
| --- | ---: | --- | ---: | ---: | --- |
| Q `a1865700e3764b4a909a60dc12b3c063e67747c7` | 1 | yes | 1 | 2/21 | no |
| H `79300e24be4ff08fb37abde64e778651c9b4a367` | 1 | yes | 1 | 2/21 | no |
| R `f26a7d82a26f0cff5a10143472c0f1851d74efeb` | 0 | no | 1/2 | 1/21 | yes |
| Exact rank geometry | 1 | yes | 1 | 2/21 | no |

## Recheck offline

From the repository root, Python 3.11+ can check the original worker hashes,
identities, recorded moments, signed tops, absolute maxima, inclusive counts
and decisions without GAFIME. Use the fixture revision
`30dc2ef91c781345115f19966422ca151c4a12c5` for the optional source comparison.

```sh
d=docs/evidence/v1.1-rank-choice
python3 -IB "$d/audit.py"
python3 -IB "$d/audit.py" --check-sources . --restore recovered-choice
OPENBLAS_NUM_THREADS=1 python3 -IB "$d/audit.py" --full
```

The second command creates a new directory with byte-exact Q.json, H.json and
R.json. The third adds NumPy and regenerates the seed-7 SplitMix64 words,
Fisher–Yates swaps, little-endian target hashes at both widths, integer
moments and binary64 models for all draws. Use `--draw 0` for just the
observations and first draw. The model uses a left fold and a separate
grouping with two alternating eight-lane accumulators, halving reductions
and three scalar tail rows. It checks each lane's absolute sum before using
an exact integer subtotal. All observed and replayed score words match their
respective models here. This agreement cannot identify a particular runtime
ISA or prove what happened inside each native permutation.

## Arithmetic and the two fixtures

Let n = 524291, i start at zero, and y = floor(i/2). All input integers are
exact in either storage width. Use doubled centered midranks, so the three
moment sums are in quarter units. For i the rank is u = 2i − (n−1). For y
it is v = 4y + 1 − (n−1), subtracting one more for the final singleton.
Each pair average removes two units of squared deviation and preserves its
dot product with the averaged vector. Thus

- X = Σu² = n(n²−1)/3 = 48039220663549960.
- Y = Σv² = Σuv = X − (n−1) = 48039220663025670.

First score columns (i, y, 0) against y. Their exact squared strengths are
Y/X, 1 and 0. Q and H report `0x1.fffffffff4001p-1` for column zero. The
row fold on (u², v², uv) gives (48039220663441792, 48039220662539392,
48039220663344784). Its quotient before clamping is `0x1.00000000081b5p+0`.
R reports 1, tying column one and leaving ID 0 first. The public gap
5.456857188335107e−12 exceeds 1e−12 for mixed and 2e−12 for fp64.

For maxT, use only (i, foil). The foil is the first shuffled target with
indices 13731 and 109852 exchanged. The two original values there are 0
and 64. ID 0 wins the observation in every wheel and is the only reported
significance row. The null maximum still covers **both** candidates.
On draw zero the foil's squared strength is (Y − 256²)²/Y², since swapping
two doubled ranks loses their squared difference in the dot product.
The integer inequality X(Y − 256²)² > Y³ makes this a strict exceedance.
ID 0 alone misses. All three wheels give the same draw-zero maximum
`0x1.fffffffffd000p-1`, between the two observed cutoffs. Every later draw
misses. Across the 40 replayed scores per profile, 39 differ between Q and
R. The maximum differs on 19 draws. **The hit changes on draw zero where
the maximum agrees.**

The named Spearman top uses signed order. MaxT uses magnitude, counting
maxima ≥ the observed magnitude with no epsilon. The corrected fraction
is (1 + hits)/(1 + draws). Thresholds are 0.5 for one draw and 0.05 for 20,
both inclusive. Fresh eager and compiled reports agreed. A separate
no-significance plan replayed each shuffled target and restored y. Its
explicit maxima reproduce both public prefix decisions. Individual internal
draw scores were not exposed. The engineered foil precludes an inference
about discovery quality or false-positive rates.

## Bound and scope

Averaging tied ranks cannot increase n(n²−1)/3. Cauchy–Schwarz gives the
same upper bound on the sum of absolute cross products. With exact
half-rank inputs and center, binary64 therefore represents every product and
partial sum in quarter units through n = 300079. The bound goes from
9007111872364320 there to 9007201920070640 at 300080, crossing 2⁵³.
This is a sufficient limit. It predicts no particular error above it.
The doubled rank sum n(n−1) still fits exactly at the tested n, so knowing
the center alone cannot settle the grouping question.

Q uses the original covariance reduction. H uses an exact complete-rank
center and retains its centered grouping. R switches to a row fold above
the bound here. Q and H differ in additional code, including draw reuse.
The agreement on these inputs establishes neither universal parity nor a
fix. Keeping the previous grouping above the bound preserves the measured
tolerance issue here. Changing grouping can change API decisions. These
results authorize no policy, production or performance change.

## Provenance

`workers.json.xz` stores the three complete JSON outputs and a path-free
projection of build receipts, source trees, wheel and extension hashes,
driver identities, tool versions and guard records. The guard data include
the recorded job names, limits, UTC intervals, sample counts, exit status
and digests of the corresponding original log and budget lines. Wrapper
digests describe files at archival time. The digest of the packed archive
is pinned in `audit.py`.

Each wheel came from a separate source archive and clean Cargo target with
incremental compilation disabled, Maturin 1.16.0, locked offline release
build, rustc 1.100.1, CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. The
runner checked installed package Python files and the loaded extension
against the wheel. Each guarded worker used isolated Python, CPUs 2 and 3,
two Rayon threads, one OpenBLAS and Polars thread each, and analysis cache
size one. Each ran both profiles with one repeat. The archive excludes
wheels, binaries, local paths and unrelated workstation telemetry.
