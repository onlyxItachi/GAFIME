# One shuffled column can change a Core Spearman maxT decision

Changing just the reduction order of the second column **during draws**
changed the 20-draw p-value from **2/21 to 1/21** on AVX2 and AVX-512F
in a constructed strict exceedance. AVX-512F also lost a mathematical tie
in a separate control. Both observed scores and every first-column score
stayed fixed within each comparison. The [earlier installed witness](../v1.1-rank-choice/README.md)
changed the observed cutoff. This standalone native experiment isolates
a change in the null maximum.

## Results

The family contains two unary columns. Only column 0 wins the observation.
Each draw contributes its larger **absolute** score across both columns,
including column 1 even though it was outside the shortlist. Draw zero is
the only possible hit in these records. Its column 1 score is negative.
Its magnitude must reach or exceed the observed cutoff, with no epsilon.

| Case | Original rung | Observed cutoff | Original draw-zero maximum | Original p | Injected p |
|---|---|---|---|---|---|
| Strict | SSE4.2 | `0x1.fffffffff68c7p-1` | `0x1.fffffffff53cfp-1` | 1/21 | 1/21 |
| Strict | AVX2 | `0x1.fffffffff38aep-1` | `0x1.fffffffff4001p-1` | 2/21 | **1/21** |
| Strict | AVX-512F | `0x1.fffffffff38aep-1` | `0x1.fffffffff4001p-1` | 2/21 | **1/21** |
| Tie | SSE4.2 | `0x1.fffffffff701ap-1` | `0x1.fffffffff53cfp-1` | 1/21 | 1/21 |
| Tie | AVX2 | `0x1.fffffffff4002p-1` | `0x1.fffffffff4001p-1` | 1/21 | 1/21 |
| Tie | AVX-512F | `0x1.fffffffff4001p-1` | `0x1.fffffffff4001p-1` | 2/21 | **1/21** |

The injected draw-zero maximum is `0x1.fffffffff2ff7p-1` throughout.
The corrected fraction is `(1 + hits) / 21`. At the inclusive 0.05
threshold, one hit gives no signal and zero hits give a signal.

**Exact rank geometry gives one hit in both fixtures.** The original
SSE4.2 reduction already misses both. In the tie case the original AVX2
observation is one binary64 step above the maximum, also missing the hit.
Preserving a particular rung preserves its existing discrepancies. These
cases warrant separate checks of same-rung parity and mathematical accuracy.

## Construction and independent comparison

Let n = 524291 and i = 0,…,n−1. Apply GAFIME's seed-7, draw-zero
Fisher–Yates schedule to the index array i to obtain p. Its derived seed
is `0x6dcd50c7f3edc106`. For each j let k = n−1−j and set

* target[p[j]] = floor(k/2)
* column0[p[j]] = k, exchanging values 0 and 50 in the strict case only
* column1[i] = i for every i.

The first shuffle therefore produces descending paired target values
opposite the ascending second column. Each subsequent draw restarts
from the original target with its own derived seed. Both input widths
represent every raw integer exactly. The probe verifies equal binary64
ranks from binary32 and binary64 storage, including fresh ranks against
the shuffled target-rank replay in all 20 draws per case.

In doubled centered ranks, each column has squared norm
`X = n(n²−1)/3 = 48039220663549960`. Averaging the target's adjacent
positions removes two squared units per pair, giving
`Y = X − (n−1) = 48039220663025670`. The final singleton keeps its
original rank. Each dot product shares the denominator √(XY), so absolute
integer cross sums suffice to order magnitudes exactly. All sums fit i64
since `n(n−1)² < 2⁶³`.

The observed column 0 cross sum is Y in the tie case. Exchanging 0 and
50 costs 100 × 100 doubled units, giving Y−10000 in the strict case.
On draw zero column 1 gives −Y in both cases. Column 0 alone misses.
All 19 later maxima miss in the recorded integer and floating controls.

## Scope and isolation

The probe uses revision `e82ce25427b4de343bc258110bc509957df6c8ae`,
tree `eb67b81f97f435e1ee98b1910e869c1e4b09dcac`. It appends the
fixture and selected original seed, shuffle, ranking and p-value
functions to a private copy of the unmodified covariance module.
The ordinary arm calls the original typed two-pass rungs. On this host
the probe checked automatic dispatch against AVX-512F for every score.

At this population the original compact adapter declines direct reduction
and its caller decodes the codes into binary64. The probe checks that
decline and the exact decoded values. Only for column 1 in null draws
does the fault arm invoke the historical generic compact kernel with one
accumulator, bypassing the normal guard. Its three moments and score
match the scalar two-pass implementation by bits for every affected
draw. The fault belongs exclusively in this isolated control. Enabling
it for significance would change a user-visible decision even with an
unchanged observation.

A two-worker ranks-only plan with two live target orders, a 24-byte
table and two 80-byte slots needs 14,680,332 bytes with a typed first
column and compact second. Two typed columns need 16,777,496 bytes,
280 above the 16 MiB budget. This models the eligible placement.
The native probe itself runs serially and enumerates both candidates
explicitly. It exercises neither the cache planner nor installed
reporting. These engineered examples estimate no discovery rates.
They do not qualify a new implementation or another machine.

## Offline replay

With Python 3.11+ from the repository root, the following checks use
only the standard library and execute no archived code.

```sh
d=docs/evidence/v1.1-opposed-rank
python3 -IB "$d/replay.py"
python3 -IB tests/release_measure/test_opposed_rank.py
python3 -IB "$d/replay.py" --extract recovered-opposed
```

The [archive](raw.json.xz) has SHA-256
`7155ed3637148cc121e729d7c454c2d62cfb1643cd09d6e2338f1d4730f4027f`.
It retains the input and result manifests, original scripts, SIMD
sources, source excerpts, compiler and CPU records, guarded output and
84 candidate records with signed cross sums, binary64 moments and
scores. The guard record retains selected job fields and the original
log digest. Binary and assembly are represented by hash only.

The [replay](replay.py) reconstructs the exact native source, validates
the manifests and checks the seeds, row order, finalizers, both-candidate
maxima, exact comparisons, inclusive counts and threshold decisions
against the guarded report. It reads the recorded moments. Regenerating
individual row values requires running the native probe. Optional
`--source PATH` checks six files in a historical checkout and
`--against PATH` checks the original capture including binary and assembly.
`--extract` requires a fresh directory and restores 15 text files.

The original guarded run on 2026-12-28 UTC used Linux x86-64, an
AMD Ryzen AI 9 HX 370, logical CPU 2, Rust 1.100.1 and LLVM 23.1.5.
The recovered directory supports a separate rerun on a host with
SSE4.2, AVX2 and AVX-512F. Review the extracted source first.

```sh
cd recovered-opposed
rustc --edition=2021 -Dwarnings -C opt-level=3 -C codegen-units=1 --emit link=probe,asm=probe.s probe.rs
taskset -c 2 ./probe > regenerated.csv
cmp raw.csv regenerated.csv
```
