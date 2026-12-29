# Compact midranks with the original SIMD order

**Component experiment only.** On one x86-64 host the ordered prototype
(E) beat expansion to binary64 at every calibrated size. Against an already
typed input E lost both small cases. It preserved each tested SIMD reduction's
own result, including a **different statistical decision from scalar** on a
long input. This is a reason to test decision parity by execution path.

## What changed in the probe

The reference (D) is `e82ce25427b4de343bc258110bc509957df6c8ae`, tree
`eb67b81f97f435e1ee98b1910e869c1e4b09dcac`. The standalone driver injects
the private `ordered.rs` and `check.rs` into the historical covariance module.
E lives only in the captured experiment. No wheel, production dispatch or
significance policy changes here.

Both axes must be complete zero-based midranks on the same paired rows.
X uses twice-rank u32 codes, Y keeps f64 ranks. This is the binary64
reduction shared by mixed and fp64. Raw features, incomplete cached columns,
arbitrary masks and fp32 are outside the experiment.

* At up to 300,079 rows the untied squared norm of doubled centered ranks,
  `n(n²−1)/3`, is at most 2⁵³. Ties only reduce it. This bounds absolute
  cross-product mass as well. D can skip mean acquisition and its
  [short compact fold](../v1.1-midrank-leaf/README.md) may regroup.
* Above that limit D's typed `midrank_corr_f64` uses the two-pass Pearson
  ladder. `compact_midrank_corr_f64` declines and the caller expands a
  compact X into a fresh vector before that same typed call.
* Up to 2²¹ rows, nonnegative doubled ranks still sum exactly to
  `n(n−1) < 2⁴²`. Their mean is known and centering is exact. E preserves
  each typed rung's two groups of L lanes (2, 4 or 8), optional last
  vector in the first group, lane sums, horizontal fold and scalar tail.
  It centers X codes by subtracting `n−1`, scales XX back by ¼ and XY by
  ½ before the original finalizer. These power-of-two scalings commute
  with rounding in this range. Nonzero terms lie on the quarter grid
  and even scaled moment mass is below 2⁶³. This argument depends on
  keeping the operation order, including the horizontal implementation.

## Control and decision evidence

The driver checked legal rank populations and compared both variances and
covariance by bits between each original two-pass SIMD rung, its known-center
version and E. It checked scalar and D compact equality in the short domain,
D compact refusal beyond it, and the module's typed dispatch against
the AVX-512 result. The receipts retain final score words and successful
assertion exits. The intermediate moments were not logged independently.

The 443 score rows cover 400 cases (short tails, cutoff neighbors, long
remainders, pairs, reversals, shuffled ties, skew and constant axes) plus
43 observations and draws for a decision witness. The original X observation
also occurs in the pair controls. All 259 short rows agree across widths.
97 of 184 longer rows differ, with maximum score span 5.456857188335107e−12.

At 524,291 rows X has distinct increasing ranks and Y has consecutive
two-way ties plus a singleton. For top choice between X and Y scored
against Y, ID 0 wins a tie. In the **separate** permutation comparison X
beats W on the original target. W starts as the seed-7 draw-zero shuffle
of Y, with positions 13,731 and 109,852 swapped (codes 1 and 257).
Each draw compares the larger absolute X or W score to X's observed
score, inclusively. W gives the same draw-zero maximum
`0x1.fffffffffd000p-1` on all four paths.

| Typed rung | X cutoff in binary64 | Top of X,Y | Hits in 20 draws | (1 + hits)/21 | ≤ 0.05 |
|---|---|---|---|---|---|
| Scalar | `0x1.0000000000000p+0` | X | none | 1/21 | yes |
| SSE4.2 | `0x1.fffffffff53cfp-1` | Y | draw 0 | 2/21 | no |
| AVX2 | `0x1.fffffffff4001p-1` | Y | draw 0 | 2/21 | no |
| AVX-512F | `0x1.fffffffff4001p-1` | Y | draw 0 | 2/21 | no |

In real arithmetic let A be the untied squared norm above and
`B = A − (n−1)` the tied norm. X has squared score `B/A` and W on draw
zero has `(B−256²)²/B²`. The latter is strictly higher by an integer
comparison. E retains the SIMD decisions on this witness. This does
not establish universal cross-ISA reproducibility. See the separate
[installed decision study](../v1.1-rank-choice/README.md).

## AVX-512 calibration

Linux, AMD Ryzen AI 9 HX 370, logical CPU 2, Rust 1.100.1, LLVM 23.1.5,
opt-level 3, 2026-12-28 UTC. Runtime checks required SSE4.2, AVX2 and
AVX-512F. Only AVX-512 was timed. Typed starts with f64 X, heap expands
a fresh vector per call, scratch reuses caller storage and E reads codes
directly. All use a typed Y. Pairs use distinct X and paired Y. Shuffle
independently permutes distinct X and seven-way tied Y, truncating the
last group. The short D compact kernel was checked but **not timed**.

Four separately launched processes each ran one precheck per arm then
eight counterbalanced rounds per case. Each of the 1,152 timed blocks
covers `max(2, ceil(2²¹/n))` calls with black-box inputs and a wrapping
output checksum verified after timing. Times in µs per call are medians
of four process medians. Ratios are medians of paired process ratios,
so dividing displayed times need not reproduce them. Ratios above one
favor E. The host was shared and CPU frequency was uncontrolled.

| Rows | Fixture | Typed µs | Heap µs | Scratch µs | E µs | Typed/E | Heap/E | Scratch/E |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | pairs | 0.517 | 1.000 | 0.986 | 0.534 | 0.966 | 1.871 | 1.846 |
| 65,537 | shuffle | 8.585 | 19.370 | 18.721 | 8.932 | 0.961 | 2.136 | 2.062 |
| 233,010 | shuffle | 32.472 | 60.145 | 59.853 | 31.399 | 1.034 | 1.919 | 1.919 |
| 300,079 | pairs | 47.905 | 88.843 | 86.496 | 43.331 | 1.104 | 2.037 | 1.986 |
| 300,080 | pairs | 105.006 | 145.889 | 147.973 | 44.626 | 2.354 | 3.279 | 3.321 |
| 350,115 | shuffle | 104.754 | 152.962 | 144.378 | 47.920 | 2.139 | 3.160 | 3.013 |
| 524,291 | pairs | 189.259 | 279.504 | 266.215 | 80.419 | 2.295 | 3.342 | 3.347 |
| 1,048,575 | shuffle | 625.786 | 974.660 | 910.967 | 250.367 | 2.438 | 3.836 | 3.638 |
| 2,097,152 | pairs | 1503.486 | 2137.554 | 2460.034 | 574.219 | 2.697 | 4.070 | 4.376 |

Against typed, E won 0/4 processes on each of the two smallest inputs
and 4/4 on the rest. E won 4/4 against each expansion in every row.
This measures only reduction and the indicated conversion. Arrays and
scratch coexist. It excludes ranking, cache placement, permutation
generation and the complete analysis. It cannot measure cache savings.

In D a ranks-only compact slot and w reserved targets cost at least
`(4 + 8w)n` bytes plus headers, with w capped by the draw batch and
at least two draws required for sharing. Under 16 MiB the 1,048,575-row
case requires one reserved target, and at 2,097,152 rows the target
alone fills the budget. That last case is a mathematical stress test.
Labels, other slots and typed preference further restrict actual use.

## Offline verification and recovery

From the repository root with Python 3.11+ and only the standard library:

```sh
python3 -IB docs/evidence/v1.1-midrank-pairs/replay.py
python3 -IB tests/release_measure/test_midrank_pairs.py
python3 -IB docs/evidence/v1.1-midrank-pairs/replay.py --extract recovered-pairs
```

[raw.json.xz](raw.json.xz) has SHA-256
`3de5f4570af5ac1493cc6c52d4cccdd5d0f947aba778f804283d467201094ecf`.
The [replay](replay.py) checks the capture and build manifest, reconstructs
`probe.rs` by exact source slices, validates six job receipts, five CSVs,
trial ordering, clock bounds, score and decision records, and recomputes
the table. It executes no archived code. `--extract` requires a fresh
directory and restores 22 text files. The original launcher documents
private staging conventions. The recovered driver can instead be built
from that directory with the command below on a matching host.

```sh
rustc --edition=2021 -Dwarnings -C opt-level=3 --emit link=probe,asm=probe.s probe.rs
taskset -c 2 ./probe check
for p in 1 2 3 4; do taskset -c 2 ./probe "$p"; done
```

Optional `--source PATH` checks the three SIMD modules and two caller
files and excerpts in a historical checkout. `--against PATH` compares
the original capture, including the executable and assembly, which are
retained here by digest only. Guard excerpts record elapsed time, exit
status, outputs and log digests. Replay cannot attest prior machine
isolation, reexecute discarded assertions or qualify a new compiler,
non-x86 target or integrated implementation.
