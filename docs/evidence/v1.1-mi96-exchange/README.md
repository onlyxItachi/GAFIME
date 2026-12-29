# MI96 and exact permutation ties

On **175 synthetic rows**, the same label exchange lowered the mixed MI
score on an RTX 4060 Laptop GPU and raised it on a Radeon 890M. At
**160 rows**, a single binary64 step on Radeon separated a corrected
p-value of 1 from 1/21. CUDA returned an exact tie for that pair.
Every experimental build preserved its own backend's default results.

These are deliberately constructed arithmetic tests. The permutations
depend on the known joint counts. They do **not** sample an exchangeability
null and their p-values carry **no statistical evidence of association**.

The two native ABI 1.1 runs used commit
`e2f861ab53633b5b08c43a54c4f6c7c0de9d697b` on 29 December 2026.
[Reproduction and raw data](REPRODUCE.md) covers the exact build identities,
host clients, schedules, recorded output and checks. For a standalone
replay from this directory with Python 3.11 or newer, run

```sh
python3 -IB replay.py
python3 -IB checks.py
```

## What changed at the decision boundary?

Each entry under **p** gives orientation 0 then orientation 1 after 20
exchanges. Each ULP count is the absolute distance between two positive
binary64 score words on the same device. Every within-group control
returned p = 1 at every tested prefix.

| Rows | CUDA ULPs | CUDA p | ROCm ULPs | ROCm p |
|---:|---:|:---|---:|:---|
| 175 | 233 | 1/21, 1 | 466 | 1, 1/21 |
| 180 | 29 | 1/21, 1 | 29 | 1/21, 1 |
| 173 | 0 | 1, 1 | 22 | 1/21, 1 |
| 160 | 0 | 1, 1 | 1 | 1, 1/21 |

For example, at 160 rows the Radeon words were `4603964790829939041` and
`4603964790829939042`. With the second as observed, every exchange
reproduced the first. There were zero exceedances. Both CUDA observations
and all their draws returned `4603964790829939042`, giving 20 exceedances.
The [replay](replay.py) prints the complete set of observed words.

With one candidate the full-family maximum is that candidate's score.
Count draws whose maximum is **greater than or equal to** the observation.
The corrected fraction is `(1 + hits) / (1 + draws)`. An exchange giving the
lower word yields 1/19, 1/20 and 1/21 at 18, 19 and 20 draws. Ties and
higher words yield 1. As a caller-side diagnostic, `p <= 0.05` first
accepts at 19 draws and `p < 0.05` at 20 when there are no hits. Neither
condition changes the inclusive rule for counting hits.

## Why the real-valued scores agree

The [fixed populations](source/hip_order.hpp.txt) have four contiguous
feature groups A, B, C, D. Each triple counts raw target labels 0, 48, 96
in that order. All pairs are finite.

| Rows | A | B | C | D |
|---:|:---|:---|:---|:---|
| 175 | 20, 13, 12 | 22, 11, 13 | 19, 18, 9 | 11, 16, 11 |
| 180 | 13, 16, 13 | 11, 15, 16 | 17, 10, 15 | 22, 20, 12 |
| 173 | 19, 9, 16 | 13, 18, 13 | 20, 11, 13 | 12, 14, 15 |
| 160 | 9, 0, 2 | 65, 0, 1 | 0, 4, 62 | 0, 12, 5 |

Orientation 0 assigns X values 0, 1, 4, 96. Orientation 1 assigns
0, 4, 1, 96. Both FP32 coordinate scales are exactly one for 96 fixed
bins. The upper endpoint maps to 95. B and C have equal sizes, so a
target permutation can exchange the two blocks. At each rotation from
1 through 20, the [client](source/threshold.hpp.txt) rotates each source
block left by that many positions. Controls keep each block in place.
Exchanges gather B from C and C from B.

The [fixture checker](fixtures.py) regenerates every offset, checks
bijectivity, and verifies 40 distinct target vectors per population even
after identifying signed zeros. It also checks the original FP32 word
fingerprints with signed zeros preserved. For **each orientation and
draw** it rebuilds the entire integer table in X-bin order 0, 1, 4, 95
and Y-bin order 0, 48, 95. Every control gives its own observed table,
every exchange the other orientation's observed table. The two observed
tables differ only by interchanging rows B and C.

That row permutation preserves the sum of `(k/n) ln(kn/(r c))` over
positive cells of mass `k` with row and column totals `r` and `c`.
Both scores subtract `3/n`, clamp at zero and divide by `ln(3)`.
The **integer table identity** proves equality in real arithmetic. A
50-digit decimal evaluation independently checks the numerical scale.
All decisions use the recorded native words directly, with zero tolerance
for any change to an exchanged word or an inclusive comparison.

## What the physical runs checked

- **hf96g1** ran 56 cases on Radeon with the ordinary walk, a skip-only
  control and a folded walk. Per build it retained 127 score snapshots
  with 3,402 words, 1,752 separately scored draw words, 192 maxima and
  1,734 corrected p-value words across 138 schedule prefixes. The largest
  absolute discrepancy across 667 sampled mixed scalar comparisons was
  1.11 × 10⁻¹⁶. The absolute bound of 2 × 10⁻¹³ applies to scalar checks
  only. The suite includes masked pairs, changing targets, duplicate
  slots, a maximum outside the selected prefix, repeated offsets, implicit
  shuffles, invalid requests, FP32 and FP64 controls, and 2- and 64-bin
  controls. Repeated-offset gathers need not be permutations.
- Eight of those cases first exercised identity, exchange, identity.
  The middle draw exactly reproduced the opposite orientation's word.
  The three prefix results were 1, 2/3, 3/4 when it was lower, and 1
  throughout otherwise. The four populations came from a host FP64
  arithmetic search. All four went into the two-device test.
- **exc29a** ran those eight orientations on both CUDA builds and all
  three ROCm builds. Per build it retained eight observations, 320 draw
  words and 96 corrected p-value words from eager and graph-requested
  calls. Every observed and gathered score was checked in both execution
  modes. The permutation API has no graph replay flag. The HIP launcher
  clears the graph request for individual permutation draws.

The default kernels use different ratio expressions and reduction
orders. The CUDA warp tree and HIP descending block tree can round
differently. This study cannot assign the cross-device differences to
one cause. It establishes agreement within each measured backend at this
revision. The tests neither measure branch frequency nor establish
universal bitwise equivalence. Other GPU activity was present at both
run boundaries. There is no performance, installed Python, release or
default-enablement claim.
