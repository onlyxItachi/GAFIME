# Core binary64 midrank leaf

On one Ryzen AI 9 HX 370, giving the AVX-512 covariance reduction the known
mean of complete midranks took about half the time of ordinary Pearson on
varying inputs. This historical experiment measures repeated reductions on
prepared arrays. It does **not** qualify a public Spearman speedup or establish
row-ordered accuracy above 300,079 rows.

## Offline readback

From the repository root with Python 3.10+ and its standard library, run

```sh
d=docs/evidence/v1.1-midrank-leaf
python3 -IB "$d/replay.py"
python3 -IB tests/release_measure/test_midrank_leaf_evidence.py
```

The JSON report includes the source and tree, trial medians, matched ratios,
breakdowns by process and first arm, adverse blocks and counter medians.
Use `--extract NEW_DIRECTORY` to recover the exact four Rust files under
`inputs/`, the 39 retained text files under `files/`, the wrapper's stdout and
selected guard fields. Use `--source CHECKOUT` to compare the four source
hashes or `--against ORIGINAL_DIRECTORY` to check the full original manifest,
including the executable and listing. Replay executes no archived code.

| Provenance | Identity |
|---|---|
| Commit | `f9c25ab03158b3b3de1d225d85559046f2612afc` |
| Tree | `fec71583aaf4e53c98ce46d2009e3c6f968b9382` |
| Original 40-entry manifest SHA-256 | `964964e70a09569686b689272603b9ed42eb21c92688d8e259311668223272df` |
| Linked executable SHA-256 | `5dd39beda08828645d701beecb5e1cdfee5abf21297edad9d8ca7acdafdad7c9` |
| Companion assembly SHA-256 | `e44c614f0fa8805f11156918b2365f8efde700d474923d4d150ea161d5d46178` |
| Historical launch wrapper SHA-256 | `ef2020e88780d113403bd3284d7bfeaaf28aabddb49d932ddbecae484846a5f6` |

`raw.json.xz` preserves the three paired CSVs, 16 single-arm CSVs, 16 perf
files, source receipt, CPU excerpt, perf version and original manifest.
The archive also stores the exact source bytes from that commit, matched to
the source receipt. Only hashes of the executable and assembly are retained.
The verifier checks the archive digest, original manifest, recovered inputs
and trial structure. It matches the 16 instruction lines in wrapper order.
The one successful guard interval ran from 06:44:33 to 06:44:36 UTC on
2026-12-28 (3.019 s including compilation). The perf headers have local
second-resolution timestamps. They cannot distinguish every launch.

## Repeated reductions

A uses `pearson_corr_f64`. B uses this revision's `midrank_corr_f64`.
The runner checks equal result bits once per case before warming A then B
three times each. The CSV repeats that preflight value, without recording each
timed result. Each of three fresh processes ran the cases below in the same
order, inserting each constant case immediately after its varying counterpart.
Each case used AB BA BA AB three times, giving 36 pairs, 18 with each arm
first. A timed value covers `max(2, floor(4194304 / n))` calls through a
function pointer. Construction, shuffling and reporting sit outside the
timer. No sorting, missing-pair selection, cache lookup, significance or
Python execution is measured.

The two time columns are pooled medians in microseconds per call. Ratios are
medians and ranges of the **individual paired A/B ratios**. Above one favors B.

| Rows | A µs | B µs | Paired A/B | Range |
|---:|---:|---:|---:|---:|
| 257 | 0.090346 | 0.040987 | 2.203 | 1.953–2.285 |
| 4,096 | 1.046890 | 0.517166 | 2.029 | 1.995–2.479 |
| 65,537 | 16.766675 | 8.315206 | 2.031 | 1.973–2.426 |
| 186,408 | 51.213227 | 25.360364 | 2.026 | 1.889–2.423 |
| 350,115 | 98.014545 | 48.579318 | 2.022 | 1.918–2.479 |
| 1,048,577 | 434.505667 | 219.459667 | 2.015 | 1.031–3.862 |
| 4,194,305 | 2,682.409000 | 1,340.787000 | 1.981 | 0.944–4.015 |

B won 251 of 252 varying pairs. At 4,194,305 rows, process 3, zero-based
block 4, A took 3,154.2915 µs and B 3,342.6675 µs. There are just two calls
per trial here. At that size the median paired ratio was 2.023 with A first
and 1.940 with B first. The wide ranges at the largest sizes, repeated use
of the same arrays and fixed case order limit generalization.

**Constant x** followed a different path. At 4,096 rows A/B took
9.748186/0.512586 µs (19.038× paired), and at 350,115 rows
841.509864/48.251182 µs (17.533×). A scans for constancy and uses scalar
mean and variance passes on varying y. B can directly reduce centered ranks
and returns positive zero. The CSV's `Avx512` describes CPU detection.
It does not imply A used vector arithmetic in these two cases.

## Process counters and linked code

A separate series ran eight fresh processes per varying case in AB BA BA AB
order. The long timed loops used 2,047 and 383 calls respectively. Each
process also prepared the inputs, checked parity and warmed **both** arms.
The first time column below is the median internal loop time per call.
The three event columns divide each process's user-mode count by its timed
row visits, then take the median. They include the extra process work.
The final column gives the median branch miss percentage.

| Rows | Arm | µs/call | Cycles/row | Instructions/row | Branches/row | Miss % |
|---:|:---:|---:|---:|---:|---:|---:|
| 65,537 | A | 17.6417 | 1.3744 | 4.9125 | 0.88060 | 0.0267 |
| 65,537 | B | 8.4761 | 0.6675 | 2.0986 | 0.31791 | 0.0479 |
| 350,115 | A | 108.3278 | 1.6630 | 5.0432 | 0.89958 | 0.0705 |
| 350,115 | B | 49.6448 | 0.7766 | 2.2303 | 0.33704 | 0.2048 |

All events reported 100.00% running. The median ratios of internal timer
duration to perf event runtime were 97.1%/94.0% (A/B) at 65,537 and
89.6%/85.0% at 350,115. Keep these process measurements separate from the
paired loop table. Branch miss percentages rose. No cache or bandwidth
events were collected.

Inspection of the original linked executable found the indirect trial call at
`0x17b6e`, A's scalar constant call at `0x182ef`, the AVX-512 mean and
finiteness loop at `0x18c50–0x18cc8` and the shared centered loop at
`0x19050–0x190b2`. The skipped loop averages 22.5 instructions and 4.5
branches per eight finite rows, consistent with the differences above.
The compiler's separate assembly listing uses two pointer increments where
the linked code uses a single shared offset. The listing is illustrative.
The hashes identify these artifacts without regenerating them in replay.

## Numerical boundary

The varying x ranks are consecutive integers. The y ranks average each
consecutive group of seven, then shuffle with seed 201. All seven lengths
leave an odd final group, so **every varying rank is integral**. The two
routines agreed bit for bit on the nine preflight fixtures on this machine,
including the separate constant controls. No other SIMD rung was forced.

For complete zero-based midranks, averaging ties preserves the sum and the
mean is `(n−1)/2`. A sufficient exact-mean bound is `n(n−1) ≤ 2^53`. Exact
centering alone does not guarantee row-ordered accumulation of squares or
cross products. Their general quarter-unit bound is `n(n²−1)/3 ≤ 2^53`,
last true at 300,079 rows. Ties cannot increase the squared norm and
Cauchy–Schwarz bounds the sum of absolute cross products. Beyond that
length, even-sized ties can generate quarter increments lost in a different
order. A useful separate stress case is raw `x[i]=i, y[i]=floor(i/2)` at
350,115 rows. It was outside this timing study. Neither the large-row
results nor the constant controls measure a later row-order fallback.

## Optional new measurements

The recorded host used Linux x86-64, Rust 1.100.1 with LLVM 23.1.5 and
perf 7.0.14. The runner used logical CPU 2. The CPU excerpt shows sibling
14 and reports aggregate cache sizes. Pinning alone does not establish
isolation. For a separate run on a suitable machine, extract to a new
directory and run the following Bash commands from its `inputs/` directory.
Use a local CPU permitted by the environment and keep new results separate.

```bash
set -euo pipefail
mkdir ../new
rustc --edition=2021 -C opt-level=3 tests/release_measure/core_midrank_leaf.rs \
  -D warnings --emit link=../new/reduce,asm=../new/reduce.s
cd ../new
for i in 1 2 3; do
  taskset -c 2 ./reduce > "block$i.csv"
done
for n in 65537 350115; do
  i=0
  for arm in ordinary midrank midrank ordinary midrank ordinary ordinary midrank; do
    i=$((i+1))
    t=ctr-$n-$i-$arm
    taskset -c 2 perf stat -x, --no-big-num \
      -e cycles:u,instructions:u,branches:u,branch-misses:u \
      -o "$t.stat" ./reduce "$arm" "$n" > "$t.csv"
  done
done
```
