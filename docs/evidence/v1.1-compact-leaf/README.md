# Reading doubled column ranks directly in Core Spearman

On one Ryzen AI 9 HX 370, reading a compact column directly with Auto8
beat decoding it into a new binary64 vector in all 160 paired process
medians. If a binary64 column was already available, reusing it was
fastest in all eight repeated-input cases through 65,537 rows. At that
same length, rotating the target changed the median Typed/Auto8 ratio
from 0.984 to 1.190.

These are local **reduction-only** observations from 2026-12-28 UTC.
The study starts with complete ranks and retains both representations.
It measures neither memory savings nor an installed analysis. It cannot
choose a column budget, justify a production dispatch threshold or
establish behavior for longer populations.

## Replay the evidence

From the repository root, use Python 3.11 or later and its standard
library. No checkout of the experimental revision, compiler, device or
network is needed. The [replay](replay.py) never executes archived code.

```sh
d=docs/evidence/v1.1-compact-leaf
python3 -IB "$d/replay.py"
python3 -IB "$d/replay.py" --case 1
python3 -IB "$d/replay.py" --regenerate
python3 -IB tests/release_measure/test_compact_leaf.py
```

The first command checks the archive hash, both source overlays and build
manifests, guard outcomes, CSV hashes, schedule, trial clocks and process
intervals. It checks the first pair's two squared norms from tie sizes,
recomputes the score from the moments, and checks the repeated-input
checksum. For shuffled or skewed inputs this pass uses the recorded cross
moment. All arms must agree on all four first-pair words and the full
window checksum. The timing report must reproduce the original text
byte for byte. The JSON output includes all eight process medians for
each arm and the within-process ratios.

`--case 1` additionally regenerates the 257-row shuffled case. Case IDs
0–19 follow the table below. `--regenerate` rebuilds every timed fixture
in Python, totaling 133 pairs and 17,721,116 row visits before repeating
the calls. It forms integer moments from the regenerated ranks and checks
the four first-pair words and the checksum over each entire call sequence.
The original CSVs retain that checksum, so later pairs cannot be compared
word by word. The separate native control pass is recorded by its output
and exit status. Offline replay does not repeat its native assertions.

## Timing results

Times are nanoseconds per call. For each process, take the median of
eight rounds for each arm. Each time below is the median across eight
processes. Ratios are medians of eight within-process ratios. A ratio
above one favors Auto8. Parentheses give its strict wins out of eight.

| Rows, pattern and mode | Typed | Heap | Auto4 | Auto8 | Heap/Auto8 | Typed/Auto8 |
|---|---:|---:|---:|---:|---:|---:|
| 31 pairs Hot | 17.98 | 32.95 | 22.52 | 29.86 | 1.104 (8) | 0.602 (0) |
| 257 shuffle Hot | 42.77 | 106.53 | 51.90 | 55.49 | 1.896 (8) | 0.774 (0) |
| 1,023 opposed Hot | 141.00 | 351.30 | 159.17 | 159.52 | 2.205 (8) | 0.885 (0) |
| 1,024 opposed Hot | 137.66 | 355.85 | 156.11 | 152.51 | 2.331 (8) | 0.901 (0) |
| 1,025 opposed Hot | 138.26 | 350.24 | 156.69 | 153.45 | 2.273 (8) | 0.902 (0) |
| 4,097 shuffle Hot | 518.70 | 1,358.63 | 577.95 | 544.31 | 2.493 (8) | 0.951 (0) |
| 16,387 skew Hot | 2,042.73 | 5,316.95 | 2,252.62 | 2,112.54 | 2.515 (8) | 0.968 (0) |
| 65,537 shuffle Hot | 8,310.78 | 21,452.67 | 9,033.28 | 8,444.22 | 2.546 (8) | 0.984 (1) |
| 131,072 unique Hot | 17,540.31 | 44,012.50 | 18,448.75 | 17,233.44 | 2.540 (8) | 1.012 (5) |
| 186,407 shuffle Hot | 25,695.46 | 63,274.58 | 26,377.08 | 24,805.00 | 2.553 (8) | 1.034 (8) |
| 186,408 shuffle Hot | 25,790.00 | 63,342.92 | 26,457.92 | 24,894.17 | 2.539 (8) | 1.032 (8) |
| 262,147 opposed Hot | 38,865.62 | 90,381.88 | 37,485.62 | 35,586.88 | 2.545 (8) | 1.094 (7) |
| 300,078 unique Hot | 48,035.62 | 105,301.88 | 43,010.00 | 40,569.38 | 2.581 (8) | 1.175 (8) |
| 300,079 pairs Hot | 44,641.88 | 103,426.88 | 43,038.75 | 40,730.00 | 2.566 (8) | 1.108 (8) |
| 300,079 skew Hot | 46,466.25 | 103,407.50 | 43,137.50 | 40,738.75 | 2.537 (8) | 1.143 (8) |
| 300,079 constant_x Hot | 44,919.38 | 103,311.88 | 42,897.50 | 40,452.50 | 2.561 (8) | 1.119 (8) |
| 65,537 shuffle Targets | 16,914.50 | 30,337.78 | 14,018.13 | 14,275.51 | 2.181 (8) | 1.190 (8) |
| 186,408 shuffle Targets | 45,544.79 | 82,506.76 | 40,375.98 | 40,829.02 | 2.039 (8) | 1.109 (8) |
| 300,079 shuffle Targets | 76,920.20 | 135,015.21 | 67,040.02 | 64,556.25 | 2.077 (8) | 1.156 (7) |
| 186,408 shuffle Pairs | 60,461.25 | 81,459.27 | 44,635.78 | 42,807.81 | 1.861 (8) | 1.371 (8) |

For the two rotating-target cases at 65,537 and 186,408 rows, Auto4
had the lowest time. The handwritten Avx512 arm led at 300,079 rotating
rows (64,010.36 ns against Auto8's 64,556.25). Each process contributes
20 different workloads. The win counts are descriptive and the paired
cases share one machine.

| Arm | Faster than Heap, out of 160 | Faster than Typed, out of 160 | Cases with median Typed/arm above one, out of 20 |
|---|---:|---:|---:|
| Scratch | 159 | 0 | 0 |
| Tile1024 | 134 | 5 | 0 |
| Auto4 | 160 | 69 | 9 |
| Auto8 | 160 | 92 | 12 |
| Avx2 | 160 | 70 | 9 |
| Avx512 | 160 | 92 | 12 |

## What ran

The harness inserts the archived `covariance_f64.rs` inside a Rust
module and uses its adjacent `isa.rs` and `covariance_common.rs`.
It directly calls the experimental routines. The independently compiled
study contains no installed Python extension, order planner or Rayon
worker pool. All arms read the same binary64 target ranks.

* **Typed** reads a prebuilt binary64 X and uses the existing centered
  implementation selected on this CPU. **Heap** expands doubled X ranks
  into a fresh vector and drops it on every call. **Scratch** expands
  into an existing buffer. **Tile1024** expands up to 1,024 rows onto
  the stack, reducing each block around the full population mean.
* **Auto4** and **Auto8** call D3's AVX2 and AVX-512F wrappers over Rust
  loops, respectively. They process eight or sixteen rows per full
  chunk. **Avx2** and **Avx512** use separate handwritten intrinsic
  controls with two accumulators per moment and scalar tails. The
  harness requires both instruction sets. Its CSV ISA column reports
  detection even when an arm deliberately uses a narrower instruction set.
* **Hot** repeats a single pair. **Targets** keeps X and walks enough Y
  arrays to cover at least 32 MiB at eight bytes per row. **Pairs** walks
  both arrays using a twelve-byte combined compact-X and typed-Y width.
  The latter also keeps binary64 X for the controls. No cache eviction,
  bandwidth, allocation counters or peak process memory were measured.
* **Unique** uses consecutive ranks. **Pairs** in the pattern column
  averages adjacent Y ranks, **opposed** reverses that Y and **shuffle**
  averages groups of seven before independently shuffling both axes.
  **Skew** has one high X and `ceil(n/32)` high Y entries. **Constant_x**
  has zero X variance. The seeded swaps use xorshift64 with shifts 13,
  7 and 17, starting at 201 for X and 997 for Y plus 19,993 per index.
  This is synthetic rank traffic, independent of the maxT seed schedule.

Each of eight fresh processes visits all 20 cases in a cyclically shifted
or reversed order. Within each case eight rounds of a Williams square
balance arm positions and directed neighbors inside the round. Each
span visits a whole number of windows covering at least 2²⁰ rows. The
10,240 spans contain 21,234,688 calls. The inner clock includes the shape
guard, arm dispatch, conversion where needed, reduction, finalization,
black boxes and checksum update. Fixture generation, preflight comparisons,
output and checksum assertions are outside it. Ranking, adaptive labels,
shuffling the original data and screening are outside the study.

## Numerical boundary and failed control

Doubled zero-based midranks preserve the mean `(n−1)/2` in rank units.
For doubled centered ranks the untied sum of squares is `n(n²−1)/3`.
Averaging a tie cannot increase it. Cauchy–Schwarz gives the same bound
for the sum of absolute cross products. It is at most 2⁵³ through
300,079 rows. Within this domain every partial sum is exact in quarter
units. Direct arms subtract `n−1` from doubled X, use ordinary centered
Y, and scale XX by ¼ and XY by ½ before the shared binary64 finalizer.
The experiment excludes the longer-column fallback.

An earlier source, **D1**, failed the job labeled `scan-limb-a2-check`
with exit 101. For the first row of the untied pair [0, 1], the helper
used the slice length for X but the full mean for Y. Auto4 returned
(XX, YY, XY, score) = (0, ¼, 0, 0) in place of (¼, ¼, ¼, 1). D3 derives
both offsets from the supplied population mean. The failure concerned
a prefix in the helper, where the slice and population lengths differ.
There are no D1 timing results in this archive.

The D3 control ran 47 lengths and eight patterns, including constants
on either or both axes. For all 376 complete fixtures it checked the
ordinary moments, typed and compact scores, and all eight arms against
integer sums with the shared score finalizer. The arms also had to agree
for prefixes, suffixes and interior slices. Empty, mismatched and
oversized dimensions exercise the harness guard. Malformed doubled-rank
samples exercise the fixture validator. Production input validation and
masked-pair handling are outside this harness.

## Source and machine records

| Run | Source | Tree |
|---|---|---|
| D1 failed control | `b6cbe06598c8c51c79945ab65699a7bff8030f80` | `e24e819b678a6630a6bb6f964ee062a2b6ed2351` |
| D3 measured | `5884a7b621b497990ef4325939469c7072ec5a5f` | `3e0521d32a93367bef954282c8a08dd2e9e5b517` |

D3 ran on Linux x86-64 with rustc 1.100.1, LLVM 23.1.5, edition 2021
and optimization level 3. Its guarded jobs ran between 21:34:52 and
21:35:03 UTC. The wrapper pins the benchmark to logical CPU 2, whose
SMT sibling is CPU 14. The shared workstation used a cooperating-job
lock and reduced scheduling priority. Other host activity and changes
in clock frequency remain possible.

In the original compiler assembly listing, lines 3952–3976 of
`compact_medium` widen two signed XMM groups to YMM. Lines 3681–3706 of
`compact_wide` widen two signed YMM groups to ZMM. Each main loop contains
two `vcvtdq2pd`, six `vmulpd` and six `vaddpd` instructions. The listing
is static compiler output. It does not count retired instructions or
identify code in an installed wheel.

The [archive](raw.json.xz) contains the harness, wrapper, three source
modules, build manifests, compiler and CPU records, raw D3 CSVs with
checksums, control outputs and report. Each job retains its UTC interval,
limits, outcome and digests of the original log and two budget records.
Host telemetry and the failed process ID are omitted. Only hashes of
the executables and complete listings are retained, with the two D3
loop extracts and enclosing function hashes.

Use `--extract NEW_DIRECTORY` to recover text records and reconstruct
both `study.rs` inputs. For independent byte comparisons, `--source DIR`
checks D3's three module files, `--against DIR` and `--failed-against DIR`
check the original D3 and D1 run directories including their binaries
and listings, and `--logs DIR JSONL` checks the 13 original job logs and
26 matching guard records.

For a separate measurement on compatible hardware, start in the
extracted `D3` directory. Use an available logical CPU and keep new
results in a fresh directory. These commands run the isolated leaf.

```sh
set -eu
mkdir ../new
rustc --edition=2021 -Dwarnings -C opt-level=3 \
  --emit link=../new/scan,asm=../new/scan.s study.rs
cd ../new
taskset -c 2 ./scan check > controls.txt
for i in 1 2 3 4 5 6 7 8; do
  taskset -c 2 ./scan "$i" > "process$i.csv"
done
```
