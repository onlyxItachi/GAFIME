# Preparing exact binary target permutations on one CPU thread

This experiment measures the host shuffle inside the mixed unary CUDA MI
trial [at 000b9f4e](https://github.com/onlyxItachi/GAFIME/tree/000b9f4ea5e93c5d18542afb7ff5d000f405ea9e/tests/gpu/experiments).
The CPU builds an entire bank of implicitly shuffled binary labels. For
15 draws over 81,923 balanced rows, preparing packed masks fell from
**2,641 to 1,857 µs** with eight-way reciprocal reduction. It fell to
1,986 µs with four-way reduction. This measures one preparation stage.
The effect on pinned transfers, GPU execution, maxT, or public analysis
requires a separate integrated comparison. No supported route changes.

## Recorded results

Wall medians in µs across four fresh processes, 20 rounds each, on one
logical CPU of an AMD Ryzen AI 9 HX 370. N is rows and D is draws. The
six original cases retain their target, draw count and seed. X width
does not enter this stage. The last two cases exercise full groups of
eight with the maximum unsigned seed.

| Case | N | D | Ones | Mask | Inv4 | Inv8 | Gather | Early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 81,923 | 3 | 40,961 | 549 | 459 | 459 | 1,742 | 543 |
| narrow | 131,077 | 15 | 65,538 | 4,271 | 3,236 | 3,094 | 14,025 | 4,180 |
| wide | 131,077 | 3 | 65,538 | 889 | 741 | 741 | 2,828 | 868 |
| balanced | 81,923 | 15 | 40,961 | 2,641 | 1,986 | 1,857 | 8,635 | 2,625 |
| sparse | 81,923 | 15 | 320 | 2,640 | 1,984 | 1,860 | 2,969 | 2,606 |
| skew | 81,923 | 15 | 76,803 | 2,638 | 1,983 | 1,858 | 3,512 | 2,613 |
| word8 | 65,536 | 8 | 32,768 | 1,133 | 831 | 721 | 3,662 | 1,130 |
| one8 | 65,537 | 8 | 1 | 1,131 | 829 | 716 | 1,266 | 434 |

- Against Mask, Inv4 improved all 24 original case/process comparisons.
  Inv8 improved 23. On skew its four within-round median ratios were
  1.426, 1.415, **0.993**, 1.428. During launch 2 one Inv8 call took
  4,263 µs wall and 4,265 µs thread CPU. Rows4 also lost to Gather there
  (0.947). The cause remains open. No sample was discarded.
- Four-way interleaving with ordinary modulo lost on every 15-draw case.
  Swapping bytes and packing afterward also lost to direct Mask. Rebuilding
  a full reciprocal table cost more than Inv8 at each pooled median.
  Reusing one can help. On balanced it took 1,780 µs, plus a separate
  147 µs median table fill and 8(N+1) bytes of persistent storage.
- Direct byte swaps sometimes lost to signed float swaps. On short they
  won only one of four launches. Interleaving eight draws without reciprocal
  reduction also lost on every 15-draw case. The table-free variants need
  up to 4N or 8N bytes of active scratch, plus N input bytes after conversion.
- Early improved all six address-producing comparisons. The short case
  skipped zero random words yet Early beat Spill. The timing difference
  cannot be attributed entirely to the skipped suffix. On one8, Early
  skipped 329,532 of 524,288 random words. On sparse it skipped 3,869
  of 1,228,830. Mask and address consumers have different downstream costs.

## Algorithm and checks

The four controls in [host.inc](host.inc.xz) preserve the old direct float
swaps, byte swaps, packed masks and conditional address output. The
[driver](draw.cpp) additionally tests swap-then-pack, simultaneous 1/2/4/8
streams with modulo or reciprocal reduction, and cold and warm reciprocal
tables at widths 4/8. Each lane has independent state and N bytes of
scratch. Group widths halve for tails. At width eight, 15 draws use
8+4+2+1 and three draws use 2+1. Three draws cannot establish an
eight-lane advantage.

For B = 2⁶⁴ and 2 ≤ n ≤ 2³², let m = floor((B−1)/n) and δ = B−nm.
Since 1 ≤ δ ≤ n, xm/B = x/n − xδ/(nB) differs from x/n by less than one
for every unsigned 64-bit x. The high half of the product is the integer
quotient or one less. Its product with n cannot overflow. The first
remainder is below 2n, so one conditional subtraction suffices. Keep 64
bits until after this correction. Among 4,588,095 targeted checks,
2,129,380 required correction and 45,828 initially exceeded UINT32_MAX.
These frequencies describe adversarial inputs. At n=1 no RNG word is used.

In descending Fisher–Yates the chosen value is final at n−1. Emit its
bit or minority address, then replace it with the last prefix value.
Spill stores the next position unconditionally and advances the cursor
on minority only. It uses one extra word across sequential draws.
Rows4 uses disjoint spill words with timed compaction. Early stops when
all minority labels are accounted for, advancing the SplitMix state
by the remaining number of increments modulo 2⁶⁴. The shortcut depends
on implicit bijections, known mass and binary labels. Explicit gathers,
arbitrary numeric targets and other streams need separate reasoning.

The gate checks 47 fixtures including bit boundaries, both minority
orientations and large seeds. It permutes u64 indices, gathers floats
and independently reconstructs masks and addresses. New index paths
check each j and final RNG state, including the skipped suffix. The timed
specializations also check complete outputs outside the interval.
Ten signed input and float-bank fingerprints match the earlier GPU gate.
FNV-1a is a diagnostic, separate from receipt SHA-256.

## Measurement and reproduction

[bench.inc](bench.inc) times conversion, scratch copies, shuffle and output
formation with preallocated ordinary heap buffers. It excludes admission,
allocation and validation. Shape and arm order are randomized reproducibly.
Each process uses a Williams square, balancing position and ordered
within-round neighbors. CPU time surrounds the raw monotonic wall timer.
Nine of 12,800 calls exceeded both a 50 µs and 5% wall-minus-CPU gap.
The control cannot exclude clock variation or shared-resource contention.

Run `python3 -IB replay.py --test` here for offline replay using Python
3.11+. It checks source hashes, the [archive](runs.json.xz), the exact
GPU gate and CPU logs, randomized order and five damaged-record controls.
It prints all 20 arms, absolute CPU and wall times, setup, context data
and per-process median paired reference/arm ratios. Above one favors the
arm. The archive retains original stdout and build identities. Local
wrapper hashes are historical metadata. Replay alone does not execute
the arithmetic or attest to hardware.

For a separate, fresh run on Linux x86-64 use these files from this
directory. GCC 15.2 and C++20 were used, including GNU 128-bit unsigned
multiply, attributes, inline assembly barriers and Linux thread clocks.
The compressed header retains the measured bytes, including a final empty
line. Run the offline replay to verify the input digests before building.
Use an available logical CPU for `cpu`. The recordings used CPU 2.

```bash
set -euo pipefail
out=$(mktemp -d)
cpu=2
cp draw.cpp bench.inc rng.inc "$out"
xz -dc host.inc.xz > "$out/host.inc"
(
  cd "$out"
  taskset -c "$cpu" g++ -std=c++20 -O3 -march=native -fno-fast-math -g0 \
    -Wall -Wextra -frandom-seed=draw29 draw.cpp -o probe
  nice -n 12 taskset -c "$cpu" ./probe check > check.jsonl
  for i in 0 1 2 3; do
    nice -n 12 taskset -c "$cpu" ./probe bench "$i" > "bench-$i.jsonl"
  done
)
python3 -IB replay.py --fresh "$out"
```

Keep fresh results separate with their compiler, source, executable and
machine identities. A native-target binary is specific to its build host.
