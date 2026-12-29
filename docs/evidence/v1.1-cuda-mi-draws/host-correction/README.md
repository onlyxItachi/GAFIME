# An unsigned correction in the host shuffle

On the balanced case with 81,923 rows, 48 features and 15 draws, four-way
mask generation took **1,645.2 µs** with an explicit unsigned correction
and **3,407.7 µs** with a conditional expression in the same executable.
The corresponding warm wall times were **2,388.0 and 4,154.6 µs**.
The simpler Fold baseline took **3,407.0 µs** overall. The comparison
uses the same packed output, transfer, GPU scoring, maximum statistic
and inclusive decision rule. These are laboratory measurements of a
fixed unary family on one machine. No runtime dispatch or release
qualification changes.

## Why the host result reversed

The [standalone experiment](../../v1.1-draw-preparation/README.md)
compiled the host stage directly with GCC 15.2 for the local CPU.
Its four-stream reciprocal version beat direct mask generation in all
24 shape and launch comparisons. In the CUDA translation unit the same
strategy lost all 24, including a repeat with native host tuning. The
input and signed float permutation fingerprints agree across all ten
common controls. The executable, wrapper code, memory placement, process
schedule and compiler path differ. The original standalone executable
was temporary, so its instruction selection remains unknown.

| Balanced study | Mask shuffle µs | Inv4 shuffle µs | Inv8 shuffle µs | Rounds per launch |
| --- | ---: | ---: | ---: | ---: |
| Standalone CPU | 2,642.2 | 1,985.7 | 1,858.1 | 20 |
| Generic host under NVCC | 2,670.8 | 3,425.1 | 3,616.9 | 16 |
| Native host under NVCC | 2,670.7 | 3,458.0 | 3,626.2 | 16 |
| Same-binary correction study | 2,662.1 | 3,407.7 | 3,594.1 | 18 |

Times throughout this packet are medians of four launch medians. The
standalone report pools samples, so its displayed times differ slightly.
Ratios and adverse counts always use same-round pairs inside one build.
For full wall comparisons use Fold. Mask and Fold share host preparation,
but Mask uses a different GPU finalizer. See [all paired results](RESULTS.md)
for the three embedded studies and the six common CPU cases.

## One expression, two generated loops

For a prefix length `n > 1` let B = 2⁶⁴, m = floor((B − 1)/n) and
δ = B − mn. Since 1 ≤ δ ≤ n and 0 ≤ x < B, the difference
x/n − xm/B = xδ/(nB) lies in [0, 1). The high half q of x·m is
the true quotient or one less. Then r = x − q·n is in [0, 2n).
Both forms below yield `x % n` with full-width unsigned intermediates.

```cpp
// Inv
return r >= n ? r - n : r;
// Select
return r - (n & (uint64_t{0} - uint64_t(r >= n)));
```

Every draw has its own seed and mutable prefix. The chosen label is
final at position n−1. Copying the last active label to its selected
position preserves the next prefix. At n=1 the code emits index zero
without advancing SplitMix. Four-way groups use 4+4+4+2+1 for 15 draws,
eight-way groups use 8+4+2+1. Both reduce to 2+1 for three draws. Short
and wide therefore provide repeated tail controls.

In the non-audit four-stream host function, all three embedded Inv4
versions have three conditional jumps and one conditional move at the
remainder corrections. Select4 has four conditional moves. Generic
Inv4's **381 normalized instructions** agree across the two revisions.
Select4 has 366. Replay checks every instruction in the control comparison
after expressing jump targets relative to the function and naming the
four memmove calls. [Site addresses](RESULTS.md#four-stream-host-disassembly)
refer to the original linked images. The evidence supports a code
generation explanation. Other scheduling and register changes may
contribute. No branch-miss counter was measured, and source syntax alone
cannot guarantee this lowering on another compiler.

## Wall time and adverse pairs

| Shape | Fold µs | Inv4 µs | Select4 µs | Inv8 µs | Select8 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 700.6 | 767.1 | 573.6 | 769.0 | 572.7 |
| narrow | 4,673.9 | 5,924.5 | 3,073.4 | 6,272.2 | 3,405.6 |
| wide | 1,258.2 | 1,347.8 | 1,029.0 | 1,353.8 | 1,032.3 |
| balanced | 3,407.0 | 4,154.6 | 2,388.0 | 4,344.7 | 2,496.6 |
| sparse | 3,291.5 | 4,076.8 | 2,291.7 | 4,288.2 | 2,418.1 |
| skew | 3,304.8 | 4,030.9 | 2,281.3 | 4,240.8 | 2,416.0 |

All 24 launch medians favored each Select arm over both its matched
Inv arm and Fold. Among 432 pairs per comparison, Select4 took longer
than Inv4 in **16 wall pairs** and **one shuffle pair**. Relative to
Fold those counts were **25 and 11**. Select8 had **13 and zero**
against Inv8, **26 and 10** against Fold. Wider interleaving did not
win consistently. Select8 lost **316 wall pairs** to Select4.

The six shapes run in three two-shape processes per launch. Each process
warms all arms and balances positions and ordered neighbors within rounds.
Odd launches reverse arm and shape traversal. All intervals are retained.
The standalone task used CPU 2, ordinary heap output and a monotonic raw
wall timer. Embedded tasks used CPUs 2 and 3 as an affinity set, pageable
byte prefixes, pinned output and a steady clock. Both shuffle timers
include binary conversion, per-draw copies, RNG, reduction and packing.
The embedded wall interval adds admission, threshold and mask transfers,
feature preparation, GPU counts, the MI reduction, full-family maxima,
inclusive counts, synchronized readback and p-values. Allocation, initial
upload, setup and verification copies are outside it. The common prefix
pool holds nine bytes per row across all arms. Neither trial isolates
device throughput or measures full discovery. The shared-workstation
guard and two boundary probes cannot establish continuous isolation.

## Provenance and replay

- The standalone CPU controls use `000b9f4ea5e93c5d18542afb7ff5d000f405ea9e`
  from the [original trial](../README.md). The embedded baseline is the
  [two-column trial](../two-column/README.md) at
  `c27d9611ec8f1e777377b9599e0464df6c372c5a`.
- `d6e8b002c398915597df3033d1894c33f4dcd675` retained a stale
  twelve-arm order check. Its first timed batch failed validation. The
  packet retains the guard transcript through the audits, error label
  and exit record. It omits machine-specific traceback paths. Original
  log SHA-256 is `70e7082844a9a3aeaff8ea82448168052b0b9c701031afa05edfb26fe2f2c38c`.
  `d8fce832ad95babb38fd7e122415bb19dd0134a1` fixed order validation
  before the accepted trials. Its staging checks were superseded by
  complemented masks and deliberately wrong in-range addresses. Neither
  predecessor contributes timing samples here.
- `f1e1ba7baf7ace01b6ba5bfe865c8e2fd7e6bbdc` supplied the 16-arm
  generic and native-host builds. The latter adds `-march=native` and
  `-fno-fast-math` to host compilation. The 18-arm study uses
  `47d8367fb7ab196069b044b3be6578aa2d7974b8` with generic host flags.
  CUDA 13.5 targeted SM89 on an NVIDIA GeForce RTX 4060 Laptop GPU.
  The measured verifier sources are [oracle16.py](oracle16.py) and
  [oracle18.py](oracle18.py).
- Capsule SHA-256 is `467f67aabeabd9b95940ea0845daf5aafab208f2396f85e521d17e10f231c43d`. Its 20,064 timed embedded intervals
  retain raw receipts, launch reports, guard records, build identities,
  fixture snapshots and normalized instruction traces. Two generic tool
  path tokens are expanded before checking the original source and build
  hashes. Executables are excluded.

Run in this directory with Python 3.11 or later and the sibling packets
in place. Replay reads local records without a compiler, GPU or network.

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables
python3 -IB replay.py --json
python3 -IB replay.py --assembly
```

`--raw` emits the embedded records keyed by filename. With a trusted
local clone containing the original revisions, `--git PATH` also checks
parentage, tree IDs, scope and every recorded input. With the original
ELFs under `generic/bank`, `native-host/bank` and `selection/bank`,
`--binaries PATH` checks their SHA-256 and regenerates normalized symbols
using GNU nm and objdump. It never executes them. Archive replay alone
cannot independently rederive instructions from absent ELF files.

Each physical gate audited exact per-position remainders, packed masks
and padding, count tables, score bits, maxima, inclusive hits, p-values
and target restoration. Per-round checks covered final decisions and
score bits. Offline replay checks the historical records, validates
the paired schedule and reproduces the stored reports. It compares
the output bits against the two-column controls while allowing the
native-host scalar reference's bounded rounding differences. The
additional address-emission controls apply only to known minority
counts under implicit bijective shuffles. No inference extends to
explicit gathers, arbitrary target alphabets or adaptive selection.
