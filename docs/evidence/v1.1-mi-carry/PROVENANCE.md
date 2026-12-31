# Evidence index and limits

The recorded GPU is an NVIDIA GeForce RTX 4060 Laptop GPU, SM89, driver
620.70.10. The probes report runtime and driver API values of 13050.
They used NVCC 13.5.37 and GCC 15.2.0 with gradual underflow, precise
division and host contraction disabled. [Acquisition metadata](records/acquisition.json)
lists source, executable, build and plan digests, target flags and each
invocation. [The manifest](manifest.json) pins the 20 archived data files.

## Source index

These are the original research commit IDs. The reader requires no Git
history. The source under test is `src/cuda/precision_kernels.cu`. Each
revision includes an ordinary control.

| Revision | Commit | Additional tally modes |
| --- | --- | --- |
| 70 | `0b134d19339955e1bf64b2301888765e3ac43e73` | 1 axis and joint runs, 2 direct joint, 3 joint runs |
| 74 | `b9fd8b988457cd5d0dc2d22cc6b95e32736768e4` | 4 first key per lane, 5 one warp election, 6 one election with staging, 7 partial marginal recovery |
| 78 | `02c795fe0021d28f63f424e4656c93588470cb1e` | 8 retained majority with staging, 9 retained majority with packed cold slots |

The archived probe CSVs retain the original output streams. The host
sweep wrote `worst.csv` to standard error and `epochs.csv` to standard
output. Identical copies share one file. The wrappers and executable binaries are outside this evidence
packet. The index preserves original hashes as identifiers. The reader
checks each archived data file and reconstructs the small run manifests.
It cannot authenticate absent binaries or rerun their original comparisons.

## Rebuilding the two probes

The [host fixtures](../../../tests/gpu/experiments/mi_carry/HOST.md)
regenerate the scalar predictions. The [CUDA fixtures](../../../tests/gpu/experiments/mi_carry/DEVICE.md)
reconstruct revisions 74 and 78 from pinned sources. Use the source
checkout containing this study if later kernels no longer match the pins.

The acquisition digests identify the original host sweep. Its
`epoch77.cpp` included the entire `hot73.cpp` with the earlier entry
point renamed. The published kit extracts the relevant helpers into
`epoch77_model.hpp` and updates the include in `epoch77.cpp`. Both GCC
and Clang reproduced the archived output streams from this version.

A separate build from this kit on 30 December 2026 used the same SM89
device and toolchain. The small and full carry probes and the small,
checkpoint and full oracle probes reproduced all five archived CSVs
byte for byte. This rerun covered the standalone probes only.

| Executable | SHA-256 of the rebuilt Linux executable |
| --- | --- |
| carry78 | `37455e4278bf77dee9921b8aad31e10a2045d1941a20984e65ea79c5e4a7569f` |
| oracle80 | `c560864e0d7ca23dc54c2fbb4cb4c49e6f30ddcf9bcaa8116d8482dd4d492dee` |

Both executables differed from the originals. Comparing `cuobjdump
--dump-sass` output, carry matched exactly. The strict oracle comparison
failed on one of 302,412 lines. The local function name for `saturation`
contained `63d878a4` in place of `f756212d`. Replacing only that complete
symbol in the original dump yielded identical disassembly and an identical
resource report. This comparison establishes the scope of the observed
code difference. It does not establish reproducible ELF files or repeat
the original installed runs and sanitizer coverage.

## What each probe actually checked

* [Warp probe](records/warp-all.csv) at revision 74 ran raw and observed
  modes 0, 2, 4, 5, 6 and 7 on eight mixed cases. Modes 5 and 6 emitted
  event totals. The reader joins the six full grids to the scalar
  `once` rows and the revision 78 score fingerprints. The two 128- and
  256-thread slot cases join the later oracle by score words. They
  exercise drains with a missing or out-of-range lane.
* [Carry probe](records/carry-all.csv) at revision 78 ran raw modes
  0, 2, 6, 8 and 9 and two additional observers for modes 8 and 9.
  Its 33 cases covered 231 launches, 9,456 observed tables, 75,504
  warp records and 33,096 score checks. The driver compared actual
  device tables, traces and guards word by word with the scalar model.
  It printed event aggregates from that checked model. The archive
  retains aggregate counts and fingerprints. Individual device arrays
  and every score word cannot be reconstructed from them.
* [Standalone carry rows](records/host.csv) and the [policy sweep](records/epochs.csv)
  matched between GCC 15.2 and Clang 22.1.6. The carry driver and its
  standalone host run share an oracle. [The reader](paired.py) joins
  all 20 fields of 27 rows by pattern, input order and thread count.
  It separately rebuilds the six tight overlap, disjoint and fixed-lane
  examples. The [17 embedded numeric rows](records/anchors.json) come
  from the original scalar header. They check 42 numbers per full
  `carry16` row. The GPU summaries determine 36 of these. The six
  per-warp maxima survive only in the scalar data and header constants.
  The policies `epoch16` and `epoch32` are scalar controls.
* [Parent comparison](records/oracle-all.csv) ran 102 cases across
  FP32, mixed and FP64. Each used the parent default at revision 74
  plus raw and observed revision 78 modes 0, 2, 6, 8 and 9. The probe
  required exact parent score words and compared histograms, guards
  and early exits to the host. It recorded 1,122 launches, 3,366 score
  checks, 1,200 observed tables and 330 observed early exits. Only the
  parent score words are printed. The mixed and FP64 host tolerance
  was 3e-13, with 2e-6 for FP32. Case errors print five significant
  digits and totals print six. The separate [checkpoint cases](records/oracle-checkpoint.csv)
  exercise 17 votes across rounds 16 and 32 and a three-lane ending.
  The reader recomputes the corrected score from counts 549, 272, 3
  and 6. The saturation helper also probes modes 1 and 3 separately.

Compute Sanitizer 2026.2.1.0 reported zero errors for memcheck with leak
checking, synccheck and initcheck on four subsets. They were
[two warp cases](records/warp-small.csv), [16 carry cases](records/carry-small.csv),
[12 mixed oracle cases](records/oracle-small.csv) and
[six additional checkpoint cases](records/oracle-checkpoint.csv).
The full grids had ordinary runs. No racecheck result is included.
The identical short tool summaries are deduplicated. Tool identity
comes from the recorded launch plans.

## Installed and static evidence

The [installed record](records/installed.json.gz) retains all distinct
case arrays from 36 installed receipts. A single CPython 3.15.3 wheel
from revision 70 was used with 12 CUDA payloads at three precisions.
An acquisition-side check verified each complete canonical receipt
against its original comparison hash, each payload against the build
index and each case array against the cross-revision digest. The export
retains three canonical arrays, summary fields and the original identity
digests. It omits environment paths and redundant receipt wrappers.
The public replay verifies the arrays directly. It cannot reconstruct
or independently authenticate the 36 full wrappers.

For each precision, [the installed reader](installed.py) checks 58 cases
including 29 graph pairs, two target states per case, 1,564 reference
table records, 108 permutation probabilities and 120 Core bootstrap
samples. It decodes little-endian metric bytes, reranks by strength and
candidate ID, takes absolute Pearson strength, recomputes null maxima
over every candidate and counts inclusive ties. It checks the rounded
bootstrap mean, population standard deviation and joint decision.
Retained numerical references use ceilings of 3e-7 for FP32 and 2e-15
for mixed and FP64. These records include table digests and counts of
occupied bins. Full source matrices and all individual cells are absent.

The [static table](records/isa.csv) and [function summaries](records/isa-meta.txt)
cover one earlier comparison binary and those same 12 payloads. The
earlier binary is called `parent` in this table. The oracle's parent
is separately identified as revision 74. For each binary the 33 MI
functions span three profiles and 11 bin specializations including
dynamic bins. The three ordinary builds matched all 33 earlier code
hashes and resource rows. Each opt-in build changed all 33. The
acquisition tool hashed trimmed cuobjdump lines containing instruction
comments and counted decoded opcode stems. The offline reader verifies
the tables and reported inventory deltas. Re-disassembly, export checks
and validation of the remaining functions require the original binaries.
