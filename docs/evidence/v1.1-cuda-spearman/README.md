# CUDA Spearman on complete finite unaries

**Experimental, outside supported dispatch.** On a physical RTX 4060
Laptop GPU the stock and candidate kernels returned identical score words
for every tested descriptor. Radix sorting removed the quadratic feature
scan. A simpler scan used fewer warp instructions on the smallest panel.
The profile counters establish a work reduction on specific inputs.
Latency, energy, production eligibility and end-to-end benefit remain open.

## Where the work goes

The cached stock kernel has already ranked the target. It still counts
values less than and equal to each feature value by visiting the full
paired population for every row. This repeats even when a resident
nonlinear projection can be reused. The [standalone probe](../../../tests/gpu/experiments/cuda_spearman/README.md)
uses the existing table from the [pinned source](https://github.com/onlyxItachi/GAFIME/blob/7de1fb7998be47b293eb717a0f56fc46b7976037/src/cuda/precision_kernels.cu)
in the same translation unit. The two stock controls are direct and
cached. The third control stages one complete column in shared memory
and uses short counters without repeated pair or Y tests. Its work
remains quadratic. All new scoring arms require complete finite columns,
a current doubled target rank array, 256 threads, and 128–4,096 rows.

The table gives measured **warp instructions per launch** for mixed
precision, 16 descriptors, one synthetic target with ties, Nsight Compute
2026.2.1. Y preparation is separate. The direct kernel receives no rank
cache. All other score kernels consume it. No column includes ingestion,
ranking the candidate set, significance or Python overhead.

| Rows | Prepare Y | Direct | Cached | Staged scan | Radix | Skip digits | Skip + folded search |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 6,452 | 329,564 | 193,692 | 83,404 | 140,812 | 97,732 | 105,204 |
| 256 | 25,064 | 1,240,604 | 702,620 | 273,548 | 148,492 | 105,092 | 113,844 |
| 512 | 99,024 | 4,868,508 | 2,726,684 | 1,016,844 | 162,188 | 120,868 | 132,420 |
| 1,024 | 393,632 | 19,349,660 | 10,805,276 | 3,977,740 | 247,196 | 185,300 | 209,860 |
| 2,048 | 1,569,600 | 77,213,340 | 43,084,316 | 15,797,132 | 427,548 | 324,028 | 378,516 |
| 4,096 | 6,268,544 | 308,546,204 | 172,129,820 | 63,028,876 | 793,756 | 604,532 | 712,812 |

At 2,048 rows the cached kernel has 67,108,864 X inner positions.
The basic radix kernel has 262,144 item visits across eight passes
and 720,896 lookup comparisons, plus histogram work, synchronization
and final scoring. These are derived loop counts. At 4,096 rows even
preparing Y once costs more instructions than the proposed X ranking
and scoring on all 16 descriptors. Warm reuse matters.

## Ordering and layouts

Collapse the two zeros, invert negative storage words and flip the sign
bit of nonnegative words. Unsigned order equals numeric order on the
finite domain. Pad to capacity 512, 1,024, 2,048 or 4,096 with the
largest unsigned key, strictly above every finite key. One block owns
one descriptor.

Each digit step forms a histogram by digit and consecutive group of
32 input positions. Equal-digit lanes in a group share a mask. Its first
lane publishes the count. An exclusive prefix in digit then group order
plus the number of matching predecessor lanes gives each key a unique
destination in stable order. Induction from the least significant digit
gives sorted keys. CTA barriers separate each use of the union for
histogram, exchange and reduction. The basic sort has seven barriers per
pass except for the last reload, or 55 for binary32 and 111 for binary64.

For each original key let F be the number of smaller keys and L the
last index at most equal to the key. Its doubled zero-based midrank is
F + L. At descending power of two d, inspect positions F + d − 1 and
L + d to decide the next bit of the corresponding integer. Previously
selected bits sum to at most capacity − 2d. Both lookups are in bounds.
Each key is present, so the final integers fit below capacity.
Use the original row order, spread flags, reduction strides and native
correlation finalizer. The largest doubled rank here is 8,190.

The [address variants](../../../tests/gpu/experiments/cuda_spearman/layout.py) test the power-of-two
access pattern. Adjacent 32-bit words map to successive shared banks.
Different addresses in the same bank can serialize, whereas reading the
same word can broadcast. See the [CUDA best practices guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks).
For 32-bit keys set b = 5, or b = 4 for 64-bit keys. Fold the next two
b-bit fields of the index into its low b bits by XOR. Higher bits stay
fixed, so this maps each aligned group bijectively to itself. The
permutation P inverts itself and preserves XOR. Apply it to the final
exchange and every lookup. The lifted version stores P(F) and P(L)
throughout the search. All bits at or below d are still zero in the
logical bases. Hence adding d − 1 or d is the same as XOR with that
constant. Their images are compile-time constants in the unrolled loop.
Recover logical indices before summing. The histogram-only variant folds
32-bit counter addresses with b = 5 in place of one padding word per
32 counters, keeping the original storage allowance.

The [sparse variant](../../../tests/gpu/experiments/cuda_spearman/sparse.py) OR-reduces the XOR
of every real key with the first key. Skip a four-bit digit if all its
bits are invariant. Every differing pair retains its most significant
difference. On the retained digits the padding is maximal. Stable ties
keep it behind real keys even when it matches their projected maximum.
If all keys agree, publish directly, including the trailing padding.
The full panel per target takes 1,595 of 2,688 possible digit passes at
each narrow profile and 2,988 of 5,376 at FP64, derived from the input
words. This mixed workload includes constants and low-cardinality columns.
For dense random words, extra tests and barriers can buy no reduction.

## Trade-offs within radix

Each row below is one non-audited 4,096-row mixed score launch.
Register counts are per thread. The last column is the CUDA occupancy
API limit for active blocks per SM. It does not measure achieved
occupancy. There are just 16 blocks in this launch and 24 SMs.

| Variant | Change | Warp instructions | Load conflicts | Store conflicts | Registers | Blocks/SM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| base | Padded histogram | 793,756 | 129,128 | 20,038 | 80 | 3 |
| digits | Fold histogram | 845,212 | 125,620 | 16,530 | 96 | 2 |
| search | Fold final keys | 986,908 | 14,191 | 20,497 | 80 | 3 |
| both | Fold counters and final keys | 1,034,652 | 10,683 | 16,989 | 95 | 2 |
| lift | Search in folded coordinates | 867,996 | 14,191 | 20,497 | 79 | 3 |
| sparse | Skip invariant digits | 604,532 | 129,128 | 20,038 | 80 | 3 |
| joint | Skip and lift | 712,812 | 14,191 | 18,705 | 90 | 2 |

Folding digit counters alone increased instruction and register demand
for a small reduction in conflicts. Skipping digits alone left the same
load conflict count here. The final search accounts for most of the
avoidable conflicts in this experiment. Keeping folded coordinates saves
118,912 instructions versus recomputing each folded lookup. Joint reduces
both warp instructions and load conflicts relative to base, at a cost in
registers. No latency winner is selected. The 4,096-row base FP64 kernel
used 96 registers and 32 KiB of shared memory. Linked resources and ptxas
showed zero local and spill bytes for the 48 new instantiations per build.

## Score parity and counterexamples

[Raw words](full.csv.xz) cover 21 lengths × seven targets × three
profiles × 16 descriptors, including one duplicate. The signals include
zero signs, subnormals, finite extremes, adjacent words, ties, constant
columns and near-one values that coincide in binary32. Each of seven
binaries ran six scoring arms. All **7,056 scores per arm** agreed bit
for bit with direct scoring. The two diagnostic arms also returned
every doubled X rank. The host compared those and native Y ranks to
independent CPU stable sorts and checked input bytes, offset three,
slot two of five, guard regions and untouched slots. The retained CSV
stores host rank fingerprints and all score words. The full device rank
vectors were compared in process.

For an independent reference subtract n − 1 from each doubled rank.
Call the integer dot product C and squared norms A and B. The mathematical
score is zero on a constant axis, otherwise C / √(AB). Compare signed
values by C|C| / (AB) and absolute values by C² / (AB), as rationals.
The [offline oracle](../../../tests/gpu/experiments/cuda_spearman/verify.py) checks single rounding
against exact midpoints using integer squares and separately replays the
native operation order. In quarter units every raw sum and scaled moment
in the binary64 path fits below 4n²(n − 1)² < 2⁵⁰. Rounding in the
variance product, square root and division can still affect the last
bit. For binary32 the tool models 256 strided accumulators, the original
reduction tree and six contraction choices. Only fused local accumulation
and contraction of n times the raw moment matched every FP32 word. This
identifies a consistent arithmetic model on these inputs.

| 147 cases per profile | FP32 | Mixed | FP64 |
| --- | ---: | ---: | ---: |
| Scores differing from single rounding of exact result, of 2,352 | 1,146 | 349 | 411 |
| Exact absolute ties, of 17,640 descriptor pairs | 3,530 | 3,530 | 3,257 |
| Exact absolute ties split | 182 | 0 | 0 |
| Strict absolute comparisons reversed | 2 | 0 | 0 |
| Cases with different absolute order | 47 | 0 | 0 |
| Cases with different absolute winner | 3 | 0 | 0 |

At n = 131 and increasing target, the exact absolute tie between
descending and ascending signals breaks to 0.9999998211860657 versus
1 in FP32. At n = 4,093, signal 5 is one only on the last row and
target 4 is zero only on the first. Their exact correlation is
1 / 4,092, but direct FP32 returns approximately −0.00000716485.
Across the full FP32 fixture two signs flipped, 14 exact zeros became
nonzero, and six strict signed comparisons reversed. The same
discrepancies are present in the original kernel. Earlier slots win
ties for these **inferred** order comparisons. No top-k, permutation,
significance or resampling algorithm was executed in this probe. Never
substitute the exact reference for a contract decision on this evidence.

## Provenance and replay

* Native sources from `7de1fb7998be47b293eb717a0f56fc46b7976037`,
  tree `8fd509e1800fc89a93a3d9ca1e92b72838d04656`, unchanged CUDA
  and common sources at the experiment parent. Linux x86-64, CUDA
  13.5.37, GCC 15.2, sm_89, driver 620.70.10, 24 SMs.
* [Compact manifest](runs.json.xz) has `context` with versions, flags,
  production source and fixture hashes. Each `runs` entry records a
  generated header, binary and ISA digests, linked resources, occupancy
  rows, sanitizer records, and two groups of projected raw measurements.
  Ledger keys are profile ID, radix bit, items per thread and audit bit.
  Values are registers per thread followed by stack, shared and
  local sizes in bytes. The 48 corresponding ptxas spill reports were
  checked per build during extraction. Binary hashes identify these
  local builds. A rebuild can change them.
* [Panel](panel.csv.xz) covers powers of two with target 8. Each capture
  has 126 launches, one replay pass per launch. Rows begin with length,
  profile and arm, followed by the raw counters in the listed metric
  order. The base has three instruction captures and three shared-memory
  captures. Other variants have one and two, respectively. All repeated
  warp instruction and bank conflict counts agreed per cell. Observed
  shared wavefront counts varied, so the repeats are separate. CPU and
  GPU clock and cache behavior were uncontrolled. Nsight Compute supplied
  only diagnostic counters for this study. Host identifiers, unrequested
  fields and incidental time readings are excluded. Full CSV digests
  refer to the original local files.
* Compute Sanitizer 2026.2.1 reported no errors in memcheck or synccheck
  and no hazards from racecheck filtered to the radix kernels, including
  audit variants. All seven builds ran [smoke](smoke.csv.xz) at 131,
  513, 1,025 and 2,049 rows. Base and joint also ran the panel through
  4,096. These scopes leave unaudited executions. See the
  [build, replay and collection commands](../../../tests/gpu/experiments/cuda_spearman/README.md).

Keep these changes outside library builds. Future experiments need
actual resident dispatch, linked graph capture, target lifetime checks,
negative controls for partial populations and schedules, and matched
uninstrumented timing across cardinalities and devices.
