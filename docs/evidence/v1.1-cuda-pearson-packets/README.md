# CUDA permutation Pearson with bounded target packets

**Experimental.** One CUDA block can score several target shuffles for
the same feature without changing the tested statistical decisions. The
work here reduces the number of kernel submissions for an eligible subset.
An application speedup remains unmeasured.

The [reproduction kit](../../../tests/gpu/experiments/cuda_pearson_packets/README.md)
works on a private export. There is no build switch in the product, new
symbol, default path, public API or wheel payload. Source pin
`3fa430e4574f223c90c76cd2130e3f2a8de59937`, tree
`668c5863a3796c2139d8a59b420e73f27fe542e7`. Later Core work through
`b00e924376f457bd95435fb90b88e2b644a8e8bf` leaves the CUDA and
common input files unchanged. The probe code and generated translation
units have separate identities in the records.

## Why keep the original reduction?

At 15 rows, draw 6 is one binary64 step below the observed correlation
using the cached target moment. Recomputing the variance of the shuffled
values turns that miss into an inclusive hit. At 517 rows the archived
control has zero hits in 25 draws. A close score alone cannot justify a
statistical substitution. See the [CUDA reference](../v1.1-pearson-ties/main-cuda.json)
and [earlier investigations](../v1.1-permutation-pearson-oracle.md).

A packet of K draws shares feature loads and centering. Each active
target keeps the same T256 lane order, double FMA chain, halving tree,
cached moments and finalizer as the ordinary kernel. Both mixed (float
storage) and FP64 (double storage) accumulate in double. The comparison
uses the maximum absolute score across **all** descriptors, including
unreported winners. No change to the disqualified MMA reductions follows.

## What ran

One physical NVIDIA GeForce RTX 4060 Laptop GPU, sm_89, 24 SMs, Linux
x86-64, driver 620.70.10, CUDA 13.5.37, GCC 15.2.0, CMake 4.3.2 and
Ninja 1.13.2. Fixed seed 201. The device ran correctness checks under a
workstation lease. Host paging precluded a controlled timing comparison.

### Standalone bank

[Short cases](check.csv.xz) and [longer banks](bank.csv.xz) cover 32
profile/fixture combinations and 344 draws. The harness compiled the
ordinary kernel table directly. K=1, 2 and 4 reproduced all 3,826 scalar
null scores bit for bit. The test compared every maximum and 3,822
cumulative counts per arm and checked 1,056 p-value words across the
four arms. The separate Python replay with `math.fma` reproduced the
3,826 null and 266 observed scalar words and rejected 11 changed
records. K-specific null words and moment checks were compared during
execution. The files retain scalar words and per-arm p-values.

This harness assumes finite inputs and finite moments. Finite data alone
does not guarantee finite variance. Its padded descriptor offset exercises
indexing only. At 65,539 rows × 32 features × 15 draws the full target
bank alone costs 7,864,680 bytes on each side in FP64. It scales with
draws. A single draw offers no within-packet feature reuse.

### Public ABI with streamed packets

[Raw records and identities](reports.json.xz) cover stock and six linked
payloads. All have the same exported names and types. A single driver
checked the origin of each loaded function. Each payload returned the
same resident score words, rejection statuses and **4,562 corrected
p-values** across the three panels. Memory forecasts differ as planned.
The checker requires both the completed packet trace and the final ABI
result. A trace alone precedes restoration and output.

| Panel per payload | Matrices | Successful calls | P-value words | Resident score checks |
|---|---:|---:|---:|---:|
| Lifecycle and decisions | 15 | 73 | 206 | 102 |
| Threshold census | 15 | 581 | 1,254 | 596 |
| Capacity and width | 12 | 36 | 3,102 | 48 |

These are checks on deliberately overlapping fixtures. The lifecycle
panel includes six rejected calls, aliased observation and output spans,
target replacement and restoration, repeated-index gathers, graph calls
and an all-invalid FP64 case. The last pairs opposite finite extrema
with a zero target. All null scores are NaN, giving maxima of negative
infinity. The caller's zero and NaN observations yield 1/6 and 1.
Inactive tail lanes must never contribute to a nonfinite threshold.

**Distribution check.** For 148 finite draw prefixes the driver supplied
1,208 threshold slots plus 40 padding slots in 578 requests. For each
distinct modeled absolute maximum m it submits m and the next higher
binary64 value. The difference of the two inclusive hit counts is the
multiplicity at m. These multiplicities accounted for every draw at
every prefix. The observations recover the tested distributions under
repeatable calls. They cannot identify individual candidate words or
execution order within a call. The recorded ABI maxima are host model
outputs. The separate bank test covers individual scalar null scores.

**Capacity check.** The forecast and launcher use the same predicate.
Eligible calls add K × (rows × storage width + 8 × descriptors) transient
device bytes. A one-draw request still reserves K rows of scores and K
targets. The checks exercise exactly 16 MiB for each K and then add a
single FP64 input row. Each corresponding packet route ran at the limit
and declined above it. A nonfinite target also stayed ordinary. Both
profiles exercised 256 and 257 reports in reverse order with signed
neighboring thresholds. At 257 descriptors the fused build retains
packet scoring but uses separate reductions.

### Work and costs

In the lifecycle panel, 50 of 73 successful calls qualified for packets,
covering 390 shuffles and 2,286 descriptor scores. Explicit offsets,
repeated gathers and graph requests retained the ordinary loop. For
these 50 calls the host trace establishes completed packets. The
following launch counts follow from their submission code. They
exclude allocation, preparation, restoration and the 23 fallbacks.

| K | Packet score launches | Split max and count launches | Fused postprocessing launches | Registers per score thread | Registers per fused thread | Static shared bytes per block, each kernel |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 390 | 780 | 390 | 32 | 10 | 2,048 |
| 2 | 214 | 780 | 214 | 36 | 13 | 4,096 |
| 4 | 122 | 780 | 122 | 40 | 22 | 8,192 |

These are linked sm_89 resources from `cuobjdump`. The standalone K=1
bank used 26 registers. K=2 and K=4 used 36 and 40 there too. All listed
packet functions reported zero stack and local bytes. Wider packets
cost more registers and shared memory and may expose too few blocks.
The launch counts do not measure memory transactions or occupancy.

The matrix retains pinned staging beyond the transient device budget,
which excludes host growth and any overlap during replacement. Each
packet still requires host shuffling, a copy and synchronization. Explicit
graphs do not get this optimization. A larger request forecast can
itself block admission under a tight budget. No broad fallback policy
for an insufficient user budget is proposed.

## Limits and next decision

Compute Sanitizer 2026.2.1.0 reported zero memcheck errors on the short
bank and the split4 and fused4 lifecycle runs, zero synccheck errors
and zero racecheck hazards on the fused4 lifecycle run. Instrumented
stdout matched. These checks do not cover allocation or stream failure
injection. The existing transient-buffer destructor cannot report a
failed free. Before considering admission, test failure recovery and
large or growing report sets, and compare complete calls, including
transfers, cold allocation, target restoration and graph alternatives,
across representative hardware. Keep this isolated until then.
