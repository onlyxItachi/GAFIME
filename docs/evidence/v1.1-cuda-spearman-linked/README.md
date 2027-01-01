# CUDA Spearman through the real launch table

**Experimental • RTX 4060 Laptop • mixed precision • no clock claim.**
The finite mixed unary substitution preserved the checked ABI and
installed reports. It moved much of the remaining instruction work to
target-rank preparation. Reducing shared load conflicts also cost extra
instructions. Neither observation ranks elapsed time.

[Fixture and replay](../../../tests/gpu/experiments/cuda_spearman/LINKED.md) ·
[Rank algorithm and limits](../v1.1-cuda-spearman/README.md) ·
[Linked receipts](records.json.xz) · [Counters](metrics.json.xz)

## Source and scope

Five private Linux x86-64 libraries built from
`edac659a49ec2601cef848e9675d880f56fac946`, tree
`4beee6082e96d97ca61bab7c3632edcc6edd159e`. Each non-stock variant
specializes the same mixed scoring hook. The hashes in `builds`
distinguish them even where the demangled names coincide. The exported
symbol sets match. There is no product build switch or packaging change.

The CUDA device reported sm_89, 24 SMs, warp size 32. Driver 620.70.10,
CUDA runtime 13050, NVCC 13.5.37, GCC 15.2.0, CMake 4.3.2, Ninja
1.13.2, single real-architecture Release image. The installed controls
used CPython 3.15.3, NumPy 2.5.5 and the matching implementation in a
local Core wheel built at `a2a39144d0b7de1aa372eeb6bf30a247e585058f`,
SHA-256 `e9dbf5c518d6a210182e62d104829ca4528b76ef485d56b563473d898eadd36f`.
That is a separate input from the explicitly loaded CUDA libraries.
The control verifies installed package files, the extension and the
mapped CUDA payload.

## Executed routes

Six groups ran in fresh processes for each of the five libraries.
All 30 raw outputs matched stock byte for byte within each group.
Another 12 graph-node traces (stock and joint) and three sanitizer
runs (joint full) retained those outputs. The linked record preserves
one output per group, every run's hashes, the installed checks and
the projected traces. The table counts **executed grids**, including
replays and internal work, rather than unique candidates or reports.

| Group | Kernels | Graph launches | Captures | Stock cached mixed unary | Stock direct mixed | Y prep | Replaced | In graph | Sum of widths replaced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed short | 38 | 8 | 7 | 17 | 6 | 3 | 17 | 13 | 40 |
| Typed full | 137 | 20 | 16 | 35 | 22 | 16 | 31 | 16 | 152 |
| Installed short | 6 | 0 | 0 | 2 | 0 | 1 | 2 | 0 | 8 |
| Ordinary | 165 | 15 | 9 | 60 | 0 | 27 | 60 | 20 | 600 |
| Generated | 133 | 10 | 6 | 21 | 15 | 17 | 21 | 5 | 62 |
| Controls | 480 | 55 | 31 | 39 | 96 | 42 | 9 | 3 | 18 |

An entry in “Replaced” means the joint trace substituted the private
radix signature at the corresponding position, preserving grid extent,
graph group and replay occurrence. “In graph” is the subset executed
inside a graph. Y prep includes all profiles. The stock columns refer
to the two exact mixed score signatures tracked by the reader. The direct kernel handles variable arity. The
other private arms have a separate traced case below.

* **Typed ABI.** The 13 successful short calls are a prefix of the
  39 in full. Even a width-one chunk qualifies when the whole plan has
  two unaries. The short replacements were eight grids of width one,
  seven of width two and two of width nine. Tests cover split chunks,
  repeated slots, top-one in both directions, descriptor error handling,
  graph reuse, changes of target, nonfinite controls, constant targets
  and interaction overflow. The full trace retains stock cached launches
  at 128, 1,024, 2,049 and 4,096 samples. Sizes 127 and 4,097 bypass
  the cache. The wide checks include zeros of both signs, subnormals,
  ties created by storage conversion and extreme finite inputs.
* **Significance control.** Three native schedule calls include a
  repeated gather and an invalid late offset. The explicit valid draws
  are identity, all zeros and a cyclic shift. Only hidden source 4
  reaches unit absolute correlation on the shift. The reported IDs are
  1, 2 and 7. Source 1 has score −1. Inclusive full-family maxT gives
  two hits and a corrected p-value of **3/4**. Restricting the maximum
  to returned candidates would give **1/2**. The scheduled path stayed
  stock. This is a guard against an accidental dispatch or a changed
  decision. It does not qualify a new permutation reduction.
* **Installed API.** Per library there were 2 short, 45 ordinary,
  25 generated and 120 control analyses. These counts exclude retained
  report reads and internal draws. Repeated calls, target replacement,
  restoration and reads after closure cover eager and compiled plans,
  with graphs where applicable. The generated panel includes a temporal
  screen with nonfinite lag prefixes and Core-fitted projections with
  executable replay. A finite later scoring stage does not imply GPU
  fitting. Controls include FP32, FP64, width one, row limits, masked
  data and a native permutation schedule with exact ties. Host-driven
  adaptive null replay and bootstrap selection require separate tests.

The oracles sort each axis on paired finite rows. In a zero-based tie
interval `[i,j)` of a paired population of size `m`, the centered
doubled midrank is `i+j-m`. For such vectors u and v the raw covariance
factor is `m*(u·v)/4`. Variance uses the same rule. The numerator before
division by four has magnitude below `4097^4 < 2^49`, so each factor
is exact in binary64. The final product, square root and division still
round. The native host oracle's common power-of-two scaling is exact at
these magnitudes. Check score words including positive zero and ordering
using the applicable tie rule. Other metrics are differential controls.
The balanced FP32 cases do not resolve the broader cancellation examples
in the [standalone study](../v1.1-cuda-spearman/README.md).

Memcheck and synccheck reported zero errors for the full typed joint
process. Racecheck was filtered to the private score kernel and reported
zero hazards. No result here covers failed GPU allocation or launch,
legacy compatibility, alternative block sizes or another device.

## What changed after replacing the feature ranks?

One mixed resident matrix of 1,537 rows and 18 columns, with 16 descriptor
slots (15 distinct) and a single Spearman metric. Nine full ABI reports
used the same descriptors. Each arm's separate Nsight Systems 2026.1.3
node trace shows **one** unary statistics grid, **three** target
statistics grids, **three** target-rank grids and **nine** score grids.
The first target, replacement and restoration had 1, 4 and 4 executions
on their respective graphs. All 16 grids used 256 threads per block.

Two complete Nsight Compute 2026.2.1 passes per arm agreed on the
instruction and conflict counts. Each score grid used 16 blocks. The
table's last column sums warp instructions across all 16 launches
including preparation, **not** across repetitions or CPUs.

| Feature scorer | Registers/thread | Warp instructions/score grid | Shared load conflicts/grid | Shared store conflicts/grid | Warp instructions/all grids |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock cached | 36 | 24,784,739 | 0 | 0 | 225,849,675 |
| Staged scan | 32 | 9,400,787 | 0 | 0 | 87,394,107 |
| Base radix | 48 | 403,203 | 34,636 | 5,300 | 6,415,851 |
| Skip constant digits | 48 | 297,883 | 34,636 | 5,300 | 5,467,971 |
| Skip + XOR lookup | 48 | 345,515 | 3,084 | 5,352 | 5,896,659 |

Each original target-rank grid issued 903,224 warp instructions. The
three preparations account for **49.6%** of the skip-only total and
**46.0%** of the joint total. This fraction depends on update frequency,
width and row distribution. Reusing a target for many reports amortizes
it. A useful next intervention is to test the same rank construction on
the target and retain the existing readiness and invalidation protocol.
The XOR lookup removed many conflicts but added 47,632 warp instructions
per grid versus skipping alone. Store wavefront counts can vary and both
repetitions are retained.

The counter receipt retains all five selected sums, block and grid shapes,
registers, static and dynamic shared bytes, signatures, hashes and
application checks. Systems and Compute are separate instrumented runs
matched by topology and artifact. The compact projections omit raw graph
node IDs. The five counter-panel Systems manifests retain the application
and checker output hashes, empty error streams and trace hashes. Those
five manifests omit the exit codes checked by the collection wrapper.
No profiler durations are used.
A desktop graphics and compute context shared the device. Neither tight
workstation access nor counter repeatability makes this a controlled
latency benchmark. There is **no dispatch recommendation** from these data.
