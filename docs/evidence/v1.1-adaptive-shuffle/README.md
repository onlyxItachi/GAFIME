# Reusing rank shuffles in adaptive maxT

At **32,768 columns and 33 permutations**, warm mixed-precision analysis
fell from **4.289 to 2.084 ms** on Core, **15.760 to 8.048 ms** on CUDA
and **17.909 to 7.611 ms** on ROCm. All eight matched process pairs on
each backend favored B. With just one permutation at the same width,
CUDA took longer in seven of eight pairs. At 32 columns, neither GPU
showed a consistent benefit from reuse.

This is a host planning comparison for a 64-row, tightly capped Pearson
search. Both arms use the same accelerator payloads. The results measure
public calls, including planning and native execution. They do not measure
individual GPU kernels or establish gains for tall data or other metrics.

## What can be reused

An adaptive permutation changes the target. The engine must compute and
rank fresh unary scores on **every draw**. A had also been shuffling and
discarding a width-sized index vector to advance the planning RNG before
each capped higher-arity shuffle. The Fisher–Yates swaps depend on the
seed and lengths, independently of which features fill those positions.

B builds a [shuffle of rank positions](../../../crates/gafime-orchestrator/src/plan/combos.rs)
once per eligible repeated search. [Core](../../../crates/gafime-cpu/src/significance.rs)
uses the supplied pool length. The [GPU host path](../../../crates/gafime-py/src/continuous.rs)
can also keep the sampled unary IDs. This takes 10 or 42 retained 32-bit
words respectively on these cases. The 64 KiB budget covers the optional
schedule. Core already receives a separate unary pool. At width 32,768
that vector can retain 128 KiB of capacity across draws even after its
length falls to 32. The ten extra positions cost 40 bytes. Building the
GPU unary order can still need width-sized temporary storage. These are
source-level sizes. Excessive schedules use direct planning, and a changed
shortlist length requires a fresh shuffle. RNG advancement includes every
rejection draw even without a materialized vector. An expanded family
with changing width has its own schedule.

The measurements support using bounded reuse on repeated wide searches
while retaining direct planning outside eligibility. They include the
associated in-place ranking changes. They cannot isolate the cost of each
change. No score, target-specific order or maxT statistic can be reused
by this argument. See the [execution contract](../../eager-resident-compiled-execution.md).

## All paired timing cases

A and B are wall medians in ms. Each of eight fresh processes per arm
contributes the median of its **seven** warm calls. Ratios report the
median of within-pair A/B times. Above one favors B. The wins column
counts pairs with lower B warm wall time. CPU uses process time on the
same seven calls. First and Compile are wall ratios for the first analysis
and compilation of each cell. P counts permutations.

| Backend | Columns | P | A ms | B ms | Warm A/B | B wins | CPU A/B | First A/B | Compile A/B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| core | 32 | 0 | 0.0168 | 0.0169 | 1.003 | 4/8 | 0.997 | 1.086 | 1.065 |
| core | 32 | 1 | 0.0549 | 0.0551 | 1.006 | 4/8 | 1.006 | 0.994 | 0.851 |
| core | 32 | 33 | 0.1929 | 0.1455 | 1.349 | 8/8 | 1.418 | 1.039 | 0.968 |
| core | 1,024 | 0 | 0.0451 | 0.0472 | 0.957 | 1/8 | 0.909 | 0.993 | 0.889 |
| core | 1,024 | 1 | 0.1095 | 0.1100 | 0.989 | 3/8 | 0.977 | 0.985 | 0.866 |
| core | 1,024 | 33 | 0.3053 | 0.2033 | 1.480 | 8/8 | 1.662 | 1.445 | 0.967 |
| core | 32,768 | 0 | 1.0371 | 1.0322 | 1.001 | 4/8 | 0.993 | 1.044 | 1.164 |
| core | 32,768 | 1 | 1.9375 | 1.9377 | 0.982 | 3/8 | 0.985 | 0.997 | 1.052 |
| core | 32,768 | 33 | 4.2888 | 2.0839 | 2.050 | 8/8 | 2.844 | 2.100 | 1.135 |
| core | 65,536 | 0 | 2.0915 | 2.0719 | 1.022 | 6/8 | 1.017 | 0.994 | 1.164 |
| core | 65,536 | 1 | 3.8694 | 3.8422 | 1.014 | 6/8 | 1.010 | 0.992 | 1.051 |
| core | 65,536 | 33 | 10.1828 | 4.0104 | 2.511 | 8/8 | 3.617 | 2.209 | 1.056 |
| cuda | 32 | 0 | 0.0675 | 0.0677 | 0.992 | 2/8 | 0.992 | 0.985 | 1.062 |
| cuda | 32 | 1 | 0.2879 | 0.2898 | 0.995 | 3/8 | 0.995 | 0.986 | 0.967 |
| cuda | 32 | 33 | 6.0944 | 5.9560 | 1.017 | 5/8 | 1.016 | 0.982 | 0.894 |
| cuda | 32,768 | 0 | 1.0589 | 1.0628 | 0.999 | 3/8 | 0.999 | 0.993 | 1.023 |
| cuda | 32,768 | 1 | 2.1315 | 2.2760 | 0.937 | 1/8 | 0.932 | 0.972 | 0.960 |
| cuda | 32,768 | 33 | 15.7603 | 8.0477 | 2.007 | 8/8 | 2.005 | 2.005 | 0.919 |
| rocm | 32 | 0 | 0.0869 | 0.0980 | 1.016 | 6/8 | 1.016 | 1.018 | 0.808 |
| rocm | 32 | 1 | 0.2824 | 0.2794 | 0.995 | 4/8 | 0.995 | 0.951 | 0.985 |
| rocm | 32 | 33 | 5.0917 | 5.0973 | 0.996 | 3/8 | 0.996 | 0.969 | 1.106 |
| rocm | 32,768 | 0 | 1.0977 | 1.1441 | 0.957 | 3/8 | 0.957 | 1.017 | 1.152 |
| rocm | 32,768 | 1 | 2.6047 | 2.6552 | 0.995 | 4/8 | 0.996 | 1.029 | 0.958 |
| rocm | 32,768 | 33 | 17.9086 | 7.6113 | 2.349 | 8/8 | 2.349 | 2.514 | 1.118 |

Zero draws disable inference. One draw keeps direct scheduling. Both
controls vary in either direction, particularly compilation at small
widths. At width 32,768 with one draw the CUDA warm ratio was 0.937,
including 0.854 for AB and 0.980 for BA starts. At that width with 33
draws, both start orders favored B on each backend. These local observations
cover a fixed, deliberately diagnostic input. They are repeated process
comparisons on a shared workstation, without a claim of independent
datasets, statistical significance or release qualification.

## Decision check

The planner seed is 4,294,967,303. For widths above 32, shuffle the
feature IDs in CPython order and keep 32. Use seed 6 to assign 32
distinct nonzero Walsh codes sampled from 1 through 63 to those features.
Other columns repeat codes 1 through 63. Shuffle 32 pairs of alternating
+1 and −1 with the same data generator for the target. The 64-row column
of code c at row i is +1 for even parity of the bits in i AND c, and −1
otherwise. Each observed or permuted target is balanced.

The selected unary columns have zero mean, as does the product of any
distinct pair. Products correspond to XOR of codes. Pearson is exactly
the integer dot product divided by 64. For each target, take the ten
largest absolute unary scores, shuffle them from the RNG state after unary
sampling, and score the first 32 pairs in combination order. Tied strengths
retain ascending feature ID on Core and unary-plan order on the GPU paths.
MaxT uses all 64 candidates of each draw. The eight strongest observed
rows use one plus the number of null maxima at least as large as their
absolute score, divided by P + 1. FP32 returns binary32 p-values.
The permutation stream is separate from the CPython planning stream.

**Counterexample.** At width 32,768 with 31 draws, the leading unary
`interaction:14` (feature 10,861) has p = 23/32 on Core and 22/32
on CUDA and ROCm. Two incorrect alternatives each yield 21/32 on both
tie policies. One freezes the observed ranking across nulls. The other
resets the rank RNG without consuming the capped unary shuffle. These
are offline negative controls. The arms agree **within** each backend.
Cross-backend tie policies differ.

The [captured worker](walsh29.py) computed its reference using integer
Walsh dot products. At every return it required the requested backend
and precision and compared all observed IDs, ordered combinations and
scores, then all tested IDs, combinations and p-values, for exact numeric
equality. Each output digest hashes the expected report after checking
the public values. The recorded null maxima belong to the oracle. They
are not a dump of hidden engine intermediates. Signed zero bits are not
distinguished by the numeric comparison. The [offline replay](replay.py)
reconstructs the inputs, signs via bit masks, distances via popcount,
null maxima and output hashes separately from the worker.

## Coverage and boundaries

The [archive](records.json.xz) contains **60 processes, 708 compiled cells
and 4,428 analyses** across 18 guarded phases on 2026-12-29 UTC,
01:45:32–01:55:20. All use Pearson, maximum arity two, per-arity cap 32,
top ten features, eight inference rows when enabled and one repeat
(bootstrap off). The default resident option is enabled and device index
defaults to zero. These are the three schedules.

| Purpose | Widths | Precision | P | Warm calls | Process pairs per backend |
|---|---|---|---|---:|---:|
| Initial check | 33, 32,768 | mixed | 0, 3, 31 | 1 | 1 |
| Verification | 32, 33, 1,024, 32,768 | FP32, mixed, FP64 | 0, 1, 31, 33 | 1 | 1 |
| Timing | 32, 32,768 plus 1,024 and 65,536 on Core | mixed | 0, 1, 33 | 7 | 8 |

Checks ran AB and their clocks remain separate from timing. Timing
processes ran AB, BA, BA, AB, BA, AB, AB, BA. Each arm ran its complete
grid in one process per pair, iterating width, then precision, then P.
Both arms use the listed order on even zero-based pairs and reverse all
three axes on odd pairs. The timing phases grouped two pairs at a time under
the shared workstation and campaign locks, with nice increment 12.

The worker times compile after input generation and engine creation.
Each compiled handle gets a first call, one warmup and then the warm
calls. The wall clocks stop on public return. CPU times cover all analysis calls
in order, including the first two entries. Traversal, checks and close
are outside these clocks. GPU timings include host work with no extra
profiling synchronization. RSS is the Linux process high water in KiB
through close of each cell. It includes earlier cells, inputs, checks and
runtime overhead. It cannot estimate device memory or isolate the optional
index storage. No Metal, bootstrap, invalid-input, oversized-schedule or
decision-path measurements are included.

## Source and reproduction

| Arm | Git commit | Wheel SHA-256 |
|---|---|---|
| A | `d915d6720baeddb0cc4d01feb71232fcf633cd7e` | `7349a7f63efa4cc9882fabee1d9829c30c16458ed4579fa19bae163318f453d9` |
| B | `6f58b1ab0fbb08091c0c64f601acbc334b4429cc` | `b38c9aec24082b360005ef3611dc70d75ea684b4f3e29c744dadf1331ea4f9c3` |

Both development wheels share a filename. Build each from its exact
Git archive in a fresh target directory with Rust 1.100.1 and Maturin
1.16.0 using `maturin build --locked --offline --release --interpreter "$python" --out "$dist"`.
Install into separate CPython 3.15.3 environments with NumPy 2.5.5 and
Polars 2.2.0. Verify source and build provenance separately. The worker
checks the loaded extension against the supplied wheel and verifies the
extension and requested GPU library mappings via Linux procfs. It does
not verify the full installed Python tree or attest source by itself.

The two default Release libraries were built from
`4749185335e6c4c42d72e940a3028f11a61ddccd`. Its Git subtree for
`src/`, `a55d43c7fdae31d16f4426dabd4107a764d46e9a`, is identical in
A and B. CUDA used 13.5.37 targeting 89-real with RT disabled. ROCm
used the 10.2 toolchain targeting gfx1150. The subsequent local inventory
at 01:56:38 UTC identified an AMD Ryzen AI 9 HX 370, GeForce RTX 4060
Laptop GPU (compute capability 8.9, driver 620.70.10) and AMD Radeon 890M
Graphics (gfx1150). This inventory is separate from process receipts.

Use the following commands from the repository root. Replay uses Python
3.11+ and the standard library only. It checks archive and worker SHA-256,
source and payload identities, process order, original JSONL byte digests,
complete schedules and every oracle before calculating the table.

```sh
packet=docs/evidence/v1.1-adaptive-shuffle
python3 -IB "$packet/replay.py"
python3 -IB "$packet/replay.py" --json
python3 -IB -m unittest discover -s tests/release_measure -p test_adaptive_shuffle.py
```

Archive SHA-256 is `553e9782f347bc50b4728ae33a601b5face8987fe1a8949472dc534e45f772f2`.
The compressed JSON holds both build trees, extension and payload digests,
runtime settings and every original worker JSONL stream in
`groups[].runs[].stdout`. The JSON replay report includes order splits,
clocks in ns and cumulative RSS for the timing grid.

For a **new** run coordinate access to the machine and check capacity
first. Set `python`, `source` and `wheel` for one arm. This example runs
the first Core timing grid. For GPU runs change the backend to cuda or
rocm and use widths 32 and 32768. After the unset lines, export
`GAFIME_CUDA_V1_LIB` or `GAFIME_ROCM_V1_LIB` with the absolute path of
the matching default payload. Repeat with the order above, keeping new
receipts separate.

```sh
unset GAFIME_V1_BOUNDARY_MODULE GAFIME_V1_ANALYZE_CACHE_SIZE
unset GAFIME_CUDA_V1_LIB GAFIME_ROCM_V1_LIB
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export POLARS_MAX_THREADS=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
nice -n 12 taskset -c 2,3 "$python" -IB "$packet/walsh29.py" "$source" "$wheel" \
  --backend core --width 32 1024 32768 65536 --precision mixed \
  --permutations 0 1 33 --repeats 7
```
