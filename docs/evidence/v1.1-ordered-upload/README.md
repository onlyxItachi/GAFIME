# GPU uploads through the first materialized result

A 4,096 × 256 mixed-precision matrix took **3.96 → 1.25 ms on CUDA** and
**3.74 → 0.82 ms on ROCm** to re-upload and score on an existing handle.
Both measurements include the complete unranked Pearson table and a device
fence. These are development measurements from one shared Linux workstation.
They exclude Python, input acquisition and handle allocation.

## Matched measurements

The [probe](../../../tests/gpu/experiments/time_matrix_ingest.cpp) uses ABI
1.1. It scores every unary column and one centered pair when available. Each
of eight shapes runs under FP32, mixed and FP64. The cases exercise odd
dimensions, one column, nonfinite values, nearly zero inputs, constants and
a change of covariance scale. Every returned table includes descriptors,
IDs, flags, ranks and values. Input and complete table hashes agreed between
the two builds within each device and case, including the changed and
restored targets. This checks equivalence to the paired baseline. Separate
host and linked tests exercise rounding and validation independently.

| Device and comparison | Upload + score | Faster cases | Replace target + score | Faster cases |
| --- | ---: | ---: | ---: | ---: |
| RTX 4060 Laptop sm_89, baseline to ordered | 1.740× | 23/24 | 1.054× | 18/24 |
| Radeon 890M gfx1150, baseline to ordered | 2.693× | 24/24 | 1.745× | 24/24 |
| Radeon 890M, ordered to direct managed writes | 1.046× | 21/24 | 0.997× | 11/24 |
| Radeon 890M, baseline to combined | 3.133× | 24/24 | 1.793× | 24/24 |

Each ratio is the median of 24 baseline/changed ratios. Each cell is the
median of four process medians of five warm repetitions. The final row is
a fresh comparison. Multiplying the two earlier medians would give a
different answer. A case counted as faster has a lower median without a
claim of statistical significance. The largest gains were on wide matrices.
Direct writes affect full uploads. The target snapshot remains available for
permutation restoration.

The CUDA single-column FP64 scale case rose from 53.01 to 54.56 µs warm.
Target replacement on CUDA ranged from 0.886× to 1.640×. First calls on
a fresh matrix were more variable. The CUDA FP32 scale case rose from
79.78 to 109.18 µs and the combined ROCm FP32 edge case from 310.81 to
350.47 µs. Ordered to direct alone gave 194.10 to 360.86 µs on that last
case. Only ordinal zero of each process is first for the process. Keep
these first calls separate from a cold service startup. No accelerator or
platform outside these devices is covered by the timing claim.

## Cost and provenance

The typed HIP path no longer reserves unused unary moments. The reported
execution peak decreased by exactly `(columns + 1) × 16` bytes for FP32 and
`(columns + 1) × 24` for mixed and FP64. CUDA peak reports were unchanged.
For a managed allocation the feature staging vector and mean vector are
also unnecessary. In the direct-write comparison median whole-process
maximum RSS fell from 148,748 to 140,308 KiB. RSS includes the runtime,
allocator and probe. It is distinct from the ABI execution peak.

| Source | Role |
| --- | --- |
| `06a186ce77ef8ae37bd7e1e958219bc0521c0140` | Paired covariance before the upload changes, same native sources as main `58dbc3b9` |
| `a3ad6aafdbfab76e54a9c35be4244dce2af63cc2` | Ordered packing and typed HIP allocation correction |
| `ff5e4c0e048dfffd36ac313064f46251992a4698` | Same with managed writes on integrated HIP, CUDA source unchanged |

[Receipts](receipts.json) link each process to its source, tree, payload,
probe, order and raw output digest. [Ordered](ordered.jsonl),
[managed](managed.jsonl) and [combined](combined.jsonl) contain the original
24-line process outputs concatenated in launch order, 768 rows in total.
Each pair of times stores nanoseconds to ABI return and to completion of
the extra fence from the same start. The table uses the latter. Each warm
batch followed an untimed primer. Replacements alternate changed and
original targets. Each pair used fresh processes in AB, BA, AB, BA order.
The last two pairs reverse all 24 cases. Host affinity was CPUs 2 and 3
on a Ryzen AI 9 HX 370, with two allocator arenas and the performance
governor. A shared lock excluded other participating heavy phases. Display
activity, scheduling and dynamic clocks remain potential sources of noise.

The [standalone packing probe](../../../tests/gpu/experiments/host_pack_probe.cpp)
ran on CPU 2 with preallocated outputs. It checks the layout, finite flags,
absolute exponents and means after each timed traversal. The six schedules
rotate through all positions, then repeat with reversed traversal in a
second process. Across 27 cases the eight-column stripe's median ratio
against a column loop was 1.713× with GCC 15.2 and 1.718× with Clang 21.1.8.
Sixteen columns gave 0.976× and 0.997×. Eight columns left fewer than eight
columns on the scalar tail. This probe uses storage-typed means. The linked
tests separately cover HIP mixed and legacy means.

## Reproduction

Replay the stored process hashes, timing pairs, rotations, outputs and
memory deltas from the repository root using Python 3.11 or later.

```sh
python tests/gpu/experiments/summarize_matrix_ingest.py
```

To collect new samples use a separate directory for each checkout. Build
Release with CMake 4.5.1 and Ninja, GCC 15.2, CUDA 13.5.37 or ROCm 10.2
with HIP 7.17. Use the commit table above for the shared libraries, and
the probe sources in this PR for every arm. Set the matching compiler and
library paths as in the native build guide. The recorded CUDA build had RT
off. The HIP result depends on host-visible managed allocations on this APU.

```sh
cmake -S src/cuda -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off \
  -DGAFIME_CUDA_BUILD_TESTS=ON
cmake --build build/cuda --target gafime_cuda_v1 -j1
cmake -S src/rocm -B build/rocm -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1150 -DGAFIME_ROCM_BUILD_TESTS=ON
cmake --build build/rocm --target gafime_rocm_v1 -j1
g++-15 -std=c++20 -O2 -Isrc/common tests/gpu/experiments/time_matrix_ingest.cpp \
  -ldl -lcrypto -o ingest
MALLOC_ARENA_MAX=2 taskset -c 2,3 ./ingest cuda "$PWD/build/cuda/libgafime_cuda_v1.so" --cycle
MALLOC_ARENA_MAX=2 taskset -c 2,3 ./ingest rocm "$PWD/build/rocm/libgafime_rocm_v1.so" --cycle
for compiler in g++-15 clang++-21; do
  "$compiler" -std=c++20 -O3 -DNDEBUG tests/gpu/experiments/host_pack_probe.cpp -o pack
  taskset -c 2 ./pack
  taskset -c 2 ./pack --reverse
done
```

Append `--reverse` to each ingest call in rounds 3 and 4. Discard all
output from an unsuccessful process. Recheck the active hardware, compiler
flags and permitted CPU set before using these examples elsewhere.
