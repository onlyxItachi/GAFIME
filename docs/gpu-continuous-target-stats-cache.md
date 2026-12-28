# GPU Continuous Unary Stats Cache

This note documents the v1 continuous unary fast path added for CUDA and ROCm
payloads. It is backend-internal and does not change the Rust/Python API or the
stable GPU C ABI.

## Ownership

Rust still owns planning, backend selection, scheduling, and result reduction.
CUDA/HIP launchers only choose the legal device kernel for a validated chunk.
CUDA/HIP kernels only compute metrics over the resident feature-major matrix.

## Fast-Path Contract

The specialized kernel is legal only for continuous arity-1 chunks when both the
resident features and target are finite. The backend computes:

- target mean and centered variance after matrix upload or target update,
- unary feature mean and centered variance after matrix upload.

Those compact stats live in backend-owned device memory and are reused for unary
Pearson/R2 scoring. The specialized scoring kernel then performs only the
feature-target covariance pass for each unary candidate.

The generic continuous kernel remains responsible for:

- arity greater than 1,
- non-finite feature or target input,
- pairwise finite filtering,
- Spearman and mutual-information companion kernels.

The launcher skips the continuous Pearson/R2 covariance kernel entirely when a
chunk requests only metric-specific kernels such as mutual information or
Spearman. This avoids a full wasted candidate sweep whose outputs would be
overwritten by the metric-specific kernels.

The original CUDA benchmark below used cached statistics for plain and
graph covariance launches outside permutation replay. Current
[typed CUDA dispatch](../src/cuda/precision_launcher.cu) also uses the
unscaled finite unary kernel during fixed-family native permutations.
The launcher shuffles the target and keeps its original mean and norm
until restoration. Permutation changes row order, so recomputing a
floating-point norm can yield different bits. The independent target-rank
cache requires zero permutations.

The original [ROCm fast path](../src/rocm/launcher.hip) remains in the
legacy scorer. Typed FP64 scoring in the Rust-driven ROCm permutation
loop recomputes the moments on each target. See the
[FP64 tie replay](evidence/v1.1-permutation-pearson-oracle.md) for the
scope and statistical consequences of these choices.

The typed CUDA and ROCm launchers invalidate descriptors and the graph
on every external target update, even when finiteness is unchanged.
A stable target pointer alone cannot establish graph reuse. CUDA's
internal permutation shuffles run inside the existing permutation
operation and do not constitute external target updates. Full matrix
upload also invalidates graph caches.

## Generic covariance launches

The generic CUDA and HIP Pearson/R2 scorers choose a grid from the input
row count before finite filtering and the candidate count in each validated
chunk. This applies to both plain launches and graph capture. The HIP
column covers fixed arities 1 through 5. For higher arities the ABI 1.0
compatibility kernel still reduces rows across a whole block at every
input size.

| Rows | Candidates per chunk | CUDA fp32 | CUDA mixed and fp64 | HIP fp32 | HIP mixed and fp64 |
|---|---|---|---|---|---|
| 1–256 | 1–6 | Independent | Independent | Independent | Independent |
| 1–256 | 7–32 | Independent | Independent | Independent | Packed |
| 1–256 | 33–128 | Independent | Packed | Packed | Packed |
| 1–256 | 129 or more | Packed | Packed | Packed | Packed |
| 257 or more | Any | Parallel | Parallel | Parallel | Parallel |

Independent launches assign one candidate to each block. CUDA launches
one thread per block. HIP keeps the 256-thread block, with only lane zero
scoring. Packed blocks assign one candidate to each active thread.
HIP uses 32 threads. CUDA starts with two threads for 129–256 candidates
at fp32 and for 33–64 at mixed or fp64. It doubles the width whenever
the count exceeds 128 groups at fp32 or 32 groups with double accumulation.
At 32 threads per block it grows the grid alone. These cutoffs trade
independent blocks against active lanes per warp. A higher group count
helped short fp32 chunks on sm_89 but also cost time in double precision.
Parallel launches reduce one candidate across an entire block. HIP requires
[fewer than 2³² work-items per grid dimension](https://rocm.docs.amd.com/projects/HIP/en/develop/doxygen/html/group___execution.html).
The packed HIP launch rejects a chunk exceeding 4,294,967,264 candidates
before rounding its lane count up to an unrepresentable grid. This bound
does not establish feasibility of other kernels or available memory.
Excess lanes return before reading a descriptor. A chunk of 38 candidates
uses two packed blocks on HIP with six active lanes in the last block.
On CUDA it uses 38 one-thread blocks at fp32 or 19 two-thread blocks with
double accumulation.
For short inputs both addressing modes visit paired finite rows in
increasing order without a barrier. Above 256 rows all lanes in each
block participate in the reduction, even with only six candidates or
only 256 finite pairs.

The [HIP launch predicate](../src/rocm/kernels.hpp) uses the accumulation
type so mixed follows fp64 even with fp32 storage. Both launchers select
addressing independently of moment scaling. These choices preserve the
[paired spread rules](precision-contract.md#pearson-and-r²-spread-on-accelerators),
the cached unary scorer and the GPU C ABI. The
[score tests](../tests/python/test_short_covariance.py) cover six and
seven candidates, partial blocks, graph replay and target replacement
using distinct orthogonal scores.

The thresholds are scheduling choices. Their effect on latency depends on
the workload and device. The [gfx1150 resource record](evidence/v1.1-rocm-short-covariance.md)
describes three earlier binaries, including the split build that packed
every short chunk. Its register and shared storage counts apply only to
those binaries.

The [paired replay study](evidence/v1.1-grid-pairs/README.md) covers the
small-grid cutoffs, larger candidate families, held-out inputs, adverse
measurements and report-return timing on sm_89 and gfx1150. Its recovery
controls are [documented separately](native-boundary-snapshots.md#short-grid-failure-recovery).

## Local Evidence

Temporary C ABI benchmark shape:

- CUDA: 8192 rows, 4096 unary candidates, 30 resident executions.
- ROCm: 4096 rows, 2048 unary candidates, 20 resident executions.
- Metrics: Pearson and R2.
- Payload baseline: clean `origin/main` built with the same compiler flags.

Observed representative results on this machine:

| Backend | Mode | Main | Branch | Result |
| --- | --- | ---: | ---: | --- |
| CUDA | plain | 46.38 GEval/s | 49.23 GEval/s | no regression target |
| CUDA | graph | 34.02 GEval/s | 46.20 GEval/s | graph replay lift |
| ROCm | plain | 6.66 GEval/s | 12.68 GEval/s | improvement |
| ROCm | graph | 5.33 GEval/s | 10.97 GEval/s | improvement |

CUDA policy-broadening follow-up after enabling unary stats for all
non-permutation covariance launches:

| Backend | Mode | Main median | Branch median | Result |
| --- | --- | ---: | ---: | --- |
| CUDA | plain | 31.7 GEval/s | 42.0 GEval/s | positive median |
| CUDA | graph | 39.7 GEval/s | 41.4 GEval/s | positive median |

Metric-only dispatch benchmark:

| Backend | Metric Set | Shape | Main | Branch | Result |
| --- | --- | --- | ---: | ---: | --- |
| CUDA | MI-only | 2048 x 1024 x 5 | 0.171 GEval/s | 0.230 GEval/s | skips wasted covariance sweep |
| ROCm | MI-only | 2048 x 1024 x 5 | 0.088 GEval/s | 0.089 GEval/s | neutral |
| CUDA | Spearman-only | 512 x 256 x 3 | 0.049 GEval/s | 0.049 GEval/s | neutral |
| ROCm | Spearman-only | 512 x 256 x 3 | 0.095 GEval/s | 0.102 GEval/s | small improvement |

Correctness gates run with staged payloads:

- `backend_02_cross_backend_parity.py`
- `graph_01_replay_parity.py`
- `contract_03_family_metric_backend_surface.py`
- `v1_architecture_gate.py --include-gpu`
