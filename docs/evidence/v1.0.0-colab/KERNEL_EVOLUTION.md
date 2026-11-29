# GAFIME Kernel & Execution Architecture Evolution (`v0.4.7` -> `v1.0.0`)

This document maps the verified source-level kernel and runtime evolution between canonical published **`v0.4.7`** (Git tag `v0.4.7`) and frozen **`v1.0.0`** (commit `06d82a4082e96f0821abe0e323ea91f4c7ee6744`, tree `1fd446e65ff6b2303e3d8b10e34e76c75ce6d216`), along with architectural observations identified during pre-execution source inspection.

> **Governance note:** All observations below are documented strictly for empirical characterization and future engineering roadmap reference. Zero production engine changes were made during this qualification preparation.

## 1. High-Level Architectural Shift

| Dimension | Published `v0.4.7` | Frozen `v1.0.0` |
| --- | --- | --- |
| **Orchestration & Planning** | Python (`gafime/engine.py`, `gafime/planning/`, `gafime/backends/native_cuda_backend.py`) + C++ `gafime_core` | Rust workspace (`gafime-orchestrator`, `gafime-cpu`, `gafime-gpu-sys`, `gafime-py`) + thin Python declaration/reporting layer |
| **GPU ABI** | Ad-hoc ctypes calls (`gafime_cuda_matrix_*`, `gafime_bucket_*`, `gafime_discrete_*`) | Frozen ABI 1.0 compatibility + canonical generic numeric-route ABI 1.1 (`gafime_gpu_numeric_routes_v2`, typed buffer views, per-payload execution gate mutex) |
| **Precision Profiles** | Single implicit `float32` GPU path (no `mixed` or `fp64` GPU lanes) | Explicit keyword-only `precision="fp32" \| "mixed" \| "fp64"` compiled into one payload with `static_assert` lane gates (Metal: `fp32` only) |
| **Matrix Residency** | Per-call `gafime_cuda_matrix_alloc` + H2D upload + free inside `_score_combos_stats_metrics` | Three explicit paths: one-shot eager, content-hashed thread-local resident LRU, and caller-owned `CompiledGafime` with `update_target()` + descriptor generation cache |
| **CUDA Graphs** | None | `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` for full-table scoring (`top_k == 0`) and GPU permutation significance (with `cudaHostAlloc` pinned target staging) |
| **Metrics Executed on GPU** | Pearson & R² only (`CUDA_STATS_METRICS`); MI and Spearman fell back to CPU | Pearson, R², Mutual Information (`mutual_info_kernel`), Spearman (`build_target_ranks_kernel` + `spearman_kernel`), two-stage Top-K, and Westfall-Young maxT significance |
| **CPU Core Backend** | C++ pybind11 `gafime_core` (SSE4.2 / AVX2 / AVX-512 / NEON) | Rust `gafime-cpu` with runtime ISA dispatch (`Scalar` / `Sse42` / `Avx2` / `Avx512` / `Neon`), Rayon candidate-level parallelism, worker-local scratch, and 3 precision lanes |

## 2. Operation-Class Kernel Equivalence Map (CUDA)

Because kernels were rewritten, split, specialized, or removed between `v0.4.7` and `v1.0.0`, profiler comparisons map **equivalent mathematical operations and execution paths** rather than raw function names:

| Operation Class | `v0.4.7` Execution Path (`src/cuda/kernels.cu`) | `v1.0.0` Execution Path (`src/cuda/precision_kernels.cu` + `precision_launcher.cu`) | Expected Profiling Focus |
| --- | --- | --- | --- |
| **Unary Pearson / R²** | `gafime_global_continuous_kernel`: 1-pass uncentered sums (`N, Σx, Σy, Σx², Σy², Σxy`), `atomicAdd` block merge, Python chunks `<= 1024`, per-call alloc/H2D/free, host finalization | `target_stats_kernel` (cached per target) + `unary_feature_stats_kernel` (cached per upload) + `continuous_unary_kernel` (1-pass centered covariance using cached stats) | Eliminated per-call `cudaMalloc`/H2D; reduced passes on repeated/target-updated workloads; SM saturation for small feature counts |
| **Arity 2..5 Pearson / R²** | `gafime_global_continuous_kernel` / `gafime_batched_kernel`: fused 1-pass uncentered FP32 + `atomicAdd`, per-call H2D | `continuous_kernel` (3-pass centered + optional abs-max scaled; templated `fp32`/`mixed`/`fp64`; 1 block per candidate; zero global materialization) + `continuous_serial_kernel` (small rows) | **Key tradeoff:** v0.4.7 1-pass uncentered FP32 vs v1.0.0 3-pass centered/scaled numerical stability; DRAM traffic & L1/L2 reuse; FP64 pipe impact in `mixed`/`fp64` |
| **Mutual Information** | CPU-only (`_complete_continuous_report_metrics`) | `mutual_info_kernel` (native GPU shared-memory histograms + warp reductions; covariance sweep skipped when MI-only) | Shared-memory bank/atomic behavior, occupancy, bin specialization across `fp32`/`mixed`/`fp64` |
| **Spearman Rank Correlation** | CPU-only (`_complete_continuous_report_metrics`) | `build_target_ranks_kernel` (cached unary target ranks for `128 <= rows <= 4096`) + `spearman_kernel` | Cache boundary transition (`4096` vs `6144` rows); quadratic $O(C \cdot N^2)$ scaling behavior |
| **Top-K Ranking & D2H Transfer** | Host Python sort over all candidate 12-float stat structs | `select_topk_partials_kernel` -> `merge_topk_partials_kernel` -> `copy_selected_rows_kernel` | D2H byte reduction on large candidate budgets (`nsys` memcpy delta) |
| **Permutation Significance** | Host Python candidate-wise permutation loop | `selected_metric_max_kernel` + `accumulate_exceedances_kernel` + `cudaHostAlloc` async H2D + CUDA Graph replay | Launch-overhead reduction via `cudaGraphLaunch` vs plain launch |
| **Overflow Diagnostics** | Absent | `interaction_diagnostics_kernel` (skipped whenever upload exponent prefix bound proves safety) | Verification of zero-invocation overhead on safe finite workloads |
| **Discrete Family** | `gafime_discrete_soft_batch_kernel`, `gafime_discrete_selection_batch_kernel`, `gafime_discrete_selection_adaptive_kernel` | Removed before v1.0.0 (replaced by decision-path family) | Excluded from A/B comparison |

## 3. Launch Policy & Precision-Pipe Interactions Across Target GPUs

From `src/cuda/kernels.cuh` and hardware specifications:

| Target GPU | SM Target | GAFIME v1.0.0 `threads_per_block` | SM Count | Memory Type & Peak BW | Non-Tensor FP32 Peak | Non-Tensor FP64 Peak | FP64:FP32 Ratio |
| --- | --- | ---: | ---: | --- | ---: | ---: | :---: |
| NVIDIA Tesla T4 | `sm_75` | `128` (`kPreAmpere`) | 40 | 16 GB GDDR6 (~320 GB/s) | ~8.14 TFLOPS | ~0.254 TFLOPS | `1:32` |
| NVIDIA L4 | `sm_89` | `256` (`kAmpereAda`) | 58 | 24 GB GDDR6 (~300 GB/s) | ~30.29 TFLOPS | ~0.473 TFLOPS | `1:64` |
| NVIDIA A100 40/80 GB | `sm_80` | `256` (`kAmpereAda`) | 108 | HBM2e (1555 / 2039 GB/s) | ~19.49 TFLOPS | ~9.746 TFLOPS | `1:2` |
| NVIDIA H100 SXM / PCIe | `sm_90` | `256` (`kHopper`) | 132 / 114 | HBM3 / HBM2e (3350 / 2000 GB/s) | ~66.9 / ~51.2 TFLOPS | ~33.45 / ~25.6 TFLOPS | `1:2` |
| NVIDIA RTX PRO 6000 Blackwell (G4) | `sm_120` | `256` (`kBlackwell`) | 188 | 96 GB GDDR7 ECC (1792 GB/s) | ~125.95 TFLOPS | ~1.968 TFLOPS | `1:64` |

## 4. Architectural Observations from Pre-Execution Source Audit

These observations were discovered by reading the frozen v1.0.0 source code (`src/cuda/`, `src/rocm/`, `src/metal/`, `python/gafime/`) and directly shaped our benchmark & profiling matrix:

1. **CUDA UVA vs Hardware UMA Flag Overlap (`src/cuda/precision_launcher.cu:246-256`):**
   `precision_cuda_device_flags()` sets `GAFIME_GPU_DEVICE_FLAG_DISCRETE` when `integrated == 0`, yet line 255 also sets `GAFIME_GPU_DEVICE_FLAG_UNIFIED_MEMORY` whenever `props.unifiedAddressing != 0` (CUDA Unified Virtual Addressing, true on virtually all discrete NVIDIA GPUs). Actual memory allocation in `precision_launcher.cu` uses explicit `cudaMalloc` + `cudaMemcpy` (plus `cudaHostAlloc` pinned staging for permutations), **not** hardware UMA or `cudaMallocManaged`. Our memory schema explicitly separates `hardware_memory_architecture` from `cuda_uva_supported` to prevent misclassification.
2. **1-Block-Per-Candidate Grid Saturation on High-SM GPUs (`src/cuda/precision_kernels.cu:485,649`):**
   `continuous_unary_kernel` and `continuous_kernel` map `blockIdx.x = combo_row` (one thread block per candidate, striding across `n_samples`). On 132-SM H100 and 188-SM RTX PRO 6000 Blackwell, small candidate counts (e.g., 16–64 unary features) launch fewer blocks than physical SMs, potentially exposing wave-tail / under-utilization effects. Our feature-scaling sweep (`16` -> `128` -> `512` unary features) and wide `64K x 512` arity-3 sweep (`40K+` candidates) directly test this transition.
3. **Three-Pass Centered Reduction vs DRAM/L2 Reuse (`src/cuda/precision_kernels.cu:636-796`):**
   `continuous_kernel` performs three full row-stride loops over `n_samples` (finite count / scale, means, centered variances & covariance), recomputing `kernel_interaction_value` in registers each pass without materializing an $N$-element interaction array in global memory. When `n_samples * cols` fits in L2 (e.g., L4's 48 MiB L2 or Blackwell's large L2), passes 2 and 3 may hit L2 heavily; once matrices exceed L2 (`256K+` to `24M` rows), `ncu` DRAM read traffic will quantify the exact bandwidth cost of 3-pass stability vs v0.4.7's 1-pass uncentered kernel.
4. **FP64 Pipe Asymmetry (`1:2` vs `1:64`) in `mixed` and `fp64` Profiles:**
   In `mixed`, `PrecisionTraits<GAFIME_PRECISION_MIXED>` performs pointwise interaction math in `float` (`Storage = float`) and reduction math in `double` (`Accumulation = double`). On T4 (`1:32`), L4 (`1:64`), and RTX PRO 6000 Blackwell (`1:64`), FP64 accumulation instructions share a dramatically narrower ALU pipe than on A100/H100 (`1:2`). Profiling `fp32` vs `mixed` vs `fp64` across both `1:2` (A100/H100) and `1:64` (L4/Blackwell) GPUs will reveal whether `mixed` remains memory-bound or hits `math_pipe_throttle` on FP64 units.
5. **Single-Block `target_stats_kernel` (`src/cuda/precision_kernels.cu:270`):**
   `target_stats_kernel` reduces `n_samples` inside a single thread block. On `16M–48M` row Blackwell matrices, measuring `update_target()` latency and `nsys` kernel duration will quantify whether single-block target-stat recomputation becomes visible at multi-million-row scale.
6. **Shared-Memory Tree Reduction with `__syncthreads()` (`src/cuda/precision_kernels.cu:692-783`):**
   `continuous_kernel` uses full `__syncthreads()` barriers down to `stride == 1` rather than warp-shuffle final reduction (`warp_reduce_sum` is used in `mutual_info_kernel`). `ncu` `barrier` stall ratios will show whether this is negligible (amortized over large `n_samples`) or visible at small row counts.
7. **Default `vram_budget_mb = 6144` Admission Cap (`python/gafime/config.py:52`):**
   `ComputeBudget` defaults to `vram_budget_mb=6144` (6 GiB). Workloads intending to exercise 24–96 GB GPUs (L4, A100, H100, Blackwell G4) must explicitly configure `vram_budget_mb=0` (or an explicit budget above the matrix size); our flagship workloads set `vram_budget_mb=0` explicitly.
8. **CUDA Graph Eligibility Boundary (`src/cuda/precision_launcher.cu:861`):**
   `graph_requested()` is true only when `GAFIME_LAUNCH_FLAG_GRAPH` is set **and** `rank.top_k == 0` (full-table scoring) or during GPU permutation loops. Our `nsys` traces will directly verify `cudaGraphLaunch` counts vs plain kernel launches.
9. **`GafimeSelector` Python Row-List Boundary (`python/gafime/sklearn.py:83-92`):**
   `GafimeSelector.fit()` currently coerces inputs via `[[float(value) for value in row] for row in X]` before passing Python lists into `GafimeEngine.analyze()`, whereas calling `GafimeEngine.analyze(X_np, y_np)` directly enters the zero-copy columnar NumPy acquisition path. Track D benchmarks both `GafimeSelector` and direct `GafimeEngine` on `california_housing` (20.6K × 8) to quantify this Python boundary cost for post-v1.0.0 engineering reference (no frozen v1.0.0 source files are modified).
