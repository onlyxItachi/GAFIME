# GAFIME v1.0.0 — Heterogeneous Benchmark & Characterization Methodology

This document defines the scientific methodology, governance boundaries, statistical rules, memory taxonomy, and kernel-profiling rules for the GAFIME v1.0.0 heterogeneous characterization campaign.

## 1. Separation of Experimental Tracks

To prevent conflating release admission gates, legacy comparisons, architectural exploration, and profiler-instrumented runs, every experiment record carries an explicit `track` and `execution_class`:

| Track | Required for Stable Release? | Execution Class(es) | Primary Harness / Driver |
| --- | :---: | --- | --- |
| `mandatory_stable_qualification` | **Yes** (CUDA Colab gate) | `smoke_gate`, `correctness_only`, `unprofiled_timing` | Frozen `tests/release_measure/` (`installed_wheel_smoke.py`, `installed_payload_smoke.py`, `precision_01_end_to_end_profiles.py`, `cold_lifecycle.py`, `perf_13_precision_profiles.py`, `perf_14_*`, `graph_01_replay_parity.py`) |
| `v047_legacy_comparison` | No (comparative reference) | `unprofiled_timing`, `correctness_only` | Frozen `tests/release_measure/perf_08_v047_distribution_ab.py` (Pearson & R² equivalent lane) |
| `v1_only_capabilities` | No (architectural) | `unprofiled_timing` | `experiments.py` (GPU MI, GPU Spearman cached/uncached, CUDA Graph replay, maxT permutations, `fp64`/`mixed`) |
| `execution_and_scaling` | No (architectural) | `unprofiled_timing`, `correctness_only` | `experiments.py` (rows, features, arity 1..5, candidate budget, Blackwell 96 GB multi-GB workloads, CPU threads, independent NumPy FP64 oracle) |
| `memory_architecture` | No (architectural) | `unprofiled_timing` | `experiments.py` (one-shot eager, resident LRU miss/hit/invalidation/eviction, explicit compiled lifecycle, amplification, post-close reclamation) |
| `kernel_characterization` | No (microarchitectural) | `static_binary_inspection`, `profiled_nsys`, `profiled_ncu` | `gpu_static_kernel_report.py`, `cuobjdump`, `nsys`, `ncu`, `telemetry.py` |

**Non-substitution rule:**
- Colab GPU results satisfy the physical CUDA Colab qualification gate for the exact assigned device(s). Evidence from each GPU model stays in its own allocation directory and is never relabeled for another GPU.
- Generic Colab CPU numbers never replace formal resident Core Stable qualification (`core_precision_production_benchmark.yml` on `self-hosted,linux,x64,gafime-core-stable`).
- Local physical CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal results are collected separately on physical hardware and merged later through the shared `gafime.heterogeneous-allocation.v1` and `gafime.heterogeneous-experiment-record.v1` schemas.

## 2. Dynamic Hardware Detection & Adaptive Tiering

Colab allocations with the same GPU name frequently differ in host CPU model, vCPU quota, host RAM, NVIDIA driver branch, CUDA toolkit version, and hardware performance counter permissions (`RmProfilingAdminOnly`). Therefore:

1. Every session starts with `hardware.detect_allocation_inventory()` before any benchmark runs, capturing exact CPU model, affinity mask (`os.sched_getaffinity`), SIMD ISA flags, `/proc/meminfo`, THP state, governor, `nvidia-smi` GPU UUID/VRAM/driver/compute capability/PCIe link/clocks/power limit, and `ncu`/`nsys`/`cuobjdump` availability.
2. Workload selection (`workloads.select_workloads_for_allocation`) filters workloads against **actual detected VRAM and host RAM**:
   - Standard laptop/T4 (16 GB) and L4 (24 GB) allocations skip 40–96 GB workloads with explicit `status="skipped"` and concrete threshold reasons rather than OOMing.
   - High-VRAM datacenter GPUs (A100 40/80 GB, H100 80 GB) and **RTX PRO 6000 Blackwell G4 (96 GB GDDR7)** explicitly execute multi-GB resident matrices (`8M x 64`, `16M x 128`, `24M x 128`, and G4-exclusive `48M x 128` = 24 GiB fp32 / 48 GiB fp64) plus wide `64K x 512` arity-3 sweeps with `ComputeBudget(vram_budget_mb=0)` so the default `6144` MiB admission ceiling does not clip high-VRAM testing.
   - Spearman row-count workloads are intentionally bounded (`rows=4096` cached target-rank path + `rows=6144` uncached control) because v1.0.0 feature ranking is $O(\text{candidates} \times \text{rows}^2)$.

## 3. Controlled `v0.4.7` vs Frozen `v1.0.0` Protocol

Strict parity rules enforced by `staging.py` and `release_gates.py`:
- **Same physical allocation & CPython interpreter** (`cp312` for canonical PyPI `v0.4.7` pinned wheels).
- **Identical shared dependencies:** `benchmark-deps.txt` frozen from `v1-venv` (`polars>=1.3,<2`, `numpy`, `scikit-learn`, `liac-arff`) and replayed verbatim into separate `v047-venv`.
- **Cryptographic identity:** Exact SHA-256 verification of both frozen `v1.0.0` wheels and canonical PyPI `v0.4.7` wheels, plus `module.__file__`, `libgafime_cuda.so` SHA-256, `ldd` linkage, and resolved `libcudart.so.13` realpath/SHA-256.
- **Equivalent workload boundary:** Cross-version comparison is restricted strictly to **Pearson and R²** (`--metrics pearson r2 --max-arity 3`) on `sklearn_friedman1_32768x24.npz`, `openml_cpu_act_197.npz`, and `openml_house_16h_574.npz` across 3 fresh workers per variant with rotated process execution order (A/B + B/A).
- **Separate candidate lanes:** Cache-disabled one-shot (`--cache-size 0`), resident eager LRU, and explicit compiled (`--include-compiled`) are reported separately.
- **v1-only capabilities separated:** `mixed`/`fp64`, native GPU `mutual_info`, native GPU `spearman`, device Top-K, CUDA Graph replay, `update_target()`, Westfall-Young maxT significance, and overflow diagnostics are characterized in their own track and never distorted into invalid apples-to-oranges claims against `v0.4.7`.

## 4. Statistical Rigor, Reproducibility, and Storage Isolation

1. **Zero Drive I/O in timed regions:** All datasets, venvs, frozen wheels, and benchmark subprocesses live exclusively on ephemeral local VM storage (`/content/gafime-scratch`). Google Drive sync (`drive_sync.sync_directory_tree`) runs only **between** completed experiments with atomic copy + SHA-256 readback verification.
2. **Fresh-process isolation:** Every release gate and every characterization experiment executes in an isolated subprocess spawned in its own session (`start_new_session=True`, `GAFIME_BENCH_OWNER` marker, Linux `pidfd` teardown). The driver never pre-imports `gafime` or `numpy`.
3. **Warmup & repetition controls:**
   - Official `cold_lifecycle.py`: 30 fresh-process repetitions per profile.
   - Official `perf_13_precision_profiles.py`: all 6 profile orders × 5 order repetitions, split per backend when needed so a single allocation completes cleanly; claim flags (`valid_for_e2e_performance_claims`, `valid_for_comparative_performance_claims`, `valid_for_arithmetic_claims`, `claim_failures`) are audited verbatim.
   - Extended scaling experiments: explicit untimed warmups + repeated timed samples; all raw nanosecond samples retained alongside `min`, `p05`, `p25`, `median`, `mean`, `p75`, `p95`, `max`, `stdev`, `iqr`, `mad`, and deterministic seeded 95% bootstrap CIs (`stats.py`).
4. **Order randomization:** Independent benchmark groups are deterministically shuffled (`--shuffle-seed`) and CUDA Graph vs plain replays are interleaved to detect thermal throttling or drift.
5. **GAFIME regression classification:** Paired ratio 95% bootstrap CIs follow GAFIME's exact thresholds (`upper <= +1%` -> `clean`; `lower > +3%` -> `blocking_regression`; `lower > +1%` -> `investigate_regression`; boundary overlap -> `inconclusive`).
6. **Honest status accounting:** Every step concludes as `passed`, `failed`, `skipped`, `unsupported`, or `inconclusive` with a mandatory `status_reason` for non-passing outcomes. Interrupted sessions resume via `checkpoint_state.json` without re-running already-passed steps.

## 5. Memory Architecture Taxonomy (UMA vs Discrete VRAM vs CUDA UVA)

The evidence schema (`schemas.MemoryArchitectureDescriptor`) enforces strict conceptual separation:

| Concept | Definition in This Study |
| --- | --- |
| **Hardware UMA** | Physically shared host+GPU memory pool (e.g., Apple Silicon `MTLResourceStorageModeShared`, AMD APU `gfx1150` integrated memory). |
| **Discrete VRAM** | Physically separate GPU memory across PCIe/NVLink (NVIDIA T4, L4, A100, H100, RTX PRO 6000 Blackwell). |
| **CUDA UVA (`unifiedAddressing`)** | Single 64-bit virtual address space across host & discrete GPU pointers. **Not** hardware UMA and **not** zero-copy. |
| **CUDA/HIP Managed Memory** | Page-migrating unified allocations (`cudaMallocManaged` / `hipMallocManaged`). Tracked separately with UVM fault/migration counts where observable. |
| **Logical Input Bytes** | `rows * cols * sizeof(Storage) + rows * sizeof(Storage)` (`source_derived_estimate`). |
| **Native Resident Storage** | Matrix + target + column means + cached unary/target stats + output buffers (`source_derived_estimate`). |
| **Host RSS / VmHWM / `ru_maxrss`** | OS-observed cumulative process memory (not an isolated native allocator count). |
| **Device `memory.used` (NVML)** | Driver/CUDA context + allocator pools + resident buffers (distinguished from allocator retention after `close()`). |
| **Memory Amplification** | Measured peak host or device delta divided by logical input bytes. |

## 6. Kernel Profiling Isolation & Instruction-Accurate Roofline

1. **Strict isolation:** Profiler runs (`ncu`, `nsys`) live in a separate notebook and carry `execution_class = "profiled_ncu" | "profiled_nsys"` with `eligible_for_performance_claims = false` enforced by `schemas.validate_experiment_record`.
2. **Zero fabrication:** If a Colab allocation returns `ERR_NVGPUCTRPERM` or lacks `ncu`/`nsys` binaries, unavailable metrics are recorded as `{"status": "unavailable", "value": null, "reason": ...}`. Static SASS/cubin inspection (`gpu_static_kernel_report.py` + `cuobjdump`) remains available regardless of hardware counter permissions.
3. **Instruction-accurate compute ceilings:** GAFIME v1.0.0 kernels execute scalar/vector FP32 and FP64 CUDA-core instructions (`FADD`/`FMUL`/`FFMA` and `DADD`/`DMUL`/`DFMA`) — **not** Tensor Core MMA instructions. Roofline ceilings therefore use:
   - Non-tensor **FP32 vector ALU peak** for `fp32` and `v0.4.7` kernels.
   - Non-tensor **FP64 ALU peak** for `fp64` kernels (and inspected alongside FP32 counts for `mixed` kernels, which execute FP32 pointwise interaction products + FP64 reductions).
   - Where live SM clocks are observed, ceilings are scaled by actual clock; otherwise nominal architecture specs are explicitly labeled `ceiling_source = "nominal_architecture_spec"`.
4. **No premature bottleneck labels:** Telemetry records objective hardware measurements (duration, DRAM bytes, achieved bandwidth, SM throughput, FP32/FP64 FLOPs, arithmetic intensity, L1/L2 hit rates, occupancy, registers, spills, warp stall ratios, power/energy, transfers/syncs) so bottleneck attribution is derived from evidence after collection.
