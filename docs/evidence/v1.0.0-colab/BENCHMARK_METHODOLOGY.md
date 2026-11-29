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
| `real_world_discovery_and_baselines` | No (applied & comparative) | `unprofiled_timing`, `predictive_validation` | `experiments.py` (`sklearn` `PolynomialFeatures` + `r_regression` fresh-process CPU speed/RSS baselines, `GafimeSelector` boundary audit, and leakage-safe 5-fold CV on `california_housing`, `covtype`, OpenML `higgs`/`house_16H`/`elevators`) |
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
- **Same physical allocation & CPython interpreter** (`cp310`–`cp314` all pinned by exact PyPI SHA-256; default target **`cp314` / Python 3.14**, provisioned natively or via `uv` standalone CPython inside ephemeral scratch when the VM ships an older minor version).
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

## 7. Real-World Tabular Datasets, Manual `scikit-learn` Baselines & Leakage-Safe Discovery CV

To evaluate GAFIME v1.0.0 beyond synthetic matrices while strictly obeying GAFIME's claim-matching and leakage-safety contracts (`AGENT.md`, `.claude/skills/benchmark-vs-manual/SKILL.md`, and `tests/release_measure/dp_08_leakage_safety.py`):

1. **Datasets:** Real public tabular datasets cached locally under `fixtures/real_datasets/` with SHA-256 fingerprints before timed execution:
   - `sklearn.datasets.fetch_california_housing` (20,640 × 8, regression)
   - `sklearn.datasets.fetch_covtype` (581,012 × 54, binary target `class == 2`, ~6.4 GiB dense pairwise float64 materialization cliff for `sklearn`)
   - OpenML `higgs` (`data_id=23512`, ~98,050 × 28, particle physics binary classification)
   - OpenML `house_16H` (`data_id=574`, 22,784 × 16, regression)
   - OpenML `elevators` (`data_id=216`, 16,599 × 18, regression)
   - Any unreachable remote fetch cleanly records `status="skipped"` with explicit reason.
2. **Fresh-process manual `scikit-learn` baseline (`execution_class="unprofiled_timing"`, `comparison_class="workflow_level_non_equivalent_baseline"`):**
   - Each tool (`sklearn_poly_r_regression` in `float64`, `gafime_core_oneshot` in `mixed`, `gafime_core_compiled` in **both `mixed` and `fp64`**, `gafime_cuda_oneshot` in `mixed`, `gafime_cuda_compiled` in **both `mixed` and `fp64`**, and `gafime_selector` on `california_housing`) runs in its own isolated fresh Python subprocess so `VmHWM` and `ru_maxrss` peak memory readings are never cross-contaminated.
   - An explicit `/proc/meminfo` `MemAvailable` guard protects the VM against dense `PolynomialFeatures` OOM on 581k×54 `covtype` and records exact required matrix bytes if skipped.
   - **Strict non-equivalence rule:** `PolynomialFeatures` forms uncentered `float64` products $x_i x_j$ with dense materialization while GAFIME forms centered products $(x_i - \mu_i)(x_j - \mu_j)$ in fused non-materializing kernels (`mixed` = `float32` storage + `float64` accumulation; `fp64` = full `float64`). Every record carries `comparable_as_kernel_speedup = false` and must be interpreted strictly as a **workflow-level end-to-end latency and memory baseline**, NEVER as an apples-to-apples kernel speedup.
3. **Live pre-flight memory headroom guard:** Before allocating any large scaling matrix (especially multi-GB Blackwell 96 GB workloads), workers inspect live `/proc/meminfo` `MemAvailable` and `nvidia-smi` `memory.free` against `logical_input_bytes * 2.25 + 512 MiB` (host transient staging) and `estimated_native_resident_bytes * 1.25 + 512 MiB` (VRAM transient headroom), skipping cleanly with an explicit receipt if headroom is insufficient rather than OOM-killing the VM.
3. **Leakage-safe 5-fold CV (`execution_class="predictive_validation"`):**
   - Strictly separated from throughput claims (`claim_scope = "bounded_downstream_predictive_validation_not_kernel_throughput_proof"`).
   - Imputation (`SimpleImputer`), scaling (`StandardScaler`), interaction ranking (`GafimeEngine` vs manual `sklearn`), and centering means are fitted **exclusively on each training fold** before transforming the held-out test fold.
   - Evaluates both a linear model (`Ridge` / `LogisticRegression`) and a nonlinear tree model (`HistGradientBoosting`) across all 5 folds, reporting per-fold scores, mean, std, fold-local discovery time, and backend capability probe.
