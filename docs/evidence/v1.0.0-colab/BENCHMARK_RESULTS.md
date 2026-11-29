# GAFIME v1.0.0 — Heterogeneous Benchmark & Characterization Results

> **Status:** `PENDING_EXECUTION` — This results report is a structured template prepared before campaign execution. **No physical Colab runtimes have been allocated and no benchmark measurements are populated yet.** Every `PENDING_EXECUTION` cell below will be populated strictly from SHA-256-verified raw evidence artifacts after execution completes.

- **Candidate:** GAFIME `v1.0.0` (`release/v1.0.0` @ `06d82a4082e96f0821abe0e323ea91f4c7ee6744`, bundle artifact `15136914727`)
- **Methodology:** [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md)
- **Kernel Evolution:** [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md)
- **Machine-Readable Manifest:** [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json)

## 1. Hardware Allocation Matrix

| Slot ID | Platform Class | Target Hardware | Memory Architecture | Driver / Runtime | Mandatory Stable Gates | Campaign Status |
| --- | --- | --- | --- | --- | --- | --- |
| `colab_t4` | `colab_cuda` | NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6) | `discrete_vram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `colab_l4` | `colab_cuda` | NVIDIA L4 (`sm_89`, 24 GB GDDR6) | `discrete_vram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `colab_a100` | `colab_cuda` | NVIDIA A100 (`sm_80`, 40/80 GB HBM2e) | `discrete_vram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `colab_h100` | `colab_cuda` | NVIDIA H100 (`sm_90`, 80 GB HBM3/2e) | `discrete_vram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `colab_blackwell_g4` | `colab_cuda` | NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7) | `discrete_vram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `colab_cpu` | `colab_cpu` | Colab CPU / Core (supplemental only) | `host_system_ram` | `PENDING_EXECUTION` | `PENDING_EXECUTION` | `not_executed` |
| `local_cpu_merge` | `local_cpu` | Local Physical CPU (separate campaign merge slot) | `host_system_ram` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` |
| `local_rocm_uma_merge` | `local_rocm_uma` | Local AMD Radeon UMA/ROCm (separate campaign merge slot) | `hardware_uma` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` |
| `local_metal_uma_merge` | `local_metal_uma` | Apple Silicon Metal UMA (separate campaign merge slot) | `hardware_uma` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` |

## 2. Track A — Mandatory Stable Qualification Summary

| Allocation | `installed_wheel_smoke` | `installed_payload_smoke --execute-profiles` | `precision_01` (18 comparisons) | `cold_lifecycle` (30 reps) | `graph_01` | `perf_13` Claim Flags |
| --- | --- | --- | --- | --- | --- | --- |
| `colab_blackwell_g4` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `colab_h100` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `colab_a100` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `colab_l4` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `colab_t4` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `colab_cpu` | `PENDING` | `N/A` | `N/A` | `N/A` | `N/A` | `PENDING` (supplemental) |

## 3. Track B — Published `v0.4.7` vs Frozen `v1.0.0` Equivalent Comparison (Pearson & R²)

| Allocation | Backend | Dataset | `v0.4.7` Median (ms) | `v1.0.0` Cache=0 Median (ms) | `v1.0.0` Compiled Median (ms) | Speedup (Cache=0 / Compiled) | Candidate ID SHA Match | Max Abs Drift |
| --- | --- | --- | ---: | ---: | ---: | --- | :---: | ---: |
| `PENDING` | `cuda` | `sklearn_friedman1_32768x24` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `cuda` | `openml_cpu_act_197` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `cuda` | `openml_house_16h_574` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

## 4. Track C — Execution Scaling, Blackwell 96 GB Flagship, Residency & CUDA Graphs

### 4.1 Row, Feature, Arity & High-VRAM Blackwell Scaling

| Allocation | Workload ID | Precision | Cold Compile (ms) | Compiled Replay Median (ms) [95% CI] | Throughput (GEval/s) | Update Target (ms) | Device Peak Delta (GiB) | Amplification |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `PENDING` | `scale_rows_256k_x32` | `fp32/mixed/fp64` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `blackwell_flagship_16m_x128_vram_scale` | `fp32/mixed/fp64` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `blackwell_g4_96gb_exclusive_48m_x128` | `fp32/mixed/fp64` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

### 4.2 Residency, LRU Cache Lifecycle & CUDA Graph Replay

| Allocation | One-Shot Eager (ms) | LRU Miss (ms) | LRU Hit (ms) | LRU Target Mutation (ms) | LRU Post-Eviction (ms) | Explicit Compile (ms) | Explicit Replay (ms) | Graph Replay Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

## 5. Track D — Real-World Tabular Datasets (`sklearn` & OpenML), Manual CPU Baselines & Leakage-Safe 5-Fold CV

### 5.1 Fresh-Process Workflow-Level Speed & Peak RSS (`sklearn` `PolynomialFeatures` + `r_regression` vs GAFIME Core/CUDA)

> **Non-Equivalent Baseline Notice:** `sklearn` computes uncentered `float64` products via dense matrix materialization, whereas GAFIME computes centered products via fused non-materializing kernels (`mixed` and `fp64` lanes reported separately). Treat this table strictly as a **workflow-level end-to-end latency and peak-RSS comparison**, NOT a direct apples-to-apples kernel speedup.

| Allocation | Dataset (Rows × Feats) | `sklearn` fp64 Median (ms) / Peak RSS | `GAFIME Core` One-Shot (`mixed`) / Compiled (`mixed` \| `fp64`) | `GAFIME CUDA` One-Shot (`mixed`) / Compiled (`mixed` \| `fp64`) | `GafimeSelector` (ms) | Dense Poly Matrix Size |
| --- | --- | --- | --- | --- | --- | ---: |
| `PENDING` | `california_housing` (20.6K × 8) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | ~5.7 MiB |
| `PENDING` | `covtype` (581K × 54) | `PENDING` | `PENDING` | `PENDING` | `skipped (>50K)` | ~6.43 GiB |
| `PENDING` | `openml:higgs` (98K × 28) | `PENDING` | `PENDING` | `PENDING` | `skipped (>50K)` | ~304 MiB |
| `PENDING` | `openml:house_16H` (22.8K × 16) | `PENDING` | `PENDING` | `PENDING` | `skipped` | ~23.6 MiB |
| `PENDING` | `openml:elevators` (16.6K × 18) | `PENDING` | `PENDING` | `PENDING` | `skipped` | ~21.6 MiB |

### 5.2 Leakage-Safe 5-Fold Predictive Discovery Validation (Bounded Downstream Study)

| Allocation | Dataset | Model Family | Raw Baseline (mean ± std) | Fold-Local `sklearn` Top-16 | Fold-Local `GAFIME` Top-16 | GAFIME Discovery Time / Fold (ms) | `sklearn` Discovery Time / Fold (ms) |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| `PENDING` | `california_housing` | `Ridge` / `HGB` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `covtype` (50K stratified) | `LogReg` / `HGB` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `openml:higgs` (50K stratified) | `LogReg` / `HGB` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `openml:house_16H` | `Ridge` / `HGB` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `openml:elevators` | `Ridge` / `HGB` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

## 6. Track E — Isolated Kernel Profiling & Precision-Aware Roofline

| Allocation | Variant & Profile | Kernel Operation Class | Mean Duration (us) | Achieved DRAM BW (GB/s) | Arith. Intensity (FLOP/B) | Compute Pipe Ceiling | % DRAM / % Compute Peak | L1 / L2 Hit (%) | Occupancy (%) | Regs / Spills | Top Warp Stall |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| `PENDING` | `v0.4.7 fp32` | `continuous_higher_order_pearson_r2` | `PENDING` | `PENDING` | `PENDING` | `fp32_vector_alu` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `v1.0.0 fp32` | `continuous_higher_order_pearson_r2` | `PENDING` | `PENDING` | `PENDING` | `fp32_vector_alu` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `v1.0.0 mixed` | `continuous_higher_order_pearson_r2` | `PENDING` | `PENDING` | `PENDING` | `fp64_vector_alu` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `PENDING` | `v1.0.0 fp64` | `continuous_higher_order_pearson_r2` | `PENDING` | `PENDING` | `PENDING` | `fp64_vector_alu` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
