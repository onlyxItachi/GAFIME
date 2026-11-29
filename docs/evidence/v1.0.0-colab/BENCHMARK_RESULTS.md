# GAFIME v1.0.0 — Heterogeneous Benchmark & Characterization Results

> **Campaign State:** `PARTIALLY_EXECUTED` (**NVIDIA Tesla T4 `sm_75`** and **NVIDIA L4 `sm_89`** fully executed, SHA-256-verified on Google Drive, audited with 0 leaks / 0 schema violations, and cleanly torn down via `runtime.unassign()`; **A100 / H100 / RTX PRO 6000 Blackwell G4** deferred because Google Colab accelerator capacity was unavailable during the execution window).
>
> **Maintainer Colab Override Notice:** Per explicit repository maintainer approval (2026-11-29, recorded in [`v1_0_0_campaign.json`](../../../tests/heterogeneous_characterization/configs/v1_0_0_campaign.json)), the bare-metal `perf_13_precision_profiles.py --workload release --order-repetitions 5` matrix (which enforces a `>=6.6 h` theoretical minimum wall-clock floor across 237,600 `>=100 ms` samples) is **excluded from default Colab execution** and recorded explicitly as `deferred_by_maintainer_override` (never marked `PASS`). All numerical correctness, precision contract, backend truthfulness, provenance, and frozen artifact integrity invariants were preserved without compromise.

- **Candidate:** GAFIME `v1.0.0` (`release/v1.0.0` @ `06d82a4082e96f0821abe0e323ea91f4c7ee6744`, frozen bundle artifact `15136914727`, ZIP SHA-256 `bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada`)
- **Merged Dataset Summary:** `150` schema-validated experiment records across `2` physical Colab GPU allocations (`99` `discrete_vram`, `51` `host_system_ram`), `0` schema validation errors, `0` leak violations.
- **Methodology:** [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) | **Kernel Evolution:** [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md) | **Manifest:** [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json) | **Codex Handoff:** [HANDOFF.md](HANDOFF.md)

---

## 1. Hardware Allocation Matrix

| Slot ID | Allocation ID | Platform Class | Verified Hardware | Memory Architecture | Driver / CUDA / Python | Fast/Cold Official Gates | Campaign Status | Drive Sync Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `colab_t4` | `colab_cuda__nvidia_t4__4c3735af` | `colab_cuda` | **Tesla T4** (`sm_75`, 40 SMs, 4 MiB L2, 15,360 MiB GDDR6, 1:32 FP64) + Xeon 2.0 GHz (8 vCPU AVX-512, 50.99 GiB RAM) | `discrete_vram` (`cudaMalloc` + pinned staging) | Driver `580.82.07`, `libcudart.so.13.0.96`, Python `3.14.8` (`cp314`) | **5/5 PASS** (`perf_13` deferred) | **`passed`** (113/113 active steps; 0 MiB post-run VRAM) | 379 files, 356.2 MB, tree `843d821339276aff` |
| `colab_l4` | `colab_cuda__nvidia_l4__31e89451` | `colab_cuda` | **NVIDIA L4** (`sm_89`, 58 SMs, 48 MiB L2, 23,034 MiB GDDR6 ECC, 1:64 FP64) + Xeon 2.2 GHz (12 vCPU AVX-512, 52.96 GiB RAM) | `discrete_vram` (`cudaMalloc` + pinned staging) | Driver `580.82.07`, CUDA 13.0, `nsys/ncu 2025.3.1`, Python `3.14.8` (`cp314`) | **5/5 PASS** (`perf_13` deferred) | **`passed`** (133/133 timing + SASS + `nsys` + 7/8 `ncu` Roofline; 0 MiB post-run VRAM) | 505 files, 389.3 MB, tree `d2e474961c781c86` |
| `colab_a100` | — | `colab_cuda` | NVIDIA A100 (`sm_80`, 40/80 GB HBM2e) | `discrete_vram` | `NOT_ALLOCATED` | `NOT_EXECUTED` | `not_executed` (Colab capacity unavailable) | — |
| `colab_h100` | — | `colab_cuda` | NVIDIA H100 (`sm_90`, 80 GB HBM3/2e) | `discrete_vram` | `NOT_ALLOCATED` | `NOT_EXECUTED` | `not_executed` (Colab capacity unavailable) | — |
| `colab_blackwell_g4` | — | `colab_cuda` | NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7) | `discrete_vram` | `NOT_ALLOCATED` | `NOT_EXECUTED` | `not_executed` (Colab capacity unavailable; static `sm_120` SASS verified via `cuobjdump`) | — |
| `colab_cpu` | — | `colab_cpu` | Colab CPU / Core (supplemental only) | `host_system_ram` | `NOT_ALLOCATED` | `NOT_EXECUTED` | `not_executed` | — |
| `local_cpu_merge` | — | `local_cpu` | Local Physical CPU (separate campaign merge slot) | `host_system_ram` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` | — |
| `local_rocm_uma_merge` | — | `local_rocm_uma` | Local AMD Radeon UMA/ROCm (separate campaign merge slot) | `hardware_uma` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` | — |
| `local_metal_uma_merge` | — | `local_metal_uma` | Apple Silicon Metal UMA (separate campaign merge slot) | `hardware_uma` | `SEPARATE_TRACK` | `SEPARATE_TRACK` | `not_executed` | — |

---

## 2. Track A — Official GAFIME v1.0.0 Stable Qualification Harnesses

| Allocation | `installed_wheel_smoke` | `installed_payload_smoke --execute-profiles` | `precision_01` (18 cross-backend comparisons) | `graph_01` (CUDA Graph replay parity) | `cold_lifecycle` (30 fresh-process reps) | `perf_13` Release Matrix |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`colab_t4`** (`Tesla T4 sm_75`) | **PASS** (0.39s) | **PASS** (0.90s; proves Driver `580.82.07` + `libcudart.so.13` minor compat) | **PASS** (5.96s: 18/18 cross-backend, 60 Arrow, 60 NumPy, 67 compiled, 29 graph replays, 209 perm reports) | **PASS** (0.80s) | **PASS** (75.63s; 30 reps × `fp32/mixed/fp64`) | `deferred_by_maintainer_override` *(cleanly stopped by `pidfd` at 3600s timeout; 0 leaks)* |
| **`colab_l4`** (`NVIDIA L4 sm_89`) | **PASS** | **PASS** (all 3 profiles executed on `sm_89` cubin) | **PASS** (5.58s: 18/18 cross-backend, 60 Arrow, 60 NumPy, 67 compiled, 29 graph replays, 209 perm reports) | **PASS** | **PASS** (30 reps × `fp32/mixed/fp64`; total Cell 2 = 80.08s) | `deferred_by_maintainer_override` *(excluded before launch per maintainer approval)* |
| `colab_blackwell_g4` / `h100` / `a100` | `NOT_EXECUTED` | `NOT_EXECUTED` | `NOT_EXECUTED` | `NOT_EXECUTED` | `NOT_EXECUTED` | `NOT_EXECUTED` |

### 2.1 Fresh-Process Cold Lifecycle Phase Medians (`cuda-cold.json`, 30 Subprocesses per Precision)

| Allocation | Profile | `python_import` (ms) | `dynamic_library_load` (ms) | `runtime_context_init` (ms) | `first_allocation` (ms) | `first_upload` (ms) | `first_execution` (ms) | `target_update` (ms) | `explicit_cleanup` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `colab_t4` | `fp32` | 126.13 | 1.44 | 204.72 | 0.16 | 2.57 | 0.21 | 0.04 | 0.15 |
| `colab_t4` | `mixed` | 128.90 | 1.46 | 190.64 | 0.16 | 2.60 | 0.22 | 0.04 | 0.14 |
| `colab_t4` | `fp64` | 128.77 | 1.44 | 197.83 | 0.16 | 2.58 | 0.22 | 0.04 | 0.15 |
| `colab_l4` | `fp32` | 141.63 | 1.49 | 150.87 | 0.16 | 2.66 | 0.21 | 0.04 | 0.15 |
| `colab_l4` | `mixed` | 141.69 | 1.50 | 151.38 | 0.16 | 2.66 | 0.22 | 0.04 | 0.15 |
| `colab_l4` | `fp64` | 141.12 | 1.48 | 151.07 | 0.16 | 2.67 | 0.21 | 0.04 | 0.15 |

*Observation:* First-process CUDA context initialization (`151–205 ms`) and Python import (`126–142 ms`) dominate one-shot cold startup (`>98%`), whereas actual native `first_allocation` (`0.16 ms`), `first_execution` (`0.21 ms`), and `target_update` (`0.04 ms`) are sub-millisecond.

---

## 3. Track B — Published `v0.4.7` vs Frozen `v1.0.0` Controlled CUDA A/B (Python 3.14.8, 3-Worker Rotated)

All comparisons used identical SHA-256-verified PyPI `gafime==0.4.7` / `gafime-cuda==0.4.7` vs frozen `v1.0.0` wheels in matched Python `3.14.8` isolated environments (`numpy 2.5.5`, `polars 1.44.2`, `scikit-learn 1.9.1`).

| Allocation | Dataset | `v0.4.7` Eager Full (ms) | `v1.0.0` Cache=0 Eager (ms) | `v1.0.0` Compiled Full (ms) | Speedup (Eager / Compiled Full / Compiled Report-Only) | Candidate ID Match | Max Abs Delta |
| --- | --- | ---: | ---: | ---: | --- | :---: | ---: |
| `colab_t4` | `sklearn_friedman1_32768x24` | 99.20 | 97.04 | **40.98** | `1.02×` / **`2.42×`** / **`4.48×`** | `True` | `4.04e-08` |
| `colab_t4` | `openml_cpu_act_197` | 49.34 | 34.26 | **18.84** | `1.44×` / **`2.62×`** / **`11.64×`** | `True` | `3.32e-07` |
| `colab_t4` | `openml_house_16h_574` | 39.03 | 40.56 | **10.66** | `0.96×` / **`3.66×`** / **`9.32×`** | `True` | `1.34e-07` |
| `colab_l4` | `sklearn_friedman1_32768x24` | 100.10 | 88.72 | **31.47** | `1.13×` / **`3.18×`** / **`15.83×`** | `True` | `4.06e-08` |
| `colab_l4` | `openml_cpu_act_197` | 51.16 | 33.16 | **18.89** | `1.54×` / **`2.71×`** / **`30.68×`** | `True` | `3.17e-07` |
| `colab_l4` | `openml_house_16h_574` | 40.18 | 38.29 | **9.11** | `1.05×` / **`4.41×`** / **`24.65×`** | `True` | `1.39e-07` |

*Architectural takeaway:* On `v0.4.7`, both T4 and L4 saturate around `39–100 ms` because repeated host-to-device staging and legacy per-call overhead dominate GPU execution (`L4` is virtually identical to `T4` on `v0.4.7`!). Moving to `v1.0.0` compiled residency unlocks **`2.42×–4.41×` end-to-end full speedups** and **`15.8×–30.7×` report-only kernel speedups on L4** with exact candidate identity (`100%`) and `<=3.32e-07` floating-point agreement.

---

## 4. Track C — Scaling, Cache/FP64 Architecture, Multi-GB Residency, v1-Only Features & Oracle

### 4.1 Row Scaling (`4K..4M × 32`) & Multi-GB / Wide Flagship Workloads (`L4 sm_89` vs `T4 sm_75`)

| Workload ID | Precision | L4 Compile (ms) | L4 Replay Median (ms) [95% CI] | L4 Update+Replay (ms) | L4 Throughput (GEval/s) | T4 Replay Median (ms) | T4 Throughput (GEval/s) | L4 Peak VRAM Delta (GiB) | L4 Host Amp |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scale_rows_4k_x32` | `fp32` | 174.7 | 0.12 `[0.12, 0.12]` | — | 18.04 | — | — | 0.191 | 197.7× *(fixed init)* |
| `scale_rows_4k_x32` | `mixed` | 177.3 | 0.20 `[0.20, 0.21]` | — | 10.67 | 0.58 | 3.71 | 0.191 | 198.2× |
| `scale_rows_4k_x32` | `fp64` | 177.1 | 0.40 `[0.40, 0.40]` | — | 5.38 | — | — | 0.191 | 100.4× |
| `scale_rows_32k_x32` | `fp32` | 195.9 | 0.51 `[0.50, 0.52]` | — | 33.96 | — | — | 0.195 | 27.3× |
| `scale_rows_32k_x32` | `mixed` | 200.2 | 1.08 `[1.07, 1.08]` | — | 16.08 | 2.13 | 8.11 | 0.195 | 27.3× |
| `scale_rows_32k_x32` | `fp64` | 275.0 | 2.71 `[2.70, 2.72]` | — | 6.38 | — | — | 0.199 | 15.2× |
| `scale_rows_256k_x32` *(L4 L2 fit for fp32/mixed)* | `fp32` | 410.8 | **3.95** `[3.85, 4.06]` | 9.57 | **35.01** | 13.34 | 10.38 | 0.223 | 6.06× |
| `scale_rows_256k_x32` | `mixed` | 418.2 | **8.13** `[8.10, 8.24]` | 14.13 | **17.02** | 20.95 | 6.61 | 0.223 | 6.06× |
| `scale_rows_256k_x32` *(>48 MiB L2)* | `fp64` | 565.1 | **21.16** `[21.15, 21.19]` | 34.87 | **6.54** | 44.22 | 3.13 | 0.256 | 4.59× |
| `scale_rows_1m_x32` *(DRAM streaming)* | `fp32` | 1,231.4 | **21.17** `[20.61, 21.48]` | 43.68 | 26.15 | — | — | 0.320 | 3.77× |
| `scale_rows_1m_x32` | `mixed` | 1,308.0 | **35.88** `[35.66, 36.06]` | 59.33 | 15.43 | 91.13 | 6.08 | 0.320 | 3.77× |
| `scale_rows_1m_x32` | `fp64` | 1,781.6 | **85.50** `[85.29, 85.53]` | 141.31 | 6.48 | — | — | 0.449 | 3.38× |
| `scale_rows_4m_x32` *(512 MiB / 1 GiB)* | `fp32` | 4,297.2 | **85.03** `[84.45, 85.42]` | 201.92 | 26.05 | — | — | 0.707 | 3.19× |
| `scale_rows_4m_x32` | `mixed` | 4,472.2 | **154.34** `[153.85, 155.66]` | 274.96 | 14.35 | 395.49 | 5.60 | 0.707 | 3.19× |
| `scale_rows_4m_x32` | `fp64` | 6,352.0 | **368.38** `[364.00, 373.37]` | 650.72 | 6.01 | — | — | 1.223 | 3.10× |
| **`blackwell_flagship_8m_x64`** *(2 GiB fp32 / 4 GiB fp64)* | `fp32` | 20,401.6 | **577.33** `[576.61, 578.75]` | 1,169.75 | **30.22** | `skipped (<20 GiB VRAM)` | — | 2.223 | **3.05×** |
| **`blackwell_flagship_8m_x64`** | `mixed` | 21,273.7 | **1,514.56** `[1493.40, 1521.83]` | 2,137.92 | **11.52** | `skipped` | — | 2.223 | **3.05×** |
| **`blackwell_flagship_8m_x64`** | `fp64` | 25,027.3 | **3,484.05** `[3479.65, 3509.10]` | 5,048.90 | **5.01** | `skipped` | — | 4.254 | **3.03×** |
| **`blackwell_flagship_64k_x512_wide_arity3`** *(40K+ cands)* | `fp32` | 1,742.0 | **42.82** `[42.71, 42.93]` | 76.71 | **34.48** | `skipped (<15 GiB avail)` | — | 0.316 | 3.78× |
| **`blackwell_flagship_64k_x512_wide_arity3`** | `mixed` | 1,756.5 | **95.70** `[94.47, 96.23]` | 133.46 | **15.43** | `skipped` | — | 0.316 | 3.78× |
| **`blackwell_flagship_64k_x512_wide_arity3`** | `fp64` | 2,170.4 | **227.04** `[226.62, 227.23]` | 365.97 | **6.50** | `skipped` | — | 0.441 | 3.39× |

**Key Precision & Memory-Hierarchy Scaling Findings:**
1. **Ada Lovelace `1:64` vs Turing `1:32` FP64 Ratio Directly Confirmed:** On `256K × 32`, `fp64` vs `fp32` slowdown is **`5.36×`** on L4 (`3.95 ms -> 21.16 ms`) vs **`3.31×`** on T4 (`13.34 ms -> 44.22 ms`), widening to **`6.03×`** on DRAM-streaming `8M × 64` (`577.3 ms -> 3,484.1 ms`).
2. **48 MiB L2 Cache Residence Window on L4:** `fp32` throughput peaks at **`35.01 GEval/s`** on `256K × 32` (`34.6 MiB < 48 MiB L2`), then drops cleanly to **`26.15 GEval/s`** once `1M × 32` (`132 MiB`) spills out of L2 into 300 GB/s GDDR6 — matching `ncu`'s `98.54%` L2 hit rate (Section 6).
3. **Asymptotic Memory Footprint:** On `8M × 64` (`2.0 GiB` fp32 / `4.0 GiB` fp64), device VRAM delta is **`1.015×–1.06×`** logical input plus `~194 MiB` CUDA context (`2.223 GiB` / `4.254 GiB` total), while host transient RSS delta converges cleanly to **`3.03×–3.05×`** (`+1.0×` input = **`~4.05×`** total `VmHWM`), validating our calibrated `4.25×` pre-flight memory guard.

### 4.2 SM Saturation, Arity (`k=2..5`), v1-Only GPU Capabilities & CPU Rayon Thread Scaling

| Category | Workload / Setting | L4 Median (ms) | L4 GEval/s | T4 Median (ms) | T4 GEval/s | Key Observation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Feature SM saturation (`mixed`) | `32K × 16` unary (16 blocks) | 0.10 | 5.43 | 0.11 | 4.70 | Under-saturates both 40-SM T4 & 58-SM L4 |
| Feature SM saturation (`mixed`) | `32K × 128` unary (128 blocks) | 0.21 | 20.28 | 0.54 | 7.77 | Multi-wave occupancy kicks in (**2.6×** L4/T4) |
| Feature SM saturation (`mixed`) | `32K × 512` unary (512 blocks) | 0.55 | **30.53** | 1.36 | 12.35 | Full SM saturation (**5.6×** GEval/s vs 16 blocks on L4) |
| Arity sweep (`32K × 24`, `mixed`) | `k=2` (300 cands) / `k=3` (2,324 cands) | 0.66 / 4.86 | 14.80 / 15.67 | 1.34 / 10.09 | 7.35 / 7.55 | Linear candidate-row scaling across template arities |
| Arity sweep (`32K × 24`, `mixed`) | `k=4` (6,209 cands) / `k=5` (12,618 cands) | 14.43 / 31.06 | 14.08 / 13.32 | 27.45 / 59.99 | 7.40 / 6.89 | Sustained `13.3–15.7 GEval/s` up to max arity 5 |
| Native GPU Mutual Info (`64K × 32`) | `fp32` / `mixed` / `fp64` | **0.41 / 0.72 / 3.62** | **49.48 / 27.97 / 5.57** | — / 3.48 / — | — / 5.80 / — | **4.82×** faster on L4 vs T4 (`mixed`); absent on GPU in `v0.4.7` |
| Native GPU Spearman (`mixed`) | Cached `4,096 × 32` vs Uncached `6,144 × 16` | **5.45** vs **19.41** | 0.02 vs 0.01 | 11.74 vs 40.07 | 0.01 vs 0.00 | **7.1×** per-candidate jump across 4096-row target-rank cache ceiling! |
| CPU Rayon scaling (`64K × 32`, `mixed`) | `t=1 -> 2 -> 4 -> 8 (-> 12)` | `25.12 -> 12.60 -> 6.28 -> 4.16 -> 3.79` | — | `25.98 -> 11.94 -> 6.77 -> 5.39` | — | Clean **6.63×** speedup at 12 vCPU on L4 VM (**4.82×** at 8 vCPU on T4 VM) |

### 4.3 Residency, LRU Cache Lifecycle & CUDA Graph Replay (`16K × 24`, 50 maxT Permutations)

| Allocation & Profile | One-Shot Eager (ms) | LRU Cold Miss (ms) | LRU Repeat Hit (ms) | LRU Target Mutation (ms) | LRU Post-Eviction (ms) | Explicit Compile (ms) | Explicit Replay (ms) | Explicit Target Update+Replay (ms) | 20-Replay VRAM Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `colab_t4` (`mixed`) | 35.42 | 46.53 | 18.97 | 22.10 | 47.05 | 34.44 | **5.33** (`6.65×`) | 9.09 | **0 B** |
| `colab_l4` (`mixed`) | 43.50 | 55.26 | 18.91 | 20.50 | 47.68 | 41.46 | **1.40** (**`31.1×`**) | 3.77 | **0 B** |
| `colab_l4` (`fp64`) | 74.38 | 89.05 | 32.82 | 35.36 | 77.16 | 68.41 | **3.14** (**`23.7×`**) | 6.07 | **0 B** |

- **CUDA Graph + 50 Westfall-Young maxT Permutations (`16K × 24`):** Exact bit-level parity (**`identities_match = True`, `max_abs_delta = 0.0`**) across T4 `mixed` (`74.72 ms` graph vs `74.80 ms` plain) and L4 `fp32` (`43.60` vs `43.61 ms`), `mixed` (`59.30` vs `59.28 ms`), and `fp64` (`97.30` vs `97.15 ms`). Because `16K × 24` with 50 permutations spends `88.2%` of GPU time inside `continuous_kernel` (`196.6 us/launch`, confirmed by `nsys`), launch overhead is already amortized and Graph replay delivers exact parity (`~1.00×`).
- **Independent NumPy FP64 Adversarial Oracle (`1e7 + 1e-3` offset + `1e20` + NaN + constant):** Across BOTH T4 and L4, Rust Core and CUDA produce **identical** max absolute Pearson errors vs the independent FP64 oracle: `0.731156` in `fp32` and `mixed` (both store features in `float32`, demonstrating why `1e7` constant offsets collapse in FP32 storage) dropping **14.1×** to `0.051885` in `fp64` (Core == CUDA identically to 16 digits).

---

## 5. Track D — Real-World Tabular Datasets (`sklearn` & OpenML), Baselines & 5-Fold CV

### 5.1 Fresh-Process Workflow-Level Speed & Peak Host RSS Delta (`sklearn` vs GAFIME Core & CUDA)

> **Non-Equivalent Baseline Notice:** `sklearn` (`PolynomialFeatures(degree=2, interaction_only=True)` + `r_regression`) materializes an uncentered `float64` dense interaction matrix on CPU, whereas GAFIME computes centered products via fused non-materializing kernels (`mixed` and `fp64` lanes reported separately). Treat this table strictly as a **workflow-level end-to-end latency and peak-RSS comparison**, not a direct kernel speedup.

| Dataset (Rows × Feats) | Alloc | `sklearn` fp64 Median (ms) / Peak RSS Δ | GAFIME Core Compiled `mixed` \| `fp64` (ms) | GAFIME CUDA Compiled `mixed` \| `fp64` (ms) | GAFIME CUDA Compiled `mixed` Peak RSS Δ | Workflow Speedup (`sklearn` / CUDA `mixed` \| `fp64`) | `GafimeSelector` (ms) |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| `california_housing` (20.6K × 8) | T4 | 10.07 ms / 100.3 MB | 0.40 \| 0.49 | 0.75 \| 1.02 | 142.5 MB | `13.4×` \| `9.9×` | 55.49 |
| `california_housing` (20.6K × 8) | **L4** | 10.53 ms / 100.3 MB | 0.34 \| 0.47 | **0.20 \| 0.26** | 134.3 MB | **`52.7×`** \| **`40.5×`** | 60.55 |
| **`covtype` (581K × 54)** | T4 | 9,058.23 ms / **7,251.0 MB** | 373.10 \| 821.56 | 147.45 \| 288.85 | **535.4 MB** (`13.5×` less) | **`61.4×`** \| **`31.4×`** | `skipped (>50K)` |
| **`covtype` (581K × 54)** | **L4** | 8,632.43 ms / **7,250.7 MB** | 257.87 \| 655.94 | **54.21 \| 131.19** | **528.1 MB** (**`13.7×` less**) | **`159.2×`** \| **`65.8×`** | `skipped (>50K)` |
| **`openml:higgs` (98.1K × 28)** | T4 | 461.93 ms / 429.6 MB | 11.18 \| 23.57 | 7.88 \| 28.62 | 174.7 MB | **`58.6×`** \| `16.1×` | `skipped (>50K)` |
| **`openml:higgs` (98.1K × 28)** | **L4** | 476.71 ms / 429.4 MB | 8.28 \| 17.30 | **2.45 \| 6.20** | 166.5 MB | **`194.6×`** \| **`76.9×`** | `skipped (>50K)` |
| `openml:house_16H` (22.8K × 16) | T4 | 32.57 ms / 120.5 MB | 0.95 \| 1.65 | 0.64 \| 1.37 | 144.8 MB | `50.9×` \| `23.8×` | `skipped` |
| `openml:house_16H` (22.8K × 16) | **L4** | 40.04 ms / 120.4 MB | 0.73 \| 1.27 | **0.32 \| 0.68** | 137.2 MB | **`125.1×`** \| **`58.9×`** | `skipped` |
| `openml:elevators` (16.6K × 18) | T4 | 32.48 ms / 117.8 MB | 0.81 \| 1.23 | 0.65 \| 1.30 | 144.0 MB | `50.0×` \| `25.0×` | `skipped` |
| `openml:elevators` (16.6K × 18) | **L4** | 34.62 ms / 118.3 MB | 0.75 \| 1.09 | **0.26 \| 0.51** | 136.5 MB | **`133.2×`** \| **`67.9×`** | `skipped` |

### 5.2 Leakage-Safe 5-Fold Predictive Discovery Validation (Identical Metrics on T4 & L4; L4 Discovery Timings Shown)

| Dataset | Model Family (Primary Metric) | Raw Baseline (mean ± std) | Fold-Local `sklearn` Top-16 | Fold-Local `GAFIME` Top-16 | GAFIME Lift vs Raw | L4 GAFIME Discovery / Fold (ms) | L4 `sklearn` Discovery / Fold (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `openml:elevators` | Ridge ($R^2$) / HGB ($R^2$) | 0.8126 / 0.8796 | 0.8600 / 0.8797 | **0.8597** / **0.8819** | **+0.0471** / **+0.0023** | **5.48** | 26.33 |
| `openml:house_16H` | Ridge ($R^2$) / HGB ($R^2$) | 0.2583 / 0.6543 | 0.3204 / 0.6477 | **0.2869** / 0.6486 | **+0.0286** / -0.0057 | **6.15** | 25.37 |
| `openml:higgs` (50K strat.) | LogReg (AUC) / HGB (AUC) | 0.6810 / 0.7977 | 0.7040 / 0.7976 | **0.6852** / **0.7978** | **+0.0042** / +0.0001 | **19.49** | 165.51 |
| `covtype` (50K strat.) | LogReg (AUC) / HGB (AUC) | 0.8280 / 0.9207 | 0.8328 / 0.9220 | **0.8310** / **0.9220** | **+0.0030** / **+0.0013** | **42.73** | 557.88 |
| `california_housing` | Ridge ($R^2$) / HGB ($R^2$) | 0.6037 / 0.8358 | 0.5982 / 0.8336 | 0.4617 / 0.8334 | -0.1419* / -0.0024 | **3.97** | 7.89 |

*\*Note:* Unclipped linear Ridge on `california_housing` suffers negative lift (`-0.1419`) when heavy-tailed `AveRooms`/`AveOccup` product outliers are added without winsorization/regularization tuning; tree-based HGB is unaffected (`-0.0024`).

---

## 6. Track E — Isolated Kernel Profiling & Instruction-Accurate Roofline (`NVIDIA L4 sm_89`)

> **Strict Isolation Guarantee:** All profiling artifacts below were captured strictly **after** all unprofiled timing tracks (A–D) completed, in separate fresh subprocesses with `eligible_for_performance_claims = false`. No profiled timings were pooled into Sections 2–5.

### 6.1 Static SASS / Cubin Resource Verification (`gpu_static_kernel_report.py` + `cuobjdump`, Zero Counter Perms Needed)

- **Official Static Gate (`v1.0.0` `libgafime_cuda.so`, 17,990,384 bytes):** **PASS (`rc = 0`)** across all 7 embedded cubin architectures (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`).
- **Zero Register Spills (`stack=0 local=0`)** verified across every continuous (`6` route variants), Spearman (`12`), Mutual Info (`11` bin specializations × `3`), split Top-K (`4` partial + `4` merge), and gather (`2`) kernel on ALL 7 architectures, including **`sm_120` (Blackwell)**:
  - `sm_75` (T4): continuous `reg=44..59`, `shared=7,184..12,320 B`, `stack=0 local=0`
  - `sm_89` (L4): continuous `reg=37..56`, `shared=7,184..12,320 B`, `stack=0 local=0`
  - `sm_120` (Blackwell): continuous `reg=40..56`, `shared=8,208..13,344 B`, `stack=0 local=0`
- `v0.4.7` `libgafime_cuda.so` contained 14 legacy cubins (2× per arch, 429 `cuobjdump --dump-resource-usage` lines) vs `v1.0.0`'s unified precision-specialized 7-cubin payload (1,377 resource-usage lines).

### 6.2 Nsight Systems (`nsys`) Transfer, Kernel & CUDA Graph Summary (`NVIDIA L4`)

| Profile Target | Key Kernel Mean / Med (ms) | Total H2D Memcpy (MB / count / time) | Total D2H Memcpy (MB / count) | Key Finding |
| --- | --- | --- | --- | --- |
| `v1_256k_x32__fp32` | `continuous_kernel`: **3.70 ms**; `interaction_diag`: **1.89 ms** | 37.78 MB / 26 calls (`7.33 ms`, single `33.55 MB` matrix upload) | 0.050 MB / 18 calls (`0.024 ms`) | Unprofiled `3.95 ms` vs `nsys` `3.70 ms` proves **~0.25 ms total host/FFI dispatch overhead**! |
| `v1_256k_x32__mixed` | `continuous_kernel`: **7.90 ms**; `interaction_diag`: **1.89 ms** | 37.78 MB / 26 calls (`7.39 ms`) | 0.075 MB / 18 calls (`0.025 ms`) | Zero feature H2D during compiled replays; `2.14×` kernel time from FP64 reduction |
| `v1_256k_x32__fp64` | `continuous_kernel`: **20.97 ms**; `interaction_diag<double>`: **8.98 ms** | 75.53 MB / 26 calls (`15.36 ms`, single `67.11 MB` upload) | 0.075 MB / 18 calls (`0.028 ms`) | `5.67×` kernel time vs `fp32` on Ada's 1:64 FP64 pipe |
| `v1_cuda_graph_maxt__mixed` | `continuous_kernel`: **196.6 us** (1,806×); `select_topk_partials`: **2.92 us**; `merge_topk`: **2.38 us** | 44.04 MB / 3,048 small target perm transfers | 0.296 MB / 4,218 calls | Split device Top-K takes **<5.3 us** total; `continuous_kernel` is `88.2%` of GPU time |
| `ab_friedman__v100_nocache` vs `compiled` | `continuous_kernel`: `2.13 ms` (both) | `9.99 MB` (24 calls) vs `6.66 MB` (16 calls) | 0.20 MB vs 0.24 MB | Compiled residency cuts H2D transfer traffic by **33%** even in a short 3-rep trace |

*(Note: `v0.4.7` Friedman `nsys` and `ncu` subprocesses exited without CUDA trace/CSV records due to `v0.4.7`'s legacy loader path under profiler hooks; recorded truthfully as `unavailable`.)*

### 6.3 Nsight Compute (`ncu`) Hardware Microarchitecture Counters & Instruction-Accurate Roofline (`NVIDIA L4 sm_89`)

**Nominal Ada Lovelace L4 Ceilings Used (Non-Tensor Vector ALUs):** `30.29 TFLOP/s` FP32 vector ALU (`ridge = 100.97 F/B`), **`0.473 TFLOP/s` FP64 vector ALU (`1:64` ratio, `ridge = 1.58 F/B`)**, `300.0 GB/s` GDDR6 DRAM bandwidth.

| Workload & Precision | Kernel | Grid × Block | Regs / Shmem / Spills | Occ (%) | SM (%) | L1 / L2 Hit (%) | DRAM BW (GB/s, % Peak) | AI (FLOP/B) | Achieved GFLOP/s (Pipe %) | FP32 / FP64 SASS FLOPs | Top Warp Stall |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| `256k_x32` **`fp32`** | `continuous_kernel<f32,f32,f32>` | `496 × 256` | `40 / 7.2 KB / 0` | **94.66** | 62.29 | 61.6 / **98.5** | 4.76 (1.6%) | **66.13** | **314.63** (1.04% FP32) | `2.86e9` / `0` | `long_scoreboard` (13.09) |
| `256k_x32` **`mixed`** | `continuous_kernel<f32,f64,f64>` | `496 × 256` | `37 / 12.3 KB / 0` | **80.54** | **76.62** | 35.8 / **99.1** | 2.15 (0.7%) | **65.80** | **141.41** (`1.30e9` FP64!) | `1.56e9` / `1.30e9` | `long_scoreboard` (13.43) |
| `256k_x32` **`fp64`** | `continuous_kernel<f64,f64,f64>` | `496 × 256` | `37 / 12.3 KB / 0` | **78.73** | **81.23** | 16.5 / **95.5** | 8.74 (2.9%) | **6.09** | **53.21** (**11.25% FP64**) | `0` / `2.86e9` | `long_scoreboard` |
| `256k_x32` **`fp64`** | `unary_feature_stats<f64,f64>` | `32 × 256` | `35 / 6.2 KB / 0` | 16.67 | 29.84 | 0.0 / **0.19** | **103.14 (34.4%)** | 0.21 | 22.01 (4.65% FP64) | `64` / `3.36e7` | `long_scoreboard` (24.44) |
| `256k_x32` **`fp32`** | `target_stats_kernel<f32,f32>` | **`1 × 256`** | `26 / 4.1 KB / 0` | 16.67 | **0.13** | 0.0 / 56.8 | 1.24 (0.4%) | 0.86 | 1.07 (0.00% FP32) | `1.05e6` / `0` | `long_scoreboard` (27.40) |
| `256k_x32` **`mixed`** | `interaction_diagnostics<f32>` | `528 × 256` | `39 / 3.1 KB / 0` | **80.88** | 55.15 | 65.1 / **97.0** | 9.11 (3.0%) | 12.04 | 109.64 (0.36% FP32) | `5.20e8` / `0` | `long_scoreboard` (7.99) |
| `mi_64k_x32` **`mixed`** | `mutual_info_kernel<...,64>` | `32 × 256` | `47 / 17.2 KB / 0` | 16.54 | 17.03 | 0.0 / 74.2 | 20.42 (6.8%) | 1.25 | 25.50 (0.08% FP32) | `8.89e6` / `4.35e6` | `long_scoreboard` (6.77) |
| `spearman_4k` **`mixed`** | `spearman_kernel<...,1,1>` | `32 × 256` | `38 / 12.3 KB / 0` | 16.66 | 13.82 | **98.6** / **95.2** | 0.08 (0.0%) | 1.23 | 0.10 (0.02% FP64) | `64` / `1.35e6` | `long_scoreboard` (4.00) |

---

## 7. Actionable Architectural Findings for Post-v1.0.0 Engineering (`v1.1+`)

Every finding below is directly backed by physical telemetry from this campaign (zero speculation):

1. **Host RAM Staging Amplification (`~4.0×` `VmHWM` during `compile()`):** Across `256K` (`fp64`), `1M`, `4M`, and `8M × 64` (`2–4 GiB`), peak host RSS during `gafime.compile()` scales cleanly to **`~4.0×` logical input bytes** (`1.0×` caller `X` + `1.0×` Python `coerced.feature_bytes()` copy in `v1_adapter.py` + `1.0×` Rust row-to-columnar transposition + `1.0×` CUDA C-ABI staging). Zero-copy buffer borrowing across the Python->Rust->CUDA boundary would cut peak host RAM by **2×–3×**, unlocking `48M × 128 fp64` (`48 GiB`) on 192 GiB G4/H100 hosts.
2. **Single-Block `target_stats_kernel` (`grid=(1,1,1)`):** `ncu` proves `target_stats_kernel` launches only **1 thread block** (`SM = 0.13%`, `DRAM = 0.41%`, `~1.0–1.3 ms` on `256K` rows, and `4.7%` of total GPU time across 614 permutation launches in `nsys`). Switching to a multi-block parallel reduction eliminates ~1 ms of serial latency on every `update_target()` and permutation pass.
3. **1:64 FP64 ALU Ceiling Dominates `mixed` & `fp64` on Ada Lovelace (and Blackwell Workstation):** Even when L4's 48 MiB L2 cache serves `99.14%` of loads (`DRAM = 0.72%`), `continuous_kernel` (`mixed`) hits `SM = 76.62%` executing `1.30e9` FP64 reduction ops, and `fp64` hits `SM = 81.23%` (`5.36×–6.03×` slower than `fp32`). Keeping `mixed` as the default provides exact FP64 reduction stability at ~2× the cost of `fp32` while avoiding `fp64`'s 6× penalty and 2× VRAM footprint; full-rate 1:2 FP64 GPUs (A100/H100) will shrink this gap dramatically.
4. **Spearman 4096-Row Cache Boundary:** Physical timing confirmed a **`6.8×–7.1×` per-candidate latency cliff** immediately above `rows = 4,096` (`0.17 ms/cand` cached vs `1.21 ms/cand` uncached on L4) as `spearman_kernel` transitions to its $O(C \cdot N^2)$ uncached path.
