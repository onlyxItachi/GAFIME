# GAFIME v1.0.0 — Heterogeneous Hardware Benchmark & Characterization Evidence

> **Campaign State:** `PARTIALLY_EXECUTED` — **4 physical NVIDIA GPU generations** completed cleanly (**Tesla T4 `sm_75`**, **NVIDIA L4 `sm_89`**, **NVIDIA A100-SXM4-80GB `sm_80`**, and **NVIDIA RTX PRO 6000 Blackwell Server Edition G4 `sm_120`, 96 GB GDDR7**): **`372` schema-validated experiment records merged**, `0` validation errors, `0` secret/path leaks, full **L4, A100 & Blackwell G4 Static SASS + `nsys` + `ncu` Hardware Roofline** captured, **Track E (`decision_path`/GBDT & `time_series`, incl. `2M×64` heavy)** executed on L4 & Blackwell G4, and multi-GB workloads validated up to **`48M × 128` (`25.3 GiB` resident VRAM in `921.9 ms`)** on Blackwell G4! **H100 (`sm_90`)** remains truthfully marked `not_executed` (deferred after 24 guarded Colab allocation attempts fell back to A100/Blackwell G4/L4/T4 and were cleanly auto-unassigned with zero silent fallback).

This directory holds the compact, reproducible, release-note-linkable documentation, integrity manifests, and handoff records for the GAFIME v1.0.0 heterogeneous hardware benchmark and architectural characterization study.

## Executive Highlights (Verified 4-GPU `T4` + `L4` + `A100-SXM4-80GB` + `Blackwell G4 96 GB`)

- **Official Fast/Cold Stable Gates (`Track A`):** **5/5 PASS** across all **4** GPUs (`installed_wheel_smoke`, `installed_payload_smoke --execute-profiles` on Driver `580.82.07` + `libcudart.so.13`, `precision_01` 18/18 cross-backend parity, `graph_01`, and 30-rep `cold_lifecycle`). Bare-metal `perf_13` (`>=6.6 h` floor) was explicitly deferred out of Colab by repository maintainer override (`deferred_by_maintainer_override`; never marked `PASS`).
- **`v0.4.7` -> `v1.0.0` Controlled CUDA A/B (`Track B`):** **`2.42×–4.66×`** end-to-end speedup and **`35.8×–50.6×`** compiled report-only speedup on A100 (**`2.57×–3.89×`** full / **`17.3×–27.7×`** report-only on Blackwell G4, **`15.8×–30.7×`** on L4, **`4.5×–11.6×`** on T4), with `100%` candidate identity match and `<=3.32e-07` max abs delta.
- **4-Architecture Silicon Scaling & 96 GB Blackwell Exclusive (`Track C`):**
  - On **Blackwell G4 (`sm_120`, 188 SMs, 96 MB L2, 96 GB GDDR7, `1:64` FP64)**, `fp32` and `mixed` beat A100 by **`1.51×–2.24×`**: **`131.74 GEval/s`** (`2.01M` cands/s on `64K×512` wide arity-3), **`94.99 GEval/s`** (`32K×512` unary), **`84.74 GEval/s`** (`24M×128 fp32`, `2.24×` A100), and **`48M × 128` (96 GB Exclusive!)** completes in **`921.9 ms` (`fp32`, `68.57 GEval/s`) / `1,026.0 ms` (`mixed`, `61.61 GEval/s`)** at `25,329 MiB` peak VRAM and `0 B` drift.
  - On **A100-SXM4-80GB (`sm_80`, `1:2` full-rate FP64)**, `mixed` has **0% overhead vs `fp32`**, full `fp64` costs only **`1.01×–1.26×`**, and A100 beats Blackwell G4's `1:64` FP64 ALU on pure `fp64` (`24M×128 fp64`: `3.85 s` vs `5.03 s`; `64K×32 fp64 MI`: `0.52 ms` vs `1.15 ms`).
- **Real-World Tabular Workflows (`Track D`):** On `covtype` (`581K×54`), Blackwell G4 CUDA compiled finishes in **`14.19 ms` (`213.1×` faster than 48-core EPYC `sklearn`'s `3,024 ms`)** and A100 in **`23.31 ms` (`370.3×` faster than 12-core Xeon `sklearn`'s `8,632 ms`, `13.7×` less host RAM)**. On `openml:house_16H`, the 48-thread AMD EPYC 9B45 Rust Core backend runs in **`0.16 ms` (`90×` faster than `sklearn`)**, matching GPU latency on small matrices.
- **Native Generated Families (`Track E` — `decision_path`/GBDT & `time_series` on L4 & Blackwell G4):**
  - `decision_path`: Recovers planted & real-world (`covtype 100K×54`) conjunctions with **6-digit identical scores across L4 & G4**, boosts `Ridge` holdout `R²` (`+0.2835` synthetic, `+0.0411` on `covtype`), and scales to **`2M × 64` heavy** in **`11.41 ms`** steady GPU (`15.43 GEval/s`) on Blackwell G4.
  - `time_series`: Expands `512–768` temporal columns (`Lag`/`Delta`/`Velocity`/`Acceleration`/`Rolling`), reaches **`198.46 GEval/s`** (`2.209 ms` GPU vs `1,967 ms` vectorized NumPy CPU = **`890×`**!) on `256K×32` `bins=96` MI, and completes **`2M × 832` (`13.3 GB` FP64 VRAM)** in **`102.7 ms` (`mixed`) / `193.2 ms` (`fp64`)** on Blackwell G4.
- **Isolated Kernel Profiling & Hardware Roofline (`L4`, `A100`, `Blackwell G4`):** Static `cuobjdump` proves **0 register spills (`stack=0 local=0`)** across all 7 cubin architectures (`sm_75`–`sm_120`); live `ncu` on **Blackwell `sm_120`** proves **`99.04%–99.13%` L2 cache hit rate** (`0.59%–1.06%` DRAM traffic) with **`1,393.7 GFLOPS` (`fp32`) / `775.2 GFLOPS` (`mixed`) / `74.2%` SM saturation (`fp64`)** and **`0.0 B` local spills**; exposes `long_scoreboard` stalls + Python `_coerce_row_major_f32` staging in `decision_path`/`time_series` as the top `v1.1` optimization targets.
- **Cross-Architecture Hyperscale Showcase (Separate Archive):** See [`docs/evidence/v1.0.0-showcase-shifts-weather/SHOWCASE_RESULTS.md`](../v1.0.0-showcase-shifts-weather/SHOWCASE_RESULTS.md) — **`220.60 Trillion` combined real-world candidate-rows** (`110.30T` A100 + `110.30T` Blackwell G4) proving **`2,657,450 / 2,657,450` (`100.000000%`, `max_abs_diff = 0.0`) bit-exact Ampere (`sm_80`) ↔ Blackwell (`sm_120`) determinism** at **`37.77 GEval/s` (`2.384×` A100 speed, `1.91×` less energy)**!

## Experimental Object (Verified Frozen Release Coordinates)

| Coordinate | Verified Value |
| --- | --- |
| Repository | `onlyxItachi/GAFIME` |
| Release branch | `release/v1.0.0` |
| Frozen source commit | `06d82a4082e96f0821abe0e323ea91f4c7ee6744` |
| Frozen source Git tree | `1fd446e65ff6b2303e3d8b10e34e76c75ce6d216` |
| Pre-Colab checkpoint branch | `qualification/v1.0.0-pre-colab` |
| Pre-Colab checkpoint commit | `85895910b48d3a5ae4205f3f5ffe220d91563451` |
| Official wheel build run | `45857407051` (`Build and Validate Wheels`, 50/50 jobs passed) |
| Frozen bundle artifact | `15136914727` (`release-bundle`, `94,514,300` bytes, expires `2026-12-26T16:46:10Z`) |
| Frozen bundle ZIP SHA-256 | `bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada` |
| Qualification work branch | `qualification/v1.0.0-colab-experiments` |

Production engine code, ABI definitions, numerical contracts, `release/v1.0.0`, and frozen artifacts remain strictly **unmodified**.

## Document Index

| Document | Purpose |
| --- | --- |
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Complete 4-GPU (`T4`, `L4`, `A100-SXM4-80GB`, `Blackwell G4 96 GB`) verified tables, L4/A100/Blackwell `ncu` Hardware Roofline, `nsys`, Static SASS, Track E (`decision_path` & `time_series`), and `v1.1` engineering roadmap |
| [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) | Experimental tracks, statistical rigor, UMA vs discrete VRAM taxonomy, and instruction-accurate Roofline methodology |
| [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md) | Source-verified `v0.4.7` -> `v1.0.0` kernel architecture map and audit observations |
| [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json) | Machine-readable schema-validated manifest binding release pins, Drive SHA-256 sync receipts (`T4`, `L4`, `A100`, `Blackwell G4 96 GB`), maintainer override policy, and deferred slots |
| [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md) | Phased operational instructions for staging, Colab MCP operations, resume-on-interrupt, and CU-safe teardown |
| [HANDOFF.md](HANDOFF.md) | Windows Antigravity -> Linux Codex CLI handoff contract, independent recomputation checks, and remaining formal Stable qualification gates |

## Governance & Scope Boundaries

1. **Mandatory Stable qualification** reuses the frozen `tests/release_measure/` harnesses verbatim without weakening tolerances or claim gates; bare-metal `perf_13` was deferred out of Colab by explicit maintainer override and must be handled separately if formal release-CI sign-off requires it.
2. **Colab CPU/Core results are supplemental only.** Formal resident Core Stable qualification remains bound to the dedicated `gafime-core-stable` runner and exact-head PR protocol.
3. **Local physical CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal tests** will be executed separately on physical hosts and merged via `orchestrator.py merge-allocations` using the shared JSON schemas.
4. **GAFIME DL Method** remains a separate consumer qualification track outside this core engine study.
