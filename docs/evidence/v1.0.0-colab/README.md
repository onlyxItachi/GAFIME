# GAFIME v1.0.0 — Heterogeneous Hardware Benchmark & Characterization Evidence

> **Campaign State:** `PARTIALLY_EXECUTED` — **3 physical NVIDIA GPU generations** completed cleanly (**Tesla T4 `sm_75`**, **NVIDIA L4 `sm_89`**, and **NVIDIA A100-SXM4-80GB `sm_80`**): **`217` schema-validated experiment records merged**, `0` validation errors, `0` secret/path leaks, full **L4 & A100 Static SASS + `nsys` + `ncu` Hardware Roofline** captured, and multi-GB HBM2e workloads validated up to **`24M × 128` (`24.6 GiB` FP64 VRAM)**. **H100 / RTX PRO 6000 Blackwell G4** slots remain truthfully marked `not_executed` due to Google Colab capacity unavailability.

This directory holds the compact, reproducible, release-note-linkable documentation, integrity manifests, and handoff records for the GAFIME v1.0.0 heterogeneous hardware benchmark and architectural characterization study.

## Executive Highlights (Verified 3-GPU `T4` + `L4` + `A100-SXM4-80GB` Measurements)

- **Official Fast/Cold Stable Gates (`Track A`):** **5/5 PASS** across all 3 GPUs (`installed_wheel_smoke`, `installed_payload_smoke --execute-profiles` on Driver `580.82.07` + `libcudart.so.13`, `precision_01` 18/18 cross-backend parity, `graph_01`, and 30-rep `cold_lifecycle`). Bare-metal `perf_13` (`>=6.6 h` floor) was explicitly deferred out of Colab by repository maintainer override (`deferred_by_maintainer_override`; never marked `PASS`).
- **`v0.4.7` -> `v1.0.0` Controlled CUDA A/B (`Track B`):** **`2.42×–4.66×`** end-to-end speedup and **`35.8×–50.6×`** compiled report-only speedup on A100 (`15.8×–30.7×` on L4, `4.5×–11.6×` on T4), with `100%` candidate identity match and `<=3.32e-07` max abs delta.
- **1:2 vs 1:64 FP64 & Multi-GB HBM2e Proof (`Track C`):** On A100-SXM4-80GB (`1:2` FP64), `mixed` has **0% overhead vs `fp32`** and full **`fp64`** costs only **`1.01×–1.26×`** (vs `5.36×–6.03×` on L4 `1:64` FP64). A100 sustains **`76.73 GEval/s`** (`32K×512`), **`65.10 GEval/s`** (`64K×512` wide arity-3), and executes **`24M × 128 fp64` (`24.61 GiB` VRAM, 4,096 arity-3 candidates)** in **`3.85 s` (`32.69 GEval/s`)** with **0 bytes** VRAM drift over 20 replays.
- **Real-World Tabular Workflows (`Track D`):** On `covtype` (`581K×54`), A100 CUDA compiled runs in **`23.31 ms` (`mixed`, `370.3×` faster than `sklearn`'s `8,632 ms`, `13.7×` less host RAM)** and **`26.89 ms` (`fp64`, `321.0×` faster)**. On `openml:higgs` (`98K×28`), A100 achieves **`1.05 ms` (`454.0×` faster than `sklearn`)**.
- **Isolated Kernel Profiling & Hardware Roofline (`Track E`, L4 & A100):** Static `cuobjdump` proves **0 register spills (`stack=0 local=0`)** across all 7 cubin architectures (`sm_75`–`sm_120`); `ncu` proves `10.9×` kernel-level FP64 speedup on A100 vs L4 (`4.93 ms` vs `53.77 ms` on `256K×32`), exposes `long_scoreboard` latency stalls as the #1 `v1.1` optimization opportunity (`float4`/`double2` vectorization), and identifies single-block `target_stats_kernel` (`grid=(1,1,1)`) + `~4.0×` host compile staging.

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
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Complete 3-GPU (`T4`, `L4`, `A100-SXM4-80GB`) verified tables, L4 vs A100 `ncu` Hardware Roofline, `nsys`, Static SASS, and `v1.1` engineering roadmap |
| [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) | Experimental tracks, statistical rigor, UMA vs discrete VRAM taxonomy, and instruction-accurate Roofline methodology |
| [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md) | Source-verified `v0.4.7` -> `v1.0.0` kernel architecture map and audit observations |
| [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json) | Machine-readable schema-validated manifest binding release pins, Drive SHA-256 sync receipts (`T4`, `L4`, `A100`), maintainer override policy, and deferred slots |
| [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md) | Phased operational instructions for staging, Colab MCP operations, resume-on-interrupt, and CU-safe teardown |
| [HANDOFF.md](HANDOFF.md) | Windows Antigravity -> Linux Codex CLI handoff contract, independent recomputation checks, and remaining formal Stable qualification gates |

## Governance & Scope Boundaries

1. **Mandatory Stable qualification** reuses the frozen `tests/release_measure/` harnesses verbatim without weakening tolerances or claim gates; bare-metal `perf_13` was deferred out of Colab by explicit maintainer override and must be handled separately if formal release-CI sign-off requires it.
2. **Colab CPU/Core results are supplemental only.** Formal resident Core Stable qualification remains bound to the dedicated `gafime-core-stable` runner and exact-head PR protocol.
3. **Local physical CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal tests** will be executed separately on physical hosts and merged via `orchestrator.py merge-allocations` using the shared JSON schemas.
4. **GAFIME DL Method** remains a separate consumer qualification track outside this core engine study.
