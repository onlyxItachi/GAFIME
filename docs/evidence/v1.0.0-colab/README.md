# GAFIME v1.0.0 — Heterogeneous Hardware Benchmark & Characterization Evidence

> **Campaign State:** `PARTIALLY_EXECUTED` — **NVIDIA Tesla T4 (`sm_75`)** and **NVIDIA L4 (`sm_89`)** campaigns completed cleanly (`150` schema-validated records merged, `0` validation errors, `0` secret/path leaks, full L4 Static SASS + `nsys` + `ncu` Hardware Roofline captured, both runtimes torn down via `runtime.unassign()`). **A100 / H100 / RTX PRO 6000 Blackwell G4** slots remain truthfully marked `not_executed` due to Google Colab accelerator capacity unavailability during the execution window.

This directory holds the compact, reproducible, release-note-linkable documentation, integrity manifests, and handoff records for the GAFIME v1.0.0 heterogeneous hardware benchmark and architectural characterization study.

## Executive Highlights (Verified T4 `sm_75` + L4 `sm_89` Measurements)

- **Official Fast/Cold Stable Gates (`Track A`):** **5/5 PASS** on both **Tesla T4** and **NVIDIA L4** (`installed_wheel_smoke`, `installed_payload_smoke --execute-profiles` on Driver `580.82.07` + `libcudart.so.13`, `precision_01` 18/18 cross-backend parity, `graph_01` CUDA Graph parity, and 30-rep fresh-process `cold_lifecycle`). Bare-metal `perf_13` (`>=6.6 h` wall-clock floor) was explicitly deferred out of Colab scope by repository maintainer override (`deferred_by_maintainer_override`; never marked `PASS`).
- **`v0.4.7` -> `v1.0.0` Controlled CUDA A/B (`Track B`):** **`2.42×–4.41×`** end-to-end speedup and **`15.8×–30.7×`** compiled report-only speedup on L4 (`4.48×–11.64×` on T4), with `100%` candidate identity match and `<=3.32e-07` max abs delta.
- **Scale & Multi-GB Residency (`Track C`):** Peak **`35.01 GEval/s`** (`fp32`, L2-resident `256K×32`), **`30.22 GEval/s`** on `8M×64` (`2 GiB` fp32 / `4 GiB` fp64 VRAM-resident), **`49.48 GEval/s`** on native GPU Mutual Info (`4.82×` L4 vs T4 in `mixed`), **`31.1×`** explicit compiled vs one-shot eager speedup on L4 with **0 bytes** VRAM drift over 20 replays.
- **Real-World Tabular Workflows (`Track D`):** On `covtype` (`581K×54`), GAFIME CUDA compiled (`mixed`) runs in **54.21 ms** with **528 MB** peak RSS delta vs `sklearn`'s **8,632 ms** / **7,251 MB** (**159.2× faster**, **13.7× less host RAM**; `fp64` is **65.8× faster** / **8.0× less RAM**). On `openml:higgs` (`98K×28`), L4 CUDA `mixed` achieves **2.45 ms** vs **476.7 ms** (**194.6× faster**).
- **Isolated Kernel Profiling & Hardware Roofline (`Track E`, L4 `sm_89`):** Static `cuobjdump` verifies **0 register spills (`stack=0 local=0`)** across all 7 cubin architectures (`sm_75`–`sm_120`); `ncu` proves `98.5%–99.1%` L2 hit rates for `256K×32` `fp32`/`mixed`, `81.2%` SM FP64 pipe saturation on Ada's 1:64 FP64 ALU, and surfaces two concrete `v1.1` optimization targets (`~4.0×` host compile staging and single-block `target_stats_kernel`).

## Experimental Object (Verified Frozen Release Coordinates)

All coordinates below were verified against GitHub (`onlyxItachi/GAFIME`), Actions run `45857407051`, and [`docs/evidence/v1.0.0-pre-colab/`](../v1.0.0-pre-colab/README.md):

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
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Release-facing verified results across Tesla T4 (`sm_75`) & NVIDIA L4 (`sm_89`), including `ncu` Hardware Roofline, `nsys`, Static SASS, and `v1.1` architectural findings |
| [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) | Experimental tracks, statistical rigor, UMA vs discrete VRAM memory taxonomy, and instruction-accurate Roofline methodology |
| [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md) | Source-verified `v0.4.7` -> `v1.0.0` kernel architecture map and architectural audit observations |
| [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json) | Machine-readable schema-validated manifest binding release pins, Drive SHA-256 sync receipts (`T4` & `L4`), maintainer override policy, and deferred slots |
| [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md) | Phased operational instructions for staging, Colab MCP operations, resume-on-interrupt, and CU-safe teardown |
| [HANDOFF.md](HANDOFF.md) | Windows Antigravity -> Linux Codex CLI handoff contract, independent recomputation checks, and remaining formal Stable qualification gates |

## Reusable Experiment Infrastructure

All executable orchestration, hardware detection, statistical analysis, telemetry parsers, Drive checkpointing, and deterministic Colab notebooks live in [`tests/heterogeneous_characterization/`](../../../tests/heterogeneous_characterization/):

- Qualification notebook: [`gafime_v1_0_0_colab_qualification.ipynb`](../../../tests/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_qualification.ipynb)
- Isolated kernel-profiling notebook: [`gafime_v1_0_0_colab_kernel_profiling.ipynb`](../../../tests/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_kernel_profiling.ipynb)

## Governance & Scope Boundaries

1. **Mandatory Stable qualification** reuses the frozen `tests/release_measure/` harnesses verbatim without weakening tolerances or claim gates; bare-metal `perf_13` was deferred out of Colab by explicit maintainer override and must still be handled separately if formal release-CI sign-off requires it.
2. **Colab CPU/Core results are supplemental only.** Formal resident Core Stable qualification remains bound to the dedicated `gafime-core-stable` runner and exact-head PR protocol.
3. **Local physical CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal tests** will be executed separately on physical hosts and merged via `orchestrator.py merge-allocations` using the shared JSON schemas.
4. **GAFIME DL Method** remains a separate consumer qualification track outside this core engine study.
