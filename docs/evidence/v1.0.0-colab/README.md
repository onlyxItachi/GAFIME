# GAFIME v1.0.0 — Heterogeneous Hardware Benchmark & Characterization Evidence

> **Campaign State:** `PREPARATION_COMPLETE` — infrastructure, notebooks, schemas, and offline validations are complete; **no paid Colab runtimes have been allocated and no physical benchmark campaign has been executed yet**.

This directory holds the compact, reproducible, release-note-linkable documentation, integrity manifests, and handoff records for the GAFIME v1.0.0 heterogeneous hardware benchmark and architectural characterization study.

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

Production engine code, ABI definitions, numerical contracts, `release/v1.0.0`, and frozen artifacts are strictly **unmodified**.

## Document Index

| Document | Purpose |
| --- | --- |
| [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) | Experimental tracks, statistical rigor, UMA vs discrete VRAM memory taxonomy, and instruction-accurate Roofline methodology |
| [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md) | Source-verified `v0.4.7` -> `v1.0.0` kernel architecture map and pre-execution architectural audit observations |
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Release-facing summary tables (populated strictly after verified execution; currently `PENDING_EXECUTION`) |
| [EVIDENCE_MANIFEST.json](EVIDENCE_MANIFEST.json) | Machine-readable schema-validated manifest binding release pins, notebooks, Drive layout, and allocation slots |
| [CAMPAIGN_RUNBOOK.md](CAMPAIGN_RUNBOOK.md) | Phased operational instructions for staging, Colab MCP operations, resume-on-interrupt, and CU-safe teardown |
| [HANDOFF.md](HANDOFF.md) | Windows Antigravity -> Linux Codex CLI handoff contract, independent recomputation checks, and PR readiness rules |

## Reusable Experiment Infrastructure

All executable orchestration, hardware detection, statistical analysis, telemetry parsers, Drive checkpointing, and deterministic Colab notebooks live in the version-agnostic reusable framework:

- [`benchmarks/heterogeneous_characterization/`](../../../benchmarks/heterogeneous_characterization/)
- Qualification notebook: [`gafime_v1_0_0_colab_qualification.ipynb`](../../../benchmarks/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_qualification.ipynb)
- Isolated kernel-profiling notebook: [`gafime_v1_0_0_colab_kernel_profiling.ipynb`](../../../benchmarks/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_kernel_profiling.ipynb)

## Governance & Scope Boundaries

1. **Mandatory Stable qualification** reuses the frozen `tests/release_measure/` harnesses verbatim without weakening tolerances or claim gates.
2. **Colab CPU/Core results are supplemental only.** Formal resident Core Stable qualification remains bound to the dedicated `gafime-core-stable` runner and exact-head PR protocol.
3. **Local physical CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal tests** will be executed separately on physical hosts and merged via `orchestrator.py merge-allocations` using the shared JSON schemas.
4. **GAFIME DL Method** is intentionally kept out of the critical path of this core engine characterization campaign and remains a separate consumer qualification track.
