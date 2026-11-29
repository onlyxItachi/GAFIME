# Evidence Handoff Contract — Windows Antigravity -> Linux Codex CLI

This document defines the handoff boundary and post-execution verification checklist between:
- **Producer Environment (Windows / WSL2 Antigravity):** Prepared and executed the Colab heterogeneous benchmark & profiling campaign across **3 physical NVIDIA GPU generations** — **Tesla T4 (`sm_75`)**, **NVIDIA L4 (`sm_89`)**, and **NVIDIA A100-SXM4-80GB (`sm_80`)** — archived all raw captures to Google Drive with SHA-256 tree receipts, and committed compact summaries, manifests, and reusable infrastructure to `qualification/v1.0.0-colab-experiments`.
- **Consumer / Reviewer Environment (Linux Codex CLI):** Independently audits raw Drive receipts, recomputes summary statistics and Roofline coordinates from preserved raw samples, merges separately executed physical-host (`local_cpu`, `local_rocm_uma`, `local_metal_uma`) and optional future `H100`/`Blackwell G4` bundles, and tracks formal Stable qualification gates before merging into `release/v1.0.0`.

## 1. Completed vs Remaining Execution Status (2026-11-29)

### Completed & Archived to Google Drive (Verified SHA-256 Tree Receipts)

| Allocation | Hardware | Drive Relative Path | Files / Bytes | Tree SHA-256 | Scope Completed |
| --- | --- | --- | --- | --- | --- |
| `colab_cuda__nvidia_t4__4c3735af` | Tesla T4 (`sm_75`, 15.0 GiB), 8 vCPU AVX-512, 50.99 GiB RAM | `GAFIME-v1.0.0-Qualification/allocations/colab_cuda__nvidia_t4__4c3735af` | 379 files / 356,167,108 B | `843d821339276affe2f137ab5ad8c33b410546c50e43ee959979a2e2f07cc450` | Track A (5/5 fast/cold gates), Track B (43/43 CUDA A/B), Track C (24/24), Track D (41/41); `0 MiB` post-run VRAM; `runtime.unassign()` verified |
| `colab_cuda__nvidia_l4__31e89451` | NVIDIA L4 (`sm_89`, 22.5 GiB, 48 MiB L2), 12 vCPU AVX-512, 52.96 GiB RAM | `GAFIME-v1.0.0-Qualification/allocations/colab_cuda__nvidia_l4__31e89451` | 505 files / 389,275,807 B | `d2e474961c781c866f4dd6d6d284549d2a7686253ce13305a1ddea6d2b855c8e` | Track A (5/5), Track B (43/43), Track C (44/44 incl. `8M×64` & `64K×512`), Track D (41/41), Track E (Static SASS, `nsys` 6/7, `ncu` 7/8 measured Roofline + `l4_evidence_compact.tar.gz`); `0 MiB` post-run VRAM; `runtime.unassign()` verified |
| `colab_cuda__nvidia_a100_80gb__afffad9b` | NVIDIA A100-SXM4-80GB (`sm_80`, 80 GiB HBM2e, 1:2 FP64), 12 vCPU AVX-512, 167.05 GiB RAM | `GAFIME-v1.0.0-Qualification/allocations/colab_cuda__nvidia_a100_80gb__afffad9b` | 451 files / 389,941,654 B | `8d4823a283ee6e64e8e039b9d8d9cd331cae506e0d84c74836c04d51da8161d7` | Track A (5/5), Track B (43/43), Track C (50/50 incl. `8M×64`, `16M×128`, `24M×128` 24 GiB FP64, `64K×512`), Track D (17/17 A100 CUDA lanes + CV), Track E (Static SASS, `nsys` 6/7, `ncu` 7/8 measured Ampere `sm_80` Roofline + `a100_evidence_compact.tar.gz`); kept alive per maintainer instruction for post-qualification extreme stress exploration |

### Formal Stable Qualification Gates & Deferred Tracks Requiring Separate Handling

> **Maintainer Colab Override Attribution (2026-11-29):** The repository maintainer explicitly authorized excluding disproportionate bare-metal CI matrices (specifically `perf_13 --workload release --order-repetitions 5`) from Colab execution to prioritize architectural characterization, without weakening numerical correctness, precision contracts, backend truthfulness, provenance, or frozen artifact integrity. None of the deferred gates below are marked `PASS`.

1. **Formal Bare-Metal `perf_13` Precision Profiles Gate (`tests/release_measure/perf_13_precision_profiles.py`):**
   - **Status:** `deferred_by_maintainer_override` (NOT marked `PASS`).
   - **Action for Codex / Release CI:** Execute on dedicated bare-metal CUDA/Core qualification runners if formal Stable 1%/3% regression sign-off requires full `perf_13` claim flags, OR document maintainer waiver in the formal `v1.0.0` release checklist.
2. **Formal Resident Core Stable Qualification:**
   - Must run on the dedicated `gafime-core-stable` bare-metal runner via the exact-head PR protocol (Colab CPU/Core runs are strictly supplemental).
3. **Optional Future `H100` (`sm_90`) & `RTX PRO 6000 Blackwell G4` (`sm_120`, 96 GB):**
   - **Status:** `not_executed` (Google Colab had zero H100/G4 capacity available during the 2026-11-29 window; static `sm_90` and `sm_120` SASS already verified spill-free via `cuobjdump`). Pre-built notebooks are already staged on Drive and merge cleanly via `orchestrator.py merge-allocations`.
4. **Local Physical Hosts (`local_cpu`, `local_rocm_uma` gfx1150, `local_metal_uma` Apple Silicon):**
   - Execute separately on physical hardware using the shared schemas (`hardware_memory_architecture = "hardware_uma"` vs `"discrete_vram"`) and merge via `orchestrator.py merge-allocations`.
5. **GAFIME DL Method v1 Consumer Track:**
   - Intentionally kept outside core engine qualification; evaluate separately.

## 2. Independent Verification Procedure for Linux Codex CLI

1. **Frozen Object Untouched:**
   ```bash
   git diff 06d82a4082e96f0821abe0e323ea91f4c7ee6744..HEAD -- \
     src/ crates/ python/ tests/release_measure/ .github/ Cargo.toml Cargo.lock pyproject.toml MANIFEST.in
   ```
   Expected output: **empty**.
2. **Notebook, Policy & Framework Integrity:**
   ```bash
   python3 -m tests.heterogeneous_characterization.build_colab_notebooks --check
   python3 -m tests.heterogeneous_characterization.orchestrator dry-run
   python3 -m pytest -q tests/heterogeneous_characterization/tests
   python3 tests/release_measure/contract_00_policy_files.py
   python3 tests/release_measure/artifact_01_release_composition.py --scope source-tree
   ```
3. **Evidence Schema & Secret-Leak Gate:**
   ```bash
   python3 -m tests.heterogeneous_characterization.orchestrator verify-evidence \
     --evidence-dir docs/evidence/v1.0.0-colab \
     --manifest docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json
   ```
   Confirm `0` `leak_violations` and `0` `schema_violations`.
4. **Independent Metric Recomputation from Drive Archives:**
   - Re-verify `DRIVE_SYNC_RECEIPT.json` SHA-256 tree digests for T4 (`843d821339276aff...`), L4 (`d2e474961c781c86...`), and A100-80GB (`8d4823a283ee6e64...`).
   - Run `orchestrator.py merge-allocations` across all 3 downloaded allocation folders (confirm `217` merged records, `0` validation errors).
   - Re-derive L4 `sm_89` and A100 `sm_80` Roofline points directly from `logs/prof_ncu__*.stdout.log` via `telemetry.parse_ncu_raw_csv` and `telemetry.compute_roofline_point`, confirming non-tensor FP32/FP64 ceilings were used and profiled timings were never mixed into unprofiled tables.

## 3. Release Governance & PR Integration Gate

- Do **not** merge directly into `release/v1.0.0` until Codex CLI completes independent verification.
- Target PR flow: `qualification/v1.0.0-colab-experiments` -> `release/v1.0.0` (evidence + reusable benchmark infrastructure only), allowing `docs/releases/v1.0.0.md` to link concisely to [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md), and [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md).
