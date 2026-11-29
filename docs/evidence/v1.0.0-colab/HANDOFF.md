# Evidence Handoff Contract — Windows Antigravity -> Linux Codex CLI

This document defines the handoff boundary and current post-execution verification checklist between:
- **Producer Environment (Windows / WSL2 Antigravity):** Prepared and executed the Colab heterogeneous benchmark & profiling campaign on **Tesla T4 (`sm_75`)** and **NVIDIA L4 (`sm_89`)**, archived all raw captures to Google Drive with SHA-256 tree receipts, and committed compact summaries, manifests, and reusable infrastructure to `qualification/v1.0.0-colab-experiments`.
- **Consumer / Reviewer Environment (Linux Codex CLI):** Independently audits raw Drive receipts, recomputes summary statistics and Roofline coordinates from preserved raw samples, merges separately executed physical-host (`local_cpu`, `local_rocm_uma`, `local_metal_uma`) and optional future high-VRAM Colab (`A100`/`H100`/`Blackwell G4`) bundles, and tracks formal Stable qualification gates before merging into `release/v1.0.0`.

## 1. Completed vs Remaining Execution Status (2026-11-29)

### Completed & Archived to Google Drive (Verified SHA-256 Receipts)

| Allocation | Hardware | Drive Relative Path | Files / Bytes | Tree SHA-256 | Scope Completed |
| --- | --- | --- | --- | --- | --- |
| `colab_cuda__nvidia_t4__4c3735af` | Tesla T4 (`sm_75`, 15.0 GiB), 8 vCPU AVX-512, 50.99 GiB RAM | `GAFIME-v1.0.0-Qualification/allocations/colab_cuda__nvidia_t4__4c3735af` | 379 files / 356,167,108 B | `843d821339276affe2f137ab5ad8c33b410546c50e43ee959979a2e2f07cc450` | Track A (5/5 fast/cold gates), Track B (43/43 CUDA A/B), Track C (24/24), Track D (41/41 across 5 real datasets); `0 MiB` post-run VRAM; `runtime.unassign()` verified |
| `colab_cuda__nvidia_l4__31e89451` | NVIDIA L4 (`sm_89`, 22.5 GiB, 48 MiB L2), 12 vCPU AVX-512, 52.96 GiB RAM | `GAFIME-v1.0.0-Qualification/allocations/colab_cuda__nvidia_l4__31e89451` | 505 files / 389,275,807 B | `d2e474961c781c866f4dd6d6d284549d2a7686253ce13305a1ddea6d2b855c8e` | Track A (5/5 fast/cold gates), Track B (43/43 CUDA A/B), Track C (44/44 incl. `8M×64` 2–4 GiB & `64K×512` wide arity-3), Track D (41/41), Track E (Static SASS `v1.0.0`/`v0.4.7`, `nsys` 6/7 traces, `ncu` 7/8 measured hardware Roofline runs + compact `l4_evidence_compact.tar.gz`); `0 MiB` post-run VRAM; `runtime.unassign()` verified |

### Formal Stable Qualification Gates & Deferred Tracks Requiring Separate Handling

> **Maintainer Colab Override Attribution (2026-11-29):** The repository maintainer explicitly authorized excluding disproportionate bare-metal CI matrices (specifically `perf_13 --workload release --order-repetitions 5`) from Colab execution to prioritize architectural characterization and conserve Compute Units, without weakening numerical correctness, precision contracts, backend truthfulness, provenance, or frozen artifact integrity. None of the deferred gates below are marked `PASS`.

1. **Formal Bare-Metal `perf_13` Precision Profiles Gate (`tests/release_measure/perf_13_precision_profiles.py`):**
   - **Status:** `deferred_by_maintainer_override` (NOT marked `PASS`).
   - **Why deferred from Colab:** Enforces `MIN_WARMUPS=10`, `MIN_REPETITIONS=30`, `MIN_PUBLIC_ORDER_REPETITIONS=5`, and `--min-sample-ms 100.0` across 4 surfaces × 3 profiles × 11 workloads × 2 policies (`237,600` samples -> `>=6.6 h` theoretical minimum wall-clock floor on any GPU; verified via clean `pidfd` timeout at 3600s on T4).
   - **Action for Codex / Release CI:** Run on dedicated bare-metal CUDA/Core qualification runners if formal Stable 1%/3% regression sign-off requires full `perf_13` claim flags, OR document maintainer waiver in the formal `v1.0.0` release checklist.
2. **Formal Resident Core Stable Qualification:**
   - Must run on the dedicated `gafime-core-stable` bare-metal runner via the exact-head PR protocol (Colab CPU/Core runs are strictly supplemental).
3. **High-VRAM Datacenter / Blackwell GPU Slots (`A100`, `H100`, `RTX PRO 6000 Blackwell G4`):**
   - **Status:** `not_executed` (Google Colab had zero A100/H100/G4 capacity available during the 2026-11-29 execution window).
   - **Ready to run immediately when capacity returns:** Pre-built notebooks (`gafime_v1_0_0_colab_qualification__g4_blackwell.ipynb`, `gafime_v1_0_0_colab_kernel_profiling__g4_blackwell.ipynb`) are already staged on Drive with calibrated `4.25×` host RAM pre-flight guards, `TMPDIR` profiler fix (`process_safety.py`), and `INCLUDE_PERF13_FULL = False`. Future runs merge seamlessly into existing T4 + L4 data via `orchestrator.py merge-allocations`.
4. **Local Physical Hosts (`local_cpu`, `local_rocm_uma` gfx1150, `local_metal_uma` Apple Silicon):**
   - Execute separately on physical hardware using the shared schemas (`hardware_memory_architecture = "hardware_uma"` vs `"discrete_vram"`) and merge via `orchestrator.py merge-allocations`.
5. **GAFIME DL Method v1 Consumer Track:**
   - Intentionally kept outside core engine qualification; evaluate in a separate consumer compatibility/performance campaign.

## 2. Storage Split (Google Drive vs GitHub)

| Artifact Class | Storage Location | Committed to Git? | Integrity Mechanism |
| --- | --- | :---: | --- |
| Raw `.ncu-rep`, `.nsys-rep`, SQLite timelines, full `ncu`/`nsys` CSVs | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/allocations/<allocation_id>/profiling/` | **No** | `DRIVE_SYNC_RECEIPT.json` SHA-256 + byte length |
| Full raw stdout/stderr logs, per-worker `perf_08`/`cold_lifecycle` raw JSONs, compact `l4_evidence_compact.tar.gz` | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/allocations/<allocation_id>/` | **No** (compact digests in Git) | `DRIVE_SYNC_RECEIPT.json` SHA-256 + `EVIDENCE_MANIFEST.json` |
| Official frozen `official-release-bundle.zip` (`94.5 MB`) | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/bundles/` | **No** | Verified against `bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada` |
| Reproducible framework code, configs, deterministic unexecuted notebooks, unit tests | GitHub: `tests/heterogeneous_characterization/` | **Yes** | Git commit SHA + `build_colab_notebooks.py --check` |
| Compact evidence summaries, methodology, kernel evolution, manifest, handoff contract | GitHub: `docs/evidence/v1.0.0-colab/` | **Yes** | Git commit SHA + `EVIDENCE_MANIFEST.json` + leak audit |

## 3. Independent Verification Procedure for Linux Codex CLI

Upon receiving `qualification/v1.0.0-colab-experiments` and Drive archive access, Linux Codex CLI should verify:

1. **Frozen Object Untouched:**
   ```bash
   git diff 06d82a4082e96f0821abe0e323ea91f4c7ee6744..HEAD -- \
     src/ crates/ python/ tests/release_measure/ .github/ Cargo.toml Cargo.lock pyproject.toml MANIFEST.in
   ```
   Expected output: **empty** (zero diffs to frozen production code, ABI, release harnesses, or packaging).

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
   - Re-verify `DRIVE_SYNC_RECEIPT.json` SHA-256 tree digests (`843d821339276aff...` for T4; `d2e474961c781c86...` for L4).
   - Run `orchestrator.py merge-allocations` across downloaded T4 + L4 directories (confirm `150` records, `0` validation errors).
   - Re-derive medians, IQRs, and 95% bootstrap CIs directly from preserved `raw_samples` in `records/*.json`, `cuda-cold.json`, and `v047_ab/cuda/*/compare_*.json`.
   - Re-derive L4 `sm_89` Roofline points from `logs/prof_ncu__*.stdout.log` via `telemetry.parse_ncu_raw_csv` and `telemetry.compute_roofline_point`, confirming non-tensor FP32 (`30.29 TF`) / FP64 (`0.473 TF`) ceilings were used and profiled timings were never mixed into unprofiled tables.

## 4. Release Governance & PR Integration Gate

- Do **not** merge directly into `release/v1.0.0` until Codex CLI completes independent verification and the maintainer decides whether to include optional future A100/H100/Blackwell G4 runs before cutting the release PR.
- Target PR flow: `qualification/v1.0.0-colab-experiments` -> `release/v1.0.0` (evidence + reusable benchmark infrastructure only), allowing `docs/releases/v1.0.0.md` to link concisely to [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md), and [KERNEL_EVOLUTION.md](KERNEL_EVOLUTION.md).
