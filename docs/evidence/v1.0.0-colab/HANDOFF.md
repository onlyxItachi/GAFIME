# Evidence Handoff Contract — Windows Antigravity -> Linux Codex CLI

This document defines the exact handoff boundary between:
- **Producer Environment (Windows / WSL2 Antigravity):** Prepares and executes the Colab heterogeneous benchmark campaign, archives heavy raw captures to Google Drive, and commits compact receipts, manifests, and markdown reports to branch `qualification/v1.0.0-colab-experiments`.
- **Consumer / Reviewer Environment (Linux Codex CLI):** Independently verifies raw receipts, recomputes summary statistics and Roofline ratios from preserved raw samples, merges local physical CPU / AMD Radeon UMA (ROCm) / Apple Metal evidence, and coordinates final integration into `release/v1.0.0` and release notes.

## 1. Storage Split (Google Drive vs GitHub)

| Artifact Class | Storage Location | Committed to Git? | Integrity Mechanism |
| --- | --- | :---: | --- |
| Raw `.ncu-rep`, `.nsys-rep`, SQLite timelines, full `ncu`/`nsys` CSVs | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/allocations/<allocation_id>/profiling/` | **No** | `DRIVE_SYNC_RECEIPT.json` SHA-256 + byte length |
| Full raw stdout/stderr logs, per-worker `perf_08`/`perf_13`/`cold_lifecycle` raw JSONs, executed `.ipynb` snapshots | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/allocations/<allocation_id>/` | **No** (compact digests in Git) | `DRIVE_SYNC_RECEIPT.json` SHA-256 + `EVIDENCE_MANIFEST.json` |
| Official frozen `official-release-bundle.zip` (`94.5 MB`) | Google Drive: `MyDrive/GAFIME-v1.0.0-Qualification/bundles/` | **No** | Verified against `bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada` |
| Reproducible framework code, configs, deterministic unexecuted notebooks, unit tests | GitHub: `benchmarks/heterogeneous_characterization/` | **Yes** | Git commit SHA + `build_colab_notebooks.py --check` |
| Compact evidence summaries, methodology, kernel evolution, manifest, handoff contract | GitHub: `docs/evidence/v1.0.0-colab/` | **Yes** | Git commit SHA + `EVIDENCE_MANIFEST.json` + leak audit |

## 2. Independent Verification Procedure for Linux Codex CLI

Upon receiving the completed `qualification/v1.0.0-colab-experiments` branch (and Drive archive access), Linux Codex CLI should verify:

1. **Frozen Object Untouched:**
   ```bash
   git diff 06d82a4082e96f0821abe0e323ea91f4c7ee6744..HEAD -- \
     src/ crates/ python/ tests/ .github/ Cargo.toml Cargo.lock pyproject.toml MANIFEST.in
   ```
   Expected output: **empty** (zero diffs to production code, ABI, release harnesses, or packaging).

2. **Notebook & Framework Integrity:**
   ```bash
   python3 -m benchmarks.heterogeneous_characterization.build_colab_notebooks --check
   python3 -m benchmarks.heterogeneous_characterization.orchestrator dry-run
   python3 -m pytest -q benchmarks/heterogeneous_characterization/tests
   ```

3. **Evidence Schema & Secret-Leak Gate:**
   ```bash
   python3 -m benchmarks.heterogeneous_characterization.orchestrator verify-evidence \
     --evidence-dir docs/evidence/v1.0.0-colab \
     --manifest docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json
   ```
   Confirm zero `leak_violations` (no tokens, cookies, Colab proxy URLs, signed private URLs, personal emails, or workstation paths) and zero `schema_violations`.

4. **Independent Metric Recomputation (After Execution):**
   - Re-verify `DRIVE_SYNC_RECEIPT.json` SHA-256s against downloaded Drive files.
   - Re-derive medians, IQRs, 95% bootstrap CIs, and 1% / 3% regression verdicts directly from preserved `raw_samples` in each `records/*.json` and `perf_13` / `cold_lifecycle` / `perf_08` JSON.
   - Re-derive Roofline points from raw `ncu` CSV FLOP and DRAM byte counters using `telemetry.compute_roofline_point`, confirming non-tensor FP32/FP64 ceilings were used.
   - Confirm `perf_13` reports `valid_for_e2e_performance_claims` and inspect `claim_failures`.
   - Confirm profiled records (`profiled_ncu`, `profiled_nsys`) were never pooled into unprofiled timing tables.

5. **Cross-Platform Evidence Merge:**
   Combine Colab GPU/CPU bundles with separately executed local physical CPU, AMD Radeon UMA (`gfx1150` ROCm), and Apple Silicon Metal UMA bundles using `orchestrator.py merge-allocations`, preserving distinct `hardware_memory_architecture` (`discrete_vram` vs `hardware_uma` vs `host_system_ram`) and never substituting Colab CPU numbers for the dedicated `gafime-core-stable` runner gate.

## 3. Release Governance & PR Integration Gate

- **Current state:** Preparation checkpoint ONLY. Do **not** open or merge a PR into `release/v1.0.0` until campaign execution and Codex verification complete.
- **Target PR flow (post-execution):** `qualification/v1.0.0-colab-experiments` -> `release/v1.0.0` (evidence + reusable benchmark infrastructure only), allowing `docs/releases/v1.0.0.md` to link concisely to `docs/evidence/v1.0.0-colab/BENCHMARK_RESULTS.md`, `BENCHMARK_METHODOLOGY.md`, and `KERNEL_EVOLUTION.md` while keeping the release notes concise and readable.
