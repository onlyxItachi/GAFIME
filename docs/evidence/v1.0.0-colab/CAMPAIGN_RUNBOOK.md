# GAFIME v1.0.0 — Heterogeneous Colab Campaign Operational Runbook

This runbook defines the exact, phased launch and recovery procedure for executing the GAFIME v1.0.0 heterogeneous hardware benchmark and kernel characterization campaign once preparation is approved.

## Prerequisites & Remaining Runtime Assumptions

1. **Frozen Bundle Availability:** Official GitHub Actions artifact `15136914727` (`release-bundle`, `94,514,300` bytes) expires `2026-12-26T16:46:10Z`. Download and verify it once on the authenticated workstation and upload it to Google Drive (`MyDrive/GAFIME-v1.0.0-Qualification/bundles/official-release-bundle.zip`) before expiration so the exact bytes survive permanently.
2. **Colab Tier & Quota Reality:**
   - **T4** / **L4** / **Colab CPU** are broadly accessible on standard paid tiers and serve as fast, low-CU first-wave validation targets.
   - **A100**, **H100**, and **RTX PRO 6000 Blackwell (G4)** availability depends on live Colab capacity and account tier (Pro/Pro+/Ultra). If H100 or A100 capacity is temporarily unavailable on the first pass, proceed with available tiers (e.g., T4, L4, Blackwell G4, CPU) without blocking the campaign; the mergeable schema incorporates later allocations seamlessly.
3. **CPython 3.14 & Runtime Presets on Colab:**
   - Both frozen `v1.0.0` wheels AND canonical PyPI `v0.4.7` Linux x86_64 wheels are cryptographically pinned across **all 5 CPython versions (`cp310`, `cp311`, `cp312`, `cp313`, `cp314`)**.
   - Cell 1 defaults to **`TARGET_PYTHON_VERSION = "3.14"`**: if the Colab VM already runs Python 3.14, it uses it natively; otherwise Cell 1 automatically provisions standalone CPython 3.14 via `uv venv --seed --python 3.14` inside ephemeral scratch so both `v1-venv` and `v047-venv` execute on exact Python 3.14.
   - To generate hardware-pinned `.ipynb` copies carrying Colab JSON `metadata` (`accelerator: "GPU"`, `colab.gpuType: "G4" | "H100" | "A100" | "L4" | "T4"`, `colab.machine_shape: "hm"`, `language_info.version: "3.14"`) AND Cell 1's strict **`REQUIRE_GPU_PATTERN` + `UNASSIGN_ON_WRONG_GPU`** no-silent-fallback guard:
     ```bash
     python3 -m tests.heterogeneous_characterization.build_colab_notebooks \
       --emit-preset h100 --output-dir /tmp/gafime-staged-notebooks
     ```
   - **Important Colab capacity note:** Google Colab's `.ipynb` metadata specifies the requested GPU tier, while live server-side availability remains controlled by Google Colab. Pairing `--emit-preset <tier>` with `REQUIRE_GPU_PATTERN` and `UNASSIGN_ON_WRONG_GPU = True` guarantees zero silent fallback: if Colab assigns a T4 or CPU instead of H100/G4, Cell 1 halts immediately with `GPU_MISMATCH_NO_FALLBACK` and unassigns the runtime before spending Compute Units.
4. **CUDA 13.3 Runtime (`libcudart.so.13`):**
   - Frozen `gafime_cuda` wheels link against `libcudart.so.13`. Cell 1 inspects `ldd` automatically; if the Colab image lacks system `libcudart.so.13`, Cell 1 downloads and SHA-256-verifies NVIDIA's pinned `cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz` (`1e59c488...`) in ephemeral scratch and scopes `LD_LIBRARY_PATH` strictly to that session.
   - Driver branch compatibility (NVIDIA 610+ GA or conditional 580+ minor-version compatibility) is established physically by running `installed_payload_smoke.py --execute-profiles`. A driver failure marks that allocation unsuitable rather than weakening gates.
5. **Hardware Performance Counters (`ncu` / `ERR_NVGPUCTRPERM`):**
   - Colab VMs may restrict non-admin access to NVIDIA performance counters (`RmProfilingAdminOnly=1`). Static SASS inspection (`gpu_static_kernel_report.py` + `cuobjdump`) and `nsys` API/memcpy traces work independently; if `ncu` hits `ERR_NVGPUCTRPERM`, the orchestrator records `status="unsupported"` and unavailable Roofline counters without fabricating metrics.
6. **Colab MCP Bridge:**
   - Use `tests/heterogeneous_characterization/colab_mcp_entry.py` with the Windows `colab-mcp` Python environment. Always pass `< /dev/null` when invoking `.exe` from WSL2 so interop does not hang on open stdin.

## Phase 0 — Workstation Pre-Flight & Drive Staging (Zero CU Spent)

1. Run offline self-checks from the repository root on `qualification/v1.0.0-colab-experiments`:
   ```bash
   python3 -m tests.heterogeneous_characterization.orchestrator dry-run
   python3 -m tests.heterogeneous_characterization.build_colab_notebooks --check
   python3 tests/heterogeneous_characterization/colab_mcp_entry.py --self-test
   python3 -m pytest -q tests/heterogeneous_characterization/tests
   ```
2. Download and verify the official frozen bundle ZIP once on the authenticated workstation (never put GitHub tokens into Colab notebooks):
   ```bash
   gh api repos/onlyxItachi/GAFIME/actions/artifacts/15136914727/zip > official-release-bundle.zip
   printf '%s  %s\n' \
     bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada \
     official-release-bundle.zip | sha256sum --check --strict
   ```
3. Stage the Drive hierarchy (`MyDrive/GAFIME-v1.0.0-Qualification/{bundles,notebooks,allocations,handoff}`), upload `official-release-bundle.zip` to `bundles/`, and upload both generated `.ipynb` files to `notebooks/` with MIME type `application/vnd.google.colaboratory` (exact `gdrive` commands are emitted by `drive_sync.build_workstation_gdrive_stage_commands()`).

## Phase 1 — Connecting to Colab Safely

1. Open the staged Drive notebook via `colab_mcp_entry.py --notebook-path /drive/<NOTEBOOK_FILE_ID> --ui-timeout 15`.
2. Complete the MCP handshake and approve the normal Chrome/Colab browser prompt.
3. If `open_colab_browser_connection` times out before approval finishes, **do not spawn a second `colab_mcp_entry.py` process**; re-query `tools/list` on the same session (`asyncio.shield` preserves initialization).
4. Verify dynamic notebook tools appear in `tools/list`.
5. **NEVER click "Run all"**. Execute cells one by one.

## Phase 2 — Per-Allocation Benchmark Execution (`gafime_v1_0_0_colab_qualification.ipynb`)

Recommended order of allocations (low-CU validation first -> flagship Blackwell G4 -> datacenter HBM GPUs):

1. **Wave 1 (Fast Pipeline Validation):** `colab_t4` or `colab_l4` + `colab_cpu`
2. **Wave 2 (Flagship 96 GB Blackwell Qualification):** `colab_blackwell_g4` (RTX PRO 6000 Blackwell, `sm_120`, 96 GB GDDR7)
3. **Wave 3 (Datacenter HBM & 1:2 FP64 Comparison):** `colab_a100` (40/80 GB) and `colab_h100` (80 GB)

Inside each allocation:
1. Run **Cell 1** (Strict `REQUIRE_GPU_PATTERN` no-fallback guard, Python 3.14 provisioning, dynamic hardware probe, bundle SHA-256 check, isolated `v1-venv` & `v047-venv`, `libcudart.so.13` check, optional checkpoint restore). Confirm the actual assigned GPU, VRAM, host RAM, driver, and benchmark CPython tag.
2. Run **Cell 2** (Track A — Mandatory Stable qualification: `installed_wheel_smoke`, `installed_payload_smoke --execute-profiles`, `precision_01`, `cold_lifecycle`, `graph_01`, per-backend `perf_13`). Confirm `valid_for_e2e_performance_claims` and zero `claim_failures`.
3. Run **Cell 3** (Track B — Controlled `v0.4.7` vs `v1.0.0` rotated 3-worker A/B on Friedman + OpenML `cpu_act` + `house_16h`).
4. Run **Cell 4** (Track C — Execution scaling, Blackwell 96 GB multi-GB workloads, residency/LRU/target-update lifecycle, CUDA Graph replay, CPU thread scaling, independent NumPy FP64 oracle).
5. Run **Cell 5** (Track D — Real-world tabular datasets from `sklearn` & OpenML: fresh-process `sklearn` `PolynomialFeatures`+`r_regression` CPU speed/RSS baseline, `GafimeSelector` boundary audit, and leakage-safe 5-fold CV discovery validation).
6. Run **Cell 6** (Leak audit, SHA-256-verified Drive sync, GPU idle VRAM check, and `google.colab.runtime.unassign()`).

## Phase 3 — Resuming an Interrupted Session

If a Colab allocation disconnects or hits a wall-clock limit mid-campaign:
1. Allocate a replacement VM of the **same** hardware model (note: if the new VM has different host CPU/RAM/driver, it generates a distinct `allocation_id` unless resuming into the exact same hardware fingerprint; keep heterogeneous hosts distinct).
2. Run **Cell 1** with `RESTORE_EXISTING_CHECKPOINT = True`.
3. Re-run the interrupted track cell (**Cell 2**, **3**, or **4**). Already-`passed` experiment IDs are skipped automatically; to re-run specific IDs only, set `ONLY_EXPERIMENT_IDS` or `FORCE_RERUN_IDS`.

## Phase 4 — Isolated Kernel Profiling (`gafime_v1_0_0_colab_kernel_profiling.ipynb`)

Run strictly in a **separate** session (never mixed with unprofiled latency timings):
1. Run **Cell 1** (setup & profiler probe).
2. Run **Cell 2** (static SASS/cubin inspection via `gpu_static_kernel_report.py` + `cuobjdump` on both `v1.0.0` and `v0.4.7`).
3. Run **Cell 3** (`nsys` timeline, H2D/D2H transfers, CUDA API syncs, CUDA Graph launch events, UVM checks).
4. Run **Cell 4** (`ncu` microarchitecture counters & instruction-accurate FP32/FP64 Roofline computation; cleanly records `unavailable` if `ERR_NVGPUCTRPERM`).
5. Run **Cell 5** (SHA-256-verified archival of `.ncu-rep`, `.nsys-rep`, CSVs, and compact JSON to Drive + `runtime.unassign()`).

## Phase 5 — Multi-Platform Merge & Evidence Verification

After Colab allocations (and later separate local CPU, AMD Radeon UMA/ROCm, and Apple Silicon Metal runs) finish:
```bash
python3 -m tests.heterogeneous_characterization.orchestrator merge-allocations \
  --inputs allocations/colab_* allocations/local_* \
  --output docs/evidence/v1.0.0-colab/merged_summary.json

python3 -m tests.heterogeneous_characterization.orchestrator verify-evidence \
  --evidence-dir docs/evidence/v1.0.0-colab \
  --manifest docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json
```

## Phase 6 — Strict CU Conservation Checklist

- Keep Colab runtimes **CLOSED** (`unassign()` + disconnect) whenever not actively running approved cells.
- Stop all owned subprocesses via `process_safety.stop_owned_descendants` (`pidfd`, never blind `pkill`) and verify GPU memory returns to idle baseline before calling `runtime.unassign()`.
- Never retain proxy tokens, browser cookies, or personal emails in notebook outputs or logs.
