"""Deterministic builder and validator for GAFIME v1.0.0 Colab qualification notebooks.

Generates two strictly separated Google Colab notebooks:
1. ``notebooks/gafime_v1_0_0_colab_qualification.ipynb``
   - Dynamic hardware & memory-architecture probe (T4, L4, A100, H100, RTX PRO 6000 Blackwell G4, CPU).
   - Cryptographically verified staging onto ephemeral local VM scratch (``/content/gafime-scratch``).
   - Track A: Mandatory Stable qualification (``installed_wheel_smoke``, ``installed_payload_smoke``,
     ``precision_01_end_to_end_profiles``, ``cold_lifecycle``, ``graph_01``, per-backend ``perf_13``).
   - Track B: Controlled PyPI ``v0.4.7`` vs frozen ``v1.0.0`` A/B (``perf_08_v047_distribution_ab``).
   - Track C: Scaling sweeps (including Blackwell 96 GB multi-GB workloads), residency/LRU/target-update,
     CUDA Graph replay, CPU thread scaling, and independent NumPy FP64 numerical oracle.
   - Final cell: pidfd owned-process verification, SHA-256 readback sync to Google Drive,
     and strict CU-conserving ``google.colab.runtime.unassign()``.

2. ``notebooks/gafime_v1_0_0_colab_kernel_profiling.ipynb``
   - Strictly isolated kernel profiling notebook (NEVER mixed with unprofiled latency runs):
     - Static SASS/cubin kernel inspection (``gpu_static_kernel_report.py`` + ``cuobjdump``).
     - Nsight Systems (``nsys``) transfer, synchronization, CUDA Graph, and UVM trace capture.
     - Nsight Compute (``ncu``) microarchitecture & instruction-accurate FP32/FP64 Roofline capture
       with runtime counter-permission probe (records ``unavailable`` if restricted; never fabricates).
     - Verified Drive archival of ``.ncu-rep`` / ``.nsys-rep`` / parsed receipts + CU-safe ``unassign()``.

Usage:
    python3 -m benchmarks.heterogeneous_characterization.build_colab_notebooks
    python3 -m benchmarks.heterogeneous_characterization.build_colab_notebooks --check
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

from .process_safety import assert_no_forbidden_leaks
from .release_pins import PINNED_CUDA_CUDART_LINUX, RELEASE_V1_0_0


PACKAGE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PACKAGE_DIR / "notebooks"
QUAL_NOTEBOOK_PATH = NOTEBOOKS_DIR / "gafime_v1_0_0_colab_qualification.ipynb"
PROF_NOTEBOOK_PATH = NOTEBOOKS_DIR / "gafime_v1_0_0_colab_kernel_profiling.ipynb"


def _md_cell(source: str, cell_id: str) -> Dict[str, Any]:
    clean = source.strip() + "\n"
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": clean.splitlines(keepends=True),
    }


def _code_cell(source: str, cell_id: str) -> Dict[str, Any]:
    clean = source.strip() + "\n"
    if not clean.startswith("# @title "):
        raise ValueError(f"Code cell {cell_id} must start with '# @title '")
    ast.parse(clean)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": clean.splitlines(keepends=True),
    }


def _qual_cell0_md() -> str:
    return f"""# GAFIME v1.0.0 Stable — Heterogeneous Colab Qualification & Architectural Characterization

> **Operational Safety Rules**
> 1. **NEVER click "Run all"**. Execute cells deliberately one by one after verifying the allocated GPU/CPU, host RAM, driver version, and Compute Unit balance.
> 2. **Ephemeral Scratch Execution**: All timed benchmarks run exclusively under `/content/gafime-scratch`. Google Drive is mounted ONLY for out-of-band bundle staging and post-step SHA-256-verified checkpoint flushing.
> 3. **Zero Fabrication & Strict Separation**: Mandatory Stable qualification (`tests/release_measure/`) is kept strictly separate from v0.4.7 comparison and exploratory scaling/memory characterization. Profiler runs (`ncu` / `nsys`) live exclusively in the separate profiling notebook.
> 4. **CU Conservation**: Always finish with the final teardown cell to verify zero leaked subprocesses, verify Drive SHA-256 readback, and release the runtime via `google.colab.runtime.unassign()`.

### Verified Frozen Release Coordinates
- Repository: `{RELEASE_V1_0_0.repository}`
- Release branch: `{RELEASE_V1_0_0.release_branch}`
- Frozen source SHA: `{RELEASE_V1_0_0.frozen_source_sha}` (tree `{RELEASE_V1_0_0.frozen_source_tree}`)
- Pre-Colab checkpoint SHA: `{RELEASE_V1_0_0.pre_colab_checkpoint_sha}`
- Official build run: `{RELEASE_V1_0_0.official_build_run_id}`
- Frozen bundle artifact: `{RELEASE_V1_0_0.frozen_bundle_artifact_id}` (`SHA-256: {RELEASE_V1_0_0.frozen_bundle_zip_sha256}`)
"""


def _qual_cell1_setup() -> str:
    return f"""# @title 1. Dynamic Hardware Probe, Frozen Bundle Verification & Isolated Venv Staging
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SCRATCH_ROOT = "/content/gafime-scratch"  # @param {{type:"string"}}
DRIVE_ROOT_RELATIVE = "GAFIME-v1.0.0-Qualification"  # @param {{type:"string"}}
QUALIFICATION_BRANCH = "qualification/v1.0.0-colab-experiments"  # @param {{type:"string"}}
MOUNT_GOOGLE_DRIVE = True  # @param {{type:"boolean"}}
INCLUDE_V047_LEGACY = True  # @param {{type:"boolean"}}
RESTORE_EXISTING_CHECKPOINT = True  # @param {{type:"boolean"}}
ESTIMATED_CU_PER_HOUR = 0.0  # @param {{type:"number"}}

FROZEN_SHA = {json.dumps(RELEASE_V1_0_0.frozen_source_sha)}
FROZEN_TREE = {json.dumps(RELEASE_V1_0_0.frozen_source_tree)}
BUNDLE_ZIP_SHA256 = {json.dumps(RELEASE_V1_0_0.frozen_bundle_zip_sha256)}
CUDART_ARCHIVE = {json.dumps(PINNED_CUDA_CUDART_LINUX.filename)}
CUDART_SHA256 = {json.dumps(PINNED_CUDA_CUDART_LINUX.sha256)}
CUDART_URL = {json.dumps(PINNED_CUDA_CUDART_LINUX.url)}

scratch = Path(SCRATCH_ROOT)
scratch.mkdir(parents=True, exist_ok=True)
framework_repo = scratch / "gafime-qualification-repo"
if not framework_repo.is_dir():
    subprocess.run(
        [
            "git",
            "clone",
            "--branch",
            QUALIFICATION_BRANCH,
            "--single-branch",
            f"https://github.com/{RELEASE_V1_0_0.repository}.git",
            str(framework_repo),
        ],
        check=True,
    )

if str(framework_repo) not in sys.path:
    sys.path.insert(0, str(framework_repo))

from benchmarks.heterogeneous_characterization.drive_sync import (
    restore_checkpoint_from_drive,
    sync_directory_tree,
)
from benchmarks.heterogeneous_characterization.hardware import detect_allocation_inventory
from benchmarks.heterogeneous_characterization.process_safety import atomic_write_json
from benchmarks.heterogeneous_characterization.release_pins import (
    verify_file_sha256,
    wheel_pair_for_cpython_tag,
)
from benchmarks.heterogeneous_characterization.staging import (
    StagingLayout,
    plan_staging_commands,
    probe_installed_environment_provenance,
)

INVENTORY = detect_allocation_inventory()
LAYOUT = StagingLayout.from_root(scratch)
LAYOUT.out_dir.mkdir(parents=True, exist_ok=True)
atomic_write_json(LAYOUT.out_dir / "allocation_inventory.json", INVENTORY)

DRIVE_ALLOC_DIR = None
BUNDLE_ZIP_PATH = scratch / "official-release-bundle.zip"
if MOUNT_GOOGLE_DRIVE:
    from google.colab import drive as _colab_drive

    _colab_drive.mount("/content/drive", force_remount=False)
    drive_base = Path("/content/drive/MyDrive") / DRIVE_ROOT_RELATIVE
    DRIVE_ALLOC_DIR = drive_base / "allocations" / INVENTORY["allocation_id"]
    DRIVE_ALLOC_DIR.mkdir(parents=True, exist_ok=True)
    drive_zip = drive_base / "bundles" / "official-release-bundle.zip"
    if drive_zip.is_file() and not BUNDLE_ZIP_PATH.is_file():
        shutil.copy2(drive_zip, BUNDLE_ZIP_PATH)
    if RESTORE_EXISTING_CHECKPOINT:
        restored = restore_checkpoint_from_drive(DRIVE_ALLOC_DIR, LAYOUT.out_dir)
        print("Checkpoint restore status:", json.dumps(restored), flush=True)

if not BUNDLE_ZIP_PATH.is_file():
    raise FileNotFoundError(
        f"Missing frozen release bundle ZIP at {{BUNDLE_ZIP_PATH}}. "
        "Stage official-release-bundle.zip into MyDrive/GAFIME-v1.0.0-Qualification/bundles/ first."
    )

verify_file_sha256(BUNDLE_ZIP_PATH, BUNDLE_ZIP_SHA256)
has_gpu = INVENTORY["primary_gpu"] is not None
py_tag = INVENTORY["python"]["cpython_tag"]
STAGING_PLAN = plan_staging_commands(
    LAYOUT,
    cpython_tag=py_tag,
    bundle_zip_path=BUNDLE_ZIP_PATH,
    include_cuda=has_gpu,
    include_v047_legacy=bool(INCLUDE_V047_LEGACY),
    host_python=sys.executable,
)
atomic_write_json(LAYOUT.out_dir / "staging_plan.json", STAGING_PLAN)

# Execute deterministic staging steps onto ephemeral local scratch.
if not LAYOUT.source_dir.is_dir():
    subprocess.run(STAGING_PLAN[0]["cmd"], check=True)
subprocess.run(STAGING_PLAN[1]["cmd"], check=True)
actual_tree = subprocess.check_output(
    ["git", "-C", str(LAYOUT.source_dir), "rev-parse", "HEAD^{{tree}}"], text=True
).strip()
if actual_tree != FROZEN_TREE:
    raise RuntimeError(f"Frozen source tree mismatch: expected {{FROZEN_TREE}}, got {{actual_tree}}")

LAYOUT.bundle_dir.mkdir(parents=True, exist_ok=True)
subprocess.run(["unzip", "-o", "-q", str(BUNDLE_ZIP_PATH), "-d", str(LAYOUT.bundle_dir)], check=True)
subprocess.run(
    ["sha256sum", "--check", "--strict", "SHA256SUMS"],
    cwd=str(LAYOUT.bundle_dir),
    check=True,
)
subprocess.run(STAGING_PLAN[3]["cmd"], check=True)

if not LAYOUT.v1_python.is_file():
    subprocess.run([sys.executable, "-m", "venv", str(LAYOUT.v1_venv)], check=True)
subprocess.run(
    [str(LAYOUT.v1_python), "-m", "pip", "install", "-q", "polars>=1.3,<2", "numpy", "scikit-learn", "liac-arff"],
    check=True,
)
freeze_txt = subprocess.check_output([str(LAYOUT.v1_python), "-m", "pip", "freeze"], text=True)
(LAYOUT.out_dir / "benchmark-deps.txt").write_text(freeze_txt, encoding="utf-8")

core_pin, cuda_pin = wheel_pair_for_cpython_tag(py_tag, backend="cuda")
core_whl = LAYOUT.bundle_dir / core_pin.filename
cuda_whl = LAYOUT.bundle_dir / cuda_pin.filename
verify_file_sha256(core_whl, core_pin.sha256)
install_whls = [str(core_whl)]
if has_gpu:
    verify_file_sha256(cuda_whl, cuda_pin.sha256)
    install_whls.append(str(cuda_whl))
subprocess.run([str(LAYOUT.v1_python), "-m", "pip", "install", "--no-deps", "--force-reinstall", *install_whls], check=True)
subprocess.run([str(LAYOUT.v1_python), "-m", "pip", "check"], check=True)

# Probe v1 environment provenance & libcudart.so.13 resolution.
V1_PROVENANCE = probe_installed_environment_provenance(
    LAYOUT.v1_python, scratch_root=scratch, variant_label="v1.0.0-frozen"
)
CUDA_PAYLOAD_SO = None
if has_gpu:
    payload_info = V1_PROVENANCE.get("native_libraries", {{}}).get("gafime_cuda_payload", {{}})
    CUDA_PAYLOAD_SO = Path(payload_info["realpath"]) if payload_info.get("realpath") else None
    ldd_info = payload_info.get("ldd_parsed", {{}})
    if not ldd_info.get("libcudart_so_13"):
        LAYOUT.runtime_dir.mkdir(parents=True, exist_ok=True)
        tar_path = LAYOUT.runtime_dir / CUDART_ARCHIVE
        if not tar_path.is_file():
            subprocess.run(["curl", "--fail", "--location", "--output", str(tar_path), CUDART_URL], check=True)
        verify_file_sha256(tar_path, CUDART_SHA256)
        subprocess.run(["tar", "-xJf", str(tar_path), "-C", str(LAYOUT.runtime_dir)], check=True)
        cudart_lib_dir = LAYOUT.runtime_dir / CUDART_ARCHIVE.replace(".tar.xz", "") / "lib"
        os.environ["LD_LIBRARY_PATH"] = f"{{cudart_lib_dir}}:{{os.environ.get('LD_LIBRARY_PATH', '')}}".rstrip(":")
        V1_PROVENANCE = probe_installed_environment_provenance(
            LAYOUT.v1_python, scratch_root=scratch, variant_label="v1.0.0-frozen"
        )

atomic_write_json(LAYOUT.out_dir / "v1_environment_provenance.json", V1_PROVENANCE)

# Optional canonical PyPI v0.4.7 staging (cp312 pinned baseline).
if INCLUDE_V047_LEGACY and py_tag == "cp312":
    from benchmarks.heterogeneous_characterization.release_pins import LEGACY_V047_LINUX_X86_64_WHEELS

    if not LAYOUT.v047_python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(LAYOUT.v047_venv)], check=True)
    LAYOUT.legacy_wheels_dir.mkdir(parents=True, exist_ok=True)
    leg_pkgs = ["gafime==0.4.7", *(["gafime-cuda==0.4.7"] if has_gpu else [])]
    subprocess.run(
        [str(LAYOUT.v047_python), "-m", "pip", "download", "--only-binary=:all:", "--no-deps", "--dest", str(LAYOUT.legacy_wheels_dir), *leg_pkgs],
        check=True,
    )
    leg_core = LEGACY_V047_LINUX_X86_64_WHEELS["cp312"]["core"]
    leg_cuda = LEGACY_V047_LINUX_X86_64_WHEELS["cp312"]["cuda"]
    verify_file_sha256(LAYOUT.legacy_wheels_dir / leg_core.filename, leg_core.sha256)
    leg_install = [str(LAYOUT.legacy_wheels_dir / leg_core.filename)]
    if has_gpu:
        verify_file_sha256(LAYOUT.legacy_wheels_dir / leg_cuda.filename, leg_cuda.sha256)
        leg_install.append(str(LAYOUT.legacy_wheels_dir / leg_cuda.filename))
    subprocess.run([str(LAYOUT.v047_python), "-m", "pip", "install", "-q", "-r", str(LAYOUT.out_dir / "benchmark-deps.txt")], check=True)
    subprocess.run([str(LAYOUT.v047_python), "-m", "pip", "install", "--no-deps", "--force-reinstall", *leg_install], check=True)
    subprocess.run([str(LAYOUT.v047_python), "-m", "pip", "check"], check=True)
    V047_PROVENANCE = probe_installed_environment_provenance(
        LAYOUT.v047_python, scratch_root=scratch, variant_label="v0.4.7-pypi"
    )
    atomic_write_json(LAYOUT.out_dir / "v047_environment_provenance.json", V047_PROVENANCE)

if DRIVE_ALLOC_DIR is not None:
    sync_directory_tree(LAYOUT.out_dir, DRIVE_ALLOC_DIR)

print(
    json.dumps(
        {{
            "allocation_id": INVENTORY["allocation_id"],
            "platform_class": INVENTORY["platform_class"],
            "gpu": (INVENTORY["primary_gpu"] or {{}}).get("name"),
            "vram_mib": (INVENTORY["primary_gpu"] or {{}}).get("memory_total_mib"),
            "cpu_count": INVENTORY["cpu"]["allowed_cpu_count"],
            "ram_gib": INVENTORY["cpu"]["ram_total_gib"],
            "cpython_tag": py_tag,
        }},
        indent=2,
    ),
    flush=True,
)
"""


def _qual_cell2_mandatory_gates() -> str:
    return r"""# @title 2. Track A — Mandatory GAFIME v1.0.0 Stable Qualification Harnesses
INCLUDE_PERF14_INGEST = False  # @param {type:"boolean"}
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from benchmarks.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "benchmarks/heterogeneous_characterization/configs/v1_0_0_campaign.json")
plan_a = build_execution_plan(
    inventory=INVENTORY,
    layout=LAYOUT,
    config=cfg,
    tracks=["mandatory_stable_qualification"],
    cuda_so_path=CUDA_PAYLOAD_SO,
    include_perf14=bool(INCLUDE_PERF14_INGEST),
    repo_root=framework_repo,
)
only = [x.strip() for x in ONLY_EXPERIMENT_IDS.split(",") if x.strip()] or None
force = [x.strip() for x in FORCE_RERUN_IDS.split(",") if x.strip()] or None
TRACK_A_RESULT = execute_plan_resumable(
    plan_a,
    layout=LAYOUT,
    drive_allocation_dir=DRIVE_ALLOC_DIR,
    only_ids=only,
    force_rerun_ids=force,
)
print(json.dumps(TRACK_A_RESULT, indent=2), flush=True)
"""


def _qual_cell3_v047_ab() -> str:
    return r"""# @title 3. Track B — Published v0.4.7 vs Frozen v1.0.0 Controlled A/B Comparison
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from benchmarks.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "benchmarks/heterogeneous_characterization/configs/v1_0_0_campaign.json")
plan_b = build_execution_plan(
    inventory=INVENTORY,
    layout=LAYOUT,
    config=cfg,
    tracks=["v047_legacy_comparison"],
    cuda_so_path=CUDA_PAYLOAD_SO,
    repo_root=framework_repo,
)
only = [x.strip() for x in ONLY_EXPERIMENT_IDS.split(",") if x.strip()] or None
force = [x.strip() for x in FORCE_RERUN_IDS.split(",") if x.strip()] or None
TRACK_B_RESULT = execute_plan_resumable(
    plan_b,
    layout=LAYOUT,
    drive_allocation_dir=DRIVE_ALLOC_DIR,
    only_ids=only,
    force_rerun_ids=force,
)
print(json.dumps(TRACK_B_RESULT, indent=2), flush=True)
"""


def _qual_cell4_scaling_memory_oracle() -> str:
    return r"""# @title 4. Track C — Execution Scaling, Blackwell 96 GB, Memory Lifecycle & Numerical Oracle
SHUFFLE_SEED = 20261129  # @param {type:"integer"}
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from benchmarks.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "benchmarks/heterogeneous_characterization/configs/v1_0_0_campaign.json")
cu_rate = float(ESTIMATED_CU_PER_HOUR) if float(ESTIMATED_CU_PER_HOUR) > 0 else None
plan_c = build_execution_plan(
    inventory=INVENTORY,
    layout=LAYOUT,
    config=cfg,
    tracks=["v1_only_capabilities", "execution_and_scaling", "memory_architecture"],
    cuda_so_path=CUDA_PAYLOAD_SO,
    shuffle_seed=int(SHUFFLE_SEED),
    repo_root=framework_repo,
    cu_per_hour=cu_rate,
)
only = [x.strip() for x in ONLY_EXPERIMENT_IDS.split(",") if x.strip()] or None
force = [x.strip() for x in FORCE_RERUN_IDS.split(",") if x.strip()] or None
TRACK_C_RESULT = execute_plan_resumable(
    plan_c,
    layout=LAYOUT,
    drive_allocation_dir=DRIVE_ALLOC_DIR,
    only_ids=only,
    force_rerun_ids=force,
)
print(json.dumps(TRACK_C_RESULT, indent=2), flush=True)
"""


def _cell_final_sync_and_unassign(title: str) -> str:
    return f"""# @title {title}
UNASSIGN_COLAB_RUNTIME = True  # @param {{type:"boolean"}}

import json
import shutil
import subprocess

from benchmarks.heterogeneous_characterization.drive_sync import sync_directory_tree
from benchmarks.heterogeneous_characterization.orchestrator import verify_evidence_directory

audit = verify_evidence_directory(LAYOUT.out_dir)
print("Evidence audit:", json.dumps(audit, indent=2), flush=True)

if DRIVE_ALLOC_DIR is not None:
    sync_receipt = sync_directory_tree(LAYOUT.out_dir, DRIVE_ALLOC_DIR)
    print(
        f"Drive sync verified: {{sync_receipt['file_count']}} files, "
        f"{{sync_receipt['total_bytes']}} bytes, tree={{sync_receipt['tree_digest_sha256'][:16]}}",
        flush=True,
    )

if shutil.which("nvidia-smi"):
    try:
        vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        print("Post-run GPU memory (MiB used, total):", vram, flush=True)
    except Exception:
        pass

if UNASSIGN_COLAB_RUNTIME:
    try:
        from google.colab import runtime as _colab_runtime

        print("Releasing Colab runtime to conserve Compute Units...", flush=True)
        _colab_runtime.unassign()
    except ImportError:
        print("Non-Colab environment; runtime.unassign() skipped.", flush=True)
"""


def _prof_cell0_md() -> str:
    return f"""# GAFIME v1.0.0 — Isolated Kernel-Level Profiling & Precision-Aware Roofline Campaign

> **Profiler Isolation Contract**
> 1. **NEVER mix profiler-instrumented timings with unprofiled latency/throughput measurements.** All artifacts emitted by this notebook carry `execution_class` in `{{"static_binary_inspection", "profiled_nsys", "profiled_ncu"}}` and `eligible_for_performance_claims = false`.
> 2. **Dynamic Counter Permission Check**: Colab allocations may restrict NVIDIA hardware performance counters (`ERR_NVGPUCTRPERM`). This notebook probes counter access first and records unavailable metrics explicitly as `"unavailable"` — NEVER fabricated.
> 3. **Instruction-Accurate Roofline**: Compute ceilings use non-tensor FP32 vector ALU and non-tensor FP64 ALU ceilings matching GAFIME's actual CUDA instructions (NEVER Tensor Core peaks).
> 4. **NEVER click "Run all"**, and always run the final teardown cell to sync `.ncu-rep` / `.nsys-rep` captures to Google Drive and call `runtime.unassign()`.
"""


def _prof_cell2_static_sass() -> str:
    return r"""# @title 2. Static SASS / Cubin Kernel Inspection (v1.0.0 & v0.4.7 — Zero Counter Permissions Needed)
import json
import shutil
import subprocess

from benchmarks.heterogeneous_characterization.process_safety import atomic_write_json

if "LAYOUT" not in globals() or not CUDA_PAYLOAD_SO:
    raise RuntimeError("Run Cell 1 on a CUDA allocation first.")

prof_dir = LAYOUT.out_dir / "profiling"
prof_dir.mkdir(parents=True, exist_ok=True)
static_script = LAYOUT.source_dir / "tests/release_measure/gpu_static_kernel_report.py"

v1_static = subprocess.run(
    [
        str(LAYOUT.v1_python),
        str(static_script),
        "--cuda-lib",
        str(CUDA_PAYLOAD_SO),
        "--require-template-matrix",
        "--require-precision-profiles",
        "--require-topk-split",
        "--require-no-spills",
    ],
    capture_output=True,
    text=True,
)
(prof_dir / "v1_static_kernel_report.stdout.txt").write_text(v1_static.stdout, encoding="utf-8")
(prof_dir / "v1_static_kernel_report.stderr.txt").write_text(v1_static.stderr, encoding="utf-8")

cuobjdump_census = {}
if shutil.which("cuobjdump"):
    targets = [("v1.0.0", CUDA_PAYLOAD_SO)]
    v047_prov = globals().get("V047_PROVENANCE") or {}
    v047_payload = (v047_prov.get("native_libraries") or {}).get("gafime_cuda_payload") or {}
    if v047_payload.get("realpath"):
        targets.append(("v0.4.7", Path(v047_payload["realpath"])))
    for label, so_path in targets:
        res = subprocess.run(["cuobjdump", "--list-elf", str(so_path)], capture_output=True, text=True)
        cuobjdump_census[label] = {
            "returncode": res.returncode,
            "elf_count": len([ln for ln in res.stdout.splitlines() if ln.strip()]),
            "stdout_head": res.stdout.splitlines()[:40],
        }
atomic_write_json(
    prof_dir / "static_inspection_summary.json",
    {"v1_static_returncode": v1_static.returncode, "cuobjdump_census": cuobjdump_census},
)
print(json.dumps({"v1_static_returncode": v1_static.returncode, "cuobjdump": bool(cuobjdump_census)}, indent=2), flush=True)
"""


def _prof_cell3_nsys_trace() -> str:
    return r"""# @title 3. Nsight Systems (nsys) — Transfers, Synchronization, CUDA Graph & UVM Trace
import json
import shutil
import subprocess

from benchmarks.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)
from benchmarks.heterogeneous_characterization.telemetry import parse_nsys_stats_csv_sections

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 first.")

if not shutil.which("nsys"):
    print(json.dumps({"status": "unavailable", "reason": "nsys_binary_not_installed"}), flush=True)
else:
    cfg = load_campaign_config(framework_repo / "benchmarks/heterogeneous_characterization/configs/v1_0_0_campaign.json")
    plan_prof = build_execution_plan(
        inventory=INVENTORY,
        layout=LAYOUT,
        config=cfg,
        tracks=["kernel_characterization"],
        cuda_so_path=CUDA_PAYLOAD_SO,
        repo_root=framework_repo,
    )
    nsys_ids = [
        s["experiment_id"]
        for s in plan_prof["steps"]
        if s["execution_class"] == "profiled_nsys" or s["experiment_id"] == "prof_prepare__ab_friedman"
    ]
    NSYS_RESULT = execute_plan_resumable(
        plan_prof,
        layout=LAYOUT,
        drive_allocation_dir=DRIVE_ALLOC_DIR,
        only_ids=nsys_ids,
    )
    print(json.dumps(NSYS_RESULT, indent=2), flush=True)
"""


def _prof_cell4_ncu_roofline() -> str:
    return r"""# @title 4. Nsight Compute (ncu) — Microarchitecture Counters & Instruction-Accurate Roofline
import json
import shutil

from benchmarks.heterogeneous_characterization.hardware import match_gpu_roofline_reference
from benchmarks.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)
from benchmarks.heterogeneous_characterization.process_safety import atomic_write_json
from benchmarks.heterogeneous_characterization.telemetry import (
    compute_roofline_point,
    parse_ncu_raw_csv,
)

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 first.")

if not shutil.which("ncu"):
    print(json.dumps({"status": "unavailable", "reason": "ncu_binary_not_installed"}), flush=True)
else:
    cfg = load_campaign_config(framework_repo / "benchmarks/heterogeneous_characterization/configs/v1_0_0_campaign.json")
    plan_prof = build_execution_plan(
        inventory=INVENTORY,
        layout=LAYOUT,
        config=cfg,
        tracks=["kernel_characterization"],
        cuda_so_path=CUDA_PAYLOAD_SO,
        repo_root=framework_repo,
    )
    ncu_run_ids = [
        s["experiment_id"]
        for s in plan_prof["steps"]
        if s["execution_class"] == "profiled_ncu" or s["experiment_id"] == "prof_prepare__ab_friedman"
    ]
    ncu_ids = [s["experiment_id"] for s in plan_prof["steps"] if s["execution_class"] == "profiled_ncu"]
    NCU_RESULT = execute_plan_resumable(
        plan_prof,
        layout=LAYOUT,
        drive_allocation_dir=DRIVE_ALLOC_DIR,
        only_ids=ncu_run_ids,
    )

    gpu = INVENTORY.get("primary_gpu") or {}
    ref = match_gpu_roofline_reference(
        str(gpu.get("name") or ""),
        vram_mib=gpu.get("memory_total_mib"),
        compute_cap=gpu.get("compute_cap"),
    )
    roofline_bundle = {"status": "collected", "gpu_profile": ref.profile_key if ref else None, "runs": {}}
    for exp_id in ncu_ids:
        log_path = LAYOUT.out_dir / "logs" / f"{exp_id}.stdout.log"
        if not log_path.is_file():
            continue
        parsed = parse_ncu_raw_csv(log_path.read_text(encoding="utf-8", errors="replace"))
        prec = exp_id.rsplit("__", 1)[-1]
        points = []
        if ref is not None and parsed.get("status") == "measured":
            for ksum in parsed.get("kernels", []):
                if ksum.get("launches"):
                    points.append(
                        compute_roofline_point(
                            kernel_entry=ksum["launches"][0],
                            gpu_ref=ref,
                            precision_profile=prec,
                        )
                    )
        roofline_bundle["runs"][exp_id] = {"ncu": parsed, "roofline_points": points}
    atomic_write_json(LAYOUT.out_dir / "profiling" / "ncu_roofline_summary.json", roofline_bundle)
    print(json.dumps({"ncu_result": NCU_RESULT, "roofline_runs": list(roofline_bundle["runs"])}, indent=2), flush=True)
"""


def build_qualification_notebook_dict() -> Dict[str, Any]:
    cells = [
        _md_cell(_qual_cell0_md(), "gafime-v100-qual-00"),
        _code_cell(_qual_cell1_setup(), "gafime-v100-qual-01"),
        _code_cell(_qual_cell2_mandatory_gates(), "gafime-v100-qual-02"),
        _code_cell(_qual_cell3_v047_ab(), "gafime-v100-qual-03"),
        _code_cell(_qual_cell4_scaling_memory_oracle(), "gafime-v100-qual-04"),
        _code_cell(
            _cell_final_sync_and_unassign(
                "5. Final Evidence Audit, SHA-256 Verified Drive Sync & CU-Safe Runtime Unassign"
            ),
            "gafime-v100-qual-05",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {
                "name": QUAL_NOTEBOOK_PATH.name,
                "provenance": [],
                "toc_visible": True,
            },
            "gafime_characterization": {
                "schema": "gafime.colab-notebook.v1",
                "role": "qualification_and_benchmark",
                "release_version": RELEASE_V1_0_0.release_version,
                "frozen_source_sha": RELEASE_V1_0_0.frozen_source_sha,
                "cell_count": len(cells),
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_profiling_notebook_dict() -> Dict[str, Any]:
    cells = [
        _md_cell(_prof_cell0_md(), "gafime-v100-prof-00"),
        _code_cell(_qual_cell1_setup(), "gafime-v100-prof-01"),
        _code_cell(_prof_cell2_static_sass(), "gafime-v100-prof-02"),
        _code_cell(_prof_cell3_nsys_trace(), "gafime-v100-prof-03"),
        _code_cell(_prof_cell4_ncu_roofline(), "gafime-v100-prof-04"),
        _code_cell(
            _cell_final_sync_and_unassign(
                "5. Archive Profiler Captures to Drive (SHA-256 Verified) & CU-Safe Runtime Unassign"
            ),
            "gafime-v100-prof-05",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {
                "name": PROF_NOTEBOOK_PATH.name,
                "provenance": [],
                "toc_visible": True,
            },
            "gafime_characterization": {
                "schema": "gafime.colab-notebook.v1",
                "role": "isolated_kernel_profiling",
                "release_version": RELEASE_V1_0_0.release_version,
                "frozen_source_sha": RELEASE_V1_0_0.frozen_source_sha,
                "cell_count": len(cells),
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate_notebook_dict(nb: Dict[str, Any], *, expected_name: str) -> None:
    """Strictly validate structure, syntax, compilation, CU teardown, and zero leaks."""
    if nb.get("nbformat") != 4:
        raise ValueError(f"{expected_name}: expected nbformat=4")
    cells = nb.get("cells") or []
    if len(cells) != 6:
        raise ValueError(f"{expected_name}: expected exactly 6 cells, got {len(cells)}")

    has_unassign = False
    for idx, cell in enumerate(cells):
        if idx == 0:
            if cell.get("cell_type") != "markdown":
                raise ValueError(f"{expected_name}: cell 0 must be markdown")
            continue
        if cell.get("cell_type") != "code":
            raise ValueError(f"{expected_name}: cell {idx} must be code")
        if cell.get("metadata") != {"cellView": "form"}:
            raise ValueError(f"{expected_name}: cell {idx} must use cellView='form'")
        if cell.get("outputs") != [] or cell.get("execution_count") is not None:
            raise ValueError(f"{expected_name}: cell {idx} must have empty outputs and execution_count=None")
        src = "".join(cell["source"])
        if not src.startswith("# @title "):
            raise ValueError(f"{expected_name}: cell {idx} must start with '# @title '")
        ast.parse(src)
        compile(src, f"{expected_name}#cell{idx}", "exec")
        if "_colab_runtime.unassign()" in src:
            has_unassign = True

    if not has_unassign:
        raise ValueError(f"{expected_name}: missing CU-conserving runtime.unassign() teardown cell")

    serialized = json.dumps(nb, ensure_ascii=False)
    assert_no_forbidden_leaks(serialized, context=expected_name)


def render_notebook_bytes(nb: Dict[str, Any]) -> bytes:
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def build_all_notebooks(*, check_only: bool = False) -> List[Tuple[Path, str]]:
    targets = [
        (QUAL_NOTEBOOK_PATH, build_qualification_notebook_dict()),
        (PROF_NOTEBOOK_PATH, build_profiling_notebook_dict()),
    ]
    results: List[Tuple[Path, str]] = []
    for path, nb in targets:
        validate_notebook_dict(nb, expected_name=path.name)
        payload = render_notebook_bytes(nb)
        digest = hashlib.sha256(payload).hexdigest()
        if check_only:
            if not path.is_file() or path.read_bytes() != payload:
                raise RuntimeError(f"Notebook out of date: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        results.append((path, digest))
    return results


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated notebooks match disk byte-for-byte without writing.",
    )
    args = parser.parse_args(argv)
    results = build_all_notebooks(check_only=args.check)
    for path, digest in results:
        status = "OK" if args.check else "WROTE"
        print(f"{status}: {path.name} (sha256={digest[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
