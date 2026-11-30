"""Deterministic builder and validator for GAFIME v1.0.0 Colab qualification notebooks.

Generates two strictly separated Google Colab notebooks:
1. ``notebooks/gafime_v1_0_0_colab_qualification.ipynb`` (8 cells)
   - Cell 0: Safety banner & verified frozen v1.0.0 release coordinates.
   - Cell 1: Dynamic hardware & memory-architecture probe, strict no-silent-fallback
     GPU guard, Python 3.14 (or configurable 3.10..3.14 via native/uv) venv staging,
     and cryptographically verified frozen v1.0.0 + canonical PyPI v0.4.7 setup.
   - Cell 2 (Track A): Mandatory Stable qualification (``installed_wheel_smoke``,
     ``installed_payload_smoke``, ``precision_01_end_to_end_profiles``,
     ``cold_lifecycle``, ``graph_01``, per-backend ``perf_13``).
   - Cell 3 (Track B): Controlled PyPI ``v0.4.7`` vs frozen ``v1.0.0`` A/B
     (``perf_08_v047_distribution_ab`` across ``cp310``..``cp314``).
   - Cell 4 (Track C): Scaling sweeps (including Blackwell 96 GB multi-GB workloads),
     residency/LRU/target-update, CUDA Graph replay, CPU thread scaling, and
     independent NumPy FP64 numerical oracle.
   - Cell 5 (Track D): Real-world tabular datasets (``sklearn`` + OpenML), fresh-process
     manual ``scikit-learn`` CPU speed/RSS baselines, ``GafimeSelector`` boundary
     characterization, and leakage-safe 5-fold CV discovery validation.
   - Cell 6 (Track E): Native generated feature families across all GPUs/CPUs —
     ``decision_path`` (GBDT-style Rust conjunction discovery + GPU scoring +
     ``HistGradientBoostingRegressor`` baseline & holdout lift) and ``time_series``
     (Lag/Delta/Velocity/Acceleration/Rolling expansion + GPU scoring + manual
     NumPy CPU baseline), with 2M-row heavy tiers gated for A100/H100/G4.
   - Cell 7: Evidence audit, SHA-256 readback sync to Google Drive, and CU-conserving
     ``google.colab.runtime.unassign()``.

2. ``notebooks/gafime_v1_0_0_colab_kernel_profiling.ipynb`` (6 cells)
   - Strictly isolated kernel profiling notebook (NEVER mixed with unprofiled timing):
     - Static SASS/cubin kernel inspection (``gpu_static_kernel_report.py`` + ``cuobjdump``).
     - Nsight Systems (``nsys``) transfer, synchronization, CUDA Graph, and UVM traces.
     - Nsight Compute (``ncu``) microarchitecture & instruction-accurate FP32/FP64 Roofline
       with runtime counter-permission probe (records ``unavailable`` if restricted).
     - Verified Drive archival of ``.ncu-rep`` / ``.nsys-rep`` / parsed receipts + CU-safe ``unassign()``.

Also supports emitting hardware-pinned Colab notebook JSON metadata presets
(``G4``, ``H100``, ``A100``, ``L4``, ``T4``, ``CPU``) with ``machine_shape="hm"``
and ``language_info.version="3.14"`` via ``--emit-preset``.

Usage:
    python3 -m tests.heterogeneous_characterization.build_colab_notebooks
    python3 -m tests.heterogeneous_characterization.build_colab_notebooks --check
    python3 -m tests.heterogeneous_characterization.build_colab_notebooks --emit-preset h100 --output-dir /tmp/staged
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Tuple

from .process_safety import assert_no_forbidden_leaks
from .release_pins import (
    DEFAULT_TARGET_PYTHON_VERSION,
    PINNED_CUDA_CUDART_LINUX,
    RELEASE_V1_0_0,
)


PACKAGE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PACKAGE_DIR / "notebooks"
QUAL_NOTEBOOK_PATH = NOTEBOOKS_DIR / "gafime_v1_0_0_colab_qualification.ipynb"
PROF_NOTEBOOK_PATH = NOTEBOOKS_DIR / "gafime_v1_0_0_colab_kernel_profiling.ipynb"

# Canonical Google Colab .ipynb metadata runtime presets.
# Note: Google Colab reads top-level metadata["accelerator"] and metadata["colab"]["gpuType"]
# + metadata["colab"]["machine_shape"] ("hm" for High-RAM) when opening a notebook.
# Server-side capacity availability is still controlled by Colab; pairing a preset with
# Cell 1's REQUIRE_GPU_PATTERN + UNASSIGN_ON_WRONG_GPU prevents silent fallback to a smaller GPU.
COLAB_RUNTIME_PRESETS: Mapping[str, Mapping[str, Any]] = {
    "g4_blackwell": {
        "accelerator": "GPU",
        "gpuType": "G4",
        "machine_shape": "hm",
        "expected_gpu_pattern": "RTX PRO 6000|Blackwell",
        "notes": "NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, sm_120, Colab G4 High-RAM).",
    },
    "h100": {
        "accelerator": "GPU",
        "gpuType": "H100",
        "machine_shape": "hm",
        "expected_gpu_pattern": "H100",
        "notes": "NVIDIA H100 80 GB HBM3 (sm_90, High-RAM).",
    },
    "a100": {
        "accelerator": "GPU",
        "gpuType": "A100",
        "machine_shape": "hm",
        "expected_gpu_pattern": "A100",
        "notes": "NVIDIA A100 40/80 GB HBM2e (sm_80, High-RAM).",
    },
    "l4": {
        "accelerator": "GPU",
        "gpuType": "L4",
        "machine_shape": "hm",
        "expected_gpu_pattern": "L4",
        "notes": "NVIDIA L4 24 GB GDDR6 (sm_89, High-RAM).",
    },
    "t4": {
        "accelerator": "GPU",
        "gpuType": "T4",
        "machine_shape": "standard",
        "expected_gpu_pattern": "T4",
        "notes": "NVIDIA Tesla T4 16 GB GDDR6 (sm_75).",
    },
    "cpu_hm": {
        "accelerator": None,
        "gpuType": None,
        "machine_shape": "hm",
        "expected_gpu_pattern": "CPU_ONLY",
        "notes": "Google Colab CPU-only High-RAM allocation for Core SIMD/Rayon benchmarking.",
    },
}


def apply_colab_runtime_preset(
    nb: Mapping[str, Any],
    *,
    preset: str,
    python_version: str = DEFAULT_TARGET_PYTHON_VERSION,
    enforce_gpu_pattern: bool = True,
) -> Dict[str, Any]:
    """Return a copy of ``nb`` configured with a Colab JSON metadata runtime preset."""
    if preset not in COLAB_RUNTIME_PRESETS:
        supported = ", ".join(sorted(COLAB_RUNTIME_PRESETS))
        raise ValueError(f"Unknown Colab runtime preset {preset!r}; expected one of: {supported}")

    cfg = COLAB_RUNTIME_PRESETS[preset]
    out = copy.deepcopy(dict(nb))
    meta = out.setdefault("metadata", {})
    colab_meta = meta.setdefault("colab", {})

    meta["language_info"] = {"name": "python", "version": str(python_version)}
    if cfg["accelerator"]:
        meta["accelerator"] = cfg["accelerator"]
    else:
        meta.pop("accelerator", None)

    if cfg["gpuType"]:
        colab_meta["gpuType"] = cfg["gpuType"]
    else:
        colab_meta.pop("gpuType", None)

    if cfg["machine_shape"] == "hm":
        colab_meta["machine_shape"] = "hm"
    else:
        colab_meta.pop("machine_shape", None)

    gafime_meta = meta.setdefault("gafime_characterization", {})
    gafime_meta["runtime_preset"] = preset
    gafime_meta["target_python_version"] = str(python_version)
    gafime_meta["expected_gpu_pattern"] = cfg["expected_gpu_pattern"] if enforce_gpu_pattern else ""

    if enforce_gpu_pattern and out.get("cells") and len(out["cells"]) > 1:
        cell1 = out["cells"][1]
        if cell1.get("cell_type") == "code":
            src = "".join(cell1["source"])
            src = src.replace(
                'REQUIRE_GPU_PATTERN = ""  # @param {type:"string"}',
                f'REQUIRE_GPU_PATTERN = {json.dumps(cfg["expected_gpu_pattern"])}  # @param {{type:"string"}}',
            )
            cell1["source"] = src.splitlines(keepends=True)

    return out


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
> 2. **Strict No-Silent-Fallback Guard**: Set `REQUIRE_GPU_PATTERN` in Cell 1 (e.g. `"H100"`, `"RTX PRO 6000|Blackwell"`, `"A100"`, `"L4"`, `"T4"`, or `"CPU_ONLY"`). If Colab assigns a fallback runtime, Cell 1 aborts immediately before staging and optionally calls `runtime.unassign()` so zero Compute Units are wasted.
> 3. **Python 3.14 & Ephemeral Scratch**: Cell 1 targets CPython `3.14` by default (using native Python 3.14 if present, or provisioning standalone CPython 3.14 via `uv` into `/content/gafime-scratch`). All timed benchmarks run exclusively on local scratch; Google Drive is used ONLY for out-of-band bundle staging and post-step SHA-256-verified checkpoint flushing.
> 4. **Zero Fabrication & Strict Separation**: Mandatory Stable qualification (`tests/release_measure/`) is kept strictly separate from v0.4.7 A/B, architectural scaling/memory characterization, real-world downstream predictive validation, and isolated profiler runs (`ncu` / `nsys`).
> 5. **CU Conservation**: Always finish with the final teardown cell to audit evidence, verify Drive SHA-256 readback, and release the runtime via `google.colab.runtime.unassign()`.

### Verified Frozen Release Coordinates
- Repository: `{RELEASE_V1_0_0.repository}`
- Release branch: `{RELEASE_V1_0_0.release_branch}`
- Frozen source SHA: `{RELEASE_V1_0_0.frozen_source_sha}` (tree `{RELEASE_V1_0_0.frozen_source_tree}`)
- Pre-Colab checkpoint SHA: `{RELEASE_V1_0_0.pre_colab_checkpoint_sha}`
- Official build run: `{RELEASE_V1_0_0.official_build_run_id}`
- Frozen bundle artifact: `{RELEASE_V1_0_0.frozen_bundle_artifact_id}` (`SHA-256: {RELEASE_V1_0_0.frozen_bundle_zip_sha256}`)
"""


def _qual_cell1_setup() -> str:
    return f"""# @title 1. Strict Hardware Guard, Python 3.14 Provisioning, Frozen Bundle & Isolated Venv Staging
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SCRATCH_ROOT = "/content/gafime-scratch"  # @param {{type:"string"}}
DRIVE_ROOT_RELATIVE = "GAFIME-v1.0.0-Qualification"  # @param {{type:"string"}}
QUALIFICATION_BRANCH = "qualification/v1.0.0-colab-experiments"  # @param {{type:"string"}}
TARGET_PYTHON_VERSION = "3.14"  # @param ["3.14", "3.13", "3.12", "runtime_default"]
REQUIRE_GPU_PATTERN = ""  # @param {{type:"string"}}
UNASSIGN_ON_WRONG_GPU = True  # @param {{type:"boolean"}}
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
else:
    subprocess.run(["git", "-C", str(framework_repo), "pull", "--ff-only"], check=True)

if str(framework_repo) not in sys.path:
    sys.path.insert(0, str(framework_repo))

import importlib
import types

importlib.invalidate_caches()
# Colab system dist-packages can ship a top-level 'tests' package that shadows PEP 420 namespace imports.
_repo_tests_dir = str(framework_repo / "tests")
_existing_tests = sys.modules.get("tests")
if _existing_tests is None:
    _tests_ns = types.ModuleType("tests")
    _tests_ns.__path__ = [_repo_tests_dir]
    sys.modules["tests"] = _tests_ns
else:
    _existing_paths = list(getattr(_existing_tests, "__path__", []))
    if _repo_tests_dir not in _existing_paths:
        _existing_tests.__path__ = [_repo_tests_dir, *_existing_paths]

from tests.heterogeneous_characterization.drive_sync import (
    restore_checkpoint_from_drive,
    sync_directory_tree,
)
from tests.heterogeneous_characterization.hardware import detect_allocation_inventory
from tests.heterogeneous_characterization.process_safety import atomic_write_json
from tests.heterogeneous_characterization.release_pins import (
    LEGACY_V047_LINUX_X86_64_WHEELS,
    verify_file_sha256,
    wheel_pair_for_cpython_tag,
)
from tests.heterogeneous_characterization.staging import (
    StagingLayout,
    plan_staging_commands,
    probe_installed_environment_provenance,
)

INVENTORY = detect_allocation_inventory()
actual_gpu_name = str((INVENTORY.get("primary_gpu") or {{}}).get("name") or "")

# Strict No-Silent-Fallback Guard: fail fast BEFORE spending time or CU on the wrong hardware tier.
if REQUIRE_GPU_PATTERN.strip():
    req = REQUIRE_GPU_PATTERN.strip()
    mismatch = False
    if req.upper() == "CPU_ONLY":
        mismatch = INVENTORY.get("primary_gpu") is not None
    else:
        mismatch = (not actual_gpu_name) or (re.search(req, actual_gpu_name, re.IGNORECASE) is None)
    if mismatch:
        msg = (
            f"GPU_MISMATCH_NO_FALLBACK: expected pattern={{req!r}}, "
            f"actual_gpu={{actual_gpu_name or 'CPU_ONLY'!r}}. "
            "Refusing to run on fallback hardware."
        )
        print(msg, flush=True)
        if UNASSIGN_ON_WRONG_GPU:
            try:
                from google.colab import runtime as _colab_runtime

                print("Unassigning fallback Colab runtime to preserve Compute Units...", flush=True)
                _colab_runtime.unassign()
            except ImportError:
                pass
        raise RuntimeError(msg)

LAYOUT = StagingLayout.from_root(scratch)
LAYOUT.out_dir.mkdir(parents=True, exist_ok=True)


def _create_target_venv(venv_path: Path, target_py: str) -> str:
    \"\"\"Create an isolated venv using native Python or standalone uv-managed CPython (e.g. 3.14).\"\"\"
    cur_minor = f"{{sys.version_info.major}}.{{sys.version_info.minor}}"
    if target_py == "runtime_default" or target_py == cur_minor:
        if not (venv_path / "bin" / "python").is_file():
            subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
        return "native_kernel_python"
    native_bin = shutil.which(f"python{{target_py}}")
    if native_bin:
        if not (venv_path / "bin" / "python").is_file():
            subprocess.run([native_bin, "-m", "venv", str(venv_path)], check=True)
        return f"system_{{native_bin}}"
    uv_bin = shutil.which("uv")
    if not uv_bin:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv_bin = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    if not (venv_path / "bin" / "python").is_file():
        subprocess.run([uv_bin, "venv", "--seed", "--python", target_py, str(venv_path)], check=True)
    return f"uv_standalone_python_{{target_py}}"


# Provision target Python environment (defaults to Python 3.14!) and detect actual venv cpython_tag.
PYTHON_PROVISIONING_METHOD = _create_target_venv(LAYOUT.v1_venv, TARGET_PYTHON_VERSION)
venv_py_info = json.loads(
    subprocess.check_output(
        [
            str(LAYOUT.v1_python),
            "-c",
            "import json, sys; print(json.dumps({{'version': sys.version.split()[0], 'cpython_tag': f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'}}))",
        ],
        text=True,
    )
)
INVENTORY["kernel_python"] = dict(INVENTORY["python"])
INVENTORY["python"] = {{
    **INVENTORY["python"],
    "version": venv_py_info["version"],
    "cpython_tag": venv_py_info["cpython_tag"],
    "provisioning_method": PYTHON_PROVISIONING_METHOD,
    "target_python_requested": TARGET_PYTHON_VERSION,
}}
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
    host_python=str(LAYOUT.v1_python),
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

# Canonical PyPI v0.4.7 staging across all pinned Linux x86_64 CPython tags (cp310..cp314).
if INCLUDE_V047_LEGACY and py_tag in LEGACY_V047_LINUX_X86_64_WHEELS:
    _create_target_venv(LAYOUT.v047_venv, TARGET_PYTHON_VERSION)
    LAYOUT.legacy_wheels_dir.mkdir(parents=True, exist_ok=True)
    leg_pkgs = ["gafime==0.4.7", *(["gafime-cuda==0.4.7"] if has_gpu else [])]
    subprocess.run(
        [str(LAYOUT.v047_python), "-m", "pip", "download", "--only-binary=:all:", "--no-deps", "--dest", str(LAYOUT.legacy_wheels_dir), *leg_pkgs],
        check=True,
    )
    leg_core = LEGACY_V047_LINUX_X86_64_WHEELS[py_tag]["core"]
    leg_cuda = LEGACY_V047_LINUX_X86_64_WHEELS[py_tag]["cuda"]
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
            "gpu": actual_gpu_name or None,
            "vram_mib": (INVENTORY["primary_gpu"] or {{}}).get("memory_total_mib"),
            "cpu_count": INVENTORY["cpu"]["allowed_cpu_count"],
            "ram_gib": INVENTORY["cpu"]["ram_total_gib"],
            "benchmark_python_version": INVENTORY["python"]["version"],
            "cpython_tag": py_tag,
            "python_provisioning": PYTHON_PROVISIONING_METHOD,
            "v047_legacy_staged": py_tag in LEGACY_V047_LINUX_X86_64_WHEELS and bool(INCLUDE_V047_LEGACY),
        }},
        indent=2,
    ),
    flush=True,
)
"""


def _qual_cell2_mandatory_gates() -> str:
    return r"""# @title 2. Track A — Mandatory GAFIME v1.0.0 Stable Qualification Harnesses
INCLUDE_PERF13_FULL = False  # @param {type:"boolean"}
INCLUDE_PERF14_INGEST = False  # @param {type:"boolean"}
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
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
if only is None and not INCLUDE_PERF13_FULL:
    # Full perf_13 --workload release --order-repetitions 5 enforces a >=6.6h wall-clock
    # floor (840 fresh subprocesses x 100ms min_sample_ms) designed for dedicated bare-metal
    # CI runners; opt in explicitly via INCLUDE_PERF13_FULL=True when desired.
    only = [
        s["experiment_id"]
        for s in plan_a["steps"]
        if not s["experiment_id"].startswith("gate_perf_13_")
    ]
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

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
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

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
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


def _qual_cell5_real_world_and_sklearn() -> str:
    return r"""# @title 5. Track D — Real-World Tabular Datasets (sklearn & OpenML), Manual CPU Baselines & Leakage-Safe CV
SHUFFLE_SEED = 20261129  # @param {type:"integer"}
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
plan_d = build_execution_plan(
    inventory=INVENTORY,
    layout=LAYOUT,
    config=cfg,
    tracks=["real_world_discovery_and_baselines"],
    cuda_so_path=CUDA_PAYLOAD_SO,
    shuffle_seed=int(SHUFFLE_SEED),
    repo_root=framework_repo,
)
only = [x.strip() for x in ONLY_EXPERIMENT_IDS.split(",") if x.strip()] or None
force = [x.strip() for x in FORCE_RERUN_IDS.split(",") if x.strip()] or None
TRACK_D_RESULT = execute_plan_resumable(
    plan_d,
    layout=LAYOUT,
    drive_allocation_dir=DRIVE_ALLOC_DIR,
    only_ids=only,
    force_rerun_ids=force,
)
print(json.dumps(TRACK_D_RESULT, indent=2), flush=True)
"""


def _qual_cell6_generated_families() -> str:
    return r"""# @title 6. Track E — Native Generated Families: Decision-Path (GBDT Comparison) & Time-Series GPU Benchmarks
SHUFFLE_SEED = 20261129  # @param {type:"integer"}
ONLY_EXPERIMENT_IDS = ""  # @param {type:"string"}
FORCE_RERUN_IDS = ""  # @param {type:"string"}

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 (Setup & Staging) first.")

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)

cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
cu_rate = float(ESTIMATED_CU_PER_HOUR) if float(ESTIMATED_CU_PER_HOUR) > 0 else None
plan_e = build_execution_plan(
    inventory=INVENTORY,
    layout=LAYOUT,
    config=cfg,
    tracks=["generated_families"],
    cuda_so_path=CUDA_PAYLOAD_SO,
    shuffle_seed=int(SHUFFLE_SEED),
    repo_root=framework_repo,
    cu_per_hour=cu_rate,
)
only = [x.strip() for x in ONLY_EXPERIMENT_IDS.split(",") if x.strip()] or None
force = [x.strip() for x in FORCE_RERUN_IDS.split(",") if x.strip()] or None
TRACK_E_RESULT = execute_plan_resumable(
    plan_e,
    layout=LAYOUT,
    drive_allocation_dir=DRIVE_ALLOC_DIR,
    only_ids=only,
    force_rerun_ids=force,
)
print(json.dumps(TRACK_E_RESULT, indent=2), flush=True)
"""


def _cell_final_sync_and_unassign(title: str) -> str:
    return f"""# @title {title}
UNASSIGN_COLAB_RUNTIME = True  # @param {{type:"boolean"}}

import json
import shutil
import subprocess

from tests.heterogeneous_characterization.drive_sync import sync_directory_tree
from tests.heterogeneous_characterization.orchestrator import verify_evidence_directory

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
> 2. **Strict No-Silent-Fallback Guard**: Set `REQUIRE_GPU_PATTERN` in Cell 1 to ensure profiling never runs on an unintended fallback GPU.
> 3. **Dynamic Counter Permission Check**: Colab allocations may restrict NVIDIA hardware performance counters (`ERR_NVGPUCTRPERM`). This notebook probes counter access first and records unavailable metrics explicitly as `"unavailable"` — NEVER fabricated.
> 4. **Instruction-Accurate Roofline**: Compute ceilings use non-tensor FP32 vector ALU and non-tensor FP64 ALU ceilings matching GAFIME's actual CUDA instructions (NEVER Tensor Core peaks).
> 5. **NEVER click "Run all"**, and always run the final teardown cell to sync `.ncu-rep` / `.nsys-rep` captures to Google Drive and call `runtime.unassign()`.
"""


def _prof_cell2_static_sass() -> str:
    return r"""# @title 2. Static SASS / Cubin Kernel Inspection (v1.0.0 & v0.4.7 — Zero Counter Permissions Needed)
import json
import shutil
import subprocess

from tests.heterogeneous_characterization.process_safety import atomic_write_json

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

from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)
from tests.heterogeneous_characterization.telemetry import parse_nsys_stats_csv_sections

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 first.")

if not shutil.which("nsys"):
    print(json.dumps({"status": "unavailable", "reason": "nsys_binary_not_installed"}), flush=True)
else:
    cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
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

from tests.heterogeneous_characterization.hardware import match_gpu_roofline_reference
from tests.heterogeneous_characterization.orchestrator import (
    build_execution_plan,
    execute_plan_resumable,
    load_campaign_config,
)
from tests.heterogeneous_characterization.process_safety import atomic_write_json
from tests.heterogeneous_characterization.telemetry import (
    compute_roofline_point,
    parse_ncu_raw_csv,
)

if "INVENTORY" not in globals() or "LAYOUT" not in globals():
    raise RuntimeError("Run Cell 1 first.")

if not shutil.which("ncu"):
    print(json.dumps({"status": "unavailable", "reason": "ncu_binary_not_installed"}), flush=True)
else:
    cfg = load_campaign_config(framework_repo / "tests/heterogeneous_characterization/configs/v1_0_0_campaign.json")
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


def build_qualification_notebook_dict(
    *,
    preset: str = "g4_blackwell",
    python_version: str = DEFAULT_TARGET_PYTHON_VERSION,
    enforce_gpu_pattern: bool = False,
) -> Dict[str, Any]:
    cells = [
        _md_cell(_qual_cell0_md(), "gafime-v100-qual-00"),
        _code_cell(_qual_cell1_setup(), "gafime-v100-qual-01"),
        _code_cell(_qual_cell2_mandatory_gates(), "gafime-v100-qual-02"),
        _code_cell(_qual_cell3_v047_ab(), "gafime-v100-qual-03"),
        _code_cell(_qual_cell4_scaling_memory_oracle(), "gafime-v100-qual-04"),
        _code_cell(_qual_cell5_real_world_and_sklearn(), "gafime-v100-qual-05"),
        _code_cell(_qual_cell6_generated_families(), "gafime-v100-qual-06"),
        _code_cell(
            _cell_final_sync_and_unassign(
                "7. Final Evidence Audit, SHA-256 Verified Drive Sync & CU-Safe Runtime Unassign"
            ),
            "gafime-v100-qual-07",
        ),
    ]
    base = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": str(python_version)},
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
    return apply_colab_runtime_preset(
        base,
        preset=preset,
        python_version=python_version,
        enforce_gpu_pattern=enforce_gpu_pattern,
    )


def build_profiling_notebook_dict(
    *,
    preset: str = "g4_blackwell",
    python_version: str = DEFAULT_TARGET_PYTHON_VERSION,
    enforce_gpu_pattern: bool = False,
) -> Dict[str, Any]:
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
    base = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": str(python_version)},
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
    return apply_colab_runtime_preset(
        base,
        preset=preset,
        python_version=python_version,
        enforce_gpu_pattern=enforce_gpu_pattern,
    )


def validate_notebook_dict(
    nb: Dict[str, Any],
    *,
    expected_name: str,
    expected_cells: int | None = None,
) -> None:
    """Strictly validate structure, syntax, compilation, GPU guard, CU teardown, and zero leaks."""
    if nb.get("nbformat") != 4:
        raise ValueError(f"{expected_name}: expected nbformat=4")
    cells = nb.get("cells") or []
    if expected_cells is not None and len(cells) != expected_cells:
        raise ValueError(f"{expected_name}: expected exactly {expected_cells} cells, got {len(cells)}")
    if len(cells) < 6:
        raise ValueError(f"{expected_name}: expected at least 6 cells, got {len(cells)}")

    has_unassign = False
    has_gpu_guard = False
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
        if "GPU_MISMATCH_NO_FALLBACK" in src:
            has_gpu_guard = True

    if not has_unassign:
        raise ValueError(f"{expected_name}: missing CU-conserving runtime.unassign() teardown cell")
    if not has_gpu_guard:
        raise ValueError(f"{expected_name}: missing strict no-silent-fallback GPU guard in Cell 1")

    serialized = json.dumps(nb, ensure_ascii=False)
    assert_no_forbidden_leaks(serialized, context=expected_name)


def render_notebook_bytes(nb: Dict[str, Any]) -> bytes:
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def build_all_notebooks(*, check_only: bool = False) -> List[Tuple[Path, str]]:
    targets = [
        (QUAL_NOTEBOOK_PATH, build_qualification_notebook_dict(), 8),
        (PROF_NOTEBOOK_PATH, build_profiling_notebook_dict(), 6),
    ]
    results: List[Tuple[Path, str]] = []
    for path, nb, cell_count in targets:
        validate_notebook_dict(nb, expected_name=path.name, expected_cells=cell_count)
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


def emit_preset_notebooks(
    *,
    preset: str,
    output_dir: Path,
    python_version: str = DEFAULT_TARGET_PYTHON_VERSION,
) -> List[Tuple[Path, str]]:
    """Emit hardware-pinned Colab notebooks with JSON metadata + strict GPU guard pre-configured."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [
        (
            out / f"gafime_v1_0_0_colab_qualification__{preset}.ipynb",
            build_qualification_notebook_dict(
                preset=preset, python_version=python_version, enforce_gpu_pattern=True
            ),
            8,
        ),
        (
            out / f"gafime_v1_0_0_colab_kernel_profiling__{preset}.ipynb",
            build_profiling_notebook_dict(
                preset=preset, python_version=python_version, enforce_gpu_pattern=True
            ),
            6,
        ),
    ]
    results: List[Tuple[Path, str]] = []
    for path, nb, cell_count in targets:
        nb["metadata"]["colab"]["name"] = path.name
        validate_notebook_dict(nb, expected_name=path.name, expected_cells=cell_count)
        payload = render_notebook_bytes(nb)
        path.write_bytes(payload)
        results.append((path, hashlib.sha256(payload).hexdigest()))
    return results


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated canonical notebooks match disk byte-for-byte without writing.",
    )
    parser.add_argument(
        "--emit-preset",
        choices=sorted(COLAB_RUNTIME_PRESETS),
        default=None,
        help="Emit hardware-pinned Colab notebooks for one target GPU/CPU preset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for --emit-preset.",
    )
    parser.add_argument(
        "--python-version",
        default=DEFAULT_TARGET_PYTHON_VERSION,
        help="Target Python version recorded in notebook metadata (default: 3.14).",
    )
    args = parser.parse_args(argv)
    if args.emit_preset:
        if args.output_dir is None:
            parser.error("--output-dir is required with --emit-preset")
        results = emit_preset_notebooks(
            preset=args.emit_preset,
            output_dir=args.output_dir,
            python_version=args.python_version,
        )
        for path, digest in results:
            print(f"EMITTED[{args.emit_preset}]: {path.name} (sha256={digest[:16]})")
        return 0

    results = build_all_notebooks(check_only=args.check)
    for path, digest in results:
        status = "OK" if args.check else "WROTE"
        print(f"{status}: {path.name} (sha256={digest[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
