"""Cryptographically verified staging for frozen v1.0.0 wheels, v0.4.7 baselines, and runtimes.

Follows ``docs/evidence/v1.0.0-pre-colab/colab.md`` strictly:
- Checks out detached frozen source commit ``06d82a4082e96f0821abe0e323ea91f4c7ee6744``
  and asserts exact Git tree ``1fd446e65ff6b2303e3d8b10e34e76c75ce6d216``.
- Verifies ``official-release-bundle.zip`` SHA-256, extracts it, runs strict
  ``SHA256SUMS`` verification, and invokes ``.github/scripts/release_bundle.py verify``.
- Creates separate isolated virtualenvs (``v1-venv`` and ``v047-venv``) sharing
  an identical frozen ``benchmark-deps.txt`` dependency snapshot (supporting
  CPython 3.10..3.14, defaulting to Python 3.14 with optional ``uv`` standalone
  CPython provisioning when the host VM kernel ships an older minor release).
- Verifies canonical PyPI ``v0.4.7`` Linux x86_64 wheel digests (``cp310``..``cp314``)
  before installing.
- Checks ``ldd`` resolution of ``libcudart.so.13`` and supports pinned
  ``cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz`` fallback when needed.
- Records exact imported module origins and native shared-library SHA-256 digests.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .process_safety import atomic_write_json, build_isolated_python_env, run_owned_subprocess
from .release_pins import (
    BENCHMARK_DEPENDENCY_SPECS,
    FROZEN_LINUX_X86_64_WHEELS,
    LEGACY_V047_LINUX_X86_64_WHEELS,
    PINNED_CUDA_CUDART_LINUX,
    RELEASE_V1_0_0,
    sha256_file,
    verify_file_sha256,
    wheel_pair_for_cpython_tag,
)
from .schemas import utc_now_iso


@dataclass(frozen=True)
class StagingLayout:
    """Ephemeral local scratch directory layout inside one Colab or Linux allocation."""

    scratch_root: Path
    source_dir: Path
    bundle_dir: Path
    out_dir: Path
    v1_venv: Path
    v047_venv: Path
    legacy_wheels_dir: Path
    fixtures_dir: Path
    runtime_dir: Path

    @classmethod
    def from_root(cls, scratch_root: Path) -> "StagingLayout":
        root = Path(scratch_root)
        return cls(
            scratch_root=root,
            source_dir=root / "gafime-source",
            bundle_dir=root / "frozen",
            out_dir=root / "qualification",
            v1_venv=root / "v1-venv",
            v047_venv=root / "v047-venv",
            legacy_wheels_dir=root / "qualification" / "legacy-wheels",
            fixtures_dir=root / "qualification" / "fixtures",
            runtime_dir=root / "qualification" / "runtime",
        )

    @property
    def v1_python(self) -> Path:
        return self.v1_venv / "bin" / "python"

    @property
    def v047_python(self) -> Path:
        return self.v047_venv / "bin" / "python"


def plan_staging_commands(
    layout: StagingLayout,
    *,
    cpython_tag: str = "cp314",
    bundle_zip_path: Path | None = None,
    include_cuda: bool = True,
    include_v047_legacy: bool = True,
    host_python: str = "python3",
) -> List[Dict[str, Any]]:
    """Build deterministic, auditable staging commands without executing them."""
    core_pin, cuda_pin = wheel_pair_for_cpython_tag(cpython_tag, backend="cuda")
    zip_path = bundle_zip_path or (layout.scratch_root / "official-release-bundle.zip")
    core_whl = layout.bundle_dir / core_pin.filename
    cuda_whl = layout.bundle_dir / cuda_pin.filename
    repo_url = f"https://github.com/{RELEASE_V1_0_0.repository}.git"

    steps: List[Dict[str, Any]] = [
        {
            "step_id": "clone_frozen_source",
            "cmd": ["git", "clone", "--no-checkout", repo_url, str(layout.source_dir)],
            "purpose": "Clone GAFIME source repository without checking out mutable default branch.",
        },
        {
            "step_id": "checkout_frozen_sha",
            "cmd": [
                "git",
                "-C",
                str(layout.source_dir),
                "checkout",
                "--detach",
                RELEASE_V1_0_0.frozen_source_sha,
            ],
            "purpose": "Check out exact frozen v1.0.0 source commit.",
            "expected_tree": RELEASE_V1_0_0.frozen_source_tree,
        },
        {
            "step_id": "verify_and_extract_bundle",
            "cmd": ["unzip", "-o", str(zip_path), "-d", str(layout.bundle_dir)],
            "expected_zip_sha256": RELEASE_V1_0_0.frozen_bundle_zip_sha256,
            "purpose": "Verify frozen release-bundle ZIP SHA-256 and extract 40 wheels + 3 sdists.",
        },
        {
            "step_id": "verify_bundle_provenance",
            "cmd": [
                host_python,
                str(layout.source_dir / ".github/scripts/release_bundle.py"),
                "verify",
                "--artifacts",
                str(layout.bundle_dir),
                "--source-sha",
                RELEASE_V1_0_0.frozen_source_sha,
                "--run-id",
                str(RELEASE_V1_0_0.official_build_run_id),
                "--repository",
                RELEASE_V1_0_0.repository,
            ],
            "purpose": "Verify bundle provenance, checksums, and build run identity.",
        },
        {
            "step_id": "create_v1_venv",
            "cmd": [host_python, "-m", "venv", str(layout.v1_venv)],
            "purpose": "Create isolated CPython environment for frozen GAFIME v1.0.0.",
        },
        {
            "step_id": "install_v1_benchmark_deps",
            "cmd": [str(layout.v1_python), "-m", "pip", "install", *BENCHMARK_DEPENDENCY_SPECS],
            "purpose": "Install shared benchmark dependencies (polars<2, numpy, scikit-learn, liac-arff).",
        },
        {
            "step_id": "install_v1_frozen_wheels",
            "cmd": [
                str(layout.v1_python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                str(core_whl),
                *([str(cuda_whl)] if include_cuda else []),
            ],
            "expected_wheels": {
                core_pin.filename: core_pin.sha256,
                **({cuda_pin.filename: cuda_pin.sha256} if include_cuda else {}),
            },
            "purpose": "Install exact checksum-verified frozen v1.0.0 wheel(s) with --no-deps.",
        },
        {
            "step_id": "check_v1_pip_consistency",
            "cmd": [str(layout.v1_python), "-m", "pip", "check"],
            "purpose": "Assert installed dependency consistency in v1-venv.",
        },
    ]

    if include_v047_legacy:
        if cpython_tag in LEGACY_V047_LINUX_X86_64_WHEELS:
            leg_core = LEGACY_V047_LINUX_X86_64_WHEELS[cpython_tag]["core"]
            leg_cuda = LEGACY_V047_LINUX_X86_64_WHEELS[cpython_tag]["cuda"]
            legacy_pkgs = ["gafime==0.4.7", *(["gafime-cuda==0.4.7"] if include_cuda else [])]
            legacy_whls = [
                str(layout.legacy_wheels_dir / leg_core.filename),
                *([str(layout.legacy_wheels_dir / leg_cuda.filename)] if include_cuda else []),
            ]
            steps.extend(
                [
                    {
                        "step_id": "create_v047_venv",
                        "cmd": [host_python, "-m", "venv", str(layout.v047_venv)],
                        "purpose": "Create separate isolated CPython environment for canonical PyPI v0.4.7.",
                    },
                    {
                        "step_id": "download_v047_wheels",
                        "cmd": [
                            str(layout.v047_python),
                            "-m",
                            "pip",
                            "download",
                            "--only-binary=:all:",
                            "--no-deps",
                            "--dest",
                            str(layout.legacy_wheels_dir),
                            *legacy_pkgs,
                        ],
                        "expected_wheels": {
                            leg_core.filename: leg_core.sha256,
                            **({leg_cuda.filename: leg_cuda.sha256} if include_cuda else {}),
                        },
                        "purpose": "Download canonical PyPI v0.4.7 binary wheels for SHA-256 verification.",
                    },
                    {
                        "step_id": "install_v047_deps_from_freeze",
                        "cmd": [
                            str(layout.v047_python),
                            "-m",
                            "pip",
                            "install",
                            "-r",
                            str(layout.out_dir / "benchmark-deps.txt"),
                        ],
                        "purpose": "Install exact frozen dependency versions matching v1-venv.",
                    },
                    {
                        "step_id": "install_v047_verified_wheels",
                        "cmd": [
                            str(layout.v047_python),
                            "-m",
                            "pip",
                            "install",
                            "--no-deps",
                            *legacy_whls,
                        ],
                        "purpose": "Install checksum-verified v0.4.7 wheel(s) into v047-venv.",
                    },
                ]
            )
        else:
            steps.append(
                {
                    "step_id": "v047_legacy_skipped_unsupported_tag",
                    "cmd": [],
                    "status": "skipped",
                    "purpose": (
                        f"Canonical pinned v0.4.7 wheel hashes cover "
                        f"{', '.join(sorted(LEGACY_V047_LINUX_X86_64_WHEELS))}; "
                        f"current tag is {cpython_tag!r}."
                    ),
                }
            )

    if include_cuda:
        steps.append(
            {
                "step_id": "optional_cudart_13_3_29_fallback",
                "conditional": "only_if_ldd_missing_libcudart_so_13",
                "cmd": [
                    "curl",
                    "--fail",
                    "--location",
                    "--output",
                    str(layout.runtime_dir / PINNED_CUDA_CUDART_LINUX.filename),
                    str(PINNED_CUDA_CUDART_LINUX.url),
                ],
                "expected_sha256": PINNED_CUDA_CUDART_LINUX.sha256,
                "purpose": "Fallback pinned CUDA 13.3.29 runtime archive if system libcudart.so.13 is absent.",
            }
        )

    return steps


def parse_ldd_output(ldd_text: str) -> Dict[str, Any]:
    """Parse ``ldd`` output into resolved libraries and missing dependencies."""
    resolved: Dict[str, str] = {}
    missing: List[str] = []
    for raw_line in ldd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=> not found" in line:
            soname = line.split("=>", 1)[0].strip()
            missing.append(soname)
            continue
        m = re.match(r"^(\S+)\s+=>\s+(/\S+)\s+\(0x[0-9a-fA-F]+\)$", line)
        if m:
            resolved[m.group(1)] = m.group(2)
    return {
        "resolved": resolved,
        "missing": missing,
        "libcudart_so_13": resolved.get("libcudart.so.13"),
        "all_resolved": len(missing) == 0,
    }


def probe_installed_environment_provenance(
    python_bin: Path,
    *,
    scratch_root: Path,
    variant_label: str,
    extra_env: Mapping[str, str] | None = None,
) -> Dict[str, Any]:
    """Inspect imported module paths, package versions, and native library SHA-256s in a child process."""
    probe_code = r"""
import hashlib, importlib, importlib.metadata, json, os, pathlib, subprocess, sys

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

out = {
    "python_executable": sys.executable,
    "python_version": sys.version,
    "sys_prefix": sys.prefix,
    "packages": {},
    "modules": {},
    "native_libraries": {},
}
for pkg in ("gafime", "gafime-cuda", "gafime-rocm", "polars", "numpy", "scikit-learn"):
    try:
        out["packages"][pkg] = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        out["packages"][pkg] = None

for mod_name in ("gafime", "gafime.gafime_py", "gafime_cuda", "gafime_rocm"):
    try:
        mod = importlib.import_module(mod_name)
        origin = getattr(mod, "__file__", None)
        out["modules"][mod_name] = {
            "imported": True,
            "file": origin,
            "version": getattr(mod, "__version__", None),
        }
        if origin and pathlib.Path(origin).is_file():
            p = pathlib.Path(origin).resolve()
            if p.suffix in {".so", ".pyd", ".dylib"}:
                out["native_libraries"][mod_name] = {
                    "realpath": str(p),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            if mod_name == "gafime_cuda":
                for cand in ("libgafime_cuda.so", "libgafime_cuda_v1.so", "gafime_cuda.so"):
                    so_path = p.parent / cand
                    if so_path.is_file():
                        rp = so_path.resolve()
                        ldd_txt = ""
                        try:
                            ldd_txt = subprocess.check_output(["ldd", str(rp)], text=True, timeout=5)
                        except Exception:
                            pass
                        out["native_libraries"]["gafime_cuda_payload"] = {
                            "realpath": str(rp),
                            "size_bytes": rp.stat().st_size,
                            "sha256": sha256_file(rp),
                            "ldd": ldd_txt,
                        }
                        break
    except Exception as exc:
        out["modules"][mod_name] = {"imported": False, "error": f"{type(exc).__name__}: {exc}"}

print(json.dumps(out))
"""
    env = build_isolated_python_env(scratch_root, extra_env=extra_env)
    res = run_owned_subprocess([str(python_bin), "-c", probe_code], env=env, timeout_s=60.0)
    if res["returncode"] != 0:
        raise RuntimeError(
            f"Environment provenance probe failed for {variant_label}: {res['stderr'][:500]}"
        )
    data = json.loads(res["stdout"])
    payload = data.get("native_libraries", {}).get("gafime_cuda_payload")
    if isinstance(payload, dict) and payload.get("ldd"):
        ldd_parsed = parse_ldd_output(payload["ldd"])
        payload["ldd_parsed"] = ldd_parsed
        cudart = ldd_parsed.get("libcudart_so_13")
        if cudart and Path(cudart).is_file():
            rp = Path(cudart).resolve()
            payload["libcudart_so_13_provenance"] = {
                "realpath": str(rp),
                "size_bytes": rp.stat().st_size,
                "sha256": sha256_file(rp),
            }
    data["variant_label"] = variant_label
    data["probed_utc"] = utc_now_iso()
    return data


def verify_staged_bundle_directory(
    bundle_dir: Path,
    *,
    cpython_tag: str = "cp314",
    include_cuda: bool = True,
) -> Dict[str, Any]:
    """Verify extracted bundle directory files against pinned SHA-256 hashes."""
    core_pin, cuda_pin = wheel_pair_for_cpython_tag(cpython_tag, backend="cuda")
    checked: Dict[str, str] = {}
    core_path = Path(bundle_dir) / core_pin.filename
    checked[core_pin.filename] = verify_file_sha256(core_path, core_pin.sha256)
    if include_cuda:
        cuda_path = Path(bundle_dir) / cuda_pin.filename
        checked[cuda_pin.filename] = verify_file_sha256(cuda_path, cuda_pin.sha256)
    sums_path = Path(bundle_dir) / "SHA256SUMS"
    if sums_path.is_file():
        checked["SHA256SUMS"] = verify_file_sha256(sums_path, RELEASE_V1_0_0.sha256sums_sha256)
    prov_path = Path(bundle_dir) / "release-bundle-provenance.json"
    if prov_path.is_file():
        checked["release-bundle-provenance.json"] = verify_file_sha256(
            prov_path, RELEASE_V1_0_0.provenance_json_sha256
        )
    return {
        "status": "verified",
        "cpython_tag": cpython_tag,
        "verified_files": checked,
        "verified_utc": utc_now_iso(),
    }


def write_staging_plan_receipt(
    plan: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Persist a staging plan JSON atomically for audit and dry-run review."""
    atomic_write_json(
        output_path,
        {
            "schema": "gafime.staging-plan.v1",
            "generated_utc": utc_now_iso(),
            "release_coordinates": {
                "repository": RELEASE_V1_0_0.repository,
                "frozen_source_sha": RELEASE_V1_0_0.frozen_source_sha,
                "frozen_source_tree": RELEASE_V1_0_0.frozen_source_tree,
                "official_build_run_id": RELEASE_V1_0_0.official_build_run_id,
                "frozen_bundle_artifact_id": RELEASE_V1_0_0.frozen_bundle_artifact_id,
            },
            "steps": list(plan),
        },
    )
    return output_path
