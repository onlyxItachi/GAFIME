"""Build a local Linux sdist and its wheel. Never install, repair or publish.

Use a trusted, provisioned CPython virtual environment containing build and
the staged build requirements. Supply a trusted CUDA 13.5 or ROCm core-10.2
prefix. This checks SDK selection, not binary compatibility or runtime loading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STAGER = ROOT / ".github/scripts/stage_gpu_payload.py"
LOCAL = "local-sdk-diagnostic-only"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sdk_file(prefix: Path, name: str) -> Path:
    path = prefix / name
    if not path.resolve(strict=True).is_relative_to(prefix) or not path.is_file():
        raise ValueError(f"expected {name} inside SDK prefix")
    return path


def sdk_environment(backend: str, prefix: Path, out: Path) -> tuple[dict, str]:
    lib = prefix / "lib"
    # The SDK supplies accelerator tools. Use only the invoking interpreter's
    # bin directory for venv tools (including patchelf), and the system host.
    bins = [prefix / "bin", Path(sys.executable).parent, Path("/usr/bin"), Path("/bin")]
    env = {
        "HOME": str(out / "home"),
        "TMPDIR": str(out / "tmp"),
        "LC_ALL": "C",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_NO_INDEX": "1",
        "MAKEFLAGS": "-j2",
        "CMAKE_BUILD_PARALLEL_LEVEL": "2",
        "MAX_JOBS": "2",
        "OMP_NUM_THREADS": "1",
    }
    if backend == "cuda":
        header = sdk_file(prefix, "include/cuda.h").read_text()
        if not re.search(r"^#define\s+CUDA_VERSION\s+13050\s*$", header, re.M):
            raise ValueError("expected CUDA 13.5 headers")
        sdk_file(prefix, "lib/libcudart.so.13")
        compiler = sdk_file(prefix, "bin/nvcc")
        env.update(
            CUDA_HOME=str(prefix),
            LD_LIBRARY_PATH=str(lib),
            NVCC_PREPEND_FLAGS="--compiler-bindir=/usr/bin/g++ --threads=1",
        )
    elif backend == "rocm":
        version = sdk_file(prefix, ".info/version").read_text().strip()
        if not version.startswith("10.2."):
            raise ValueError("expected ROCm 10.2")
        compiler = sdk_file(prefix, "bin/hipcc")
        clang = sdk_file(prefix, "lib/llvm/bin/clang++")
        sdk_file(prefix, "lib/libamdhip64.so.7")
        sdk_file(prefix, "lib/libhsa-runtime64.so.1")
        bins.insert(1, clang.parent)
        env.update(
            ROCM_PATH=str(prefix),
            HIP_PATH=str(prefix),
            HIP_PLATFORM="amd",
            HIP_CLANG_PATH=str(clang.parent),
            LD_LIBRARY_PATH=f"{lib}:{lib}/llvm/lib:{lib}/rocm_sysdeps/lib",
            GAFIME_ROCM_ARCHS="linux-release",
        )
    else:
        raise ValueError("unknown payload backend")
    env["PATH"] = os.pathsep.join(map(str, bins))
    banner = subprocess.check_output(
        [compiler, "--version"], env=env, cwd=out, text=True
    )
    if backend == "cuda":
        valid = "release 13.5," in banner
    else:
        valid = "HIP version: 7.17." in banner and "AMD clang version 24." in banner
    if not valid:
        raise ValueError(f"unexpected {compiler.name} version: {banner}")
    return env, banner


def stage_payload(backend: str, out: Path, env: dict) -> Path:
    stage = out / "stage"
    # The production stager removes any previous destination. Never give it
    # an existing one, including dangling symlinks.
    if stage.exists() or stage.is_symlink():
        raise FileExistsError(stage)
    subprocess.run(
        [sys.executable, "-I", "-B", STAGER, backend, stage],
        cwd=out,
        env=env,
        check=True,
    )
    path = stage / f"gafime_{backend}/build_policy.json"
    if backend == "rocm":
        original = json.loads(path.read_bytes())
        # Preserve the actual architecture and ABI contract only. No inherited
        # build image, driver matrix, glibc floor, or SDK qualification claim.
        keep = (
            "backend",
            "distribution_identity",
            "gfx_targets",
            "platform_tag",
            "precision_abi_version",
            "precision_profiles",
            "wheel_policy",
            "userspace_bundled",
        )
        policy = {key: original[key] for key in keep}
        policy.update(
            rocm_version="10.2",
            qualification=LOCAL,
            external_runtime={
                "required_sonames": ["libamdhip64.so.7"],
                "requirement": "Isolated ROCm 10.2 userspace",
            },
        )
        path.write_text(json.dumps(policy, sort_keys=True, indent=2) + "\n")
        (stage / "README.md").write_text(
            "Isolated Linux ROCm 10.2 diagnostic payload. Not for distribution.\n"
        )
    return path


def build(backend: str, prefix: Path, out: Path) -> None:
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or sys.implementation.name != "cpython"
    ):
        raise ValueError("requires Linux x86_64 CPython")
    prefix = prefix.resolve(strict=True)
    out = out.absolute()
    if (
        prefix == Path("/")
        or re.search(r"[\s:;]", str(prefix))
        or out.resolve().is_relative_to(prefix)
    ):
        raise ValueError("use an isolated SDK prefix and separate output")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name in ("home", "tmp"):
        (out / name).mkdir()
    env, compiler = sdk_environment(backend, prefix, out)
    git_env = {"PATH": os.defpath, "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0"}
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, env=git_env, text=True
    )
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, env=git_env
    )
    diagnostic_hash = digest(Path(__file__))
    stager_hash = digest(STAGER)
    policy = stage_payload(backend, out, env)
    targets = "cuda_architectures" if backend == "cuda" else "gfx_targets"
    dist = out / "dist"
    with (out / "build.log").open("wb") as log:
        # Default build mode runs the wheel build from the newly built sdist.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "build",
                "--no-isolation",
                "--outdir",
                dist,
                out / "stage",
            ],
            cwd=out,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    (sdist,) = dist.glob(f"gafime_{backend}-*.tar.gz")
    (wheel,) = dist.glob(f"gafime_{backend}-*-linux_x86_64.whl")
    record = {
        "qualification": LOCAL,
        "backend": backend,
        "checkout_head": head.strip(),
        "dirty_at_start": bool(dirty),
        "diagnostic_sha256": diagnostic_hash,
        "stager_sha256": stager_hash,
        "requested_targets": json.loads(policy.read_bytes())[targets],
        "python": platform.python_version(),
        "compiler": compiler.replace(str(prefix), "<prefix>"),
        "policy_sha256": digest(policy),
        "artifacts_sha256": {
            artifact.name: digest(artifact) for artifact in (sdist, wheel)
        },
    }
    (out / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(out / "receipt.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("prefix", type=Path, help="CUDA 13.5 or ROCm core-10.2 root")
    parser.add_argument("out", type=Path, help="new, private output directory")
    args = parser.parse_args()
    build(args.backend, args.prefix, args.out)
