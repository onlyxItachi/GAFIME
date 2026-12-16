"""Run the opt-in Linux resident recipe CTests against an isolated SDK prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
# Check the loaded runtime, including the dependency path after symlink resolution.
# A child process picks up the same LD_LIBRARY_PATH as CTest at startup.
PROBE = """
import ctypes, json, pathlib, sys
payload = ctypes.CDLL(sys.argv[1])
version = ctypes.c_int()
query = getattr(payload, sys.argv[2])
query.argtypes = [ctypes.POINTER(ctypes.c_int)]
if query(ctypes.byref(version)) != 0:
    raise RuntimeError("runtime version query failed")
maps = pathlib.Path('/proc/self/maps').read_text().splitlines()
print(json.dumps([version.value, sorted({line.split(maxsplit=5)[5] for line in maps if '/' in line})]))
"""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tools(cache: Path, env: dict[str, str], nvcc_host: str | None) -> dict:
    """Use the tools actually selected at configure time, including CTest."""
    names = {
        "CMAKE_COMMAND": "cmake",
        "CMAKE_CTEST_COMMAND": "ctest",
        "CMAKE_MAKE_PROGRAM": "ninja",
        "CMAKE_CXX_COMPILER": "cxx",
    }
    if nvcc_host is not None:
        names["CMAKE_CUDA_HOST_COMPILER"] = "nvcc_host"
    paths = {}
    for line in cache.read_text().splitlines():
        key, _, value = line.partition("=")
        name = names.get(key.partition(":")[0])
        if name:
            paths[name] = value
    if nvcc_host is not None and paths.get("nvcc_host") != nvcc_host:
        raise ValueError("missing or mismatched CUDA host compiler in CMake cache")
    if not set(names.values()).issubset(paths) or not all(
        Path(path).is_absolute() for path in paths.values()
    ):
        raise ValueError("expected absolute build tool paths in CMake cache")
    return {
        name: {
            "path": path,
            "version": subprocess.check_output(
                [path, "--version"], env=env, text=True
            ).splitlines()[0],
            "sha256": digest(Path(path)),
        }
        for name, path in paths.items()
    }


def runtime_identity(prefix: Path, cuda: bool, version: int, paths: list[str]) -> dict:
    expected = ("libcudart",) if cuda else ("libamdhip64", "libhsa-runtime64")
    if cuda and version != 13050:
        raise ValueError(f"expected CUDA 13.5 runtime, got {version}")
    if not cuda and version // 100000 != 717:
        raise ValueError(f"expected HIP 7.17 runtime, got {version}")
    identity = {}
    for stem in expected:
        libs = [Path(p) for p in paths if Path(p).name.startswith(stem + ".so")]
        if len(libs) != 1 or not libs[0].resolve(strict=True).is_relative_to(prefix):
            raise ValueError(f"expected one {stem} inside SDK prefix, got {libs}")
        path = libs[0].resolve(strict=True)
        identity[path.name] = digest(path)
    return {"runtime_api_version": version, "loaded_libraries_sha256": identity}


def verify_results(report: Path, backend: str) -> list[str]:
    runs = ET.parse(report).findall(".//testcase")
    required = {
        f"gafime_{backend}_resident_recipe_pearson",
        f"gafime_{backend}_precision_abi_smoke",
    }
    if backend == "cuda":
        required.add("gafime_cuda_recipe_device_export")
    passed = [
        run.attrib["name"]
        for run in runs
        if run.get("status") == "run"
        and all(child.tag not in {"skipped", "failure", "error"} for child in run)
    ]
    if len(passed) != len(runs) or not required.issubset(passed):
        raise ValueError("failed, skipped or missing required device CTests")
    return passed


def build_environment() -> dict[str, str]:
    """Keep CC and CXX for host fixtures, but avoid overriding SDK selections."""
    env = os.environ.copy()
    for key in (
        "LD_PRELOAD",
        "CFLAGS",
        "CXXFLAGS",
        "CPATH",
        "CPLUS_INCLUDE_PATH",
        "LIBRARY_PATH",
        "CMAKE_PREFIX_PATH",
        "CMAKE_PROJECT_INCLUDE",
        "HIP_PATH",
        "CUDA_PATH",
        "CUDACXX",
        "CUDAHOSTCXX",
        "CUDAARCHS",
        "NVCC_CCBIN",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "CMAKE_TOOLCHAIN_FILE",
        "CUDAFLAGS",
        "HIPFLAGS",
    ):
        env.pop(key, None)
    for lang in ("CXX", "CUDA", "HIP"):
        for tool in ("COMPILER", "LINKER"):
            env.pop(f"CMAKE_{lang}_{tool}_LAUNCHER", None)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("prefix", type=Path, help="CUDA 13.5 or ROCm core-10.2 root")
    parser.add_argument("arch", help="single CUDA SM number or ROCm gfx target")
    parser.add_argument("out", type=Path, help="new build directory")
    args = parser.parse_args()
    prefix = args.prefix.resolve(strict=True)
    backend = args.backend
    cuda = backend == "cuda"
    out = args.out.absolute()
    if not sys.platform.startswith("linux") or not re.fullmatch(
        r"[0-9]{2,3}" if cuda else r"gfx[0-9a-f]{3,4}", args.arch
    ):
        parser.error("Linux only. Provide a target such as 89 or gfx1150.")
    if (
        re.search(r"[\s:;]", str(prefix))
        or prefix == Path("/")
        or out.resolve().is_relative_to(prefix)
    ):
        parser.error(
            "use an isolated prefix without spaces or path separators and separate output"
        )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    env = build_environment()
    lib = prefix / "lib"
    env.update(PATH=f"{prefix}/bin:{env['PATH']}", LD_LIBRARY_PATH=str(lib), LC_ALL="C")
    options = [
        "BUILD_TESTS",
        "LOCAL_RECIPE_APPLY",
        "LOCAL_RECIPE_PEARSON",
        "LOCAL_RECIPE_PEARSON_PARALLEL",
    ]
    host = None
    if cuda:
        compiler = prefix / "bin/nvcc"
        host = shutil.which("g++")
        if not host:
            parser.error("g++ not found")
        host = os.path.abspath(host)
        env.update(CUDA_HOME=str(prefix), NVCC_PREPEND_FLAGS="--threads=1")
        flags = [
            f"-DCMAKE_CUDA_COMPILER={compiler}",
            f"-DCMAKE_CUDA_HOST_COMPILER:FILEPATH={host}",
            f"-DCUDAToolkit_ROOT={prefix}",
            f"-DGAFIME_CUDA_ARCHITECTURES={args.arch}-real",
        ]
        options.extend(
            ["LOCAL_RECIPE_PEARSON_TARGET_CACHE", "LOCAL_RECIPE_DEVICE_EXPORT"]
        )
    else:
        if not (prefix / ".info/version").read_text().strip().startswith("10.2."):
            parser.error("expected ROCm core 10.2")
        compiler = lib / "llvm/bin/clang++"
        env.update(
            ROCM_PATH=str(prefix),
            LD_LIBRARY_PATH=f"{lib}:{lib}/llvm/lib:{lib}/rocm_sysdeps/lib",
            PATH=f"{compiler.parent}:{env['PATH']}",
        )
        flags = [
            f"-DCMAKE_HIP_COMPILER={compiler}",
            f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={prefix}",
            f"-DCMAKE_HIP_COMPILER_ROCM_LIB={lib}",
            f"-DCMAKE_HIP_FLAGS=--rocm-path={prefix} --hip-path={prefix}",
            f"-DCMAKE_HIP_ARCHITECTURES={args.arch}",
            f"-DGAFIME_AMDHIP64={lib}/libamdhip64.so",
        ]
    if not compiler.resolve(strict=True).is_relative_to(prefix):
        parser.error("compiler resolves outside prefix")
    compiler_version = subprocess.check_output(
        [compiler, "--version"], env=env, text=True
    )
    if ("release 13.5," if cuda else "AMD clang version 24.") not in compiler_version:
        parser.error(f"unexpected compiler: {compiler_version}")
    out.mkdir(parents=True, exist_ok=False)
    flags.extend(f"-DGAFIME_{backend.upper()}_{key}=ON" for key in options)
    subprocess.run(
        [
            "cmake",
            "-S",
            ROOT / "src" / backend,
            "-B",
            out,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            *flags,
        ],
        env=env,
        check=True,
    )
    tools = build_tools(out / "CMakeCache.txt", env, host)
    subprocess.run([tools["cmake"]["path"], "--build", out, "-j2"], env=env, check=True)
    payload = out / f"libgafime_{backend}_v1.so"
    query = "cudaRuntimeGetVersion" if cuda else "hipRuntimeGetVersion"
    version, paths = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-c", PROBE, payload, query], env=env
        )
    )
    runtime = runtime_identity(prefix, cuda, version, paths)
    report = out / "results.xml"
    subprocess.run(
        [
            tools["ctest"]["path"],
            "--test-dir",
            out,
            "--no-tests=error",
            "--output-on-failure",
            "--output-junit",
            report,
            "-j1",
        ],
        env=env,
        check=True,
    )
    receipt = {
        "checkout_head": commit,
        "dirty_at_start": bool(changes),
        "diagnostic_sha256": digest(Path(__file__)),
        "backend": backend,
        "target": args.arch,
        "compiler": compiler_version,
        "build_tools": tools,
        "flags": flags,
        "payload_sha256": digest(payload),
        "tests": verify_results(report, backend),
        "junit_sha256": digest(report),
        **runtime,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(out / "receipt.json")


if __name__ == "__main__":
    main()
