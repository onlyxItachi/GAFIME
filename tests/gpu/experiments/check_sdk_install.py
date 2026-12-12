"""Validate a newly built Linux SDK pilot wheel in a fresh installed environment.

CUDA requires the repaired manylinux wheel. This checks trusted, locally built artifacts. It does not authorize publication.
The production ROCm policy requires its own independent qualification.
"""

import argparse
import ctypes
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import sys
import zipfile

from build_sdk_payload import LOCAL, ROOT, sdk_file
from check_toolchain_prefix import digest, runtime_identity

sys.path.insert(0, str(ROOT / "tests/release_measure"))
import artifact_01_release_composition as composition  # noqa: E402
import installed_payload_smoke as smoke  # noqa: E402


def check_policy(backend, policy):
    if backend == "cuda":
        if policy != smoke.CUDA_BUILD_POLICY:
            raise ValueError("unexpected CUDA build contract")
        return
    # Anchor to the existing payload surfaces and full set of targets.
    # Driver support, platform floors and image provenance require qualification.
    source = ROOT / ".github/scripts/rocm_10_2_0_system_policy.json"
    expected = json.loads(source.read_text(encoding="utf-8"))
    if (
        policy.get("qualification") != LOCAL
        or policy.get("rocm_version") != "10.2"
        or policy.get("userspace_bundled") is not False
        or policy.get("external_runtime", {}).get("required_sonames")
        != ["libamdhip64.so.7"]
        or any(
            policy.get(key) != expected[key]
            for key in (
                "backend",
                "distribution_identity",
                "gfx_targets",
                "platform_tag",
                "precision_abi_version",
                "precision_profiles",
                "wheel_policy",
            )
        )
        or {"driver_compatibility", "build_inputs", "glibc_minimum"} & policy.keys()
    ):
        raise ValueError(
            "expected a local ROCm 10.2 diagnostic, with no release claims"
        )


def expected_runtime(prefix, cuda):
    if prefix == Path("/") or prefix != prefix.resolve(strict=True):
        raise ValueError("use a canonical isolated SDK prefix")
    if cuda:
        names = ("libcudart.so.13",)
    else:
        marker = sdk_file(prefix, ".info/version").read_text(encoding="utf-8").strip()
        if not marker.startswith("10.2."):
            raise ValueError("expected ROCm 10.2")
        names = ("libamdhip64.so.7", "libhsa-runtime64.so.1")
    return {
        path: digest(path)
        for name in names
        for path in (sdk_file(prefix, "lib/" + name).resolve(strict=True),)
    }


def check_loaded_runtime(prefix, cuda, expected, version, paths):
    runtime = runtime_identity(prefix, cuda, version, sorted(paths))
    if not set(map(str, expected)).issubset(paths) or runtime[
        "loaded_libraries_sha256"
    ] != {path.name: sha for path, sha in expected.items()}:
        raise ValueError("loaded runtime differs from the selected SDK libraries")
    return runtime


def run(backend, prefix, wheel):
    expected = expected_runtime(prefix, backend == "cuda")
    payload = smoke.PAYLOADS[backend]
    if any(os.environ.get(p["env"]) for p in smoke.PAYLOADS.values()):
        raise ValueError("unset vendor library overrides before import")
    package = payload["package"]
    (artifact,) = composition._discover_artifacts(wheel)
    version = metadata.version("gafime")
    if metadata.version(payload["distribution"]) != version:
        raise ValueError("payload version differs from installed Core")
    composition._assert_common_metadata(artifact, version)
    composition._assert_payload_wheel(artifact, payload["distribution"])
    if backend == "cuda":
        composition._assert_cuda_system_wheel(artifact)
    module = import_module(package)
    directory = Path(module.__file__).resolve().parent
    data = directory / "build_policy.json"
    library = directory / f"lib{package}.so"
    with zipfile.ZipFile(wheel) as archive:
        for path in (library, data):
            if path.is_symlink() or path.read_bytes() != archive.read(
                f"{package}/{path.name}"
            ):
                raise ValueError(f"installed file does not match wheel: {path.name}")
    policy = json.loads(data.read_text(encoding="utf-8"))
    check_policy(backend, policy)
    core = import_module("gafime")
    smoke._assert_installed(core, ROOT, "gafime")
    smoke._assert_installed(module, ROOT, package)
    import_module("gafime._payloads").discover_payloads(backend)
    if Path(os.environ[payload["env"]]).resolve(strict=True) != library:
        raise ValueError("wrong runtime selected")
    smoke._assert_package_helpers(module, directory, library)
    smoke._assert_payload_separation(backend, payload)
    smoke._assert_exported_symbols(library, backend)
    if backend == "rocm":
        smoke._assert_linux_rocm_runtime(library, directory, policy)
    else:
        smoke._assert_cuda_distribution_surface(library)
    declared = core.backend_capabilities(backend, probe=False).payload_build_policy
    if declared.source != "package" or declared.value != policy:
        raise ValueError("public build information differs from installed policy")
    smoke._assert_numeric_route_abi(library, backend)
    smoke._assert_public_precision_capabilities(core, backend, probe=True)
    smoke._exercise_distributed_profiles(core, backend)
    # Verify the actual runtime and HSA paths in the process doing the work.
    cuda = backend == "cuda"
    handle = ctypes.CDLL(str(library))
    query = getattr(handle, "cudaRuntimeGetVersion" if cuda else "hipRuntimeGetVersion")
    query.argtypes = [ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    result = ctypes.c_int()
    if query(ctypes.byref(result)) != 0:
        raise RuntimeError("runtime version query failed")
    maps = Path("/proc/self/maps").read_text().splitlines()
    paths = {line.split(maxsplit=5)[5] for line in maps if "/" in line}
    runtime = check_loaded_runtime(prefix, cuda, expected, result.value, paths)
    return dict(
        qualification=LOCAL,
        backend=backend,
        package_version=version,
        python=sys.version.split()[0],
        wheel_sha256=digest(wheel),
        library_sha256=digest(library),
        **runtime,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("prefix", type=Path)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    result = run(
        args.backend, args.prefix.resolve(strict=True), args.wheel.resolve(strict=True)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
