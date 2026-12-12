"""Host controls for the opt-in SDK diagnostic. No accelerator or SDK needed."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from check_toolchain_prefix import (
    build_environment,
    build_tools,
    runtime_identity,
    verify_results,
)


def test_runtime_must_match_prefix_and_reported_version(tmp_path: Path) -> None:
    prefix = tmp_path / "isolated"
    prefix.mkdir()
    payload = prefix / "libcudart.so.13"
    payload.write_bytes(b"test")
    paths = [str(payload)]
    assert runtime_identity(prefix, True, 13050, paths)["runtime_api_version"] == 13050
    with pytest.raises(ValueError, match="13.5"):
        runtime_identity(prefix, True, 13030, paths)
    with pytest.raises(ValueError, match="one libcudart"):
        runtime_identity(prefix, True, 13050, [])
    other = tmp_path / "libcudart.so.13"
    payload.rename(other)
    with pytest.raises(ValueError, match="one libcudart"):
        runtime_identity(prefix, True, 13050, [str(other)])
    payload.symlink_to(other)
    with pytest.raises(ValueError, match="one libcudart"):
        runtime_identity(prefix, True, 13050, paths)


def test_rocm_requires_both_hip_and_hsa(tmp_path: Path) -> None:
    paths = []
    for name in ("libamdhip64.so.7", "libhsa-runtime64.so.1"):
        path = tmp_path / name
        paths.append(str(path))
        path.touch()
    result = runtime_identity(tmp_path, False, 71726434, paths)
    assert len(result["loaded_libraries_sha256"]) == 2
    with pytest.raises(ValueError, match="one libhsa"):
        runtime_identity(tmp_path, False, 71726434, paths[:1])
    with pytest.raises(ValueError, match="HIP 7.17"):
        runtime_identity(tmp_path, False, 70200000, paths)


@pytest.mark.parametrize("failure", ["<skipped/>", "<failure/>", "<error/>"])
def test_no_partial_device_results(tmp_path: Path, failure: str) -> None:
    report = tmp_path / "report.xml"
    base = '<testcase name="gafime_cuda_precision_abi_smoke" status="run"/>'
    base += '<testcase name="gafime_cuda_resident_recipe_pearson" status="run"/>'
    report.write_text(f"<testsuite>{base}</testsuite>")
    with pytest.raises(ValueError):
        verify_results(report, "cuda")
    export = '<testcase name="gafime_cuda_recipe_device_export" status="run">'
    report.write_text(f"<testsuite>{base}{export}{failure}</testcase></testsuite>")
    with pytest.raises(ValueError):
        verify_results(report, "cuda")
    report.write_text(f"<testsuite>{base}{export}</testcase></testsuite>")
    assert len(verify_results(report, "cuda")) == 3


def test_build_tool_receipt_uses_configured_commands(tmp_path: Path) -> None:
    cache = tmp_path / "CMakeCache.txt"
    cache.write_text(
        "".join(
            f"CMAKE_{key}:FILEPATH={sys.executable}\n"
            for key in ("COMMAND", "CTEST_COMMAND", "MAKE_PROGRAM", "CXX_COMPILER")
        )
    )
    base = cache.read_text()
    for invalid in ("", "CMAKE_CUDA_HOST_COMPILER:FILEPATH=/wrong/g++\n"):
        cache.write_text(base + invalid)
        with pytest.raises(ValueError, match="CUDA host compiler"):
            build_tools(cache, dict(os.environ), sys.executable)
    cache.write_text(base + f"CMAKE_CUDA_HOST_COMPILER:FILEPATH={sys.executable}\n")
    tools = build_tools(cache, dict(os.environ), sys.executable)
    assert set(tools) == {"cmake", "ctest", "ninja", "cxx", "nvcc_host"}
    for tool in tools.values():
        assert tool["path"] == sys.executable
        assert tool["version"].startswith("Python ")
        assert len(tool["sha256"]) == 64
    other = cache.read_text().split("\n", 1)[1]
    for bad in ("", "CMAKE_COMMAND:FILEPATH=relative/cmake\n"):
        cache.write_text(bad + other)
        with pytest.raises(ValueError, match="absolute build tool"):
            build_tools(cache, dict(os.environ), None)


def test_child_ignores_inherited_nvcc_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = (
        "CUDACXX",
        "CUDAHOSTCXX",
        "CUDAARCHS",
        "NVCC_CCBIN",
        "NVCC_APPEND_FLAGS",
        "NVCC_PREPEND_FLAGS",
        "CMAKE_CUDA_COMPILER_LAUNCHER",
        "CMAKE_CUDA_LINKER_LAUNCHER",
    )
    for key in keys:
        monkeypatch.setenv(key, "/bogus/override")
    monkeypatch.setenv("CXX", "/host/c++")
    env = build_environment()
    assert env["CXX"] == "/host/c++"
    assert all(key not in env for key in keys)
    assert all(os.environ[key] == "/bogus/override" for key in keys)
