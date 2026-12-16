"""CPU-only controls. Exercise the real stager without invoking a compiler."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import sys

import pytest

import build_sdk_payload as pilot

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="Linux x86_64 SDK diagnostic",
)


def fake_prefix(tmp_path: Path, backend: str) -> Path:
    sdk = tmp_path / "sdk"
    if backend == "cuda":
        files = {
            "bin/nvcc": "#!/bin/sh\necho 'release 13.5, V13.5.37'\n",
            "include/cuda.h": "#define CUDA_VERSION 13050\n",
            "lib/libcudart.so.13": "",
        }
    else:
        files = {
            ".info/version": "10.2.0\n",
            "bin/hipcc": "#!/bin/sh\necho 'HIP version: 7.17.0'\necho 'AMD clang version 24.0'\n",
            "lib/llvm/bin/clang++": "",
            "lib/libamdhip64.so.7": "",
            "lib/libhsa-runtime64.so.1": "",
        }
    for name, data in files.items():
        path = sdk / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        if name.startswith("bin/"):
            path.chmod(0o700)
    return sdk


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_stage_and_build_boundary(tmp_path, monkeypatch, backend):
    prefix = fake_prefix(tmp_path, backend)
    out = tmp_path / "local"
    for name in (
        "HIPCC_COMPILE_FLAGS_APPEND",
        "NVCC_APPEND_FLAGS",
        "GAFIME_ROCM_ARCHS",
        "CFLAGS",
        "GIT_DIR",
        "LD_PRELOAD",
        "PYTHONPATH",
        "PATH",
    ):
        monkeypatch.setenv(name, "/ambient")
    run = subprocess.run

    def intercept(command, **kwargs):
        if "-m" not in command:
            return run(command, **kwargs)
        # Stop at the real PEP 517 command, before creating any packages.
        assert command == [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "build",
            "--no-isolation",
            "--outdir",
            out / "dist",
            out / "stage",
        ]
        env = kwargs["env"]
        assert kwargs["check"] and kwargs["cwd"] == out
        assert all("/ambient" not in value for value in env.values())
        assert env["PATH"].split(":")[0] == str(prefix / "bin")
        assert env["HOME"] == str(out / "home")
        assert env["MAKEFLAGS"] == "-j2"
        assert env["PIP_NO_INDEX"] == "1"
        if backend == "cuda":
            assert env["CUDA_HOME"] == str(prefix)
            assert "--threads=1" in env["NVCC_PREPEND_FLAGS"]
            assert "GAFIME_ROCM_ARCHS" not in env
        else:
            assert env["HIP_PATH"] == env["ROCM_PATH"] == str(prefix)
            assert env["GAFIME_ROCM_ARCHS"] == "linux-release"
            assert "NVCC_PREPEND_FLAGS" not in env
        raise subprocess.CalledProcessError(8, command)

    monkeypatch.setattr(subprocess, "run", intercept)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        pilot.build(backend, prefix, out)
    assert exc.value.returncode == 8
    assert not (out / "receipt.json").exists()
    stage = out / "stage"
    policy_path = stage / f"gafime_{backend}/build_policy.json"
    policy = json.loads(policy_path.read_bytes())
    readme = (stage / "README.md").read_text()
    if backend == "cuda":
        assert policy["cuda_architectures"] == [
            "75",
            "80",
            "86",
            "89",
            "90",
            "100",
            "120",
        ]
        assert policy["cuda_runtime_libraries"]["linux"] == "libcudart.so.13"
        assert "qualification" not in policy
    else:
        release = json.loads(
            (pilot.STAGER.parent / "rocm_10_2_0_system_policy.json").read_bytes()
        )
        assert policy["gfx_targets"] == release["gfx_targets"]
        assert policy["qualification"] == "local-sdk-diagnostic-only"
        assert policy["rocm_version"] == "10.2"
        assert policy["userspace_bundled"] is False
        assert policy["external_runtime"]["required_sonames"] == ["libamdhip64.so.7"]
        assert "7.2." not in policy_path.read_text() + readme
        assert "10.2" in readme and "Not for distribution" in readme
        assert {"driver_compatibility", "build_inputs", "glibc_minimum"}.isdisjoint(
            policy
        )


@pytest.mark.parametrize(
    ("backend", "file", "value"),
    [
        ("cuda", "include/cuda.h", "#define CUDA_VERSION 13030"),
        ("cuda", "bin/nvcc", "#!/bin/sh\necho 'release 13.50,'"),
        ("rocm", ".info/version", "10.20.0"),
        ("rocm", "bin/hipcc", "#!/bin/sh\necho 'HIP version: 7.2.0'"),
    ],
)
def test_version_mismatch(tmp_path, backend, file, value):
    prefix = fake_prefix(tmp_path, backend)
    (prefix / file).write_text(value)
    with pytest.raises(ValueError, match="expected"):
        pilot.sdk_environment(backend, prefix, tmp_path)


@pytest.mark.parametrize(
    ("backend", "path"),
    [
        ("cuda", "bin/nvcc"),
        ("cuda", "lib/libcudart.so.13"),
        ("rocm", "lib/llvm/bin/clang++"),
        ("rocm", "lib/libamdhip64.so.7"),
    ],
)
def test_sdk_symlink_escape(tmp_path, backend, path):
    prefix = fake_prefix(tmp_path, backend)
    outside = tmp_path / "external"
    (prefix / path).rename(outside)
    (prefix / path).symlink_to(outside)
    with pytest.raises(ValueError, match="inside SDK prefix"):
        pilot.sdk_environment(backend, prefix, tmp_path)


def test_only_fresh_separate_output(tmp_path):
    sdk = fake_prefix(tmp_path, "cuda")
    with pytest.raises(ValueError, match="separate output"):
        pilot.build("cuda", sdk, sdk / "output")
    stage = tmp_path / "stage"
    stage.mkdir()
    sentinel = stage / "existing"
    sentinel.touch()
    with pytest.raises(FileExistsError):
        pilot.build("cuda", sdk, tmp_path)
    with pytest.raises(FileExistsError):
        pilot.stage_payload("cuda", tmp_path, {})
    assert sentinel.is_file()
