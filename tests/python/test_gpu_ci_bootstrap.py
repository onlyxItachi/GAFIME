from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github" / "scripts"
HELPER = "provision_gpu_rpms.sh"
MANIFESTS = {"cuda": "cuda_13_5_rpms.sha256", "rocm": "rocm_10_2_0_rpms.sha256"}
AMD_KEY = "090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd"
KEY_SHA256 = "27e46a2d43e125859fb8a62c3b75bf798aeb95fa6f7d9bf790c1167ed9a0b39c"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux CI bootstrap")


def _fixture_bytes(name: str) -> bytes:
    return f"GPU bootstrap fixture: {name}".encode()


@pytest.fixture(params=["cuda", "rocm"])
def backend(request):
    return request.param


@pytest.fixture
def bootstrap(tmp_path: Path, backend):
    # No command in this harness can install packages or write system paths.
    scripts = tmp_path / "checkout with spaces" / ".github" / "scripts"
    scripts.mkdir(parents=True)
    key_name = "D42D0685.pub" if backend == "cuda" else "packages.gpg"
    helper = (
        (SCRIPTS / HELPER)
        .read_text()
        .replace(
            KEY_SHA256 if backend == "cuda" else AMD_KEY,
            hashlib.sha256(_fixture_bytes(key_name)).hexdigest(),
        )
    )
    (scripts / HELPER).write_text(helper)
    names = [
        line.split()[1]
        for line in (SCRIPTS / MANIFESTS[backend]).read_text().splitlines()
    ]
    (scripts / MANIFESTS[backend]).write_text(
        "".join(
            f"{hashlib.sha256(_fixture_bytes(name)).hexdigest()}  {name}\n"
            for name in names
        )
    )
    mock_bin = tmp_path / "mock-bin"
    mock_bin.mkdir()
    mock = mock_bin / "mock-command"
    mock.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json
import os
from pathlib import Path
import sys

command = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["GPU_TEST_EVENTS"], "a") as stream:
    stream.write(json.dumps({"command": command, "args": args}) + "\n")
failure = os.environ.get("GPU_TEST_FAIL", "")
if failure == command or (failure == "signature" and command == "rpm" and "--checksig" in args):
    sys.exit(7)
if command == "curl":
    name = args[-1].rsplit("/", 1)[-1]
    if os.environ["GPU_TEST_BACKEND"] == "cuda":
        prefix="https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/"
    elif name == "packages.gpg":
        prefix="https://stable.repo.amd.com/rocm/gpg/"
    else:
        prefix="https://stable.repo.amd.com/rocm/core/packages/rhel8/x86_64/"
    assert args[-1] == prefix + name
    data = f"GPU bootstrap fixture: {name}".encode()
    if os.environ.get("GPU_TEST_CORRUPT") == name:
        data += b"corruption"
    Path(args[args.index("--output") + 1]).write_bytes(data)
elif command == "sha256sum":
    os.execv(os.environ["GPU_TEST_REAL_SHA256SUM"], ["sha256sum", *args])
elif command == "rpm" and "--checksig" in args:
    if failure == "unsigned":
        print("Payload SHA256 digest: OK")
    else:
        key = "d42d0685" if os.environ["GPU_TEST_BACKEND"] == "cuda" else "6c5bb456"
        if failure == "wrong_signer":
            key = "deadbeef"
        print(f"Header V4 RSA/SHA512 Signature, key ID {key}: OK")
elif command not in ("rpm", "dnf", "ln"):
    raise AssertionError(command)
"""
    )
    mock.chmod(0o755)
    for command in ("curl", "sha256sum", "rpm", "dnf", "ln"):
        (mock_bin / command).symlink_to(mock)
    events = tmp_path / "events.jsonl"
    checks = tmp_path / "file-checks.txt"
    download_root = tmp_path / "downloads"
    download_root.mkdir()
    env = dict(
        os.environ, PATH=f"{mock_bin}:{os.environ['PATH']}", TMPDIR=str(download_root)
    )
    env.update(
        GPU_TEST_EVENTS=str(events),
        GPU_TEST_BACKEND=backend,
        GPU_TEST_FILE_CHECKS=str(checks),
        GPU_TEST_REAL_SHA256SUM=shutil.which("sha256sum") or "/usr/bin/sha256sum",
    )
    wrapper = r"""
test() {
    if [[ "${2:-}" == /usr/local/cuda-13.5/* || "${2:-}" == /opt/rocm/core-10.2/* ]]; then
        printf '%s\n' "$2" >> "$GPU_TEST_FILE_CHECKS"
        [[ "$2" != "${GPU_TEST_MISSING_COMPONENT:-}" ]]
    else
        builtin test "$@"
    fi
}
export -f test
exec bash "$1" "$GPU_TEST_BACKEND"
"""

    def run(**overrides: str):
        result = subprocess.run(
            ["bash", "-c", wrapper, "bootstrap-test", str(scripts / HELPER)],
            env=dict(env, **overrides),
            capture_output=True,
            text=True,
            timeout=30,
        )
        calls = (
            [json.loads(line) for line in events.read_text().splitlines()]
            if events.exists()
            else []
        )
        assert not list(download_root.iterdir()), (
            "bootstrap must clean its own temporary downloads"
        )
        return result, calls

    return scripts, names, checks, run


def test_bootstrap_verifies_every_package_before_explicit_local_install(
    bootstrap, backend
):
    _scripts, names, checks, run = bootstrap
    result, calls = run()
    assert result.returncode == 0, result.stderr
    assert len(names) == (13 if backend == "cuda" else 6)
    downloads = [call for call in calls if call["command"] == "curl"]
    assert {call["args"][-1].rsplit("/", 1)[-1] for call in downloads} == {
        *names,
        "D42D0685.pub" if backend == "cuda" else "packages.gpg",
    }
    hashes = [i for i, call in enumerate(calls) if call["command"] == "sha256sum"]
    imports = [
        i
        for i, call in enumerate(calls)
        if call["command"] == "rpm" and "--import" in call["args"]
    ]
    signatures = [
        i
        for i, call in enumerate(calls)
        if call["command"] == "rpm" and "--checksig" in call["args"]
    ]
    installs = [i for i, call in enumerate(calls) if call["command"] == "dnf"]
    assert (
        len(hashes) == 2
        and len(imports) == 1
        and len(signatures) == len(names)
        and len(installs) == 1
    )
    assert max(hashes) < imports[0] < min(signatures) <= max(signatures) < installs[0]
    args = calls[installs[0]]["args"]
    assert args[:6] == [
        "--disablerepo=cuda*",
        "--disablerepo=rocm*",
        "--setopt=localpkg_gpgcheck=1",
        "--setopt=install_weak_deps=False",
        "install",
        "-y",
    ]
    paths = args[6 : 6 + len(names)]
    assert len(paths) == len(names) and {Path(path).name for path in paths} == set(
        names
    )
    assert all(Path(path).is_absolute() for path in paths)
    if backend == "rocm":
        assert args[6 + len(names) :] == [
            "libstdc++-devel-8.5.0-31.el8_10.alma.1.x86_64"
        ]
        assert len(checks.read_text().splitlines()) == 8
        assert not any(call["command"] == "ln" for call in calls)
        return
    assert len(args) == 6 + len(names)
    assert len(checks.read_text().splitlines()) == 12
    assert calls[-1] == {
        "command": "ln",
        "args": ["-sfn", "/usr/local/cuda-13.5", "/usr/local/cuda"],
    }


@pytest.mark.parametrize(
    "failure", ["curl", "rpm", "signature", "unsigned", "wrong_signer"]
)
def test_bootstrap_does_not_install_unverified_inputs(bootstrap, failure):
    _scripts, _names, _checks, run = bootstrap
    result, calls = run(GPU_TEST_FAIL=failure)
    assert result.returncode != 0
    assert not any(call["command"] in ("dnf", "ln") for call in calls)


@pytest.mark.parametrize("corrupt_key", [True, False])
def test_bootstrap_rejects_checksum_mismatch_before_key_import(
    bootstrap, backend, corrupt_key
):
    _scripts, names, _checks, run = bootstrap
    key = "D42D0685.pub" if backend == "cuda" else "packages.gpg"
    filename = key if corrupt_key else names[-1]
    result, calls = run(GPU_TEST_CORRUPT=filename)
    assert result.returncode != 0
    assert not any(call["command"] in ("rpm", "dnf", "ln") for call in calls)


@pytest.mark.parametrize(
    "change", ["missing", "empty", "duplicate", "path", "hash", "extra"]
)
def test_bootstrap_rejects_bad_manifest_before_download(bootstrap, change, backend):
    scripts, _names, _checks, run = bootstrap
    manifest = scripts / MANIFESTS[backend]
    lines = manifest.read_text().splitlines()
    if change == "missing":
        lines.pop()
    elif change == "empty":
        lines = []
    elif change == "duplicate":
        lines[-1] = lines[0]
    elif change == "path":
        lines[0] = lines[0].replace("  ", "  ../")
    elif change == "hash":
        lines[0] = "not-a-sha256  " + lines[0].split()[1]
    else:
        lines[0] += " extra-field"
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""))
    result, calls = run()
    assert result.returncode != 0
    assert calls == []


def test_bootstrap_propagates_install_failure_without_toolkit_link(bootstrap):
    _scripts, _names, _checks, run = bootstrap
    result, calls = run(GPU_TEST_FAIL="dnf")
    assert result.returncode != 0
    assert not any(call["command"] == "ln" for call in calls)


def test_bootstrap_missing_manifest_fails_before_download(bootstrap, backend):
    scripts, _names, _checks, run = bootstrap
    (scripts / MANIFESTS[backend]).unlink()
    result, calls = run()
    assert result.returncode != 0
    assert "missing RPM checksum manifest" in result.stderr
    assert calls == []


@pytest.mark.parametrize(
    "component",
    [
        ("bin/nvdisasm", "lib/llvm/bin/llvm-readelf"),
        ("include/crt/host_config.h", "include/hip/hip_runtime.h"),
        ("lib64/libcudart.so.13", "lib/libamdhip64.so.7"),
    ],
)
def test_bootstrap_rejects_missing_installed_components(bootstrap, backend, component):
    _scripts, _names, _checks, run = bootstrap
    path = (
        "/usr/local/cuda-13.5/" + component[0]
        if backend == "cuda"
        else "/opt/rocm/core-10.2/" + component[1]
    )
    result, calls = run(GPU_TEST_MISSING_COMPONENT=path)
    assert result.returncode != 0
    assert "missing " in result.stderr
    assert not any(call["command"] == "ln" for call in calls)


@pytest.mark.parametrize("change", ["partial", "repinned"])
def test_release_gate_requires_full_pinned_bootstrap(tmp_path: Path, backend, change):
    namespace = runpy.run_path(
        str(ROOT / "tests/release_measure/artifact_01_release_composition.py")
    )
    check = namespace["_assert_gpu_ci_bootstrap"]
    check(ROOT)
    scripts = tmp_path / ".github" / "scripts"
    scripts.mkdir(parents=True)
    for name in (HELPER, *MANIFESTS.values()):
        shutil.copyfile(SCRIPTS / name, scripts / name)
    manifest = scripts / MANIFESTS[backend]
    if change == "partial":
        manifest.write_text("\n".join(manifest.read_text().splitlines()[:-1]) + "\n")
    else:
        manifest.write_text("0" * 64 + manifest.read_text()[64:])
    with pytest.raises(AssertionError, match="complete (13|6)-RPM"):
        check(tmp_path)


@pytest.mark.parametrize(
    "removed",
    ["rpm --checksig --verbose", "--setopt=localpkg_gpgcheck=1", KEY_SHA256, AMD_KEY],
)
def test_release_gate_rejects_bootstrap_verification_drift(
    tmp_path: Path, removed: str
):
    namespace = runpy.run_path(
        str(ROOT / "tests/release_measure/artifact_01_release_composition.py")
    )
    scripts = tmp_path / ".github" / "scripts"
    scripts.mkdir(parents=True)
    for name in MANIFESTS.values():
        shutil.copyfile(SCRIPTS / name, scripts / name)
    (scripts / HELPER).write_text(
        (SCRIPTS / HELPER).read_text().replace(removed, "REMOVED")
    )
    with pytest.raises(AssertionError, match="lost verified provisioning"):
        namespace["_assert_gpu_ci_bootstrap"](tmp_path)


@pytest.mark.parametrize(
    "workflow_name,job",
    [
        ("build_wheels.yml", "validate_rocm_payload_wheels"),
        ("publish_release.yml", "verify_public_rocm_install"),
    ],
)
@pytest.mark.parametrize(
    "pin",
    [
        "CUDA_CUDART_VERSION: '13.5.37'",
        "bash /project/.github/scripts/provision_gpu_rpms.sh rocm",
        "export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib",
    ],
)
def test_linux_gpu_checks_reject_build_publish_drift(workflow_name, job, pin):
    namespace = runpy.run_path(
        str(ROOT / "tests/release_measure/artifact_01_release_composition.py")
    )
    check = namespace["_assert_linux_gpu_runtime_inputs"]
    workflow = (ROOT / ".github/workflows" / workflow_name).read_text()
    check(workflow, job)
    with pytest.raises(AssertionError, match="verification must"):
        check(workflow.replace(pin, "removed"), job)


def test_release_gate_rejects_windows_provisioning_drift():
    namespace = runpy.run_path(
        str(ROOT / "tests/release_measure/artifact_01_release_composition.py")
    )
    workflow = (ROOT / ".github/workflows/build_wheels.yml").read_text()
    check = namespace["_assert_build_workflow"]
    check(workflow)
    for pin in ("toolset: '14.52'", "--with-inspection-tools", "_MSC_VER != 1952"):
        with pytest.raises(AssertionError, match="Windows CUDA builds must verify"):
            check(workflow.replace(pin, "removed"))
