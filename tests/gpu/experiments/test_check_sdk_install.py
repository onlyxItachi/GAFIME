"""Host controls for the installed-wheel probe. No SDK required."""

from pathlib import Path
import pytest

import check_sdk_install as check


def library(base: Path, name: str) -> Path:
    path = base / "lib" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    return path


def test_root_and_sibling_library_rejected(tmp_path):
    with pytest.raises(ValueError, match="isolated"):
        check.expected_runtime(Path("/"), True)
    name = "libcudart.so.13"
    correct = library(tmp_path, name)
    sibling = library(tmp_path / "other", name)
    expected = check.expected_runtime(tmp_path, True)
    check.check_loaded_runtime(tmp_path, True, expected, 13050, {str(correct)})
    # Same bytes inside the prefix but a different SDK.
    with pytest.raises(ValueError, match="selected SDK"):
        check.check_loaded_runtime(tmp_path, True, expected, 13050, {str(sibling)})
    correct.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="selected SDK"):
        check.check_loaded_runtime(tmp_path, True, expected, 13050, {str(correct)})


def test_hip_version_and_hsa_pair(tmp_path):
    hip = library(tmp_path, "libamdhip64.so.7")
    hsa = library(tmp_path, "libhsa-runtime64.so.1")
    version = tmp_path / ".info/version"
    version.parent.mkdir()
    version.write_text("7.2.3")
    with pytest.raises(ValueError, match="10.2"):
        check.expected_runtime(tmp_path, False)
    version.write_text("10.2.0")
    expected = check.expected_runtime(tmp_path, False)
    check.check_loaded_runtime(
        tmp_path, False, expected, 71726434, {str(hip), str(hsa)}
    )
    other = library(tmp_path / "other", hsa.name)
    with pytest.raises(ValueError, match="selected SDK"):
        check.check_loaded_runtime(
            tmp_path, False, expected, 71726434, {str(hip), str(other)}
        )
