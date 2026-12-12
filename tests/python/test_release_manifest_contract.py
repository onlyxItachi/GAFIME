from __future__ import annotations

import copy
from email.message import Message
from fnmatch import fnmatchcase
from importlib.metadata import requires
import json
import os
from pathlib import Path
import sys
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[2]
RELEASE_MEASURE = ROOT / "tests" / "release_measure"
sys.path.insert(0, str(RELEASE_MEASURE))

import artifact_01_release_composition as artifact_gate  # noqa: E402
from release_manifest import load_release_manifest, render_release_matrix  # noqa: E402
from release_version import ReleaseVersion, validate_project_versions  # noqa: E402


def test_manifest_derives_bundle_count_and_generated_document() -> None:
    manifest = load_release_manifest(ROOT)
    manifest_text = (ROOT / ".github" / "release-artifacts.json").read_text(
        encoding="utf-8"
    )

    wheel_count = sum(
        len(wheel.python_versions)
        for distribution in manifest.standard_distributions
        for wheel in distribution.wheels
    )
    sdist_count = len(manifest.standard_distributions)
    assert manifest.supported_python == ("3.11", "3.12", "3.13", "3.14", "3.15")
    assert (wheel_count, sdist_count) == (40, 3)
    assert manifest.standard_artifact_count == sum(
        distribution.artifact_count for distribution in manifest.standard_distributions
    )
    assert manifest.standard_artifact_count == wheel_count + sdist_count
    assert "validation_limit" not in manifest_text
    assert (ROOT / "docs" / "releases" / "release-artifact-matrix.md").read_text(
        encoding="utf-8"
    ) == render_release_matrix(manifest)


def test_windows_arm64_uses_full_cpython_nuget_matrix() -> None:
    manifest = load_release_manifest(ROOT)
    windows_arm = next(
        wheel
        for wheel in manifest.distribution("gafime").wheels
        if wheel.platform == "win_arm64"
    )
    workflow = (ROOT / ".github" / "workflows" / "build_wheels.yml").read_text(
        encoding="utf-8"
    )
    builder = artifact_gate._workflow_job_block(workflow, "build_arm_windows_wheels")
    validator = artifact_gate._workflow_job_block(
        workflow, "validate_windows_arm_wheel"
    )
    provisioner = (
        ROOT / ".github" / "scripts" / "provision_windows_arm64_python.py"
    ).read_text(encoding="utf-8")

    assert windows_arm.python_versions == manifest.supported_python
    assert "CIBW_BUILD: ${{ env.CIBW_BUILD }}" in builder
    assert "CIBW_TEST_COMMAND:" in builder
    assert "--identifier cp311-win_arm64" in builder
    for version in manifest.supported_python:
        identifier = f"cp{version.replace('.', '')}-win_arm64"
        assert identifier in validator
    assert "pythonarm64" in provisioner
    assert "install_cpython" in provisioner
    assert "from cibuildwheel.venv import virtualenv" in provisioner
    assert "python -m virtualenv" not in workflow
    assert "\n          fi\n" not in validator
    assert "cibuildwheel==4.4.0" in builder
    assert "cibuildwheel==4.4.0" in validator


def test_rocm_loop_rejects_split_or_reordered_matrix() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build_wheels.yml").read_text(
        encoding="utf-8"
    )
    for replacement in ("cp314\n                cp315", "cp315 cp314"):
        mutated = workflow.replace("cp314 cp315; do", f"{replacement}; do")
        assert mutated != workflow
        with pytest.raises(AssertionError, match="ROCm install loop"):
            artifact_gate._assert_build_workflow(mutated)


def test_workflow_artifact_drift_names_distribution_and_platform() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build_wheels.yml").read_text(
        encoding="utf-8"
    )
    mutated = workflow.replace(
        "artifact: cibw-cuda-windows-wheels",
        "artifact: stale-cuda-windows-wheels",
        1,
    )
    assert mutated != workflow

    with pytest.raises(
        AssertionError,
        match=r"gafime-cuda/win_amd64 artifact .* "
        r"is absent from build_cuda_payload_wheels",
    ):
        artifact_gate._assert_release_manifest_workflow(mutated)


def test_cuda_linux_validation_accepts_auditwheel_multi_platform_tag() -> None:
    manifest = load_release_manifest(ROOT)
    cuda_linux = manifest.distribution("gafime-cuda").wheels[0]
    repaired_wheel = (
        "gafime_cuda-1.0.0b2-cp311-cp311-"
        "manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"
    )

    assert fnmatchcase(repaired_wheel, cuda_linux.filename_pattern("3.11"))


def test_optional_dependency_drift_names_distribution_and_extra() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mutated = copy.deepcopy(project)
    mutated["project"]["optional-dependencies"]["metal"] = [
        "gafime-metal==0; platform_system == 'Darwin'"
    ]

    with pytest.raises(AssertionError, match=r"release manifest backend extras"):
        artifact_gate._assert_release_manifest_pyproject(
            mutated, project["project"]["version"]
        )


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize(
    "headers", [(), (">=3.10",), (">=3.12",), (">=3.11", ">=3.11")]
)
def test_artifact_requires_manifest_python_floor(
    kind: str, headers: tuple[str, ...]
) -> None:
    metadata = Message()
    metadata["License-Expression"] = artifact_gate.LICENSE_EXPRESSION
    metadata["License-File"] = "LICENSE"
    metadata["Requires-Dist"] = "gafime==1.0.0"
    artifact = artifact_gate.Artifact(
        path=Path("payload"),
        kind=kind,
        distribution="gafime-cuda",
        version="1.0.0",
        metadata=metadata,
        members=frozenset({"LICENSE"}),
    )
    for header in headers:
        metadata["Requires-Python"] = header
    with pytest.raises(AssertionError, match="Requires-Python"):
        artifact_gate._assert_common_metadata(artifact, "1.0.0")
    del metadata["Requires-Python"]
    metadata["Requires-Python"] = ">=3.11"
    artifact_gate._assert_common_metadata(artifact, "1.0.0")


def test_core_builder_rejects_stale_tooling_or_opt_in_extension_features() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    artifact_gate._assert_release_manifest_pyproject(project, version)

    stale = copy.deepcopy(project)
    stale["build-system"]["requires"] = ["maturin>=1.7,<2"]
    with pytest.raises(AssertionError, match="PEP 517"):
        artifact_gate._assert_release_manifest_pyproject(stale, version)

    for feature in (
        "pyo3/extension-module",
        "pyo3/abi3",
        "local-resident-recipe-experiment",
    ):
        project["tool"]["maturin"]["features"] = [feature]
        with pytest.raises(AssertionError, match="extension linkage"):
            artifact_gate._assert_release_manifest_pyproject(project, version)


POLARS_MODERN = "polars>=2.2,<3"


@pytest.mark.parametrize(
    "bad_requirements",
    (
        [],
        ["polars>=1.3,<2"],
        ["polars>=2.0,<3"],
        ["polars>=2.2"],
        ["polars>=2.2,<3; python_full_version >= '3.11'"],
        [
            "polars>=1.3,<2; python_full_version < '3.11'",
            "polars>=2.2,<3; python_full_version >= '3.11'",
        ],
        [POLARS_MODERN, POLARS_MODERN],
        [POLARS_MODERN, "polars[rt64]>=2.2,<3"],
        [POLARS_MODERN, "polars>=2.2,<3; sys_platform != 'win32'"],
    ),
)
def test_polars_dependency_profile_drift_is_rejected(
    bad_requirements: list[str],
) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project["project"]["dependencies"] = bad_requirements

    with pytest.raises(AssertionError, match=r"Polars package profile"):
        artifact_gate._assert_release_manifest_pyproject(
            project, project["project"]["version"]
        )


@pytest.mark.parametrize(
    "requirements",
    (
        [POLARS_MODERN],
        ["Polars (<3, >=2.2)"],
    ),
)
def test_polars_dependency_accepts_metadata_specifier_order(
    requirements: list[str],
) -> None:
    artifact_gate._assert_polars_package_profiles(requirements, "test metadata")


def test_source_polars_dependency_profiles_are_complete() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    artifact_gate._assert_polars_package_profiles(
        project["project"]["dependencies"], "pyproject.toml"
    )


@pytest.mark.skipif(
    os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1",
    reason="installed artifact metadata is exercised by the installed wheel suite",
)
def test_installed_polars_dependency_profiles_match_source() -> None:
    artifact_gate._assert_polars_package_profiles(
        requires("gafime") or [], "installed Core"
    )


def test_polars_package_profile_requires_an_installed_probe() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build_wheels.yml").read_text(
        encoding="utf-8"
    )
    mutated = workflow.replace("--check-polars-profile", "")
    assert mutated != workflow
    with pytest.raises(
        AssertionError, match="validate_windows_arm_wheel must .* probe"
    ):
        artifact_gate._assert_polars_profile_jobs(
            mutated, ("validate_windows_arm_wheel",)
        )


def test_release_tag_uses_semver_while_artifacts_use_pep440() -> None:
    release = validate_project_versions(ROOT)

    artifact_gate._assert_release_tag(
        ROOT,
        release,
        f"refs/tags/{release.tag}",
        None,
        False,
    )
    with pytest.raises(AssertionError, match="canonical SemVer tag|must equal"):
        artifact_gate._assert_release_tag(
            ROOT,
            release,
            f"refs/tags/{release.tag}-unexpected",
            None,
            False,
        )


@pytest.mark.parametrize(
    "semver",
    ("1.0.0-alpha.0", "1.0.0-beta.2", "1.0.0-rc.3", "1.0.0", "1.0.1"),
)
def test_release_tag_mapping_preserves_prerelease_and_stable_rules(
    tmp_path: Path, semver: str
) -> None:
    release = ReleaseVersion.from_semver(semver)
    note = tmp_path / release.release_note
    note.parent.mkdir(parents=True)
    note.write_text("# Release-note fixture\n", encoding="utf-8")

    artifact_gate._assert_release_tag(
        tmp_path, release, f"refs/tags/{release.tag}", None, False
    )
    with pytest.raises(AssertionError, match="canonical SemVer tag|must equal"):
        artifact_gate._assert_release_tag(
            tmp_path, release, f"refs/tags/{release.tag}-unexpected", None, False
        )

    # Stable SemVer and PEP 440 intentionally coincide. Compact prerelease
    # spellings remain invalid Git tags; accepting stable must not weaken that.
    pep440_ref = f"refs/tags/v{release.pep440}"
    if release.prerelease:
        with pytest.raises(AssertionError, match="canonical SemVer tag|must equal"):
            artifact_gate._assert_release_tag(
                tmp_path, release, pep440_ref, None, False
            )
    else:
        assert pep440_ref == f"refs/tags/{release.tag}"
        artifact_gate._assert_release_tag(tmp_path, release, pep440_ref, None, False)


def test_rocm_policy_report_aggregates_every_cpython_wheel_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python_tags = ("cp311", "cp312", "cp313", "cp314", "cp315")
    artifacts = [
        artifact_gate.Artifact(
            path=tmp_path / f"gafime_rocm-1.0.0b2-{tag}-{tag}-linux_x86_64.whl",
            kind="wheel",
            distribution="gafime-rocm",
            version="1.0.0b2",
            metadata=None,
            members=frozenset(),
        )
        for tag in reversed(python_tags)
    ]

    def fake_wheel_report(
        artifact: artifact_gate.Artifact, _root: Path
    ) -> dict[str, object]:
        return {
            "schema_version": 1,
            "artifact": artifact.path.name,
            "wheel_bytes": 100,
            "wheel_uncompressed_bytes": 200,
            "native_payload_uncompressed_bytes": 150,
            "policy_sha256": "0" * 64,
            "wheel_policy": "system",
            "rocm_version": "10.2.0",
            "platform_tag": "linux_x86_64",
            "userspace_bundled": False,
            "required_sonames": ["libamdhip64.so.7"],
            "advertised_architectures": [
                "gfx90a",
                "gfx942",
                "gfx950",
                "gfx1030",
                "gfx1031",
                "gfx1032",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1150",
                "gfx1151",
                "gfx1200",
                "gfx1201",
            ],
        }

    monkeypatch.setattr(artifact_gate, "_assert_rocm_system_wheel", fake_wheel_report)
    report = artifact_gate._rocm_system_policy_report(artifacts, ROOT)

    assert report["schema_version"] == 2
    assert report["wheel_count"] == len(python_tags)
    assert [wheel["artifact"] for wheel in report["wheels"]] == [
        f"gafime_rocm-1.0.0b2-{tag}-{tag}-linux_x86_64.whl" for tag in python_tags
    ]


def test_rocm_build_marker_requires_the_exact_thirteen_target_policy() -> None:
    policy = json.loads(
        (ROOT / ".github" / "scripts" / "rocm_10_2_0_system_policy.json").read_text(
            encoding="utf-8"
        )
    )
    targets = policy["gfx_targets"]
    payload = (
        b"GAFIME_ROCM_BUILD_INFO:arch="
        + ",".join(targets).encode("ascii")
        + b";wave_mi_mask=3;"
    )

    assert artifact_gate._assert_rocm_build_target_marker(
        payload, "test.so", targets
    ) == tuple(targets)

    incomplete = payload.replace(b",gfx1201", b"")
    with pytest.raises(AssertionError, match="exact policy target set"):
        artifact_gate._assert_rocm_build_target_marker(incomplete, "test.so", targets)
