"""Immutable release coordinates and cryptographic pins for GAFIME v1.0.0 qualification.

All hashes and coordinates in this module are verified verbatim against:
- ``docs/evidence/v1.0.0-pre-colab/README.md``
- ``docs/evidence/v1.0.0-pre-colab/colab.md``
- ``docs/evidence/v1.0.0-pre-colab/SHA256SUMS``
- ``docs/evidence/v1.0.0-pre-colab/verification.json``
- GitHub Actions workflow run ``45857407051`` on ``onlyxItachi/GAFIME``

Never relax or bypass checksum verification during staging or execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Mapping, Tuple


@dataclass(frozen=True)
class ReleaseCoordinates:
    """Verified immutable identity for the GAFIME v1.0.0 Stable candidate."""

    repository: str = "onlyxItachi/GAFIME"
    release_version: str = "1.0.0"
    release_branch: str = "release/v1.0.0"
    frozen_source_sha: str = "06d82a4082e96f0821abe0e323ea91f4c7ee6744"
    frozen_source_tree: str = "1fd446e65ff6b2303e3d8b10e34e76c75ce6d216"
    pre_colab_checkpoint_branch: str = "qualification/v1.0.0-pre-colab"
    pre_colab_checkpoint_sha: str = "85895910b48d3a5ae4205f3f5ffe220d91563451"
    official_build_run_id: int = 45857407051
    frozen_bundle_artifact_id: int = 15136914727
    frozen_bundle_zip_sha256: str = (
        "bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada"
    )
    frozen_bundle_zip_size_bytes: int = 94_514_300
    frozen_bundle_expires_utc: str = "2026-12-26T16:46:10Z"
    release_manifest_sha256: str = (
        "cb884fff37d2aaa7f23001fe9cdaae4fb40de31fdfd4af607ebf6fb434b04f58"
    )
    sha256sums_sha256: str = (
        "6029a66850ff3c70f0c0193ed306678ede476c9fea7d0b904530b1e85a816eea"
    )
    provenance_json_sha256: str = (
        "90f5d75527fbeb3c54b8704b1326f441b63d419731c991a83971f061e1373a9f"
    )
    cuda_binary_targets: Tuple[str, ...] = (
        "sm_75",
        "sm_80",
        "sm_86",
        "sm_89",
        "sm_90",
        "sm_100",
        "sm_120",
    )


@dataclass(frozen=True)
class PinnedFile:
    """A single downloadable or bundled artifact pinned by exact SHA-256."""

    filename: str
    sha256: str
    url: str | None = None
    notes: str = ""


RELEASE_V1_0_0 = ReleaseCoordinates()

# Pinned Linux x86_64 CPython 3.10..3.14 Core and CUDA wheels from the frozen
# official bundle (Artifact 15136914727 / SHA256SUMS).
FROZEN_LINUX_X86_64_WHEELS: Mapping[str, Mapping[str, PinnedFile]] = {
    "cp310": {
        "core": PinnedFile(
            filename="gafime-1.0.0-cp310-cp310-manylinux_2_28_x86_64.whl",
            sha256="ae0e3d15e9e120e1a40935425d96945c0abf10a77a9874466fe26c1c02d87d74",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-1.0.0-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="cc3d5db3d034d88975f59dc3445e1913edf7a1d223690f1f141dc19284db4d27",
        ),
        "rocm": PinnedFile(
            filename="gafime_rocm-1.0.0-cp310-cp310-linux_x86_64.whl",
            sha256="98352d285fa71ee3704e8951d5fed1b80e40737c659615e05ff97e9fc93e7941",
        ),
    },
    "cp311": {
        "core": PinnedFile(
            filename="gafime-1.0.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            sha256="7edee397e43e0f0df54a66a85b679c0db7846691f8b5d37306dd5e642a021554",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-1.0.0-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="ad59d8cc0a2cc6338ccdc5c30108b8a98c1c88b71450846aa59c8f6d0a425889",
        ),
        "rocm": PinnedFile(
            filename="gafime_rocm-1.0.0-cp311-cp311-linux_x86_64.whl",
            sha256="64dbd8a62e9b5146048b82269aad33e946b4c484b4f6a76145b1015ff11134a7",
        ),
    },
    "cp312": {
        "core": PinnedFile(
            filename="gafime-1.0.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            sha256="fe8ac74045a7ce4a2ddf14e7f6eda8a9f163d96b7050fbbcec2236edd2e95459",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-1.0.0-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="1d4a9bcbddb0a7fcd50767701045eef6d3766558c39d1a45618cce25aadeb986",
        ),
        "rocm": PinnedFile(
            filename="gafime_rocm-1.0.0-cp312-cp312-linux_x86_64.whl",
            sha256="3e2ed2b2f04785e3636bb1161286873f629a3421fc5b141b1d3dbf0eff12a924",
        ),
    },
    "cp313": {
        "core": PinnedFile(
            filename="gafime-1.0.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            sha256="5e3694a953184fe3dcd251de1e1e451e1f95730f5074a81d6c9f1681d8565b91",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-1.0.0-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="734fe57b60966139d527dc9b31b645e3437d2f9b3162584608749c11579554b2",
        ),
        "rocm": PinnedFile(
            filename="gafime_rocm-1.0.0-cp313-cp313-linux_x86_64.whl",
            sha256="158f47089ede1b196031c05aa30e3a807851c8ffa222a5d240718f7938f3fadc",
        ),
    },
    "cp314": {
        "core": PinnedFile(
            filename="gafime-1.0.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            sha256="16d0150135a000819ba7532cce46291d1073feb8bc7b7235c9f9ed421ae075ae",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-1.0.0-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="f8e96c17b37ad7282bc46c7b89a027b0fcfff399fa57f7573018be13fc94f1cf",
        ),
        "rocm": PinnedFile(
            filename="gafime_rocm-1.0.0-cp314-cp314-linux_x86_64.whl",
            sha256="6d532d6b7fd9e6eabb135f1c6569c19f72f0706738ac56b167b1640e9937146f",
        ),
    },
}

# Canonical published PyPI v0.4.7 Linux x86_64 CPython 3.10..3.14 baseline files.
# All 10 digests are verified directly against https://pypi.org/pypi/{gafime,gafime-cuda}/0.4.7/json
# (and cp312 cross-checked against docs/evidence/v1.0.0-pre-colab/colab.md).
LEGACY_V047_LINUX_X86_64_WHEELS: Mapping[str, Mapping[str, PinnedFile]] = {
    "cp310": {
        "core": PinnedFile(
            filename="gafime-0.4.7-1-cp310-cp310-manylinux_2_28_x86_64.whl",
            sha256="1a85ed4d19917ce12409d9b74fde4f70893ce42664b96e0814e2d93ddacd57c5",
            notes="Canonical PyPI gafime==0.4.7 Linux x86_64 cp310 wheel",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-0.4.7-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="0140227cbf705e4f68b33973df0dcda08766faedf0eda3eb760484a693fd2a3d",
            notes="Canonical PyPI gafime-cuda==0.4.7 Linux x86_64 cp310 wheel (contains sm_120)",
        ),
    },
    "cp311": {
        "core": PinnedFile(
            filename="gafime-0.4.7-1-cp311-cp311-manylinux_2_28_x86_64.whl",
            sha256="3579158c04f2861327af5c8c88020511e19c72bacc317156a34a9776bc47e512",
            notes="Canonical PyPI gafime==0.4.7 Linux x86_64 cp311 wheel",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-0.4.7-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="39fedce1ec883538f9d1270c6120dd0ac794b6c31a7ac4d84402fac84ee337c0",
            notes="Canonical PyPI gafime-cuda==0.4.7 Linux x86_64 cp311 wheel (contains sm_120)",
        ),
    },
    "cp312": {
        "core": PinnedFile(
            filename="gafime-0.4.7-1-cp312-cp312-manylinux_2_28_x86_64.whl",
            sha256="8aa98d1afe6d5dbeee104cfa013997bd55d20c82556920d74c46dc527bb76ffd",
            notes="Canonical PyPI gafime==0.4.7 Linux x86_64 cp312 wheel",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-0.4.7-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="10b4ff60894f7bed6b01674c42d2e20154ba01119964c5ae914daca71b53b3c6",
            notes="Canonical PyPI gafime-cuda==0.4.7 Linux x86_64 cp312 wheel (contains sm_120)",
        ),
    },
    "cp313": {
        "core": PinnedFile(
            filename="gafime-0.4.7-1-cp313-cp313-manylinux_2_28_x86_64.whl",
            sha256="dcb23c26b3db9063675d6f50ade54e85557ac870af9e345f808b8b6ee0998fa8",
            notes="Canonical PyPI gafime==0.4.7 Linux x86_64 cp313 wheel",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-0.4.7-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="60626011d9e00daa7a0ac6e7b09b69a1c7d0df963d78f95906a5002a5b422660",
            notes="Canonical PyPI gafime-cuda==0.4.7 Linux x86_64 cp313 wheel (contains sm_120)",
        ),
    },
    "cp314": {
        "core": PinnedFile(
            filename="gafime-0.4.7-1-cp314-cp314-manylinux_2_28_x86_64.whl",
            sha256="fb0b5b94f594dee03c0f38348b940b9b07db614c1938b32797e2563af7a7e3ae",
            notes="Canonical PyPI gafime==0.4.7 Linux x86_64 cp314 wheel",
        ),
        "cuda": PinnedFile(
            filename="gafime_cuda-0.4.7-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            sha256="ac941acb6e06d2f6d948afeb5e5d1ba83bb5ee03115dba51dbbecfbe37948b9c",
            notes="Canonical PyPI gafime-cuda==0.4.7 Linux x86_64 cp314 wheel (contains sm_120)",
        ),
    },
}

DEFAULT_TARGET_PYTHON_VERSION = "3.14"
DEFAULT_TARGET_CPYTHON_TAG = "cp314"

# Pinned NVIDIA CUDA 13.3.29 runtime redistributable fallback when the Colab VM
# system library does not already provide libcudart.so.13.
PINNED_CUDA_CUDART_LINUX = PinnedFile(
    filename="cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz",
    sha256="1e59c4888267d27ba1a9bd0f3669a6439db1334a96e754cd9013c7c73e18dc9d",
    url=(
        "https://developer.download.nvidia.com/compute/cuda/redist/"
        "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.3.29-archive.tar.xz"
    ),
    notes="Exact CUDA_CUDART_LINUX_URL/SHA256 from build_wheels.yml for libcudart.so.13 fallback",
)

# Pinned benchmark dependency baseline matching colab.md (Polars strictly <2).
BENCHMARK_DEPENDENCY_SPECS: Tuple[str, ...] = (
    "polars>=1.3,<2",
    "numpy",
    "scikit-learn",
    "liac-arff",
)


def sha256_file(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify exact SHA-256 digest of ``path`` or raise ``ValueError``."""
    actual = sha256_file(path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def parse_sha256sums(path: Path) -> Dict[str, str]:
    """Parse a standard ``sha256sum`` file into ``{filename: sha256}``."""
    entries: Dict[str, str] = {}
    for line_no, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS line {line_no}: {raw_line!r}")
        digest, filename = parts[0].lower(), parts[1].lstrip("*").strip()
        if filename in entries:
            raise ValueError(f"Duplicate SHA256SUMS entry for {filename!r}")
        entries[filename] = digest
    return entries


def verify_pins_against_checkpoint(checkpoint_dir: Path) -> Dict[str, object]:
    """Cross-check hardcoded pins in this module against ``docs/evidence/v1.0.0-pre-colab``."""
    import json

    sums_path = Path(checkpoint_dir) / "SHA256SUMS"
    verif_path = Path(checkpoint_dir) / "verification.json"
    prov_path = Path(checkpoint_dir) / "release-bundle-provenance.json"

    sums_digest = verify_file_sha256(sums_path, RELEASE_V1_0_0.sha256sums_sha256)
    prov_digest = verify_file_sha256(prov_path, RELEASE_V1_0_0.provenance_json_sha256)
    sums = parse_sha256sums(sums_path)
    verif = json.loads(verif_path.read_text(encoding="utf-8"))

    candidate = verif.get("candidate", {})
    bundle = verif.get("bundle", {})
    mismatches: list[str] = []

    checks = [
        ("candidate.commit", candidate.get("commit"), RELEASE_V1_0_0.frozen_source_sha),
        ("candidate.tree", candidate.get("tree"), RELEASE_V1_0_0.frozen_source_tree),
        ("candidate.branch", candidate.get("branch"), RELEASE_V1_0_0.release_branch),
        ("bundle.build_run_id", bundle.get("build_run_id"), RELEASE_V1_0_0.official_build_run_id),
        ("bundle.artifact_id", bundle.get("artifact_id"), RELEASE_V1_0_0.frozen_bundle_artifact_id),
        ("bundle.zip_sha256", bundle.get("zip_sha256"), RELEASE_V1_0_0.frozen_bundle_zip_sha256),
        ("bundle.zip_size", bundle.get("zip_size"), RELEASE_V1_0_0.frozen_bundle_zip_size_bytes),
        ("bundle.manifest_sha256", bundle.get("manifest_sha256"), RELEASE_V1_0_0.release_manifest_sha256),
    ]
    for label, actual, expected in checks:
        if actual != expected:
            mismatches.append(f"{label}: expected {expected!r}, got {actual!r}")

    checked_wheels = 0
    for py_tag, packages in FROZEN_LINUX_X86_64_WHEELS.items():
        for pkg_kind, pinned in packages.items():
            checked_wheels += 1
            actual_sum = sums.get(pinned.filename)
            if actual_sum != pinned.sha256:
                mismatches.append(
                    f"SHA256SUMS[{py_tag}.{pkg_kind}] ({pinned.filename}): "
                    f"expected {pinned.sha256}, got {actual_sum}"
                )

    if mismatches:
        raise ValueError("Checkpoint pin mismatch(es):\n- " + "\n- ".join(mismatches))

    return {
        "status": "verified",
        "checkpoint_dir": str(checkpoint_dir),
        "sha256sums_sha256": sums_digest,
        "provenance_sha256": prov_digest,
        "checked_wheel_pins": checked_wheels,
        "total_sha256sums_entries": len(sums),
    }


def wheel_pair_for_cpython_tag(py_tag: str, *, backend: str = "cuda") -> Tuple[PinnedFile, PinnedFile]:
    """Return pinned ``(core_wheel, backend_wheel)`` for a Linux x86_64 CPython tag."""
    if py_tag not in FROZEN_LINUX_X86_64_WHEELS:
        supported = ", ".join(sorted(FROZEN_LINUX_X86_64_WHEELS))
        raise ValueError(f"Unsupported CPython tag {py_tag!r}; expected one of: {supported}")
    group = FROZEN_LINUX_X86_64_WHEELS[py_tag]
    if backend not in group:
        raise ValueError(f"Unsupported backend wheel kind {backend!r} for {py_tag}")
    return group["core"], group[backend]


def legacy_wheel_pair_for_cpython_tag(py_tag: str) -> Tuple[PinnedFile, PinnedFile]:
    """Return canonical PyPI ``v0.4.7`` ``(core_wheel, cuda_wheel)`` for a CPython tag."""
    if py_tag not in LEGACY_V047_LINUX_X86_64_WHEELS:
        supported = ", ".join(sorted(LEGACY_V047_LINUX_X86_64_WHEELS))
        raise ValueError(
            f"Unsupported legacy v0.4.7 CPython tag {py_tag!r}; expected one of: {supported}"
        )
    group = LEGACY_V047_LINUX_X86_64_WHEELS[py_tag]
    return group["core"], group["cuda"]
