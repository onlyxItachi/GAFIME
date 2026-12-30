#!/usr/bin/env python3
"""Validate source-build policy and release archive composition."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from email.parser import Parser
from fnmatch import fnmatchcase
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from typing import BinaryIO, Iterable, Iterator
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / ".github" / "scripts"))
from release_manifest import (  # noqa: E402
    load_release_manifest,
    python_tag,
    render_release_matrix,
)
from release_version import ReleaseVersion, validate_project_versions  # noqa: E402


RELEASE_MANIFEST = load_release_manifest(ROOT)
CORE_BUILDER = "maturin==1.16.0"
LICENSE_EXPRESSION = "Apache-2.0"
ROCM_SYSTEM_POLICY = ROOT / ".github" / "scripts" / "rocm_10_2_0_system_policy.json"
GPU_MANYLINUX_IMAGE = (
    "quay.io/pypa/manylinux_2_28_x86_64@sha256:"
    "a68affc83eb85ea2d53c3ae9a72166148da53633b0a0e78b09b4ada08d958f5e"
)
CUDA_RPM_MANIFEST_SHA256 = (
    "bb984f514af72a2d6aaae42ebcd72a448726e8f89f03b1976bfdff670e2d7bb7"
)
ROCM_RPM_MANIFEST_SHA256 = (
    "f76ab96fcd2fed615f6652e4b6b9aebde622ecbbfdbbdbc9a0f0484da9b8b3c5"
)
ROCM_REPOSITORY = "https://stable.repo.amd.com/rocm/core/packages/rhel8/x86_64"
ROCM_GPG_KEY_URL = "https://stable.repo.amd.com/rocm/gpg/packages.gpg"
ROCM_GPG_KEY_SHA256 = "090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd"
ROCM_BUILD_PACKAGES = (
    "amdrocm-base10.2-10.2.0-2.x86_64",
    "amdrocm-llvm-devel10.2-10.2.0-2.x86_64",
    "amdrocm-llvm10.2-10.2.0-2.x86_64",
    "amdrocm-runtime-devel10.2-10.2.0-2.x86_64",
    "amdrocm-runtime10.2-10.2.0-2.x86_64",
    "amdrocm-sysdeps10.2-10.2.0-2.x86_64",
    "libstdc++-devel-8.5.0-31.el8_10.alma.1.x86_64",
)
# These verifier-local ceilings bound archive inspection before a distribution
# specific policy or archive member is trusted. The original frozen candidate's
# largest compressed package was 4,570,211 bytes, largest expanded package was
# 28,230,681 bytes, and largest member was 28,191,336 bytes. The generic caps
# retain room for non-ROCm package evolution; ROCm receives its checked-in 6 MB,
# 33 MB, and 34 MB ceilings before content inspection below. The 256-entry cap
# leaves more than twice the 107 members in the largest recorded package. These
# are availability guardrails, not replacements for a distribution's tighter
# artifact policy.
ARCHIVE_MAX_COMPRESSED_BYTES = 16 * 1024 * 1024
ARCHIVE_MAX_MEMBERS = 256
ARCHIVE_MAX_MEMBER_BYTES = 48 * 1024 * 1024
ARCHIVE_MAX_EXPANDED_BYTES = 64 * 1024 * 1024
ARCHIVE_METADATA_BYTES = 1_000_000
ARCHIVE_SCAN_CHUNK_BYTES = 64 * 1024
# The retained wheels have at most 41 entries, a 53-byte filename, and a
# 2,848-byte central directory. These bounds keep ZipFile from constructing
# unbounded ZipInfo records before the per-member validator runs, while leaving
# substantial room for ordinary release metadata and ZIP comments.
ARCHIVE_MAX_ZIP_CENTRAL_DIRECTORY_BYTES = 128 * 1024
ARCHIVE_MAX_ZIP_FILENAME_BYTES = 512
ARCHIVE_MAX_ZIP_ENTRY_METADATA_BYTES = 4 * 1024
# The retained sdists have at most 107 logical members. CUDA and ROCm use up to
# 34 PAX records, each carrying only an mtime field; the generous limits below
# preserve ordinary PAX paths and GNU long names while bounding metadata that
# tarfile consumes before yielding a normal member.
ARCHIVE_MAX_TAR_HEADER_RECORDS = 512
ARCHIVE_MAX_TAR_SPECIAL_METADATA_RECORDS = 128
ARCHIVE_MAX_TAR_CONSECUTIVE_SPECIAL_RECORDS = 4
ARCHIVE_MAX_TAR_SPECIAL_METADATA_BYTES = 64 * 1024
ARCHIVE_MAX_TAR_SPECIAL_METADATA_TOTAL_BYTES = 1 * 1024 * 1024
ARCHIVE_MAX_TAR_PAX_FIELDS = 128
ARCHIVE_MAX_TAR_PAX_FIELDS_TOTAL = 512
ARCHIVE_MAX_TAR_PAX_FIELD_BYTES = 4 * 1024
SUPPORTED_WHEEL_COMPRESSION = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})

_ZIP_CENTRAL_DIRECTORY_HEADER = struct.Struct("<4s4B4HL2L5H2L")
_ZIP_LOCAL_FILE_HEADER = struct.Struct("<4s2B4HL2L2H")
_ZIP_CENTRAL_DIRECTORY_SIGNATURE = b"PK\x01\x02"
_ZIP_LOCAL_FILE_HEADER_SIGNATURE = b"PK\x03\x04"
_ZIP64_SENTINEL_16 = (1 << 16) - 1
_ZIP64_SENTINEL_32 = (1 << 32) - 1
_TAR_SPECIAL_METADATA_TYPES = frozenset(
    {
        tarfile.XHDTYPE,
        tarfile.XGLTYPE,
        tarfile.SOLARIS_XHDTYPE,
        tarfile.GNUTYPE_LONGNAME,
        tarfile.GNUTYPE_LONGLINK,
    }
)
# ``tarfile`` applies only these standard keys (and stores ``comment``) before
# ordinary member validation. A PAX ``size`` or GNU sparse key changes how it
# advances through later members, so the verifier rejects those unsupported
# forms before handing bytes to tarfile.
_TAR_ALLOWED_PAX_KEYS = frozenset(
    {
        b"atime",
        b"charset",
        b"comment",
        b"ctime",
        b"gid",
        b"gname",
        b"hdrcharset",
        b"linkpath",
        b"mtime",
        b"path",
        b"uid",
        b"uname",
    }
)
CANONICAL_PRECISION_PROFILES = ("fp32", "mixed", "fp64")
REQUIRED_PRECISION_ABI_IDENTITIES = (
    b"gafime_gpu_numeric_routes_v2",
    b"gafime_gpu_matrix_alloc_v2",
    b"gafime_gpu_matrix_upload_v2",
    b"gafime_gpu_matrix_update_target_v2",
    b"gafime_gpu_execute_v2",
    b"gafime_gpu_execution_memory_peak_v2",
    b"gafime_gpu_permutation_memory_peak_v2",
    b"gafime_gpu_permutation_pvalues_v2",
    b"gafime_gpu_interaction_diagnostics_v2",
    b"gafime_gpu_matrix_free_v2",
)
FORBIDDEN_PREFREEZE_PRECISION_ABI_IDENTITIES = (
    b"gafime_gpu_precision_capabilities",
    b"gafime_gpu_matrix_upload_f32_v2",
    b"gafime_gpu_matrix_upload_f64_v2",
    b"gafime_gpu_matrix_update_target_f32_v2",
    b"gafime_gpu_matrix_update_target_f64_v2",
    b"gafime_gpu_execute_f32_v2",
    b"gafime_gpu_execute_f64_v2",
    b"gafime_gpu_permutation_pvalues_f32_v2",
    b"gafime_gpu_permutation_pvalues_f64_v2",
)
FORBIDDEN_PRECISION_DISTRIBUTION_IDENTITY = re.compile(
    r"(?i)(?:^|[/_.-])gafime(?:[/_.-](?:cuda|rocm))?[/_.-](?:fp32|mixed|fp64)(?:$|[/_.-])"
)

# Experimental CUDA RT/OptiX remains valid local CMake-only source, but none of
# its identities may cross an archive boundary.  These names are deliberately
# more specific than the words "RT" and "OptiX": release metadata is allowed to
# document that the features are disabled, while implementation identifiers,
# ABI names, and archive members are not allowed in a standard distribution.
FORBIDDEN_RT_ABI_IDENTITIES = re.compile(
    rb"(?<![A-Za-z0-9_])"
    rb"gafime_gpu_decision_path_(?:membership|score|release_device_state)"
    rb"(?![A-Za-z0-9_])"
)
FORBIDDEN_OPTIX_IDENTIFIERS = re.compile(
    rb"(?:"
    rb"OPTIX_[A-Z0-9_]+|"
    rb"Optix[A-Za-z0-9_]+|"
    rb"optix[A-Z][A-Za-z0-9_]*|"
    rb"[A-Za-z0-9_]*optix_[A-Za-z0-9_]+|"
    rb"GAFIME_[A-Z0-9_]*OPTIX[A-Z0-9_]*|"
    rb"(?:lib)?nvoptix(?:\.dll)?|"
    rb"optix\.(?:h|hpp)"
    rb")"
)
FORBIDDEN_RT_IDENTIFIER = re.compile(
    rb"(?<![A-Za-z0-9])(?:"
    rb"(?i:rt_[A-Za-z0-9][A-Za-z0-9_]*)|"
    rb"(?i:[A-Za-z0-9][A-Za-z0-9_]*_rt(?:_[A-Za-z0-9][A-Za-z0-9_]*)?)|"
    rb"[A-Za-z0-9]+Rt(?:[A-Z][A-Za-z0-9]*)+"
    rb")(?![A-Za-z0-9])"
)
FORBIDDEN_RT_DISTRIBUTION_IDENTITY = re.compile(
    rb"(?i)(?<![A-Za-z0-9_])gafime[-_]cuda[-_]rt(?![A-Za-z0-9_])"
)
FORBIDDEN_RT_SOURCE_IDENTITIES = re.compile(
    rb"(?:"
    rb"GafimeDecisionPath(?:Term|Batch|ScoreBatch)|"
    rb"GafimeGpuDecisionPath(?:Membership|Score|ReleaseDeviceState)Fn|"
    rb"DecisionPathRtPolicy|"
    rb"supports_decision_path_(?:membership|score)|"
    rb"decision_path_(?:membership|score)_abi"
    rb")"
)
NATIVE_WHEEL_SUFFIXES = (
    ".a",
    ".bc",
    ".cubin",
    ".dll",
    ".dylib",
    ".fatbin",
    ".lib",
    ".metallib",
    ".o",
    ".obj",
    ".pyc",
    ".pyd",
    ".so",
)
NATIVE_MAGIC_PREFIXES = (
    b"\x7fELF",
    b"!<arch>\n",
    b"MZ",
    b"MTLB",
    b"\xca\xfe\xba\xbe",
    b"\xca\xfe\xba\xbf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xbf\xba\xfe\xca",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
)
NESTED_ARCHIVE_SUFFIXES = (
    ".7z",
    ".bz2",
    ".egg",
    ".gz",
    ".jar",
    ".rar",
    ".tar",
    ".tbz",
    ".tgz",
    ".txz",
    ".whl",
    ".xz",
    ".zip",
    ".zst",
)
NESTED_ARCHIVE_MAGIC_PREFIXES = (
    b"7z\xbc\xaf\x27\x1c",
    b"BZh",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"Rar!\x1a\x07",
    b"\x1f\x8b",
    b"\x28\xb5\x2f\xfd",
    b"\xfd7zXZ\x00",
)
SDIST_SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cfg",
    ".cmake",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hip",
    ".hpp",
    ".inc",
    ".in",
    ".json",
    ".map",
    ".metal",
    ".mm",
    ".ptx",
    ".py",
    ".pyi",
    ".rs",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SDIST_SOURCE_NAMES = {"Cargo.lock", "CMakeLists.txt", "Makefile"}
NON_IMPLEMENTATION_HASH_MEMBERS = {"RECORD", "RECORD.jws", "RECORD.p7s"}

PAYLOAD_IDENTITIES = {
    distribution.name: (
        distribution.backend,
        distribution.package,
        "off" if distribution.backend == "cuda" else None,
    )
    for distribution in RELEASE_MANIFEST.distributions
    if distribution.backend is not None
}
DISTRIBUTIONS = RELEASE_MANIFEST.all_distribution_names
CUDA_SDIST_SOURCES = {
    "src/common/covariance_policy.hpp",
    "src/common/feature_major.hpp",
    "src/common/gafime_gpu_abi.hpp",
    "src/common/gafime_gpu_exports.map",
    "src/common/gafime_gpu_internal_abi.hpp",
    "src/common/gpu_abi_impl.hpp",
    "src/common/gpu_execution_gate.hpp",
    "src/common/precision_graph.hpp",
    "src/cuda/cuda_api.hpp",
    "src/cuda/cuda_internal.hpp",
    "src/cuda/kernels.cuh",
    "src/cuda/precision_kernels.cu",
    "src/cuda/precision_kernels.cuh",
    "src/cuda/precision_launcher.cu",
}
ROCM_SDIST_SOURCES = {
    "src/common/covariance_policy.hpp",
    "src/common/feature_major.hpp",
    "src/common/gafime_gpu_abi.hpp",
    "src/common/gafime_gpu_internal_abi.hpp",
    "src/common/gpu_abi_impl.hpp",
    "src/common/gpu_execution_gate.hpp",
    "src/common/precision_graph.hpp",
    "src/rocm/gafime_rocm_exports.map",
    "src/rocm/kernels.hip",
    "src/rocm/kernels.hpp",
    "src/rocm/launcher.hip",
    "src/rocm/precision.hpp",
    "src/rocm/rocm_api.hpp",
}


@dataclass(frozen=True)
class Artifact:
    path: Path
    kind: str
    distribution: str
    version: str
    metadata: object
    members: frozenset[str]
    platforms: frozenset[str] = frozenset()
    python_tags: frozenset[str] = frozenset()
    build_policy: dict[str, object] | None = None
    build_provenance: dict[str, object] | None = None
    # Wheel ``members`` use their final import-install destination. The source
    # mapping preserves the corresponding canonical ZIP member for byte reads.
    archive_members: frozenset[str] | None = None
    member_sources: tuple[tuple[str, str], ...] = ()


def _artifact_archive_members(artifact: Artifact) -> frozenset[str]:
    return (
        artifact.archive_members
        if artifact.archive_members is not None
        else artifact.members
    )


def _artifact_member_source(artifact: Artifact, member: str) -> str:
    return dict(artifact.member_sources).get(member, member)


def _canonical_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _project_version(root: Path) -> str:
    return validate_project_versions(root).pep440


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _assert_polars_package_profiles(requirements: Iterable[str], context: str) -> None:
    """Core requires one unconditional Polars dependency for every supported Python."""
    profiles = []
    for requirement in requirements:
        core = requirement.strip()
        if not re.match(r"(?i)^polars(?=\s|[<>=!~@\[(;]|$)", core):
            continue
        specifiers = core[len("polars") :].strip()
        if specifiers.startswith("(") and specifiers.endswith(")"):
            specifiers = specifiers[1:-1]
        profiles.append(sorted(part.strip() for part in specifiers.split(",", 2)))
    _require(
        profiles == [["<3", ">=2.2"]],
        f"{context} Polars package profile must be exactly one unmarked "
        f"polars>=2.2,<3 dependency, found {profiles}",
    )


def _canonical_archive_member(
    path: Path,
    name: str,
    *,
    directory: bool,
) -> str:
    _require(
        bool(name) and "\x00" not in name and "\\" not in name,
        f"{path.name} contains a non-canonical archive member {name!r}",
    )
    _require(
        not name.startswith("/")
        and re.match(r"^[A-Za-z]:", name) is None
        and not name.endswith("//"),
        f"{path.name} contains a non-canonical archive member {name!r}",
    )
    if name.endswith("/"):
        _require(
            directory,
            f"{path.name} contains a non-canonical archive member {name!r}",
        )
        canonical = name[:-1]
    else:
        canonical = name
    components = canonical.split("/")
    _require(
        bool(canonical)
        and all(component not in {"", ".", ".."} for component in components),
        f"{path.name} contains a non-canonical archive member {name!r}",
    )
    _require(
        "/".join(components) == canonical,
        f"{path.name} contains a non-canonical archive member {name!r}",
    )
    return canonical


def _assert_archive_compressed_limit(path: Path) -> None:
    compressed_bytes = path.stat().st_size
    _require(
        compressed_bytes <= ARCHIVE_MAX_COMPRESSED_BYTES,
        f"{path.name} compressed archive size {compressed_bytes} exceeds verifier "
        f"limit {ARCHIVE_MAX_COMPRESSED_BYTES}",
    )


def _open_archive_size(path: Path, stream: BinaryIO) -> int:
    """Get and bound the size of the already-opened archive descriptor."""
    stream.seek(0, os.SEEK_END)
    compressed_bytes = stream.tell()
    _require(
        compressed_bytes <= ARCHIVE_MAX_COMPRESSED_BYTES,
        f"{path.name} compressed archive size {compressed_bytes} exceeds verifier "
        f"limit {ARCHIVE_MAX_COMPRESSED_BYTES}",
    )
    return compressed_bytes


def _read_exact_archive_bytes(
    path: Path, stream: BinaryIO, size: int, context: str
) -> bytes:
    data = stream.read(size)
    _require(
        len(data) == size,
        f"{path.name} has a truncated {context}",
    )
    return data


def _assert_zip_local_header_metadata(
    path: Path,
    stream: BinaryIO,
    *,
    local_offset: int,
    directory_start: int,
) -> None:
    _require(
        0 <= local_offset <= directory_start - _ZIP_LOCAL_FILE_HEADER.size,
        f"{path.name} has an out-of-range ZIP local header offset",
    )
    stream.seek(local_offset)
    local_header = _ZIP_LOCAL_FILE_HEADER.unpack(
        _read_exact_archive_bytes(
            path,
            stream,
            _ZIP_LOCAL_FILE_HEADER.size,
            "ZIP local file header",
        )
    )
    _require(
        local_header[0] == _ZIP_LOCAL_FILE_HEADER_SIGNATURE,
        f"{path.name} has an invalid ZIP local file header",
    )
    filename_bytes, extra_bytes = local_header[10:12]
    _require(
        filename_bytes <= ARCHIVE_MAX_ZIP_FILENAME_BYTES
        and filename_bytes + extra_bytes <= ARCHIVE_MAX_ZIP_ENTRY_METADATA_BYTES
        and local_offset + _ZIP_LOCAL_FILE_HEADER.size + filename_bytes + extra_bytes
        <= directory_start,
        f"{path.name} has oversized ZIP local-header metadata",
    )


def _assert_wheel_metadata_admission(path: Path, stream: BinaryIO) -> None:
    """Bound ZIP parser metadata before constructing any ``ZipInfo`` objects."""
    archive_size = _open_archive_size(path, stream)
    # Use the same bounded bootstrap ZipFile uses for EOCD/ZIP64 selection. It
    # reads at most the standard EOCD tail plus fixed ZIP64 control records, but
    # does not construct central-directory entries. This verifier supports the
    # classic end record used by every retained wheel; rejecting archive-level
    # ZIP64 keeps the location calculation identical on CPython 3.11 through
    # 3.14, whose private ZIP64 location handling differs.
    end_record = zipfile._EndRecData(stream)
    _require(end_record is not None, f"{path.name} has no ZIP end record")
    _require(
        end_record[0] == b"PK\x05\x06",
        f"{path.name} uses unsupported ZIP64 end-record metadata",
    )
    disk_number = end_record[1]
    directory_disk_number = end_record[2]
    entries_on_disk = end_record[3]
    entries_total = end_record[4]
    directory_bytes = end_record[5]
    directory_offset = end_record[6]
    _require(
        disk_number == 0
        and directory_disk_number == 0
        and entries_on_disk == entries_total,
        f"{path.name} must use a single-disk ZIP directory",
    )
    directory_start = end_record[9] - directory_bytes
    prefix_bytes = directory_start - directory_offset
    _require(
        prefix_bytes >= 0
        and 0 <= directory_start <= archive_size
        and directory_bytes <= archive_size - directory_start,
        f"{path.name} has an invalid ZIP central-directory range",
    )
    _require(
        entries_total <= ARCHIVE_MAX_MEMBERS,
        f"{path.name} has more than {ARCHIVE_MAX_MEMBERS} ZIP directory entries",
    )
    _require(
        directory_bytes <= ARCHIVE_MAX_ZIP_CENTRAL_DIRECTORY_BYTES,
        f"{path.name} ZIP central directory exceeds verifier metadata limit",
    )
    stream.seek(directory_start)
    directory = _read_exact_archive_bytes(
        path, stream, directory_bytes, "ZIP central directory"
    )
    cursor = 0
    records = 0
    while cursor < len(directory):
        _require(
            len(directory) - cursor >= _ZIP_CENTRAL_DIRECTORY_HEADER.size,
            f"{path.name} has a truncated ZIP central-directory entry",
        )
        central_header = _ZIP_CENTRAL_DIRECTORY_HEADER.unpack_from(directory, cursor)
        _require(
            central_header[0] == _ZIP_CENTRAL_DIRECTORY_SIGNATURE,
            f"{path.name} has an invalid ZIP central-directory entry",
        )
        _require(
            central_header[6] in SUPPORTED_WHEEL_COMPRESSION,
            f"{path.name} uses unsupported ZIP compression in its directory",
        )
        filename_bytes, extra_bytes, comment_bytes = central_header[12:15]
        variable_bytes = filename_bytes + extra_bytes + comment_bytes
        _require(
            filename_bytes <= ARCHIVE_MAX_ZIP_FILENAME_BYTES
            and variable_bytes <= ARCHIVE_MAX_ZIP_ENTRY_METADATA_BYTES
            and variable_bytes
            <= len(directory) - cursor - _ZIP_CENTRAL_DIRECTORY_HEADER.size,
            f"{path.name} has oversized ZIP central-directory metadata",
        )
        _require(
            central_header[18] != _ZIP64_SENTINEL_32
            and central_header[15] != _ZIP64_SENTINEL_16,
            f"{path.name} uses unsupported ZIP64 local-header metadata",
        )
        _assert_zip_local_header_metadata(
            path,
            stream,
            local_offset=central_header[18] + prefix_bytes,
            directory_start=directory_start,
        )
        cursor += _ZIP_CENTRAL_DIRECTORY_HEADER.size + variable_bytes
        records += 1
        _require(
            records <= ARCHIVE_MAX_MEMBERS,
            f"{path.name} has more than {ARCHIVE_MAX_MEMBERS} ZIP directory entries",
        )
    _require(
        records == entries_total,
        f"{path.name} ZIP directory entry count does not match its end record",
    )


@contextmanager
def _open_bounded_wheel(path: Path) -> Iterator[zipfile.ZipFile]:
    """Open a wheel only after bounded raw ZIP metadata admission."""
    try:
        with path.open("rb") as raw:
            _assert_wheel_metadata_admission(path, raw)
            raw.seek(0)
            with zipfile.ZipFile(raw) as archive:
                yield archive
    except (
        OSError,
        RuntimeError,
        UnicodeError,
        ValueError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
    ) as error:
        raise AssertionError(
            f"unable to inspect bounded wheel {path.name}: {error}"
        ) from error


class _ArchiveBudget:
    """Bound archive directory traversal before content reads begin."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.members = 0
        self.expanded_bytes = 0

    def add(self, name: str, size: object) -> None:
        _require(
            isinstance(size, int) and 0 <= size <= ARCHIVE_MAX_MEMBER_BYTES,
            f"{self.path.name} member {name!r} expanded size {size!r} exceeds "
            f"verifier member limit {ARCHIVE_MAX_MEMBER_BYTES}",
        )
        self.members += 1
        _require(
            self.members <= ARCHIVE_MAX_MEMBERS,
            f"{self.path.name} has more than {ARCHIVE_MAX_MEMBERS} archive members",
        )
        self.expanded_bytes += size
        _require(
            self.expanded_bytes <= ARCHIVE_MAX_EXPANDED_BYTES,
            f"{self.path.name} expanded archive size {self.expanded_bytes} exceeds "
            f"verifier limit {ARCHIVE_MAX_EXPANDED_BYTES}",
        )


def _wheel_install_destination(path: Path, name: str, *, directory: bool) -> str:
    """Map a canonical wheel member to its import-install destination."""
    parts = name.split("/")
    _require(
        not (parts[0].casefold().endswith(".data") and not parts[0].endswith(".data")),
        f"{path.name} uses ambiguous wheel .data casing in {name!r}",
    )
    if directory or not parts[0].endswith(".data"):
        return name
    _require(
        len(parts) >= 3 and parts[1] in {"purelib", "platlib"},
        f"{path.name} uses an unsupported wheel install scheme in {name!r}",
    )
    return "/".join(parts[2:])


# Windows release wheels ship these reviewed paths. Keep the set closed so an
# unrecognized alternate name cannot address a file or directory under NTFS
# short-name aliasing. The native extension tag and dist-info version are the
# only generated parts of the layout.
_WINDOWS_CORE_MODULES = (
    "__init__.py",
    "__main__.py",
    "_payloads.py",
    "_precision.py",
    "_version.py",
    "api.py",
    "capabilities.py",
    "cli.py",
    "compile/__init__.py",
    "compile/api.py",
    "compile/artifact.py",
    "compile/flags.py",
    "config.py",
    "dataloader.py",
    "decision_path.py",
    "errors.py",
    "families.py",
    "io.py",
    "recipes.py",
    "reporting/__init__.py",
    "reporting/report.py",
    "sklearn.py",
    "subfunctions.py",
    "telemetry.py",
    "tutorial.py",
    "v1_adapter.py",
)


def _windows_wheel_layout(path: Path) -> tuple[set[str], set[str]] | None:
    fields = path.stem.rsplit("-", 3)
    if len(fields) != 4 or not any(
        tag == "win32" or tag.startswith("win_") for tag in fields[-1].split(".")
    ):
        return None
    prefix, python_tag, abi_tag, platform = fields
    project, _, version_and_build = prefix.partition("-")
    version = version_and_build.partition("-")[0]
    _require(
        (project, platform)
        in {
            ("gafime", "win_amd64"),
            ("gafime", "win_arm64"),
            ("gafime_cuda", "win_amd64"),
        }
        and re.fullmatch(r"cp3[0-9]+", python_tag) is not None
        and abi_tag == python_tag,
        f"{path.name} does not match a supported Windows release wheel layout",
    )
    _require(
        re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?", version)
        is not None,
        f"{path.name} has a non-canonical Windows wheel version",
    )
    dist_info = f"{project}-{version}.dist-info"
    files = {
        f"{dist_info}/{name}"
        for name in ("METADATA", "WHEEL", "RECORD", "licenses/LICENSE")
    }
    if project == "gafime":
        files.update(f"gafime/{module}" for module in _WINDOWS_CORE_MODULES)
        files.update(
            (
                f"gafime/gafime_py.{python_tag}-{platform}.pyd",
                f"{dist_info}/entry_points.txt",
                f"{dist_info}/sboms/gafime-py.cyclonedx.json",
            )
        )
    else:
        files.update(
            (
                "gafime_cuda/__init__.py",
                f"gafime_cuda/_native.{python_tag}-{platform}.pyd",
                "gafime_cuda/build_policy.json",
                "gafime_cuda/gafime_cuda.dll",
                "gafime_cuda/gafime_cuda.exp",
                "gafime_cuda/gafime_cuda.lib",
                f"{dist_info}/top_level.txt",
            )
        )
    directories = {
        parent.as_posix()
        for name in files
        for parent in PurePosixPath(name).parents
        if parent.parts
    }
    return files, directories


def _wheel_destination_components(path: Path, destination: str) -> Iterable[str]:
    for part in destination.split("/"):
        portable_part = unicodedata.normalize("NFC", part.rstrip(" .").casefold())
        _require(
            bool(portable_part),
            f"{path.name} has an ambiguous empty portable install destination "
            f"component in {destination!r}",
        )
        yield portable_part


class _WheelDestination:
    def __init__(self) -> None:
        self.children: dict[str, _WheelDestination] = {}
        self.is_file = False

    def add(self, path: Path, destination: str) -> None:
        """Check each component once, irrespective of existing member count."""
        conflict = (
            f"{path.name} contains a file/parent install-destination conflict "
            f"for {destination!r}"
        )
        node = self
        for component in _wheel_destination_components(path, destination):
            _require(not node.is_file, conflict)
            # Avoid constructing a node for components already in the index.
            child = node.children.get(component)
            if child is None:
                child = _WheelDestination()
                node.children[component] = child
            node = child
        _require(
            not node.is_file,
            f"{path.name} contains archive members with the same install destination "
            f"{destination!r}",
        )
        _require(not node.children, conflict)
        node.is_file = True


def _validated_wheel_members(
    path: Path, archive: zipfile.ZipFile
) -> tuple[dict[str, zipfile.ZipInfo], frozenset[str], dict[str, str]]:
    _assert_archive_compressed_limit(path)
    members: dict[str, zipfile.ZipInfo] = {}
    installed_members: set[str] = set()
    member_sources: dict[str, str] = {}
    destinations = _WheelDestination()
    windows_layout = _windows_wheel_layout(path)
    budget = _ArchiveBudget(path)
    for info in archive.infolist():
        _require(
            info.compress_type in SUPPORTED_WHEEL_COMPRESSION,
            f"{path.name} uses unsupported ZIP compression for {info.filename!r}",
        )
        _require(
            info.orig_filename == info.filename,
            f"{path.name} contains a non-canonical archive member "
            f"{info.orig_filename!r}",
        )
        is_directory = info.is_dir()
        budget.add(info.filename, 0 if is_directory else info.file_size)
        if info.create_system == 3:
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            file_type = stat.S_IFMT(unix_mode)
            _require(
                file_type in {0, stat.S_IFREG, stat.S_IFDIR}
                and not (is_directory and file_type == stat.S_IFREG)
                and not (not is_directory and file_type == stat.S_IFDIR),
                f"{path.name} archive members must be regular files or directories: "
                f"{info.filename!r}",
            )
        name = _canonical_archive_member(
            path,
            info.orig_filename,
            directory=is_directory,
        )
        _require(
            name not in members,
            f"{path.name} contains duplicate archive member {name!r}",
        )
        members[name] = info
        if windows_layout is not None:
            files, directories = windows_layout
            _require(
                name in (directories if is_directory else files),
                f"{path.name} has an unapproved Windows wheel destination {name!r}",
            )
        destination = _wheel_install_destination(path, name, directory=is_directory)
        installed_members.add(destination)
        if is_directory:
            continue
        destinations.add(path, destination)
        member_sources[destination] = name
    return members, frozenset(installed_members), member_sources


def _validated_sdist_members(
    path: Path, archive: tarfile.TarFile
) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    budget = _ArchiveBudget(path)
    for info in archive:
        budget.add(info.name, info.size)
        _require(
            info.isfile() or info.isdir(),
            f"{path.name} archive members must be regular files or directories: "
            f"{info.name!r}",
        )
        name = _canonical_archive_member(path, info.name, directory=info.isdir())
        _require(
            name not in members,
            f"{path.name} contains duplicate archive member {name!r}",
        )
        members[name] = info
    return members


def _iter_bounded_chunks(
    stream: BinaryIO,
    path: Path,
    member: str,
    *,
    maximum: int,
) -> Iterator[bytes]:
    """Yield a member without requesting an unbounded decompression read."""
    total = 0
    while True:
        request = min(ARCHIVE_SCAN_CHUNK_BYTES, maximum - total + 1)
        chunk = stream.read(request)
        _require(
            isinstance(chunk, bytes),
            f"unable to read {member!r} from {path.name}",
        )
        if not chunk:
            return
        total += len(chunk)
        _require(
            total <= maximum,
            f"{path.name} member {member!r} expanded beyond verifier limit {maximum}",
        )
        yield chunk


def _read_bounded_member(
    stream: BinaryIO,
    path: Path,
    member: str,
    *,
    maximum: int,
) -> bytes:
    return b"".join(_iter_bounded_chunks(stream, path, member, maximum=maximum))


class _BoundedArchiveReader:
    """Expose a decompressed tar stream without honoring oversized read hints."""

    def __init__(self, stream: BinaryIO, size: int, path: Path) -> None:
        self._stream = stream
        self._size = size
        self._path = path

    def _remaining(self) -> int:
        return max(0, self._size - self._stream.tell())

    def read(self, size: int = -1) -> bytes:
        remaining = self._remaining()
        request = remaining if size < 0 else min(size, remaining)
        return self._stream.read(request)

    def readline(self, size: int = -1) -> bytes:
        remaining = self._remaining()
        request = remaining if size < 0 else min(size, remaining)
        return self._stream.readline(request)

    def readinto(self, buffer: bytearray | memoryview) -> int:
        view = memoryview(buffer)
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            target = offset
        elif whence == 1:
            target = self._stream.tell() + offset
        elif whence == 2:
            target = self._size + offset
        else:
            raise ValueError(f"invalid seek origin {whence}")
        _require(
            0 <= target <= self._size,
            f"{self._path.name} tar parser sought outside the bounded expanded stream",
        )
        return self._stream.seek(target)

    def tell(self) -> int:
        return self._stream.tell()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def _tar_header_payload_size(path: Path, header: bytes) -> int:
    """Decode the standard octal or GNU base-256 TAR size field safely."""
    try:
        payload_size = tarfile.nti(header[124:136])
    except (ValueError, OverflowError) as error:
        raise AssertionError(f"{path.name} has an invalid TAR header size") from error
    _require(
        0 <= payload_size <= ARCHIVE_MAX_MEMBER_BYTES,
        f"{path.name} TAR header size exceeds verifier member limit",
    )
    return payload_size


def _assert_pax_metadata_admission(path: Path, payload: bytes) -> int:
    """Bound PAX framing before tarfile decodes or applies its fields."""
    offset = 0
    fields = 0
    numeric_keys = frozenset({b"atime", b"ctime", b"gid", b"mtime", b"uid"})
    while offset < len(payload):
        if payload[offset] == 0:
            _require(
                not any(payload[offset:]),
                f"{path.name} has non-padding bytes after PAX metadata",
            )
            break
        separator = payload.find(b" ", offset)
        _require(separator >= 0, f"{path.name} has invalid PAX metadata framing")
        length_text = payload[offset:separator]
        _require(
            1 <= len(length_text) <= 10 and length_text.isdigit(),
            f"{path.name} has invalid PAX metadata length",
        )
        record_length = int(length_text)
        record_end = offset + record_length
        _require(
            5 <= record_length <= len(payload) - offset
            and payload[record_end - 1] == ord("\n"),
            f"{path.name} has invalid PAX metadata record",
        )
        keyword, equals, value = payload[separator + 1 : record_end - 1].partition(b"=")
        _require(
            bool(keyword)
            and equals == b"="
            and len(keyword) <= 128
            and len(value) <= ARCHIVE_MAX_TAR_PAX_FIELD_BYTES,
            f"{path.name} has oversized PAX metadata field",
        )
        _require(
            not keyword.startswith(b"GNU.sparse"),
            f"{path.name} uses unsupported GNU sparse PAX metadata",
        )
        _require(
            keyword != b"size" and keyword in _TAR_ALLOWED_PAX_KEYS,
            f"{path.name} uses unsupported PAX metadata key {keyword!r}",
        )
        _require(
            keyword not in numeric_keys or len(value) <= 64,
            f"{path.name} has an oversized numeric PAX metadata field",
        )
        fields += 1
        _require(
            fields <= ARCHIVE_MAX_TAR_PAX_FIELDS,
            f"{path.name} has too many PAX metadata fields",
        )
        offset = record_end
    return fields


def _assert_tar_metadata_admission(
    path: Path,
    stream: _BoundedArchiveReader,
    expanded_bytes: int,
) -> None:
    """Walk raw TAR records before tarfile processes extension metadata."""
    offset = 0
    headers = 0
    logical_members = 0
    special_records = 0
    consecutive_special_records = 0
    special_extent_bytes = 0
    pax_fields = 0
    while offset < expanded_bytes:
        _require(
            expanded_bytes - offset >= tarfile.BLOCKSIZE,
            f"{path.name} has a truncated TAR header block",
        )
        stream.seek(offset)
        header = _read_exact_archive_bytes(
            path, stream, tarfile.BLOCKSIZE, "TAR header block"
        )
        if not any(header):
            return
        headers += 1
        _require(
            headers <= ARCHIVE_MAX_TAR_HEADER_RECORDS,
            f"{path.name} has more than {ARCHIVE_MAX_TAR_HEADER_RECORDS} TAR headers",
        )
        payload_size = _tar_header_payload_size(path, header)
        member_type = header[156:157]
        _require(
            member_type != tarfile.GNUTYPE_SPARSE,
            f"{path.name} uses unsupported GNU sparse TAR metadata",
        )
        if member_type not in _TAR_SPECIAL_METADATA_TYPES:
            try:
                member = tarfile.TarInfo.frombuf(
                    header,
                    tarfile.ENCODING,
                    "surrogateescape",
                )
            except (tarfile.HeaderError, UnicodeError, ValueError) as error:
                raise AssertionError(
                    f"{path.name} has an invalid TAR header"
                ) from error
            _require(
                member.isfile() or member.isdir(),
                f"{path.name} archive members must be regular files or directories: "
                f"{member.name!r}",
            )
            _require(
                not member.isdir() or payload_size == 0,
                f"{path.name} archive members must be regular files or directories: "
                f"{member.name!r}",
            )
        padded_payload_size = (
            (payload_size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE
        ) * tarfile.BLOCKSIZE
        next_offset = offset + tarfile.BLOCKSIZE + padded_payload_size
        _require(
            next_offset <= expanded_bytes,
            f"{path.name} has a truncated TAR member payload",
        )
        if member_type in _TAR_SPECIAL_METADATA_TYPES:
            special_records += 1
            consecutive_special_records += 1
            # tarfile's PAX/GNU extension handlers read ``_block(size)``, not
            # merely the declared payload. Admit and inspect that exact padded
            # extent before the parser can materialize it.
            special_extent_bytes += padded_payload_size
            _require(
                special_records <= ARCHIVE_MAX_TAR_SPECIAL_METADATA_RECORDS
                and consecutive_special_records
                <= ARCHIVE_MAX_TAR_CONSECUTIVE_SPECIAL_RECORDS
                and padded_payload_size <= ARCHIVE_MAX_TAR_SPECIAL_METADATA_BYTES
                and special_extent_bytes
                <= ARCHIVE_MAX_TAR_SPECIAL_METADATA_TOTAL_BYTES,
                f"{path.name} has excessive TAR extension metadata",
            )
            stream.seek(offset + tarfile.BLOCKSIZE)
            padded_payload = _read_exact_archive_bytes(
                path,
                stream,
                padded_payload_size,
                "TAR extension metadata",
            )
            payload = padded_payload[:payload_size]
            _require(
                not any(padded_payload[payload_size:]),
                f"{path.name} has nonzero TAR extension metadata padding",
            )
            if member_type in {
                tarfile.XHDTYPE,
                tarfile.XGLTYPE,
                tarfile.SOLARIS_XHDTYPE,
            }:
                pax_fields += _assert_pax_metadata_admission(path, payload)
                _require(
                    pax_fields <= ARCHIVE_MAX_TAR_PAX_FIELDS_TOTAL,
                    f"{path.name} has too many PAX metadata fields",
                )
        else:
            consecutive_special_records = 0
            logical_members += 1
            _require(
                logical_members <= ARCHIVE_MAX_MEMBERS,
                f"{path.name} has more than {ARCHIVE_MAX_MEMBERS} archive members",
            )
        offset = next_offset


def _read_zip_member(
    path: Path,
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    maximum: int,
) -> bytes:
    _require(
        info.compress_type in SUPPORTED_WHEEL_COMPRESSION and info.file_size <= maximum,
        f"{path.name} member {info.filename!r} exceeds safe read limit {maximum}",
    )
    try:
        with archive.open(info) as stream:
            return _read_bounded_member(stream, path, info.filename, maximum=maximum)
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:
        raise AssertionError(
            f"unable to read {info.filename!r} from {path.name}: {error}"
        ) from error


def _read_tar_member(
    path: Path,
    archive: tarfile.TarFile,
    info: tarfile.TarInfo,
    *,
    maximum: int,
) -> bytes:
    _require(
        info.size <= maximum,
        f"{path.name} member {info.name!r} exceeds safe read limit {maximum}",
    )
    try:
        stream = archive.extractfile(info)
        _require(stream is not None, f"unable to read {info.name!r} from {path.name}")
        assert stream is not None
        with stream:
            return _read_bounded_member(stream, path, info.name, maximum=maximum)
    except (OSError, EOFError, tarfile.TarError) as error:
        raise AssertionError(
            f"unable to read {info.name!r} from {path.name}: {error}"
        ) from error


@contextmanager
def _open_bounded_sdist(path: Path) -> Iterator[tarfile.TarFile]:
    """Expand a gzip sdist into bounded temporary storage before tar parses it.

    PAX and GNU metadata is consumed by ``tarfile`` before normal member
    headers. Counting the complete decompressed stream first therefore bounds
    those hidden records, padding, and trailers as well as ordinary files.
    """
    try:
        with path.open("rb") as raw:
            _open_archive_size(path, raw)
            raw.seek(0)
            with gzip.GzipFile(fileobj=raw, mode="rb") as source:
                with tempfile.SpooledTemporaryFile(
                    max_size=ARCHIVE_SCAN_CHUNK_BYTES, mode="w+b"
                ) as expanded:
                    expanded_bytes = 0
                    for chunk in _iter_bounded_chunks(
                        source,
                        path,
                        "gzip stream",
                        maximum=ARCHIVE_MAX_EXPANDED_BYTES,
                    ):
                        expanded.write(chunk)
                        expanded_bytes += len(chunk)
                    expanded.seek(0)
                    bounded_expanded = _BoundedArchiveReader(
                        expanded, expanded_bytes, path
                    )
                    _assert_tar_metadata_admission(
                        path,
                        bounded_expanded,
                        expanded_bytes,
                    )
                    bounded_expanded.seek(0)
                    with tarfile.open(fileobj=bounded_expanded, mode="r:") as archive:
                        yield archive
    except (OSError, EOFError, gzip.BadGzipFile, tarfile.TarError) as error:
        raise AssertionError(
            f"unable to inspect bounded sdist {path.name}: {error}"
        ) from error


def _scan_archive_member(
    path: Path,
    member: str,
    stream: BinaryIO,
) -> tuple[bool, tuple[str, ...]]:
    """Inspect one member after streaming it through the admission bound.

    Keeping the existing whole-member matcher semantics matters: its regular
    expressions deliberately consider byte boundaries and the full UTF-8 value.
    The bounded reader caps this one allocation before the matcher sees it.
    """
    data = _read_bounded_member(
        stream,
        path,
        member,
        maximum=ARCHIVE_MAX_MEMBER_BYTES,
    )
    if _is_nested_archive_member(member, data):
        return True, ()
    native_member = _is_native_member(member, data)
    scan_data = _rt_scan_data(member, data)
    source_member = _is_source_text_member(
        member,
        scan_data,
        native_member=native_member,
    )
    if not native_member and not source_member:
        return False, ()
    return False, tuple(
        _forbidden_rt_content(
            scan_data,
            source_member=source_member,
            native_member=native_member,
        )
    )


def _validated_sdist_root(path: Path, members: Iterable[str]) -> str:
    roots = {name.split("/", 1)[0] for name in members}
    _require(len(roots) == 1, f"{path.name} must contain one top-level directory")
    root = next(iter(roots))
    expected_root = path.name.removesuffix(".tar.gz")
    _require(
        root == expected_root,
        f"{path.name} root {root!r} does not match canonical archive filename stem "
        f"{expected_root!r}",
    )
    return root


def _assert_no_precision_distribution_identity(artifact: Artifact) -> None:
    identities = [
        artifact.path.name,
        *artifact.members,
        *_artifact_archive_members(artifact),
    ]
    forbidden = sorted(
        identity
        for identity in identities
        if FORBIDDEN_PRECISION_DISTRIBUTION_IDENTITY.search(identity)
    )
    _require(
        not forbidden,
        f"{artifact.path.name} contains forbidden precision-specific package "
        f"identities: {forbidden}",
    )


def _run_export_tool(command: list[str], native_path: Path) -> str:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise AssertionError(
            f"{command[0]} is required to inspect exact exports from {native_path.name}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip()
        raise AssertionError(
            f"unable to inspect exact exports from {native_path.name} with "
            f"{' '.join(command)}: {detail}"
        ) from exc
    return result.stdout


def _native_exported_symbols(native_path: Path, native: bytes) -> set[str]:
    if native.startswith(b"\x7fELF"):
        output = _run_export_tool(
            ["readelf", "--dyn-syms", "--wide", str(native_path)], native_path
        )
        exports = set()
        for line in output.splitlines():
            fields = line.split()
            if (
                len(fields) >= 8
                and fields[0].endswith(":")
                and fields[4] in {"GLOBAL", "WEAK"}
                and fields[6] != "UND"
            ):
                exports.add(fields[7].split("@", 1)[0])
        return exports
    if native.startswith(b"MZ"):
        if os.name == "nt":
            output = _run_export_tool(
                ["dumpbin", "/exports", str(native_path)], native_path
            )
            return {
                match.group(1)
                for line in output.splitlines()
                if (
                    match := re.match(
                        r"^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+"
                        r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=.*)?$",
                        line,
                    )
                )
            }
        output = _run_export_tool(
            ["llvm-readobj", "--coff-exports", str(native_path)], native_path
        )
        return {
            match.group(1)
            for line in output.splitlines()
            if (match := re.match(r"^\s*Name:\s+(\S+)\s*$", line))
        }
    if native.startswith(
        (
            b"\xca\xfe\xba\xbe",
            b"\xca\xfe\xba\xbf",
            b"\xce\xfa\xed\xfe",
            b"\xcf\xfa\xed\xfe",
            b"\xbf\xba\xfe\xca",
            b"\xfe\xed\xfa\xce",
            b"\xfe\xed\xfa\xcf",
        )
    ):
        if sys.platform == "darwin":
            output = _run_export_tool(["nm", "-gjU", str(native_path)], native_path)
            return {
                line.strip().removeprefix("_")
                for line in output.splitlines()
                if line.strip()
            }
        output = _run_export_tool(
            [
                "llvm-nm",
                "--defined-only",
                "--extern-only",
                "--format=posix",
                str(native_path),
            ],
            native_path,
        )
        return {
            line.split()[0].removeprefix("_")
            for line in output.splitlines()
            if line.split()
        }
    raise AssertionError(
        f"cannot identify native binary format for exact ABI export inspection: "
        f"{native_path.name}"
    )


def _assert_native_precision_abi(
    archive: zipfile.ZipFile,
    artifact: Artifact,
    native_member: str,
    backend: str,
) -> None:
    source_member = _artifact_member_source(artifact, native_member)
    try:
        info = archive.getinfo(source_member)
    except KeyError as error:
        raise AssertionError(
            f"{artifact.path.name} has no native payload {native_member!r}"
        ) from error
    native = _read_zip_member(
        artifact.path,
        archive,
        info,
        maximum=ARCHIVE_MAX_MEMBER_BYTES,
    )
    with tempfile.TemporaryDirectory(prefix="gafime-native-exports-") as temporary:
        native_path = Path(temporary) / PurePosixPath(native_member).name
        native_path.write_bytes(native)
        exports = _native_exported_symbols(native_path, native)
    missing = [
        identity.decode("ascii")
        for identity in REQUIRED_PRECISION_ABI_IDENTITIES
        if identity.decode("ascii") not in exports
    ]
    _require(
        not missing,
        f"{artifact.path.name} native payload {native_member} is missing additive "
        f"precision ABI identities: {missing}",
    )
    unexpected = [
        identity.decode("ascii")
        for identity in FORBIDDEN_PREFREEZE_PRECISION_ABI_IDENTITIES
        if identity.decode("ascii") in exports
    ]
    _require(
        not unexpected,
        f"{artifact.path.name} native payload {native_member} exposes removed "
        f"pre-freeze precision ABI identities: {unexpected}",
    )


def _sdist_member_bytes(artifact: Artifact, relative: str) -> bytes:
    with _open_bounded_sdist(artifact.path) as archive:
        members = _validated_sdist_members(artifact.path, archive)
        root = _validated_sdist_root(artifact.path, members)
        member_name = f"{root}/{relative}"
        member = members.get(member_name)
        _require(
            member is not None and member.isfile(),
            f"{artifact.path.name} expected one source member {relative!r}",
        )
        assert member is not None
        return _read_tar_member(
            artifact.path,
            archive,
            member,
            maximum=ARCHIVE_MAX_MEMBER_BYTES,
        )


def _forbidden_rt_path(path: str) -> bool:
    lowered = path.lower()
    if "optix" in lowered:
        return True
    return "rt" in {token for token in re.split(r"[^a-z0-9]+", lowered) if token}


def _is_native_member(member: str, data: bytes) -> bool:
    name = PurePosixPath(member).name.lower()
    return (
        name.endswith(NATIVE_WHEEL_SUFFIXES)
        or ".so." in name
        or data.startswith(NATIVE_MAGIC_PREFIXES)
    )


def _is_sdist_source_member(member: str) -> bool:
    path = PurePosixPath(member)
    return (
        path.name in SDIST_SOURCE_NAMES or path.suffix.lower() in SDIST_SOURCE_SUFFIXES
    )


def _is_nested_archive_member(member: str, data: bytes) -> bool:
    name = PurePosixPath(member).name.lower()
    return (
        name.endswith(NESTED_ARCHIVE_SUFFIXES)
        or data.startswith(NESTED_ARCHIVE_MAGIC_PREFIXES)
        or (len(data) >= 262 and data[257:262] == b"ustar")
    )


def _is_utf8_text(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _is_source_text_member(member: str, data: bytes, *, native_member: bool) -> bool:
    name = PurePosixPath(member).name
    return (
        name not in NON_IMPLEMENTATION_HASH_MEMBERS
        and not native_member
        and (_is_sdist_source_member(member) or _is_utf8_text(data))
    )


def _rt_scan_data(member: str, data: bytes) -> bytes:
    if member != "gafime_cuda/build_policy.json":
        return data
    # These two exact declaration keys are validated with the complete policy
    # object later. Neutralize only their names so the archive-wide source scan
    # still rejects any forbidden implementation value or additional identity.
    return data.replace(b'"optix_rt"', b'"acceleration_policy"').replace(
        b'"rt_sources_included"', b'"experimental_sources_included"'
    )


def _forbidden_rt_content(
    data: bytes, *, source_member: bool, native_member: bool = False
) -> list[str]:
    findings = []
    if FORBIDDEN_RT_ABI_IDENTITIES.search(data):
        findings.append("RT-only decision-path GPU ABI")
    if FORBIDDEN_RT_DISTRIBUTION_IDENTITY.search(data):
        findings.append("retired RT distribution identity")
    if (source_member or native_member) and FORBIDDEN_RT_SOURCE_IDENTITIES.search(data):
        findings.append("RT-only source identity")
    if (source_member or native_member) and FORBIDDEN_OPTIX_IDENTIFIERS.search(data):
        findings.append("OptiX implementation identifier")
    # Broad snake/camel-case heuristics are useful for textual implementation
    # source, but arbitrary fatbinary bytes can coincidentally spell short
    # camel-case tokens. Native members retain the exact ABI, distribution,
    # source-identity, and OptiX checks above.
    if source_member and FORBIDDEN_RT_IDENTIFIER.search(data):
        findings.append("RT implementation identifier")
    return findings


def _format_rt_findings(findings: list[str]) -> str:
    limit = 20
    rendered = findings[:limit]
    if len(findings) > limit:
        rendered.append(f"... and {len(findings) - limit} more")
    return "; ".join(rendered)


def _assert_rt_matchers() -> None:
    forbidden_source_samples = (
        b"gafime_gpu_decision_path_membership",
        b"gafime_gpu_decision_path_score",
        b"gafime_gpu_decision_path_release_device_state",
        b"DecisionPathRtPolicy",
        b"GafimeDecisionPathScoreBatch",
        b"supports_decision_path_membership",
        b"decision_path_score_abi",
        b"OptixDeviceContext",
        b"nvoptix.dll",
        b"cuda_rt_optional",
        b"gafime_cuda_rt",
    )
    for sample in forbidden_source_samples:
        _require(
            bool(_forbidden_rt_content(sample, source_member=True)),
            f"RT artifact matcher missed {sample!r}",
        )

    allowed_samples = (
        b"OptiX RT is disabled in every standard artifact.",
        b'{"optix_rt": "off", "rt_sources_included": false}',
        b"gafime_cuda_runtime",
        b"gafime_gpu_decision_path_scoreboard",
        b"startTime = monotonic_ns()",
    )
    for sample in allowed_samples:
        _require(
            not _forbidden_rt_content(sample, source_member=False),
            f"RT artifact matcher rejected allowed policy data {sample!r}",
        )

    _require(
        not _forbidden_rt_content(b"QvYRtE", source_member=False, native_member=True),
        "native artifact matcher must not interpret arbitrary fatbinary bytes "
        "as source identifiers",
    )
    for sample in (
        b"gafime_gpu_decision_path_membership",
        b"GafimeDecisionPathScoreBatch",
        b"OptixDeviceContext",
    ):
        _require(
            bool(
                _forbidden_rt_content(sample, source_member=False, native_member=True)
            ),
            f"native artifact matcher missed exact forbidden identity {sample!r}",
        )

    _require(
        _is_native_member("payload.bin", b"\x7fELF\x02\x01")
        and _is_native_member("payload.dll", b"not-a-real-binary"),
        "native artifact detection must cover magic and suffix identities",
    )
    _require(
        _is_sdist_source_member("src/cuda/geometry.inc")
        and _is_utf8_text(b"implementation source"),
        "source artifact detection must cover neutral include fragments",
    )
    _require(
        _is_source_text_member(
            "src/cuda/geometry", b"rt_launch_geometry", native_member=False
        )
        and not _is_source_text_member(
            "gafime.dist-info/RECORD", b"QvYRtE", native_member=False
        ),
        "source text detection must cover extensionless implementation files "
        "without interpreting wheel hash manifests as source",
    )
    allowed_policy = b'{"optix_rt":"off","rt_sources_included":false}'
    _require(
        not _forbidden_rt_content(
            _rt_scan_data("gafime_cuda/build_policy.json", allowed_policy),
            source_member=True,
        )
        and bool(
            _forbidden_rt_content(
                _rt_scan_data("crates/gafime-py/src/build_policy.json", allowed_policy),
                source_member=True,
            )
        ),
        "only the exact validated CUDA policy path may use disabled-policy keys",
    )
    _require(
        _is_nested_archive_member("geometry.zip", b"not-a-real-archive")
        and _is_nested_archive_member("geometry.dat", b"PK\x03\x04payload"),
        "nested archive detection must cover suffix and magic identities",
    )


def _assert_wheel_rt_free(
    path: Path, archive: zipfile.ZipFile, members: frozenset[str]
) -> None:
    forbidden_paths = sorted(member for member in members if _forbidden_rt_path(member))
    _require(
        not forbidden_paths,
        f"{path.name} contains forbidden RT/OptiX archive members: {forbidden_paths}",
    )
    findings = []
    nested_archives = []
    file_infos = sorted(
        (info for info in archive.infolist() if not info.is_dir()),
        key=lambda info: info.filename,
    )
    for info in file_infos:
        member = info.filename.rstrip("/")
        try:
            with archive.open(info) as stream:
                nested, member_findings = _scan_archive_member(path, member, stream)
        except (OSError, RuntimeError, zipfile.BadZipFile) as error:
            raise AssertionError(
                f"unable to inspect {member!r} from {path.name}: {error}"
            ) from error
        if nested:
            nested_archives.append(member)
            continue
        for identity in member_findings:
            findings.append(f"{member}: {identity}")
    _require(
        not nested_archives,
        f"{path.name} contains forbidden nested archive members: {nested_archives}",
    )
    _require(
        not findings,
        f"{path.name} compiled native members contain forbidden RT/OptiX "
        f"identities: {_format_rt_findings(findings)}",
    )


def _assert_sdist_rt_free(
    path: Path,
    archive: tarfile.TarFile,
    root: str,
    member_infos: dict[str, tarfile.TarInfo],
) -> None:
    raw_members = frozenset(member_infos)
    members = sorted(
        name[len(root) + 1 :]
        for name in raw_members
        if name.startswith(f"{root}/") and len(name) > len(root) + 1
    )
    forbidden_paths = sorted(member for member in members if _forbidden_rt_path(member))
    _require(
        not forbidden_paths,
        f"{path.name} contains forbidden RT/OptiX archive members: {forbidden_paths}",
    )

    findings = []
    nested_archives = []
    for name, info in sorted(member_infos.items()):
        if not info.isfile() or not name.startswith(f"{root}/"):
            continue
        member = name[len(root) + 1 :]
        try:
            extracted = archive.extractfile(info)
            _require(extracted is not None, f"unable to inspect {info.name}")
            assert extracted is not None
            with extracted:
                nested, member_findings = _scan_archive_member(path, member, extracted)
        except (OSError, EOFError, tarfile.TarError) as error:
            raise AssertionError(
                f"unable to inspect {member!r} from {path.name}: {error}"
            ) from error
        if nested:
            nested_archives.append(member)
            continue
        for identity in member_findings:
            findings.append(f"{member}: {identity}")
    _require(
        not nested_archives,
        f"{path.name} contains forbidden nested archive members: {nested_archives}",
    )
    _require(
        not findings,
        f"{path.name} contains forbidden RT/OptiX source or ABI identities: "
        f"{_format_rt_findings(findings)}",
    )


def _metadata_from_text(text: str, path: Path) -> tuple[str, str, object]:
    metadata = Parser().parsestr(text)
    name = metadata.get("Name")
    version = metadata.get("Version")
    _require(bool(name), f"{path.name} metadata has no Name")
    _require(bool(version), f"{path.name} metadata has no Version")
    return _canonical_name(str(name)), str(version), metadata


def _rocm_wheel_limits() -> dict[str, object]:
    policy = _load_rocm_system_policy(ROOT)
    limits = policy["artifact_limits"]
    _require(isinstance(limits, dict), "ROCm artifact limits must be a mapping")
    return limits


def _assert_rocm_wheel_compressed_admission(path: Path) -> dict[str, object]:
    """Apply the checked-in ROCm compressed-byte ceiling before ZIP parsing."""
    limits = _rocm_wheel_limits()
    wheel_bytes = path.stat().st_size
    _require(
        wheel_bytes <= limits["wheel_bytes"],
        f"{path.name} size {wheel_bytes} exceeds policy limit {limits['wheel_bytes']}",
    )
    return limits


def _assert_rocm_wheel_admission(
    path: Path,
    distribution: str,
    member_infos: dict[str, zipfile.ZipInfo],
    member_sources: dict[str, str],
) -> None:
    """Apply the reviewed ROCm artifact ceilings before full-content scanning."""
    if distribution != "gafime-rocm":
        return
    limits = _assert_rocm_wheel_compressed_admission(path)
    file_infos = [info for info in member_infos.values() if not info.is_dir()]
    uncompressed_bytes = sum(info.file_size for info in file_infos)
    _require(
        uncompressed_bytes <= limits["wheel_uncompressed_bytes"],
        f"{path.name} uncompressed size {uncompressed_bytes} exceeds policy limit "
        f"{limits['wheel_uncompressed_bytes']}",
    )
    native_name = "gafime_rocm/libgafime_rocm.so"
    source_name = member_sources.get(native_name)
    _require(
        source_name is not None,
        f"{path.name} must contain one Linux ROCm native payload",
    )
    native_info = member_infos[source_name]
    _require(
        native_info.file_size <= limits["native_payload_uncompressed_bytes"],
        f"{path.name} native payload size {native_info.file_size} exceeds policy limit "
        f"{limits['native_payload_uncompressed_bytes']}",
    )


def _read_wheel(path: Path) -> Artifact:
    try:
        filename_prefix, wheel_python_tag, abi_tag, platform_tag = path.name[
            :-4
        ].rsplit("-", 3)
        prefix_parts = filename_prefix.split("-")
        if not path.name.endswith(".whl") or len(prefix_parts) not in (2, 3):
            raise ValueError
        build_tag = prefix_parts[2] if len(prefix_parts) == 3 else ""
    except ValueError as exc:
        raise AssertionError(f"invalid wheel filename: {path.name}") from exc
    _require(
        not build_tag or re.fullmatch(r"[0-9][A-Za-z0-9_]*", build_tag) is not None,
        f"invalid wheel filename: {path.name}: non-canonical build tag {build_tag!r}",
    )
    filename_distribution = _canonical_name(prefix_parts[0])
    if filename_distribution == "gafime-rocm":
        _assert_rocm_wheel_compressed_admission(path)
    _assert_archive_compressed_limit(path)
    with _open_bounded_wheel(path) as archive:
        member_infos, members, member_sources = _validated_wheel_members(path, archive)
        archive_members = frozenset(member_infos)
        _assert_rocm_wheel_admission(
            path,
            filename_distribution,
            member_infos,
            member_sources,
        )
        candidates = sorted(
            name for name in members if name.endswith(".dist-info/METADATA")
        )
        _require(len(candidates) == 1, f"{path.name} must contain one METADATA file")
        metadata_text = _read_zip_member(
            path,
            archive,
            member_infos[member_sources[candidates[0]]],
            maximum=ARCHIVE_METADATA_BYTES,
        ).decode("utf-8")
        distribution, version, metadata = _metadata_from_text(metadata_text, path)
        if distribution != filename_distribution:
            _assert_rocm_wheel_admission(
                path,
                distribution,
                member_infos,
                member_sources,
            )
        _assert_wheel_rt_free(path, archive, archive_members)
        wheel_candidates = sorted(
            name for name in members if name.endswith(".dist-info/WHEEL")
        )
        _require(len(wheel_candidates) == 1, f"{path.name} must contain one WHEEL file")
        wheel_metadata = Parser().parsestr(
            _read_zip_member(
                path,
                archive,
                member_infos[member_sources[wheel_candidates[0]]],
                maximum=ARCHIVE_METADATA_BYTES,
            ).decode("utf-8")
        )
        policy_names = sorted(
            f"{package}/build_policy.json"
            for _, package, _ in PAYLOAD_IDENTITIES.values()
            if f"{package}/build_policy.json" in members
        )
        _require(
            len(policy_names) <= 1,
            f"{path.name} contains multiple payload build policies: {policy_names}",
        )
        build_policy = (
            json.loads(
                _read_zip_member(
                    path,
                    archive,
                    member_infos[member_sources[policy_names[0]]],
                    maximum=ARCHIVE_METADATA_BYTES,
                ).decode("utf-8")
            )
            if policy_names
            else None
        )
        provenance_names = sorted(
            f"{package}/build_provenance.json"
            for backend, package, _ in PAYLOAD_IDENTITIES.values()
            if backend == "cuda" and f"{package}/build_provenance.json" in members
        )
        _require(
            len(provenance_names) <= 1,
            f"{path.name} contains multiple CUDA build provenance records: "
            f"{provenance_names}",
        )
        build_provenance = (
            json.loads(
                _read_zip_member(
                    path,
                    archive,
                    member_infos[member_sources[provenance_names[0]]],
                    maximum=ARCHIVE_METADATA_BYTES,
                ).decode("utf-8")
            )
            if provenance_names
            else None
        )
    filename_version = prefix_parts[1]
    _require(
        filename_distribution == distribution,
        f"{path.name} filename distribution {filename_distribution!r} does not match "
        f"METADATA Name {distribution!r}",
    )
    _require(
        filename_version == version,
        f"{path.name} filename version {filename_version!r} does not match "
        f"METADATA Version {version!r}",
    )
    python_tags = frozenset(wheel_python_tag.split("."))
    abi_tags = frozenset(abi_tag.split("."))
    platform_tags = frozenset(platform_tag.split("."))
    expected_python_tags = {
        python_tag(version) for version in RELEASE_MANIFEST.supported_python
    }
    _require(
        len(python_tags) == 1
        and python_tags == abi_tags
        and python_tags <= expected_python_tags,
        f"{path.name} must use one matching per-CPython interpreter/ABI tag from "
        f"{sorted(expected_python_tags)}",
    )
    filename_tags = {
        f"{python}-{abi}-{platform}"
        for python in python_tags
        for abi in abi_tags
        for platform in platform_tags
    }
    wheel_tags = set(wheel_metadata.get_all("Tag", []))
    _require(
        wheel_tags == filename_tags,
        f"{path.name} filename tags {sorted(filename_tags)} do not match "
        f"internal WHEEL tags {sorted(wheel_tags)}",
    )
    internal_build = wheel_metadata.get("Build", "")
    _require(
        internal_build == build_tag,
        f"{path.name} filename build tag {build_tag!r} does not match "
        f"internal WHEEL Build {internal_build!r}",
    )
    return Artifact(
        path=path,
        kind="wheel",
        distribution=distribution,
        version=version,
        metadata=metadata,
        members=members,
        platforms=platform_tags,
        python_tags=python_tags,
        build_policy=build_policy,
        build_provenance=build_provenance,
        archive_members=archive_members,
        member_sources=tuple(sorted(member_sources.items())),
    )


def _read_sdist(path: Path) -> Artifact:
    with _open_bounded_sdist(path) as archive:
        member_infos = _validated_sdist_members(path, archive)
        raw_members = frozenset(member_infos)
        root = _validated_sdist_root(path, raw_members)
        members = frozenset(
            name[len(root) + 1 :]
            for name in raw_members
            if name.startswith(f"{root}/") and len(name) > len(root) + 1
        )
        _assert_sdist_rt_free(path, archive, root, member_infos)
        metadata_name = f"{root}/PKG-INFO"
        _require(metadata_name in raw_members, f"{path.name} has no root PKG-INFO")
        metadata_text = _read_tar_member(
            path,
            archive,
            member_infos[metadata_name],
            maximum=ARCHIVE_METADATA_BYTES,
        ).decode("utf-8")
        policy_names = sorted(
            f"{root}/{package}/build_policy.json"
            for _, package, _ in PAYLOAD_IDENTITIES.values()
            if f"{root}/{package}/build_policy.json" in raw_members
        )
        _require(
            len(policy_names) <= 1,
            f"{path.name} contains multiple payload build policies: {policy_names}",
        )
        build_policy = (
            json.loads(
                _read_tar_member(
                    path,
                    archive,
                    member_infos[policy_names[0]],
                    maximum=ARCHIVE_METADATA_BYTES,
                ).decode("utf-8")
            )
            if policy_names
            else None
        )
        provenance_names = sorted(
            f"{root}/{package}/build_provenance.json"
            for backend, package, _ in PAYLOAD_IDENTITIES.values()
            if backend == "cuda"
            and f"{root}/{package}/build_provenance.json" in raw_members
        )
        _require(
            len(provenance_names) <= 1,
            f"{path.name} contains multiple CUDA build provenance records: "
            f"{provenance_names}",
        )
        build_provenance = (
            json.loads(
                _read_tar_member(
                    path,
                    archive,
                    member_infos[provenance_names[0]],
                    maximum=ARCHIVE_METADATA_BYTES,
                ).decode("utf-8")
            )
            if provenance_names
            else None
        )
    distribution, version, metadata = _metadata_from_text(metadata_text, path)
    return Artifact(
        path=path,
        kind="sdist",
        distribution=distribution,
        version=version,
        metadata=metadata,
        members=members,
        build_policy=build_policy,
        build_provenance=build_provenance,
    )


def _discover_artifacts(path: Path) -> list[Artifact]:
    paths: list[Path]
    if path.is_file():
        paths = [path]
    else:
        paths = sorted(
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file()
            and (candidate.name.endswith(".whl") or candidate.name.endswith(".tar.gz"))
        )
    _require(bool(paths), f"no wheels or source distributions found under {path}")
    names = [candidate.name for candidate in paths]
    _require(
        len(names) == len(set(names)), f"duplicate artifact filenames found: {names}"
    )
    artifacts = [
        _read_wheel(candidate)
        if candidate.name.endswith(".whl")
        else _read_sdist(candidate)
        for candidate in paths
    ]
    unknown = sorted(
        {artifact.distribution for artifact in artifacts} - set(DISTRIBUTIONS)
    )
    _require(not unknown, f"unexpected distributions in release artifacts: {unknown}")
    return artifacts


def _assert_license(artifact: Artifact) -> None:
    metadata = artifact.metadata
    expression = metadata.get("License-Expression")
    _require(
        expression == LICENSE_EXPRESSION,
        f"{artifact.path.name} License-Expression is {expression!r}, expected {LICENSE_EXPRESSION!r}",
    )
    license_files = metadata.get_all("License-File", [])
    _require(
        any(PurePosixPath(value).name == "LICENSE" for value in license_files),
        f"{artifact.path.name} metadata does not declare LICENSE",
    )
    _require(
        any(PurePosixPath(member).name == "LICENSE" for member in artifact.members),
        f"{artifact.path.name} does not contain LICENSE",
    )


def _assert_common_metadata(artifact: Artifact, version: str) -> None:
    _require(
        artifact.version == version,
        f"{artifact.path.name} metadata version {artifact.version!r} != {version!r}",
    )
    _assert_license(artifact)
    minimum = f">={RELEASE_MANIFEST.supported_python[0]}"
    _require(
        artifact.metadata.get_all("Requires-Python", []) == [minimum],
        f"{artifact.path.name} must declare Requires-Python: {minimum} exactly once",
    )
    raw_requirements = artifact.metadata.get_all("Requires-Dist", [])
    requirements = {
        requirement.split(";", 1)[0].strip() for requirement in raw_requirements
    }
    if artifact.distribution == "gafime":
        _assert_polars_package_profiles(raw_requirements, artifact.path.name)
        payload_dependencies = sorted(
            requirement
            for requirement in requirements
            if re.match(r"(?i)^gafime[-_.](cuda|rocm|metal)\b", requirement)
        )
        _require(
            not payload_dependencies,
            f"{artifact.path.name} Core metadata depends on payload distributions: "
            f"{payload_dependencies}",
        )
        return
    _require(
        f"gafime=={version}" in requirements,
        f"{artifact.path.name} must require the exact base gafime version {version}",
    )


CORE_LOCAL_SDIST_EXCLUSIONS = {
    "crates/gafime-types/src/local_cmake_experiment.rs",
    "crates/gafime-gpu-sys/src/local_cmake_experiment.rs",
    "crates/gafime-gpu-sys/src/tests/local_cmake_experiment.rs",
    "crates/gafime-gpu-sys/tests/local_cmake_experiment_numeric_domain.rs",
    "crates/gafime-py/src/generated/local_cmake_experiment.rs",
    "crates/gafime-py/src/runtime/local_cmake_experiment.rs",
    "crates/gafime-gpu-sys/src/resident_recipe.rs",
    "crates/gafime-gpu-sys/src/resident_recipe/**",
    "crates/gafime-gpu-sys/tests/local_resident_recipe.rs",
    "crates/gafime-py/src/resident_recipe/gpu.rs",
    "crates/gafime-py/src/resident_recipe/gpu/**",
    "crates/gafime-py/src/cuda_recipe_dlpack.rs",
    "crates/gafime-py/src/continuous/local_screened_device_maxima.rs",
    "crates/gafime-py/src/continuous/temporal_maxima_tests/screened_device.rs",
}


def _assert_core_sdist(artifact: Artifact, root: Path) -> None:
    _require(
        artifact.kind == "sdist" and artifact.distribution == "gafime",
        f"expected core sdist, found {artifact.path.name}",
    )
    expected_native = {
        path.relative_to(root).as_posix()
        for path in (root / "src" / "common").rglob("*")
        if path.is_file()
    }
    expected = expected_native | {
        "Cargo.lock",
        "Cargo.toml",
        "LICENSE",
        "README.md",
        "pyproject.toml",
    }
    missing = sorted(expected - artifact.members)
    _require(not missing, f"core sdist is missing reproducibility sources: {missing}")
    backend_sources = sorted(
        member
        for member in artifact.members
        if member.startswith(("src/cuda/", "src/rocm/", "src/metal/", "tests/gpu/"))
    )
    _require(
        not backend_sources,
        f"core sdist must not carry backend or experimental test sources: "
        f"{backend_sources}",
    )
    # Check the archive itself as well as the build configuration.
    local_sources = sorted(
        member
        for member in artifact.members
        if any(fnmatchcase(member, pattern) for pattern in CORE_LOCAL_SDIST_EXCLUSIONS)
    )
    _require(
        not local_sources,
        f"core sdist contains local experiment sources: {local_sources}",
    )
    payload_members = sorted(
        member
        for member in artifact.members
        if member.startswith(
            tuple(f"{package}/" for _, package, _ in PAYLOAD_IDENTITIES.values())
        )
    )
    _require(
        not payload_members,
        f"core sdist contains external payload files: {payload_members}",
    )


def _payload_identity(distribution: str) -> tuple[str, str, str | None]:
    _require(
        distribution in PAYLOAD_IDENTITIES,
        f"unknown payload distribution identity: {distribution}",
    )
    return PAYLOAD_IDENTITIES[distribution]


def _native_library_names(package: str) -> set[str]:
    return {
        f"{package}.dll",
        f"lib{package}.so",
        f"{package}.so",
        f"{package}.pyd",
    }


def _assert_payload_sdist(artifact: Artifact, expected_distribution: str) -> None:
    backend, package, _ = _payload_identity(expected_distribution)
    expected_sources = {
        "cuda": CUDA_SDIST_SOURCES,
        "rocm": ROCM_SDIST_SOURCES,
    }[backend]
    _require(
        artifact.kind == "sdist" and artifact.distribution == expected_distribution,
        f"expected {expected_distribution} sdist, found {artifact.path.name}",
    )
    expected = expected_sources | {
        "LICENSE",
        "MANIFEST.in",
        "PKG-INFO",
        "README.md",
        "gafime/_dummy.c",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        f"{package}/__init__.py",
        f"{package}/build_policy.json",
        f"{package}.egg-info/PKG-INFO",
        f"{package}.egg-info/SOURCES.txt",
        f"{package}.egg-info/dependency_links.txt",
        f"{package}.egg-info/requires.txt",
        f"{package}.egg-info/top_level.txt",
    }
    missing = sorted(expected - artifact.members)
    _require(not missing, f"{expected_distribution} sdist is missing files: {missing}")
    allowed = expected | {
        "gafime",
        package,
        f"{package}.egg-info",
        "src",
        "src/common",
        f"src/{backend}",
    }
    unexpected = sorted(artifact.members - allowed)
    _require(
        not unexpected,
        f"{expected_distribution} sdist contains unexpected members: {unexpected}",
    )
    other_packages = {
        f"{other_package}/"
        for distribution, (_, other_package, _) in PAYLOAD_IDENTITIES.items()
        if distribution != expected_distribution
    }
    leaked = sorted(
        member
        for member in artifact.members
        if any(
            member.startswith(f"src/{other_backend}/")
            for other_backend in {"cuda", "rocm", "metal"} - {backend}
        )
        or any(member.startswith(prefix) for prefix in other_packages)
    )
    _require(
        not leaked,
        f"{expected_distribution} sdist contains another payload variant: {leaked}",
    )
    unexpected_sources = sorted(
        member
        for member in artifact.members
        if member.startswith("src/")
        and member not in expected_sources
        and member not in {"src/common", f"src/{backend}"}
    )
    _require(
        not unexpected_sources,
        f"{expected_distribution} sdist contains unexpected native sources: "
        f"{unexpected_sources}",
    )
    experimental_rt = sorted(
        member
        for member in artifact.members
        if PurePosixPath(member).name
        in {"rt_kernels.cu", "rt_kernels.cuh", "rt_launcher.cu", "rt_launcher.cuh"}
        or ".optix-sdk/" in member
    )
    _require(
        not experimental_rt,
        f"{expected_distribution} sdist contains experimental RT sources: "
        f"{experimental_rt}",
    )
    precision_sources = b"\n".join(
        _sdist_member_bytes(artifact, member) for member in sorted(expected_sources)
    )
    for identity in REQUIRED_PRECISION_ABI_IDENTITIES:
        _require(
            identity in precision_sources,
            f"{expected_distribution} sdist precision sources omit "
            f"{identity.decode('ascii')}",
        )
    backend_precision_source = _sdist_member_bytes(
        artifact,
        f"src/{backend}/{'precision_launcher.cu' if backend == 'cuda' else 'launcher.hip'}",
    )
    for identity in REQUIRED_PRECISION_ABI_IDENTITIES:
        _require(
            identity in backend_precision_source,
            f"{expected_distribution} {backend} sources omit canonical ABI identity "
            f"{identity.decode('ascii')}",
        )
    for profile in (
        b"GAFIME_PRECISION_FP32",
        b"GAFIME_PRECISION_MIXED",
        b"GAFIME_PRECISION_FP64",
    ):
        _require(
            profile in precision_sources,
            f"{expected_distribution} sdist precision sources omit {profile.decode('ascii')}",
        )
    specialization_markers = {
        "cuda": (
            b"make_kernel_set<GAFIME_PRECISION_FP32>",
            b"make_kernel_set<GAFIME_PRECISION_MIXED>",
            b"make_kernel_set<GAFIME_PRECISION_FP64>",
        ),
        "rocm": (
            b"GAFIME_HIP_INSTANTIATE_PRECISION_PROFILE(float, float, float)",
            b"GAFIME_HIP_INSTANTIATE_PRECISION_PROFILE(float, double, double)",
            b"GAFIME_HIP_INSTANTIATE_PRECISION_PROFILE(double, double, double)",
        ),
    }[backend]
    for marker in specialization_markers:
        _require(
            marker in precision_sources,
            f"{expected_distribution} sdist omits compiled specialization "
            f"{marker.decode('ascii')}",
        )


def _assert_cuda_build_policy(artifact: Artifact, expected_rt_mode: str) -> None:
    _require(expected_rt_mode == "off", "distributed CUDA artifacts cannot select RT")
    expected = {
        "cuda_architectures": ["75", "80", "86", "89", "90", "100", "120"],
        "cuda_tuning_policy": "runtime-device-class",
        "cuda_tuning_sm": None,
        "cuda_runtime": "system",
        "cuda_runtime_libraries": {
            "linux": "libcudart.so.13",
            "windows": "nvcudart_hybrid64.dll",
        },
        "optix_rt": "off",
        "precision_abi_version": "1.1",
        "precision_profiles": ["fp32", "mixed", "fp64"],
        "rt_sources_included": False,
        "per_architecture_tuning": False,
        "runtime_architecture_dispatch": True,
    }
    _require(
        artifact.build_policy == expected,
        f"{artifact.path.name} CUDA build policy {artifact.build_policy!r} != {expected!r}",
    )
    forbidden = sorted(
        member
        for member in artifact.members
        if PurePosixPath(member).name
        in {
            "rt_kernels.cu",
            "rt_kernels.cuh",
            "rt_launcher.cu",
            "rt_launcher.cuh",
        }
        or ".optix-sdk/" in member
        or PurePosixPath(member).name == "optix.h"
    )
    _require(
        not forbidden, f"CUDA distribution contains RT or OptiX sources: {forbidden}"
    )
    _require(
        artifact.build_provenance is None,
        f"{artifact.path.name} standard CUDA artifact contains RT provenance",
    )
    bundled_runtime = sorted(
        member
        for member in artifact.members
        if PurePosixPath(member)
        .name.lower()
        .startswith(("libcudart", "cudart64_", "nvcudart"))
    )
    _require(
        not bundled_runtime,
        f"{artifact.path.name} contains bundled CUDA runtime files: {bundled_runtime}",
    )


def _assert_cuda_system_wheel(artifact: Artifact) -> None:
    _assert_cuda_build_policy(artifact, "off")
    linux_platforms = {
        platform
        for platform in artifact.platforms
        if re.fullmatch(r"manylinux_[0-9]+_[0-9]+_x86_64", platform)
    }
    valid_linux = "manylinux_2_28_x86_64" in linux_platforms and linux_platforms == set(
        artifact.platforms
    )
    valid_windows = artifact.platforms == {"win_amd64"}
    _require(
        artifact.kind == "wheel"
        and artifact.distribution == "gafime-cuda"
        and (valid_linux or valid_windows),
        f"{artifact.path.name} is not a pinned CUDA system-runtime wheel",
    )
    native_name = (
        "gafime_cuda/libgafime_cuda.so"
        if valid_linux
        else "gafime_cuda/gafime_cuda.dll"
    )
    _assert_archive_compressed_limit(artifact.path)
    with _open_bounded_wheel(artifact.path) as archive:
        _member_infos, installed_members, member_sources = _validated_wheel_members(
            artifact.path, archive
        )
        _require(
            native_name in installed_members,
            f"{artifact.path.name} is missing {native_name}",
        )
        native_info = archive.getinfo(member_sources[native_name])
        native = _read_zip_member(
            artifact.path,
            archive,
            native_info,
            maximum=ARCHIVE_MAX_MEMBER_BYTES,
        )
        with tempfile.TemporaryDirectory(prefix="gafime-cuda-system-") as temporary:
            native_path = Path(temporary) / PurePosixPath(native_name).name
            native_path.write_bytes(native)
            if native_path.suffix == ".so":
                dynamic = _readelf_dynamic(native_path)
                _require(
                    "libcudart.so.13" in dynamic["NEEDED"],
                    f"{artifact.path.name} must dynamically require system "
                    f"libcudart.so.13: {dynamic['NEEDED']}",
                )
                _require(
                    not dynamic["RPATH"] and not dynamic["RUNPATH"],
                    f"{artifact.path.name} embeds a CUDA runtime search path: "
                    f"{dynamic}",
                )
            elif os.name == "nt":
                dumpbin = shutil.which("dumpbin")
                _require(
                    dumpbin is not None,
                    "dumpbin is required for Windows CUDA dependency validation",
                )
                result = subprocess.run(
                    [dumpbin, "/DEPENDENTS", str(native_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                binary = native_path.read_bytes().lower()
                loader_identities = (b"nvcuda.dll", b"nvcudart_hybrid64.dll")
                _require(
                    all(identity in binary for identity in loader_identities),
                    f"{artifact.path.name} must retain the CUDA 13.5 system "
                    "hybrid-loader identities nvcuda.dll and "
                    "nvcudart_hybrid64.dll; direct PE dependencies were: "
                    f"{result.stdout.strip()}",
                )


def _load_rocm_system_policy(root: Path) -> dict[str, object]:
    policy_path = root / ".github" / "scripts" / ROCM_SYSTEM_POLICY.name
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    _require(
        policy.get("schema_version") == 1
        and policy.get("backend") == "rocm"
        and policy.get("distribution_identity") == "gafime-rocm"
        and policy.get("wheel_policy") == "system"
        and policy.get("rocm_version") == "10.2.0"
        and policy.get("platform_tag") == "linux_x86_64"
        and policy.get("glibc_minimum") == "2.28"
        and policy.get("userspace_bundled") is False
        and policy.get("sbom_required") is False
        and policy.get("mixed_runtime_coexistence") == "host-managed-single-runtime",
        "checked-in ROCm system-wheel policy identity is invalid",
    )
    _require(
        policy.get("precision_abi_version") == "1.1"
        and policy.get("precision_profiles") == ["fp32", "mixed", "fp64"],
        "checked-in ROCm system-wheel precision profile contract is invalid",
    )
    expected_build_inputs = {
        "image": GPU_MANYLINUX_IMAGE,
        "packages": list(ROCM_BUILD_PACKAGES),
        "rocm_gpg_key_sha256": ROCM_GPG_KEY_SHA256,
        "rocm_gpg_key_url": ROCM_GPG_KEY_URL,
        "rocm_repository": ROCM_REPOSITORY,
        "rocm_rpm_manifest_sha256": ROCM_RPM_MANIFEST_SHA256,
    }
    _require(
        policy.get("build_inputs") == expected_build_inputs,
        "checked-in ROCm system-wheel build inputs are not fully pinned",
    )
    external_runtime = policy.get("external_runtime")
    _require(
        isinstance(external_runtime, dict)
        and external_runtime.get("required_sonames") == ["libamdhip64.so.7"]
        and isinstance(external_runtime.get("requirement"), str)
        and "ROCm 10.2.0" in external_runtime["requirement"]
        and "system dynamic loader only"
        in str(external_runtime.get("search_policy", "")),
        "checked-in ROCm system runtime prerequisite is invalid",
    )
    limits = policy.get("artifact_limits")
    _require(
        isinstance(limits, dict)
        and all(
            isinstance(limits.get(name), int) and limits[name] > 0
            for name in (
                "wheel_bytes",
                "wheel_uncompressed_bytes",
                "native_payload_uncompressed_bytes",
            )
        ),
        "checked-in ROCm system-wheel artifact limits are invalid",
    )
    return policy


def _assert_rocm_build_policy(artifact: Artifact, root: Path) -> dict[str, object]:
    expected = _load_rocm_system_policy(root)
    _require(
        artifact.build_policy == expected,
        f"{artifact.path.name} ROCm build policy differs from the reviewed manifest",
    )
    return expected


def _readelf_dynamic(path: Path) -> dict[str, tuple[str, ...]]:
    try:
        result = subprocess.run(
            ["readelf", "-d", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise AssertionError(
            "readelf is required for ROCm wheel closure checks"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise AssertionError(
            f"readelf could not inspect {path.name}: {exc.stderr.strip()}"
        ) from exc
    values: dict[str, list[str]] = {
        "NEEDED": [],
        "SONAME": [],
        "RPATH": [],
        "RUNPATH": [],
    }
    for line in result.stdout.splitlines():
        match = re.search(r"\((NEEDED|SONAME|RPATH|RUNPATH)\).*\[([^]]*)\]", line)
        if match:
            values[match.group(1)].append(match.group(2))
    return {name: tuple(items) for name, items in values.items()}


def _assert_rocm_build_target_marker(
    native_payload: bytes, artifact_name: str, expected_targets: object
) -> tuple[str, ...]:
    matches = re.findall(rb"GAFIME_ROCM_BUILD_INFO:arch=([^;\x00]+);", native_payload)
    _require(
        matches and all(match == matches[0] for match in matches),
        f"{artifact_name} ROCm payload has no single consistent build target marker",
    )
    try:
        advertised = tuple(matches[0].decode("ascii").split(","))
    except UnicodeDecodeError as exc:
        raise AssertionError(
            f"{artifact_name} ROCm build target marker is not ASCII"
        ) from exc
    _require(
        isinstance(expected_targets, list)
        and len(expected_targets) == 13
        and all(
            isinstance(target, str) and target.startswith("gfx")
            for target in expected_targets
        )
        and len(set(expected_targets)) == len(expected_targets),
        f"{artifact_name} reviewed ROCm target policy is not a unique 13-target set",
    )
    _require(
        all(advertised)
        and len(set(advertised)) == len(advertised)
        and set(advertised) == set(expected_targets),
        f"{artifact_name} ROCm build target marker does not advertise the exact "
        f"policy target set: {advertised}",
    )
    return advertised


def _assert_rocm_system_wheel(artifact: Artifact, root: Path) -> dict[str, object]:
    policy = _assert_rocm_build_policy(artifact, root)
    _require(
        artifact.kind == "wheel"
        and artifact.distribution == "gafime-rocm"
        and artifact.platforms == {"linux_x86_64"},
        f"{artifact.path.name} is not the reviewed ROCm system-wheel shape",
    )
    limits = policy["artifact_limits"]
    _require(isinstance(limits, dict), "ROCm artifact limits must be a mapping")
    wheel_bytes = artifact.path.stat().st_size
    _require(
        wheel_bytes <= limits["wheel_bytes"],
        f"{artifact.path.name} size {wheel_bytes} exceeds policy limit "
        f"{limits['wheel_bytes']}",
    )

    _assert_archive_compressed_limit(artifact.path)
    with _open_bounded_wheel(artifact.path) as archive:
        member_infos, installed_members, member_sources = _validated_wheel_members(
            artifact.path, archive
        )
        file_infos = [info for info in archive.infolist() if not info.is_dir()]
        uncompressed_bytes = sum(info.file_size for info in file_infos)
        _require(
            uncompressed_bytes <= limits["wheel_uncompressed_bytes"],
            f"{artifact.path.name} uncompressed size {uncompressed_bytes} exceeds "
            f"policy limit {limits['wheel_uncompressed_bytes']}",
        )
        _require(
            "gafime_rocm/libgafime_rocm.so" in installed_members,
            f"{artifact.path.name} must contain one Linux ROCm native payload",
        )
        native_info = member_infos[member_sources["gafime_rocm/libgafime_rocm.so"]]
        _require(
            native_info.file_size <= limits["native_payload_uncompressed_bytes"],
            f"{artifact.path.name} native payload size {native_info.file_size} exceeds "
            f"policy limit {limits['native_payload_uncompressed_bytes']}",
        )
        native_payload = _read_zip_member(
            artifact.path,
            archive,
            native_info,
            maximum=limits["native_payload_uncompressed_bytes"],
        )
        forbidden = sorted(
            member
            for member in installed_members
            if member.startswith("gafime_rocm.libs/")
            or PurePosixPath(member).name.startswith(
                (
                    "libamd",
                    "libhsa",
                    "librocprofiler",
                    "libdrm",
                    "libpthread",
                )
            )
        )
        _require(
            not forbidden,
            f"{artifact.path.name} system policy contains vendored ROCm userspace: "
            f"{forbidden}",
        )
        sboms = [
            member for member in installed_members if ".dist-info/sboms/" in member
        ]
        _require(
            not sboms,
            f"{artifact.path.name} system policy unexpectedly carries a repair SBOM: "
            f"{sboms}",
        )
        with tempfile.TemporaryDirectory(prefix="gafime-rocm-system-") as temporary:
            native_path = Path(temporary) / "libgafime_rocm.so"
            native_path.write_bytes(native_payload)
            dynamic = _readelf_dynamic(native_path)
        advertised_architectures = _assert_rocm_build_target_marker(
            native_payload, artifact.path.name, policy["gfx_targets"]
        )

    _require(
        not dynamic["RPATH"] and not dynamic["RUNPATH"],
        f"{artifact.path.name} system payload embeds a runtime search path: {dynamic}",
    )
    required_sonames = policy["external_runtime"]["required_sonames"]
    _require(
        sorted(name for name in dynamic["NEEDED"] if name.startswith("libamdhip64"))
        == required_sonames,
        f"{artifact.path.name} ROCm runtime dependency differs from policy: "
        f"{dynamic['NEEDED']}",
    )
    allowed_needed = {
        "ld-linux-x86-64.so.2",
        "libamdhip64.so.7",
        "libc.so.6",
        "libgcc_s.so.1",
        "libm.so.6",
        # POSIX threading is separate from libc on the glibc 2.28 builder.
        "libpthread.so.0",
        "libstdc++.so.6",
    }
    unexpected_needed = sorted(set(dynamic["NEEDED"]) - allowed_needed)
    _require(
        not unexpected_needed,
        f"{artifact.path.name} has undeclared direct dependencies: {unexpected_needed}",
    )
    return {
        "schema_version": 1,
        "artifact": artifact.path.name,
        "wheel_bytes": wheel_bytes,
        "wheel_uncompressed_bytes": uncompressed_bytes,
        "native_payload_uncompressed_bytes": native_info.file_size,
        "policy_sha256": hashlib.sha256(
            (root / ".github" / "scripts" / ROCM_SYSTEM_POLICY.name).read_bytes()
        ).hexdigest(),
        "wheel_policy": policy["wheel_policy"],
        "rocm_version": policy["rocm_version"],
        "platform_tag": policy["platform_tag"],
        "userspace_bundled": False,
        "required_sonames": required_sonames,
        "advertised_architectures": list(advertised_architectures),
    }


def _rocm_system_policy_report(
    artifacts: list[Artifact], root: Path
) -> dict[str, object]:
    _require(artifacts, "ROCm policy report requires at least one wheel")
    wheel_reports = [
        _assert_rocm_system_wheel(artifact, root)
        for artifact in sorted(artifacts, key=lambda item: item.path.name)
    ]
    common_fields = (
        "policy_sha256",
        "wheel_policy",
        "rocm_version",
        "platform_tag",
        "userspace_bundled",
        "required_sonames",
    )
    first = wheel_reports[0]
    for report in wheel_reports[1:]:
        for field in common_fields:
            _require(
                report[field] == first[field],
                f"ROCm wheel policy report disagrees on {field}: {report['artifact']}",
            )

    artifact_fields = (
        "artifact",
        "wheel_bytes",
        "wheel_uncompressed_bytes",
        "native_payload_uncompressed_bytes",
        "advertised_architectures",
    )
    return {
        "schema_version": 2,
        "distribution": "gafime-rocm",
        "wheel_count": len(wheel_reports),
        **{field: first[field] for field in common_fields},
        "wheels": [
            {field: report[field] for field in artifact_fields}
            for report in wheel_reports
        ],
    }


def _assert_core_wheel(artifact: Artifact) -> None:
    _require(
        artifact.kind == "wheel" and artifact.distribution == "gafime",
        f"expected core wheel, found {artifact.path.name}",
    )
    payload_packages = tuple(
        f"{package}/" for _, package, _ in PAYLOAD_IDENTITIES.values()
    )
    payload_libraries = {
        name
        for _, package, _ in PAYLOAD_IDENTITIES.values()
        for name in _native_library_names(package)
    }
    leaked_payloads = sorted(
        member
        for member in artifact.members
        if member.startswith(payload_packages)
        or PurePosixPath(member).name in payload_libraries
    )
    _require(
        not leaked_payloads,
        f"core wheel contains external payload files: {leaked_payloads}",
    )
    core = RELEASE_MANIFEST.distribution("gafime")
    matching_specs = [
        wheel for wheel in core.wheels if wheel.platform in artifact.platforms
    ]
    _require(
        len(matching_specs) <= 1,
        f"{artifact.path.name} matches multiple core platform policies",
    )
    embedded = set(matching_specs[0].embedded_backends) if matching_specs else set()
    metal_members = {
        "gafime/_metal/libgafime_metal_v1.dylib",
        "gafime/_metal/gafime_metal_v1.metallib",
    }
    packaged_metal = {
        member for member in artifact.members if member.startswith("gafime/_metal/")
    }
    if "metal" in embedded:
        _require(
            packaged_metal == metal_members,
            f"{artifact.path.name} bundled Metal files {sorted(packaged_metal)} != "
            f"{sorted(metal_members)}",
        )
        with _open_bounded_wheel(artifact.path) as archive:
            _assert_native_precision_abi(
                archive,
                artifact,
                "gafime/_metal/libgafime_metal_v1.dylib",
                "metal",
            )
    else:
        _require(
            not packaged_metal,
            f"{artifact.path.name} unexpectedly embeds Metal: {sorted(packaged_metal)}",
        )


def _assert_payload_wheel(artifact: Artifact, expected_distribution: str) -> None:
    _, package, _ = _payload_identity(expected_distribution)
    _require(
        artifact.kind == "wheel" and artifact.distribution == expected_distribution,
        f"expected {expected_distribution} wheel, found {artifact.path.name}",
    )
    _require(
        any(member.startswith(f"{package}/") for member in artifact.members),
        f"{artifact.path.name} does not contain {package}",
    )
    native_names = _native_library_names(package)
    native_members = sorted(
        member
        for member in artifact.members
        if PurePosixPath(member).name in native_names
    )
    expected_native_count = 1
    _require(
        len(native_members) == expected_native_count,
        f"{artifact.path.name} must contain exactly {expected_native_count} native "
        "payload artifacts; "
        f"found {native_members}",
    )
    with _open_bounded_wheel(artifact.path) as archive:
        backend = _payload_identity(expected_distribution)[0]
        _assert_native_precision_abi(archive, artifact, native_members[0], backend)
    other_packages = {
        f"{other_package}/"
        for distribution, (_, other_package, _) in PAYLOAD_IDENTITIES.items()
        if distribution != expected_distribution
    }
    other_native_names = {
        name
        for distribution, (_, other_package, _) in PAYLOAD_IDENTITIES.items()
        if distribution != expected_distribution
        for name in _native_library_names(other_package)
    }
    leaked = sorted(
        member
        for member in artifact.members
        if any(member.startswith(prefix) for prefix in other_packages)
        or PurePosixPath(member).name in other_native_names
    )
    _require(
        not leaked, f"{artifact.path.name} contains another payload variant: {leaked}"
    )


def _select(
    artifacts: Iterable[Artifact], distribution: str, kind: str
) -> list[Artifact]:
    return [
        artifact
        for artifact in artifacts
        if artifact.distribution == distribution and artifact.kind == kind
    ]


def _assert_one(items: list[Artifact], label: str) -> Artifact:
    _require(len(items) == 1, f"expected exactly one {label}, found {len(items)}")
    return items[0]


def _assert_wheel_platforms(
    artifacts: list[Artifact], distribution: str, expected: set[str]
) -> None:
    wheels = _select(artifacts, distribution, "wheel")
    matched_platforms = []
    for artifact in wheels:
        matches = artifact.platforms & expected
        _require(
            len(matches) == 1,
            f"{artifact.path.name} platform tags {sorted(artifact.platforms)} must "
            f"match exactly one release platform from {sorted(expected)}",
        )
        matched_platforms.append(next(iter(matches)))
    actual = set(matched_platforms)
    _require(
        len(matched_platforms) == len(actual),
        f"{distribution} has duplicate release wheel platforms",
    )
    _require(
        actual == expected,
        f"{distribution} wheel platforms {sorted(actual)} != {sorted(expected)}",
    )


def _assert_distribution_wheels(
    artifacts: list[Artifact], distribution_name: str
) -> None:
    distribution = RELEASE_MANIFEST.distribution(distribution_name)
    wheels = _select(artifacts, distribution_name, "wheel")
    expected_patterns = [
        pattern for wheel in distribution.wheels for pattern in wheel.filename_patterns
    ]
    for pattern in expected_patterns:
        matches = [
            artifact for artifact in wheels if fnmatchcase(artifact.path.name, pattern)
        ]
        _require(
            len(matches) == 1,
            f"{distribution_name} expected one wheel matching {pattern!r}, "
            f"found {[artifact.path.name for artifact in matches]}",
        )
    unmatched = sorted(
        artifact.path.name
        for artifact in wheels
        if not any(
            fnmatchcase(artifact.path.name, pattern) for pattern in expected_patterns
        )
    )
    _require(
        not unmatched,
        f"{distribution_name} contains wheels outside the manifest matrix: {unmatched}",
    )
    _require(
        len(wheels) == len(expected_patterns),
        f"{distribution_name} wheel count {len(wheels)} != manifest-derived "
        f"{len(expected_patterns)}",
    )


def _assert_scope(
    artifacts: list[Artifact], scope: str, root: Path, version: str
) -> None:
    for artifact in artifacts:
        _assert_no_precision_distribution_identity(artifact)
        _assert_common_metadata(artifact, version)
        if artifact.kind == "wheel" and artifact.distribution == "gafime":
            _assert_core_wheel(artifact)
        elif artifact.kind == "wheel":
            _assert_payload_wheel(artifact, artifact.distribution)

    expected_count: int
    if scope == "core-sdist":
        expected_count = 1
        _assert_core_sdist(_assert_one(artifacts, "core sdist"), root)
    elif scope == "core-wheel":
        expected_count = len(artifacts)
        _require(expected_count > 0, "no core wheels found")
        for artifact in artifacts:
            _assert_core_wheel(artifact)
    elif scope in {"cuda-sdist", "rocm-sdist"}:
        expected_count = 1
        backend = scope.removesuffix("-sdist")
        _assert_payload_sdist(
            _assert_one(artifacts, f"{backend} sdist"), f"gafime-{backend}"
        )
        if backend == "cuda":
            _assert_cuda_build_policy(artifacts[0], "off")
        elif backend == "rocm":
            _assert_rocm_build_policy(artifacts[0], root)
    elif scope in {"cuda-wheel", "rocm-wheel"}:
        backend = scope.removesuffix("-wheel")
        expected_count = len(artifacts)
        _require(expected_count > 0, f"no {backend} wheels found")
        if backend == "rocm":
            _assert_distribution_wheels(artifacts, "gafime-rocm")
        for artifact in artifacts:
            _assert_payload_wheel(artifact, f"gafime-{backend}")
            if backend == "cuda":
                _assert_cuda_system_wheel(artifact)
            elif backend == "rocm":
                _assert_rocm_system_wheel(artifact, root)
    elif scope == "sdists":
        expected_count = len(RELEASE_MANIFEST.standard_distributions)
        _assert_core_sdist(
            _assert_one(_select(artifacts, "gafime", "sdist"), "core sdist"), root
        )
        for backend in ("cuda", "rocm"):
            payload_sdist = _assert_one(
                _select(artifacts, f"gafime-{backend}", "sdist"),
                f"{backend} sdist",
            )
            _assert_payload_sdist(payload_sdist, f"gafime-{backend}")
            if backend == "cuda":
                _assert_cuda_build_policy(payload_sdist, "off")
            elif backend == "rocm":
                _assert_rocm_build_policy(payload_sdist, root)
    elif scope == "core-release":
        distribution = RELEASE_MANIFEST.distribution("gafime")
        expected_count = distribution.artifact_count
        _assert_distribution_wheels(artifacts, distribution.name)
        _assert_core_sdist(
            _assert_one(_select(artifacts, "gafime", "sdist"), "core sdist"), root
        )
    elif scope == "cuda-release":
        distribution = RELEASE_MANIFEST.distribution("gafime-cuda")
        expected_count = distribution.artifact_count
        _assert_distribution_wheels(artifacts, distribution.name)
        _assert_payload_sdist(
            _assert_one(_select(artifacts, "gafime-cuda", "sdist"), "CUDA sdist"),
            "gafime-cuda",
        )
        for artifact in artifacts:
            if artifact.kind == "wheel":
                _assert_cuda_system_wheel(artifact)
            else:
                _assert_cuda_build_policy(artifact, "off")
    elif scope == "rocm-release":
        distribution = RELEASE_MANIFEST.distribution("gafime-rocm")
        expected_count = distribution.artifact_count
        _assert_distribution_wheels(artifacts, distribution.name)
        _assert_payload_sdist(
            _assert_one(_select(artifacts, "gafime-rocm", "sdist"), "ROCm sdist"),
            "gafime-rocm",
        )
        for artifact in artifacts:
            if artifact.kind == "wheel":
                _assert_rocm_system_wheel(artifact, root)
            else:
                _assert_rocm_build_policy(artifact, root)
    elif scope == "full-release":
        expected_count = RELEASE_MANIFEST.standard_artifact_count
        scope_by_distribution = {
            "gafime": "core-release",
            "gafime-cuda": "cuda-release",
            "gafime-rocm": "rocm-release",
        }
        for distribution in RELEASE_MANIFEST.standard_distributions:
            _assert_scope(
                _select_distribution(artifacts, distribution.name),
                scope_by_distribution[distribution.name],
                root,
                version,
            )
    else:
        raise AssertionError(f"unsupported artifact scope: {scope}")
    _require(
        len(artifacts) == expected_count,
        f"{scope} expected {expected_count} artifacts, found {len(artifacts)}",
    )


def _select_distribution(
    artifacts: Iterable[Artifact], distribution: str
) -> list[Artifact]:
    return [artifact for artifact in artifacts if artifact.distribution == distribution]


def _assert_release_tag(
    root: Path,
    release: ReleaseVersion,
    github_ref: str,
    git_sha: str | None,
    required: bool,
) -> None:
    expected = release.tag
    if github_ref.startswith("refs/tags/"):
        actual = github_ref.removeprefix("refs/tags/")
        _require(actual == expected, f"release tag {actual!r} must equal {expected!r}")
    elif required:
        command = ["git", "tag", "--points-at", git_sha or "HEAD", "--list", "v*"]
        result = subprocess.run(
            command,
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        tags = {line.strip() for line in result.stdout.splitlines() if line.strip()}
        _require(
            expected in tags,
            f"publishing requires commit {git_sha or 'HEAD'} to carry tag {expected}; found {sorted(tags)}",
        )
    if github_ref.startswith("refs/tags/") or required:
        release_note = root / release.release_note
        _require(release_note.is_file(), f"release note is missing: {release_note}")


def _write_checksums(artifacts: list[Artifact], output: Path) -> None:
    lines = []
    for artifact in sorted(artifacts, key=lambda item: item.path.name):
        digest = hashlib.sha256(artifact.path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {artifact.path.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="ascii")


def _workflow_job_block(workflow: str, job_name: str) -> str:
    marker = f"\n  {job_name}:\n"
    _require(marker in workflow, f"release workflow is missing job {job_name}")
    tail = workflow.split(marker, 1)[1]
    next_job = re.search(r"\n  [A-Za-z0-9_]+:\n", tail)
    return tail if next_job is None else tail[: next_job.start()]


def _assert_polars_profile_jobs(
    workflow: str, jobs: Iterable[str], *, receipt_install: bool = False
) -> None:
    binary_policy = (
        "--only-binary=:all:"
        if receipt_install
        else "--only-binary=polars,polars-runtime-32"
    )
    for job in jobs:
        block = _workflow_job_block(workflow, job)
        _require(
            binary_policy in block
            and "-m pip check" in block
            and "--check-polars-profile" in block,
            f"{job} must install binary Polars, check dependencies and probe the installed Polars profile",
        )
        if receipt_install:
            _require(
                re.search(r"-r (?:/project/)?requirements\.txt(?:\s|$)", block) is not None,
                f"{job} must install receipt dependencies from requirements.txt",
            )


def _assert_release_manifest_pyproject(
    project: dict[str, object], version: str
) -> None:
    _require(
        project["build-system"].get("build-backend") == "maturin"
        and project["build-system"].get("requires") == [CORE_BUILDER],
        f"Core PEP 517 builds must use {CORE_BUILDER}",
    )
    _require(
        not project["tool"]["maturin"].get("features"),
        "Core release builds must leave extension linkage to Maturin and avoid opt-in features",
    )
    project_metadata = project["project"]
    _assert_polars_package_profiles(
        project_metadata["dependencies"], "pyproject.toml project dependencies"
    )
    optional = project_metadata["optional-dependencies"]
    expected_python = set(RELEASE_MANIFEST.supported_python)
    actual_python = {
        classifier.removeprefix("Programming Language :: Python :: ")
        for classifier in project_metadata["classifiers"]
        if classifier.startswith("Programming Language :: Python :: ")
    }
    _require(
        actual_python == expected_python,
        f"release manifest supported Python versions {sorted(expected_python)} != "
        f"pyproject classifiers {sorted(actual_python)}",
    )
    _require(
        project_metadata["requires-python"]
        == f">={RELEASE_MANIFEST.supported_python[0]}",
        "pyproject requires-python must start at the release manifest minimum",
    )
    expected_backend_extras = {
        distribution.extra_name
        for distribution in RELEASE_MANIFEST.standard_distributions
        if distribution.extra_name is not None
    }
    actual_backend_extras = set(optional) & {"cuda", "rocm", "metal"}
    _require(
        actual_backend_extras == expected_backend_extras,
        "release manifest backend extras "
        f"{sorted(expected_backend_extras)} != pyproject backend extras "
        f"{sorted(actual_backend_extras)}",
    )
    for distribution in RELEASE_MANIFEST.standard_distributions:
        if distribution.extra_name is None:
            continue
        expected = [f"{distribution.name}=={version}; {distribution.extra_marker}"]
        actual = optional.get(distribution.extra_name)
        _require(
            actual == expected,
            f"release manifest {distribution.name} extra {distribution.extra_name!r} "
            f"expects {expected!r}, found {actual!r}",
        )


def _assert_release_manifest_workflow(workflow: str) -> None:
    global_selector = f'CIBW_BUILD: "{RELEASE_MANIFEST.build_selector}"'
    _require(
        global_selector in workflow,
        "build workflow CPython selector must match the release manifest",
    )

    checked_build_jobs: set[str] = set()
    checked_validation_jobs: set[tuple[str, tuple[str, ...]]] = set()
    required_freeze_dependencies: set[str] = set()
    for distribution in RELEASE_MANIFEST.standard_distributions:
        sdist_job = _workflow_job_block(workflow, distribution.sdist_build_job)
        _require(
            f"name: {distribution.sdist_artifact}" in sdist_job,
            f"{distribution.name} sdist artifact {distribution.sdist_artifact!r} "
            f"is absent from {distribution.sdist_build_job}",
        )
        required_freeze_dependencies.add(distribution.sdist_build_job)

        for wheel in distribution.wheels:
            build_job = _workflow_job_block(workflow, wheel.build_job)
            _require(
                wheel.artifact in build_job,
                f"{distribution.name}/{wheel.platform} artifact {wheel.artifact!r} "
                f"is absent from {wheel.build_job}",
            )
            required_freeze_dependencies.add(wheel.build_job)
            if wheel.build_job not in checked_build_jobs:
                selector = (
                    "CIBW_BUILD: ${{ env.CIBW_BUILD }}"
                    if wheel.python_versions == RELEASE_MANIFEST.supported_python
                    else f'CIBW_BUILD: "{wheel.build_selector}"'
                )
                _require(
                    selector in build_job,
                    f"{wheel.build_job} does not build its manifest-declared "
                    f"CPython matrix {wheel.build_selector!r}",
                )
                checked_build_jobs.add(wheel.build_job)

            validation_job = _workflow_job_block(workflow, wheel.validation_job)
            _require(
                wheel.validation_label in validation_job
                and wheel.artifact in validation_job,
                f"{wheel.validation_job} does not validate "
                f"{distribution.name}/{wheel.platform}",
            )
            required_freeze_dependencies.add(wheel.validation_job)
            validation_key = (wheel.validation_job, wheel.python_versions)
            if validation_key not in checked_validation_jobs:
                for version in wheel.python_versions:
                    _require(
                        f'"{version}"' in validation_job
                        or python_tag(version) in validation_job,
                        f"{wheel.validation_job} does not validate Python {version}",
                    )
                checked_validation_jobs.add(validation_key)

            if wheel.embedded_backends:
                _require(
                    wheel.embedded_backends == ("metal",),
                    f"unsupported embedded backend set for {wheel.platform}: "
                    f"{wheel.embedded_backends}",
                )
                _require(
                    "stage_metal_payload.py" in build_job,
                    "Apple Silicon Core wheels must stage Metal in the Core package",
                )
                _require(
                    "--backend metal" in validation_job
                    and "--execute-metal" in validation_job,
                    "every Apple Silicon Core wheel must execute its embedded Metal "
                    "payload during validation",
                )

    freeze_job = _workflow_job_block(workflow, "freeze_release_bundle")
    _require(
        "name: Shared release tag, version, and full-artifact preflight" in freeze_job,
        "freeze job must preserve the protected-branch required check name",
    )
    for dependency in sorted(required_freeze_dependencies):
        _require(
            f"- {dependency}" in freeze_job,
            f"frozen release bundle does not wait for {dependency}",
        )
    _require(
        f"pattern: {RELEASE_MANIFEST.bundle_download_pattern}" in freeze_job
        and f"name: {RELEASE_MANIFEST.bundle_artifact}" in freeze_job,
        "freeze job does not consume and publish the manifest-declared bundle",
    )
    _require(
        "--scope full-release" in freeze_job
        and ".github/scripts/release_bundle.py create" in freeze_job,
        "freeze job must validate complete composition before writing provenance",
    )
    _require(
        "Bind built and authoritative source identities" in freeze_job
        and "git rev-parse HEAD" in freeze_job
        and "github.event.pull_request.head.sha" in freeze_job
        and "--built-source-sha" in freeze_job
        and "--authoritative-source-sha" in freeze_job,
        "freeze provenance must bind the checked-out tree and PR-head source "
        "identities separately",
    )


def _assert_release_manifest_documentation(root: Path) -> None:
    matrix_path = root / "docs" / "releases" / "release-artifact-matrix.md"
    _require(matrix_path.is_file(), "generated release artifact matrix is missing")
    expected = render_release_matrix(RELEASE_MANIFEST)
    actual = matrix_path.read_text(encoding="utf-8")
    _require(
        actual == expected,
        "docs/releases/release-artifact-matrix.md differs from "
        ".github/release-artifacts.json; regenerate it with "
        "tests/release_measure/release_manifest.py --write",
    )
    runbook = (root / "docs" / "releases" / "release-operations.md").read_text(
        encoding="utf-8"
    )
    _require(
        "release-artifact-matrix.md" in runbook,
        "release operations must link the manifest-derived artifact matrix",
    )


def _assert_gpu_ci_bootstrap(root: Path) -> None:
    scripts = root / ".github" / "scripts"
    helper = (scripts / "provision_gpu_rpms.sh").read_text(encoding="utf-8")
    for manifest, digest, count in (
        ("cuda_13_5_rpms.sha256", CUDA_RPM_MANIFEST_SHA256, 13),
        ("rocm_10_2_0_rpms.sha256", ROCM_RPM_MANIFEST_SHA256, 6),
    ):
        raw = (scripts / manifest).read_bytes()
        entries = [line.split() for line in raw.decode("ascii").splitlines()]
        _require(
            hashlib.sha256(raw).hexdigest() == digest
            and len(entries) == count
            and all(
                len(entry) == 2 and re.fullmatch(r"[0-9a-f]{64}", entry[0])
                and entry[1] in helper for entry in entries
            )
            and manifest in helper,
            f"GPU bootstrap must pin the complete {count}-RPM closure for {manifest}",
        )
    for required in (
        "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64",
        "27e46a2d43e125859fb8a62c3b75bf798aeb95fa6f7d9bf790c1167ed9a0b39c",
        "signer=d42d0685",
        ROCM_REPOSITORY,
        ROCM_GPG_KEY_URL,
        ROCM_GPG_KEY_SHA256,
        "signer=6c5bb456",
        *ROCM_BUILD_PACKAGES,
        "sha256sum --check --strict",
        "rpm --checksig --verbose",
        "Signature, key ID $signer: OK$",
        "--disablerepo='cuda*' --disablerepo='rocm*' --setopt=localpkg_gpgcheck=1",
        'install -y "${rpm_paths[@]}" "${os_packages[@]}"',
        "bin/cuobjdump bin/nvdisasm",
        "nvvm/bin/cicc",
        "lib/llvm/bin/{clang++,llvm-objcopy,clang-offload-bundler,llvm-readelf}",
        "lib/libamdhip64.so.7 lib/libhsa-runtime64.so.1",
    ):
        _require(
            required in helper,
            f"GPU bootstrap lost verified provisioning: {required}",
        )
    for forbidden in (
        "cuda-rhel8.repo", "--nogpgcheck", "--nodeps", "--disablerepo='*'"
    ):
        _require(
            forbidden not in helper,
            f"GPU bootstrap contains forbidden bypass: {forbidden}",
        )


def _assert_linux_gpu_runtime_inputs(workflow: str, rocm_job: str) -> None:
    _require(
        "CUDA_CUDART_VERSION: '13.5.37'" in workflow
        and (
            "CUDA_CUDART_LINUX_URL: "
            "'https://developer.download.nvidia.com/compute/cuda/redist/"
            "cuda_cudart/linux-x86_64/"
            "cuda_cudart-linux-x86_64-13.5.37-archive.tar.xz'"
        ) in workflow
        and (
            "CUDA_CUDART_LINUX_SHA256: "
            "'26ca1b8963ce1b73e0e77113c711730545cacaaee7233c0526477d96d4c621fe'"
        ) in workflow,
        "Linux CUDA verification must pin the CUDA 13.5.37 runtime archive",
    )
    validator = _workflow_job_block(workflow, rocm_job)
    _require(
        f"GPU_WHEEL_BUILDER_IMAGE: '{GPU_MANYLINUX_IMAGE}'" in workflow
        and '"$GPU_WHEEL_BUILDER_IMAGE"' in validator
        and "bash /project/.github/scripts/provision_gpu_rpms.sh rocm" in validator
        and "export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib" in validator,
        "Linux ROCm verification must use the pinned builder and ROCm 10.2 runtime",
    )


def _assert_build_workflow(workflow: str, root: Path = ROOT) -> None:
    _assert_release_manifest_workflow(workflow)
    _require(
        "pull_request:" in workflow
        and "push:" in workflow
        and "workflow_dispatch:" in workflow,
        "build workflow must support review, mainline, and explicit frozen builds",
    )
    for forbidden in (
        "refs/tags/",
        "gh-action-pypi-publish",
        "softprops/action-gh-release",
        "build_cuda_rt",
        "gafime_cuda_rt",
        "gafime-cuda-rt",
        "gafime_rocm_bundled",
        "gafime-rocm-bundled",
        "rt_kernels.cu",
        "rt_launcher.cu",
        "GAFIME_OPTIX",
        "OPTIX_SDK",
    ):
        _require(
            forbidden not in workflow,
            f"build workflow contains forbidden release path {forbidden!r}",
        )
    _require(
        re.search(r"(?m)^\s+target\s*$", workflow) is None,
        "workflow caches must not archive build target directories",
    )
    _require(
        "auditwheel repair --plat manylinux_2_28_x86_64 --exclude libcudart.so.13"
        in workflow
        and ('delvewheel repair --exclude "cudart64_13.dll;nvcudart_hybrid64.dll"')
        in workflow
        and "cudart_static.lib" not in workflow,
        "CUDA wheel repair must preserve the system-runtime boundary",
    )
    _assert_linux_gpu_runtime_inputs(workflow, "validate_rocm_payload_wheels")
    cuda_build = _workflow_job_block(workflow, "build_cuda_payload_wheels")
    rocm_build = _workflow_job_block(workflow, "build_rocm_linux_payload_wheels")
    for backend, builder in (("cuda", cuda_build), ("rocm", rocm_build)):
        _require(
            "CIBW_MANYLINUX_X86_64_IMAGE: ${{ env.GPU_WHEEL_BUILDER_IMAGE }}" in builder
            and f'bash "{{project}}/.github/scripts/provision_gpu_rpms.sh" {backend}'
            in builder,
            f"{backend} build must use the pinned Linux SDK image and bootstrap",
        )
    provision = (
        root / ".github" / "scripts" / "provision_cuda_13_5_windows.py"
    ).read_text(encoding="utf-8")
    _require(
        'MANIFEST = "redistrib_13.5.0.json"' in provision
        and (
            'MANIFEST_SHA256 = '
            '"401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596"'
        ) in provision
        and "hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256" in provision
        and 'hashlib.file_digest(source, "sha256").hexdigest()' in provision
        and "if actual != sha256:" in provision
        and '"cuda_cudart"' in provision
        and '"bin/x64/cudart64_13.dll"' in provision
        and '"lib/x64/cudart.lib"' in provision
        and '"bin/cuobjdump.exe", "bin/nvdisasm.exe"' in provision
        and "python .github/scripts/provision_cuda_13_5_windows.py" in cuda_build
        and "--with-inspection-tools" in cuda_build
        and "toolset: '14.52'" in cuda_build
        and "_MSC_VER != 1952" in cuda_build
        and "--preprocess $probe" in cuda_build
        and r"\bV13\.5\.37\b" in cuda_build
        and "network_installers" not in cuda_build,
        "Windows CUDA builds must verify the pinned archive set and host compiler",
    )
    cuda_validator = _workflow_job_block(workflow, "validate_cuda_payload_wheels")
    _require(
        "Provision pinned CUDA runtime prerequisite (Linux)" in cuda_validator
        and '"$CUDA_CUDART_LINUX_URL"' in cuda_validator
        and '"$CUDA_CUDART_LINUX_SHA256"' in cuda_validator
        and "sha256sum --check --strict" in cuda_validator
        and 'test -f "$runtime_root/lib/libcudart.so.13"' in cuda_validator
        and '>> "$GITHUB_ENV"' in cuda_validator,
        "Linux CUDA validation must provision the pinned external runtime "
        "without modifying wheel artifacts",
    )
    _require(
        "command -v nvdisasm" in cuda_build
        and "where.exe nvdisasm.exe" in cuda_build
        and "GAFIME_ROCM_ARCHS=linux-release" in rocm_build
        and "ROCM_PATH=/opt/rocm/core-10.2" in rocm_build
        and "GAFIME_ROCM_WHEEL_POLICY=system" in rocm_build,
        "GPU builds must retain cross-platform machine-code and system-runtime checks",
    )
    _assert_gpu_ci_bootstrap(root)
    validator_conditions = {
        "validate_wheels": (
            "needs.build_wheels.result == 'success' && "
            "needs.build_arm_linux_wheels.result == 'success'"
        ),
        "validate_windows_arm_wheel": (
            "needs.build_arm_windows_wheels.result == 'success'"
        ),
        "validate_cuda_payload_wheels": (
            "needs.build_wheels.result == 'success' && "
            "needs.build_cuda_payload_wheels.result == 'success'"
        ),
        "validate_rocm_payload_wheels": (
            "needs.build_wheels.result == 'success' && "
            "needs.build_rocm_linux_payload_wheels.result == 'success'"
        ),
    }
    for job_name, condition in validator_conditions.items():
        job = _workflow_job_block(workflow, job_name)
        _require(
            condition in job and "!cancelled()" not in job,
            f"{job_name} must run only after successful artifact producers",
        )
    windows_arm_builder = _workflow_job_block(workflow, "build_arm_windows_wheels")
    _require(
        "python-version: '3.11'" in windows_arm_builder
        and "cibuildwheel==4.4.0" in windows_arm_builder
        and "provision_windows_arm64_python.py" in windows_arm_builder
        and "--identifier cp311-win_arm64" in windows_arm_builder
        and "CIBW_BUILD: ${{ env.CIBW_BUILD }}" in windows_arm_builder
        and "CIBW_TEST_COMMAND:" in windows_arm_builder,
        "Windows ARM64 must build and test the full CPython matrix through "
        "cibuildwheel's pinned NuGet pythonarm64 provisioner",
    )
    windows_arm_validator = _workflow_job_block(workflow, "validate_windows_arm_wheel")
    for version in RELEASE_MANIFEST.supported_python:
        identifier = f"cp{version.replace('.', '')}-win_arm64"
        _require(
            f'"{version}"' in windows_arm_validator
            and identifier in windows_arm_validator,
            f"Windows ARM64 target-runtime validation is missing {identifier}",
        )
    _require(
        'python-version: "3.11"' in windows_arm_validator
        and "cibuildwheel==4.4.0" in windows_arm_validator
        and "provision_windows_arm64_python.py" in windows_arm_validator
        and "--venv " in windows_arm_validator
        and "$env:TARGET_PYTHON" in windows_arm_validator,
        "Windows ARM64 validators must execute each wheel with its NuGet-provisioned "
        "target interpreter",
    )
    _require(
        "\n          fi\n" not in windows_arm_validator,
        "Windows ARM64 PowerShell validation must not contain Bash terminators",
    )
    core_validator = _workflow_job_block(workflow, "validate_wheels")
    _require(
        "Run full Python suite from the fresh Core wheel" in core_validator
        and "GAFIME_TEST_INSTALLED_PACKAGE=1" in core_validator
        and "import gafime.gafime_py" in core_validator
        and 'os.path.join(os.environ["GITHUB_WORKSPACE"], "tests", "python")'
        in core_validator,
        "the Linux Core CPython matrix must run the full Python suite from each "
        "fresh wheel",
    )
    rocm_validator = _workflow_job_block(workflow, "validate_rocm_payload_wheels")
    rocm_tags = " ".join(
        python_tag(version) for version in RELEASE_MANIFEST.supported_python
    )
    _require(
        f"for python_tag in {rocm_tags}; do" in rocm_validator,
        "ROCm install loop must execute the manifest CPython matrix",
    )
    _require(
        'python_abi_tag="${python_tag}-${python_tag}"' in rocm_validator
        and 'python="/opt/python/${python_abi_tag}/bin/python"' in rocm_validator
        and 'gafime-*-"${python_abi_tag}"-manylinux_2_28_x86_64.whl' in rocm_validator
        and 'gafime_rocm-*-"${python_abi_tag}"-linux_x86_64.whl' in rocm_validator
        and '"${python_tag}"-"${python_tag}"' not in rocm_validator,
        "ROCm validation must select one matching Core/payload pair per CPython ABI",
    )
    _require(
        workflow.count("--machine-code-evidence-dir") == 3
        and workflow.count("--machine-code-wheel") == 3
        and "cuda-profile-evidence-${{ runner.os }}" in workflow
        and "name: rocm-profile-evidence" in workflow,
        "CUDA and ROCm wheel builds must retain hash-bound typed machine-code "
        "profile evidence",
    )
    freeze = _workflow_job_block(workflow, "freeze_release_bundle")
    _require(
        "Download CUDA and ROCm profile machine-code evidence" in freeze
        and "--verify-wheel-evidence dist" in freeze
        and "--evidence-dir precision-evidence" in freeze,
        "the release freeze must bind typed machine-code evidence to the exact "
        "downloaded payload wheels",
    )
    _require(
        'python -m pip install "installer==0.7.0" "packaging==25.0"' in freeze
        and "Verify requested retagged Core wheels install as exact archives" in freeze
        and 'python -m installer --destdir "$install_root" "$wheel"' in freeze,
        "the optional Core build-tag path must verify every post-retag archive "
        "before the release freeze",
    )


def _assert_publish_workflow(workflow: str) -> None:
    _require(
        "workflow_dispatch:" in workflow
        and "\n  push:" not in workflow
        and "\n  pull_request:" not in workflow,
        "publisher must be an explicit manual workflow",
    )
    for forbidden in (
        "python -m cibuildwheel",
        "python -m build",
        "maturin build",
        "auditwheel",
        "delvewheel",
        "retag_wheel",
        "repair-wheel",
        "wheel tags",
        "gafime_cuda_rt",
        "gafime-cuda-rt",
        "gafime_rocm_bundled",
        "gafime-rocm-bundled",
        "rt_kernels.cu",
        "rt_launcher.cu",
        "GAFIME_OPTIX",
        "OPTIX_SDK",
    ):
        _require(
            forbidden not in workflow,
            f"publisher contains forbidden build or distribution path {forbidden!r}",
        )

    preflight = _workflow_job_block(workflow, "publication_preflight")
    _require(
        ".github/workflows/build_wheels.yml" in preflight
        and "ref: ${{ github.sha }}" in preflight
        and "run-id: ${{ inputs.build_run_id }}" in preflight
        and "release_bundle.py verify" in preflight
        and "--scope full-release" in preflight,
        "publisher must bind a successful build run and revalidate its frozen bundle",
    )
    for token in (
        "run_path=\"$(jq -r '.path'",
        "run_conclusion=\"$(jq -r '.conclusion'",
        "run_event=\"$(jq -r '.event // empty'",
        "run_branch=\"$(jq -r '.head_branch // empty'",
        "run_sha=\"$(jq -r '.head_sha'",
        "DISPATCH_REF: ${{ github.ref }}",
        "DISPATCH_SHA: ${{ github.sha }}",
        '[ "$DISPATCH_REF" != "$tag_ref" ]',
        "checked_out_sha=\"$(git rev-parse --verify 'HEAD^{commit}')\"",
        '[ "$checked_out_sha" != "$DISPATCH_SHA" ]',
        'git fetch --force origin "+$tag_ref:$tag_ref"',
        '[ "$tag_sha" != "$DISPATCH_SHA" ]',
        '[ "$run_path" != ".github/workflows/build_wheels.yml" ]',
        '[ "$run_conclusion" != "success" ]',
        'case "$run_event" in',
        "push|workflow_dispatch)",
        'release_branch="release/$RELEASE_TAG"',
        'branch_ref="refs/heads/$release_branch"',
        'git check-ref-format "$branch_ref"',
        '[ "$run_branch" != "$release_branch" ]',
        '[ "$tag_sha" != "$run_sha" ]',
        '"refs/heads/$release_branch:refs/remotes/origin/$release_branch"',
        'branch_sha="$(git rev-parse --verify',
        '[ "$branch_sha" != "$tag_sha" ]',
        'git merge-base --is-ancestor "$tag_sha" origin/main',
    ):
        _require(
            token in preflight,
            "publisher must bind the frozen build to the exact admitted "
            f"release branch: missing {token!r}",
        )
    _require(
        "Install cross-format ABI inspection tools" in preflight
        and "sudo apt-get install --yes llvm" in preflight
        and "command -v llvm-nm" in preflight
        and "command -v llvm-readobj" in preflight,
        "publisher preflight must install the cross-format ABI inspection tools",
    )
    _require(
        "check_pypi_artifact_collisions.py" in preflight
        and "--allow-matching-existing" in preflight,
        "publisher must fail closed on PyPI collisions unless hashes match",
    )

    core = _workflow_job_block(workflow, "publish_pypi_core")
    cuda = _workflow_job_block(workflow, "publish_pypi_cuda")
    rocm = _workflow_job_block(workflow, "publish_pypi_rocm")
    for name, job in (
        ("preflight", preflight),
        ("Core", core),
        ("CUDA", cuda),
        ("ROCm", rocm),
    ):
        _require(
            "cibuildwheel" not in job,
            f"{name} frozen-bundle publication lane must not invoke or install "
            "a wheel builder",
        )
    _require(
        "needs: publication_preflight" in core,
        "Core publication must follow frozen-bundle preflight",
    )
    for name, job in (("CUDA", cuda), ("ROCm", rocm)):
        _require(
            "publish_pypi_core" in job,
            f"{name} payload must never publish before matching Core",
        )
    for name, job in (("Core", core), ("CUDA", cuda), ("ROCm", rocm)):
        _require(
            "release_bundle.py verify" in job and "pypa/gh-action-pypi-publish" in job,
            f"{name} publisher must verify then upload the frozen bytes",
        )
        _require(
            "ref: ${{ needs.publication_preflight.outputs.source_sha }}" in job,
            f"{name} publisher must execute the exact preflight-bound source",
        )
        ref_check = job.find("verify_release_ref_identity.py")
        upload = job.find("pypa/gh-action-pypi-publish")
        _require(
            0 <= ref_check < upload,
            f"{name} publisher must recheck live release refs immediately before upload",
        )
        _require(
            "skip-existing: ${{ inputs.allow_matching_existing_pypi_files }}" in job,
            f"{name} publisher may recover only through the hash-matched input",
        )
    _require(
        "gafime_rocm-*.tar.gz" in rocm and "gafime_rocm-*.whl" not in rocm,
        "PyPI ROCm publication must contain only the system-runtime sdist",
    )

    public_jobs = (
        "verify_public_core_and_cuda",
        "verify_public_windows_arm_core",
        "verify_public_rocm_install",
    )
    for job_name in public_jobs:
        job = _workflow_job_block(workflow, job_name)
        _require(
            "publish_pypi_cuda" in job and "publish_pypi_rocm" in job,
            f"{job_name} must run only after both payload publication lanes",
        )
        _require(
            "ref: ${{ needs.publication_preflight.outputs.source_sha }}" in job,
            f"{job_name} must execute the exact preflight-bound source",
        )
        _require(
            "actions/download-artifact" in job
            and "name: release-bundle" in job
            and "run-id: ${{ inputs.build_run_id }}" in job
            and "release_bundle.py verify" in job
            and "BUILD_RUN_ID: ${{ inputs.build_run_id }}" in job,
            f"{job_name} must independently bind its public receipt to the exact "
            "verified frozen build bundle",
        )
        bundle_verification = job.find("release_bundle.py verify")
        receipt_validation = job.find("check_pypi_artifact_collisions.py")
        _require(
            0 <= bundle_verification < receipt_validation,
            f"{job_name} must verify the frozen bundle before validating a public "
            "resolver receipt",
        )
    public_matrix = _workflow_job_block(workflow, "verify_public_core_and_cuda")
    for version in RELEASE_MANIFEST.supported_python:
        _require(
            f'"{version}"' in public_matrix,
            f"public install matrix is missing Python {version}",
        )
    _require(
        "--backend metal" in public_matrix and "--execute-metal" in public_matrix,
        "public Apple Silicon Core installation must execute bundled Metal",
    )
    _require(
        "installed_wheel_smoke.py" in public_matrix
        and "Verify public Core wheel and advertised precision profiles"
        in public_matrix
        and "Verify public CUDA payload separation and precision ABI exports"
        in public_matrix
        and "--backend cuda" in public_matrix,
        "public Core/CUDA installs must verify the fresh Core wheel and CUDA "
        "precision ABI surface",
    )
    _require(
        '"gafime==$PYPI_VERSION"' in public_matrix
        and '"gafime-cuda==$PYPI_VERSION"' in public_matrix,
        "public installation must pin Core and CUDA to the same release identity",
    )
    _require(
        "pip download --no-cache-dir --only-binary=:all: --no-deps" in public_matrix
        and "--require-complete-published" in public_matrix
        and "--receipt-dir" in public_matrix
        and "--receipt-project" in public_matrix
        and 'pip install --no-cache-dir --no-deps "$receipt_dir"/*.whl'
        in public_matrix,
        "public Core/CUDA installation must install only a complete, frozen-byte "
        "resolver receipt after wheel-only resolution",
    )
    _require(
        public_matrix.find("check_pypi_artifact_collisions.py")
        < public_matrix.find(
            'pip install --no-cache-dir --no-deps "$receipt_dir"/*.whl'
        ),
        "public Core/CUDA receipt validation must precede its local install",
    )
    _require(
        "Provision pinned CUDA runtime prerequisite (Linux)" in public_matrix
        and "runner.os == 'Linux' && matrix.platform.cuda == true" in public_matrix
        and "CUDA_CUDART_LINUX_SHA256" in public_matrix
        and 'test -f "$runtime_root/lib/libcudart.so.13"' in public_matrix
        and '>> "$GITHUB_ENV"' in public_matrix,
        "public Linux CUDA verification must provision the pinned system runtime",
    )
    public_windows_arm = _workflow_job_block(workflow, "verify_public_windows_arm_core")
    for version in RELEASE_MANIFEST.supported_python:
        identifier = f"cp{version.replace('.', '')}-win_arm64"
        _require(
            f'"{version}"' in public_windows_arm and identifier in public_windows_arm,
            f"public Windows ARM64 validation is missing {identifier}",
        )
    _require(
        'python-version: "3.11"' in public_windows_arm
        and "cibuildwheel==4.4.0" in public_windows_arm
        and "provision_windows_arm64_python.py" in public_windows_arm
        and "--venv " in public_windows_arm
        and "$env:TARGET_PYTHON" in public_windows_arm,
        "public Windows ARM64 validation must execute every exact wheel in its "
        "NuGet-provisioned target interpreter",
    )
    _require(
        "Verify public Windows ARM64 Core precision profiles" in public_windows_arm
        and "installed_wheel_smoke.py" in public_windows_arm,
        "public Windows ARM64 installs must execute the Core precision smoke",
    )
    _require(
        "pip download --no-cache-dir --only-binary=:all: --no-deps"
        in public_windows_arm
        and "--require-complete-published" in public_windows_arm
        and "--receipt-dir" in public_windows_arm
        and "--receipt-project gafime" in public_windows_arm
        and "pip install --no-cache-dir --no-deps $wheels[0].FullName"
        in public_windows_arm,
        "public Windows ARM64 installation must install only its verified frozen "
        "wheel receipt",
    )
    _require(
        public_windows_arm.find("check_pypi_artifact_collisions.py")
        < public_windows_arm.find(
            "pip install --no-cache-dir --no-deps $wheels[0].FullName"
        ),
        "public Windows ARM64 receipt validation must precede its local install",
    )
    _assert_linux_gpu_runtime_inputs(workflow, "verify_public_rocm_install")
    public_rocm = _workflow_job_block(workflow, "verify_public_rocm_install")
    _require(
        "installed_wheel_smoke.py" in public_rocm
        and "installed_payload_smoke.py" in public_rocm
        and "--backend rocm" in public_rocm,
        "public ROCm source installation must verify both Core and payload "
        "precision surfaces",
    )
    _require(
        "pip download --no-cache-dir --only-binary=:all: --no-deps" in public_rocm
        and "--require-complete-published" in public_rocm
        and "--receipt-project gafime" in public_rocm
        and "--receipt-project gafime-rocm" in public_rocm
        and "--download-sdist-project gafime-rocm" in public_rocm
        and "pip install --no-cache-dir --no-deps" in public_rocm
        and '"$receipt_dir"/*.whl "$receipt_dir"/*.tar.gz' in public_rocm,
        "public ROCm installation must fetch its source distribution as a raw "
        "verified receipt before pip prepares it",
    )
    _require(
        public_rocm.find("check_pypi_artifact_collisions.py")
        < public_rocm.find("pip install --no-cache-dir --no-deps"),
        "public ROCm raw receipt validation must precede every pip source install",
    )

    github_release = _workflow_job_block(workflow, "publish_github_release")
    _require(
        "cibuildwheel" not in github_release,
        "GitHub Release publication must not invoke or install a wheel builder",
    )
    for job_name in public_jobs:
        _require(
            f"- {job_name}" in github_release,
            f"GitHub Release must wait for {job_name}",
        )
    _require(
        "release_bundle.py verify" in github_release
        and "softprops/action-gh-release" in github_release
        and "files: dist/*" in github_release,
        "GitHub Release must publish the verified frozen bundle after public installs",
    )
    _require(
        "ref: ${{ needs.publication_preflight.outputs.source_sha }}"
        in github_release
        and 0
        <= github_release.find("verify_release_ref_identity.py")
        < github_release.find("softprops/action-gh-release"),
        "GitHub Release must use the bound source and recheck live release refs "
        "immediately before publication",
    )


def _assert_source_tree(root: Path) -> None:
    _assert_rt_matchers()
    dockerfiles = (root / "Dockerfile", root / "Dockerfile.smoketest")
    for path in dockerfiles:
        text = path.read_text(encoding="utf-8")
        _require(
            "--no-build-isolation" in text,
            f"{path.name} must exercise no-build-isolation",
        )
        _require(f'"{CORE_BUILDER}"' in text, f"{path.name} must install {CORE_BUILDER}")
        _require("1.100.1" in text, f"{path.name} must pin Rust 1.100.1")
        _require(
            'CMD ["gafime", "--check"' in text,
            f"{path.name} must execute the public CLI",
        )

    manifest_lines = {
        line.strip()
        for line in (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    }
    _require(
        "recursive-include src/common *" in manifest_lines,
        "Core source manifest must retain shared ABI headers",
    )
    _require(
        "recursive-include src *" not in manifest_lines
        and "recursive-include tests/gpu *" not in manifest_lines,
        "Core source manifest must exclude backend and GPU test sources",
    )

    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    pyproject = tomllib.loads(pyproject_text)
    _assert_release_manifest_pyproject(pyproject, _project_version(root))
    requirements = [
        line.strip()
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    _assert_polars_package_profiles(requirements, "requirements.txt")
    sdist_paths = {
        str(entry["path"])
        for entry in pyproject["tool"]["maturin"].get("include", [])
        if entry.get("format") == "sdist"
    }
    sdist_exclusions = {
        str(entry["path"])
        for entry in pyproject["tool"]["maturin"].get("exclude", [])
        if entry.get("format") == "sdist"
    }
    _require(
        "src/common/**/*" in sdist_paths
        and "src/**/*" not in sdist_paths
        and not any(path.startswith("tests/gpu") for path in sdist_paths),
        "Maturin Core sdist policy must include only shared native headers",
    )
    _require(
        pyproject["tool"]["maturin"].get("no-default-features") is True,
        "Maturin Core builds must keep local CMake experiment support disabled",
    )
    _require(
        CORE_LOCAL_SDIST_EXCLUSIONS <= sdist_exclusions,
        "Maturin Core sdist must exclude every local experiment module",
    )
    cargo_py = (root / "crates" / "gafime-py" / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    _require(
        "abi3" not in cargo_py
        and tomllib.loads(cargo_py)["dependencies"]["pyo3"] == "0.30.1",
        "Core Python extension must use PyO3 0.30.1 and dedicated CPython wheels",
    )

    stage_path = root / ".github" / "scripts" / "stage_gpu_payload.py"
    stage_script = stage_path.read_text(encoding="utf-8")
    for token in (
        'license = "Apache-2.0"',
        'dependencies = ["gafime=={version}"]',
        '"cuda_runtime": "system"',
        '"linux": "libcudart.so.13"',
        '"windows": "nvcudart_hybrid64.dll"',
        '"precision_abi_version": "1.1"',
        '"precision_profiles": ["fp32", "mixed", "fp64"]',
        '"rt_sources_included": False',
        'choices=("system",)',
    ):
        _require(token in stage_script, f"payload staging is missing {token!r}")
    for forbidden in (
        "py_limited_api",
        "Py_LIMITED_API",
        "abi3",
        "gafime_cuda_rt",
        "gafime-cuda-rt",
        "gafime_rocm_bundled",
        "gafime-rocm-bundled",
        '"rt_kernels.cu"',
        '"rt_launcher.cu"',
        "GAFIME_CUDA_DISTRIBUTION_NO_RT",
    ):
        _require(
            forbidden not in stage_script,
            f"payload staging contains forbidden policy {forbidden!r}",
        )
    _require(
        '"-cudart",\n            "shared"' in stage_script
        and '"-cudart",\n            "static"' not in stage_script,
        "distributed CUDA payload must dynamically link the system runtime",
    )
    _require(
        not (root / ".github" / "scripts" / "rocm_7_2_3_bundled_policy.json").exists(),
        "obsolete bundled-ROCm distribution policy must not remain active",
    )
    rocm_policy = _load_rocm_system_policy(root)
    _require(
        len(rocm_policy["gfx_targets"]) == 13,
        "system ROCm policy must retain every release code-object target",
    )

    with tempfile.TemporaryDirectory(prefix="gafime-payload-stage-") as temporary:
        temporary_root = Path(temporary)
        for backend in ("cuda", "rocm"):
            output = temporary_root / backend
            command = [sys.executable, str(stage_path), backend, str(output)]
            if backend == "rocm":
                command.extend(("--rocm-wheel-policy", "system"))
            subprocess.run(command, cwd=root, check=True)
            forbidden_files = sorted(
                path.relative_to(output).as_posix()
                for path in output.rglob("*")
                if path.is_file()
                and (
                    path.name
                    in {
                        "rt_kernels.cu",
                        "rt_kernels.cuh",
                        "rt_launcher.cu",
                        "rt_launcher.cuh",
                    }
                    or "optix" in path.as_posix().lower()
                )
            )
            _require(
                not forbidden_files,
                f"{backend} staged distribution contains RT sources: {forbidden_files}",
            )
            expected_precision_sources = {
                "cuda": {
                    "src/cuda/precision_kernels.cu",
                    "src/cuda/precision_kernels.cuh",
                    "src/cuda/precision_launcher.cu",
                },
                "rocm": {"src/rocm/precision.hpp"},
            }[backend]
            staged_files = {
                path.relative_to(output).as_posix()
                for path in output.rglob("*")
                if path.is_file()
            }
            _require(
                expected_precision_sources <= staged_files,
                f"{backend} staged distribution omits precision sources: "
                f"{sorted(expected_precision_sources - staged_files)}",
            )
            _require(
                not any(
                    path.endswith("precision_abi_smoke.cpp") for path in staged_files
                ),
                f"{backend} staged distribution contains a backend test helper",
            )

    metal_stage = (root / ".github" / "scripts" / "stage_metal_payload.py").read_text(
        encoding="utf-8"
    )
    _require(
        'default=REPO_ROOT / "python" / "gafime" / "_metal"' in metal_stage
        and '"-DCMAKE_OSX_ARCHITECTURES=arm64"' in metal_stage,
        "Metal must stage only into the Apple Silicon Core package",
    )
    _require(
        not (root / ".github" / "scripts" / "stage_metal_distribution.py").exists(),
        "a separate Metal distribution path must not exist",
    )

    cuda_cmake = (root / "src" / "cuda" / "CMakeLists.txt").read_text(encoding="utf-8")
    _require(
        "GAFIME_CUDA_RT_BUILD_MODE" in cuda_cmake
        and "PROPERTY STRINGS off on both" in cuda_cmake,
        "experimental RT must remain available only through local CMake selection",
    )

    build_workflow = (root / ".github" / "workflows" / "build_wheels.yml").read_text(
        encoding="utf-8"
    )
    contract_workflow = (
        root / ".github" / "workflows" / "v1_contract_validation.yml"
    ).read_text(encoding="utf-8")
    native_workflow = (
        root / ".github" / "workflows" / "native_platform_validation.yml"
    ).read_text(encoding="utf-8")
    publish_workflow = (
        root / ".github" / "workflows" / "publish_release.yml"
    ).read_text(encoding="utf-8")
    _assert_polars_profile_jobs(
        build_workflow, ("validate_wheels", "validate_windows_arm_wheel")
    )
    _assert_polars_profile_jobs(
        contract_workflow, ("contract_and_numpy_parity", "metal_payload_compile")
    )
    _assert_polars_profile_jobs(
        native_workflow, ("metal_macos", "arm_linux", "arm_windows")
    )
    _assert_polars_profile_jobs(
        publish_workflow,
        (
            "verify_public_core_and_cuda",
            "verify_public_windows_arm_core",
            "verify_public_rocm_install",
        ),
        receipt_install=True,
    )
    _assert_build_workflow(build_workflow, root)
    _assert_publish_workflow(publish_workflow)
    _assert_release_manifest_documentation(root)

    collision_script = (
        root / ".github" / "scripts" / "check_pypi_artifact_collisions.py"
    )
    collision_test = subprocess.run(
        [sys.executable, str(collision_script), "--self-test"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    _require(
        collision_test.returncode == 0
        and "PYPI COLLISION SELF-TEST: PASS" in collision_test.stdout,
        "PyPI collision preflight self-test failed: "
        f"stdout={collision_test.stdout!r} stderr={collision_test.stderr!r}",
    )

    workflow_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((root / ".github" / "workflows").glob("*.yml"))
    )
    _require(
        "rustup default stable" not in workflow_text,
        "workflows must not select floating Rust stable",
    )
    for retired_staging_option in (
        "--cuda-rt",
        "--rocm-wheel-policy bundled",
    ):
        _require(
            retired_staging_option not in workflow_text,
            f"workflow still invokes retired payload option {retired_staging_option!r}",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scope",
        choices=(
            "source-tree",
            "core-sdist",
            "core-wheel",
            "cuda-sdist",
            "rocm-sdist",
            "cuda-wheel",
            "rocm-wheel",
            "sdists",
            "core-release",
            "cuda-release",
            "rocm-release",
            "full-release",
        ),
        required=True,
    )
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--github-ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--git-sha", default=os.environ.get("GITHUB_SHA"))
    parser.add_argument("--require-release-tag", action="store_true")
    parser.add_argument("--write-checksums", type=Path)
    parser.add_argument("--write-rocm-report", type=Path)
    args = parser.parse_args()

    root = args.project_root.resolve()
    release = validate_project_versions(root)
    version = release.pep440
    if args.scope == "source-tree":
        _assert_source_tree(root)
        print(f"RELEASE SOURCE POLICY: PASS version={version}")
        return

    if args.artifacts is None:
        parser.error("--artifacts is required for archive scopes")
    artifacts = _discover_artifacts(args.artifacts.resolve())
    _assert_scope(artifacts, args.scope, root, version)
    if args.scope == "full-release":
        _assert_release_tag(
            root,
            release,
            args.github_ref,
            args.git_sha,
            args.require_release_tag,
        )
    if args.write_checksums is not None:
        _write_checksums(artifacts, args.write_checksums.resolve())
    if args.write_rocm_report is not None:
        rocm_wheels = _select(artifacts, "gafime-rocm", "wheel")
        report = _rocm_system_policy_report(rocm_wheels, root)
        report_path = args.write_rocm_report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(
        f"RELEASE ARTIFACT COMPOSITION: PASS scope={args.scope} "
        f"version={version} artifacts={len(artifacts)}"
    )


if __name__ == "__main__":
    main()
