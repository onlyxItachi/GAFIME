"""Out-of-band local-scratch-to-Google-Drive checkpoint and evidence sync.

Design rules enforced by this module:
1. All timed GAFIME benchmarks execute strictly on ephemeral local VM storage
   (e.g., ``/content/gafime-scratch``). Drive I/O is NEVER inside a timed region.
2. Evidence sync runs only between experiments (or at checkpoint boundaries)
   with atomic temp-file writes and SHA-256 readback verification.
3. Large raw artifacts (``.ncu-rep``, ``.nsys-rep``, telemetry streams, raw
   logs, full notebook outputs) are persisted under Drive's
   ``MyDrive/GAFIME-v1.0.0-Qualification/allocations/<allocation_id>/`` while
   compact SHA-256 receipts and summaries sync into the GitHub evidence folder.
4. Workstation-side ``gdrive`` CLI commands are generated explicitly with
   ``readonly`` / ``mutate`` namespace separation and dry-run support.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Sequence

from .process_safety import atomic_write_json
from .release_pins import sha256_file
from .schemas import utc_now_iso


DEFAULT_DRIVE_ROOT_RELATIVE = "GAFIME-v1.0.0-Qualification"

DRIVE_SUBDIRECTORIES = (
    "bundles",
    "notebooks",
    "allocations",
    "handoff",
)


@dataclass(frozen=True)
class SyncReceipt:
    """Integrity receipt for a single verified local-to-Drive file transfer."""

    relative_path: str
    size_bytes: int
    sha256: str
    destination_path: str
    synced_utc: str
    verified_readback: bool


def sync_file_verified(src: Path, dst: Path) -> SyncReceipt:
    """Copy ``src`` to ``dst`` atomically and verify exact SHA-256 readback."""
    source = Path(src)
    destination = Path(dst)
    if not source.is_file():
        raise FileNotFoundError(f"Source evidence file does not exist: {source}")

    expected_sha = sha256_file(source)
    expected_size = source.stat().st_size
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Skip rewriting if destination already matches exact byte length and digest.
    if destination.is_file() and destination.stat().st_size == expected_size:
        if sha256_file(destination) == expected_sha:
            return SyncReceipt(
                relative_path=source.name,
                size_bytes=expected_size,
                sha256=expected_sha,
                destination_path=str(destination),
                synced_utc=utc_now_iso(),
                verified_readback=True,
            )

    tmp = destination.with_name(f".{destination.name}.{os.getpid()}.sync.tmp")
    try:
        shutil.copy2(source, tmp)
        os.replace(tmp, destination)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    actual_sha = sha256_file(destination)
    actual_size = destination.stat().st_size
    if actual_sha != expected_sha or actual_size != expected_size:
        raise IOError(
            f"Drive readback verification failed for {destination.name}: "
            f"expected ({expected_size} B, {expected_sha}), "
            f"got ({actual_size} B, {actual_sha})"
        )

    return SyncReceipt(
        relative_path=source.name,
        size_bytes=actual_size,
        sha256=actual_sha,
        destination_path=str(destination),
        synced_utc=utc_now_iso(),
        verified_readback=True,
    )


def sync_directory_tree(
    local_root: Path,
    drive_root: Path,
    *,
    exclude_suffixes: Sequence[str] = (".tmp", ".partial", ".pyc"),
    exclude_dirs: Sequence[str] = ("__pycache__", "tmp", "v1-venv", "v047-venv", "gafime-source"),
) -> Dict[str, Any]:
    """Incrementally sync completed evidence from local scratch into a Drive target folder.

    Returns a machine-readable sync manifest containing SHA-256 receipts for
    every synchronized file.
    """
    src_root = Path(local_root)
    dst_root = Path(drive_root)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Local evidence root does not exist: {src_root}")

    excluded_dir_set = set(exclude_dirs)
    receipts: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    total_bytes = 0

    for current_dir, dirnames, filenames in os.walk(src_root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dir_set)
        for fname in sorted(filenames):
            if any(fname.endswith(sfx) for sfx in exclude_suffixes) or fname.startswith("."):
                skipped_files.append(fname)
                continue
            src_file = Path(current_dir) / fname
            rel = src_file.relative_to(src_root)
            dst_file = dst_root / rel
            receipt = sync_file_verified(src_file, dst_file)
            total_bytes += receipt.size_bytes
            receipts.append(
                {
                    "relative_path": rel.as_posix(),
                    "size_bytes": receipt.size_bytes,
                    "sha256": receipt.sha256,
                    "synced_utc": receipt.synced_utc,
                    "verified_readback": receipt.verified_readback,
                }
            )

    manifest = {
        "schema": "gafime.drive-sync-receipt.v1",
        "synced_utc": utc_now_iso(),
        "file_count": len(receipts),
        "total_bytes": total_bytes,
        "skipped_count": len(skipped_files),
        "files": receipts,
    }
    manifest_digest = hashlib.sha256(
        (
            "\n".join(f"{r['sha256']}  {r['relative_path']}" for r in receipts) + "\n"
        ).encode("utf-8")
    ).hexdigest()
    manifest["tree_digest_sha256"] = manifest_digest

    atomic_write_json(dst_root / "DRIVE_SYNC_RECEIPT.json", manifest)
    return manifest


def restore_checkpoint_from_drive(
    drive_allocation_dir: Path,
    local_allocation_dir: Path,
) -> Dict[str, Any]:
    """Restore prior checkpoint state and completed records from Drive to local scratch."""
    src_root = Path(drive_allocation_dir)
    dst_root = Path(local_allocation_dir)
    if not src_root.is_dir():
        return {"restored": False, "reason": "drive_allocation_dir_absent", "file_count": 0}

    restored: List[str] = []
    for candidate_rel in ("checkpoint_state.json", "allocation_inventory.json"):
        src_file = src_root / candidate_rel
        if src_file.is_file():
            sync_file_verified(src_file, dst_root / candidate_rel)
            restored.append(candidate_rel)

    records_src = src_root / "records"
    if records_src.is_dir():
        for rec_file in sorted(records_src.glob("*.json")):
            sync_file_verified(rec_file, dst_root / "records" / rec_file.name)
            restored.append(f"records/{rec_file.name}")

    return {
        "restored": bool(restored),
        "file_count": len(restored),
        "files": restored,
        "restored_utc": utc_now_iso(),
    }


def build_workstation_gdrive_stage_commands(
    *,
    drive_root_name: str = DEFAULT_DRIVE_ROOT_RELATIVE,
    bundle_zip_local_path: str = "official-release-bundle.zip",
    notebook_paths: Sequence[str] = (
        "benchmarks/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_qualification.ipynb",
        "benchmarks/heterogeneous_characterization/notebooks/gafime_v1_0_0_colab_kernel_profiling.ipynb",
    ),
) -> List[Dict[str, Any]]:
    """Return ordered workstation ``gdrive`` CLI commands for staging notebooks and bundle.

    Commands are declarative data for review and dry-run verification; callers
    execute ``mutate`` commands only after explicit operator approval.
    """
    cmds: List[Dict[str, Any]] = [
        {
            "step": "inspect_existing_root",
            "namespace": "readonly",
            "cmd": ["gdrive", "readonly", "search", "--name-contains", drive_root_name, "--json"],
            "purpose": "Check whether the qualification root folder already exists in Drive.",
        },
        {
            "step": "create_root_folder",
            "namespace": "mutate",
            "cmd": ["gdrive", "mutate", "mkdir", drive_root_name],
            "purpose": "Create top-level Drive qualification folder (skip if already present).",
        },
    ]
    for sub in DRIVE_SUBDIRECTORIES:
        cmds.append(
            {
                "step": f"create_subdir_{sub}",
                "namespace": "mutate",
                "cmd": ["gdrive", "mutate", "mkdir", sub, "--parent", "<ROOT_FOLDER_ID>"],
                "purpose": f"Create '{sub}' folder inside {drive_root_name}.",
            }
        )
    cmds.append(
        {
            "step": "upload_frozen_release_bundle",
            "namespace": "mutate",
            "cmd": [
                "gdrive",
                "mutate",
                "upload",
                bundle_zip_local_path,
                "--parent",
                "<BUNDLES_FOLDER_ID>",
            ],
            "purpose": "Upload SHA-256-verified official frozen release bundle ZIP once for all Colab allocations.",
        }
    )
    for nb_path in notebook_paths:
        nb_name = Path(nb_path).name
        cmds.append(
            {
                "step": f"upload_notebook_{nb_name}",
                "namespace": "mutate",
                "cmd": [
                    "gdrive",
                    "mutate",
                    "upload",
                    nb_path,
                    "--mime-type",
                    "application/vnd.google.colaboratory",
                    "--parent",
                    "<NOTEBOOKS_FOLDER_ID>",
                ],
                "purpose": f"Register {nb_name} as a native Google Colaboratory notebook in Drive.",
            }
        )
    return cmds
