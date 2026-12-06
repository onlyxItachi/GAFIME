#!/usr/bin/env python3
"""Stage pinned Windows CUDA development archives in a fresh toolkit prefix."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlopen
from zipfile import ZipFile


VENDOR = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFEST = "redistrib_13.5.0.json"
MANIFEST_SHA256 = "401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596"
ARCHITECTURE = "windows-x86_64"
COMPONENTS = ("cuda_nvcc", "cuda_crt", "cuda_cudart", "libnvvm", "cccl")
INSPECTION_COMPONENTS = ("cuda_cuobjdump", "cuda_nvdisasm")
TOOLKIT_DIRECTORIES = frozenset(("bin", "include", "lib", "nvvm"))
REQUIRED_FILES = (
    "bin/nvcc.exe",
    "bin/cudafe++.exe",
    "bin/x64/cudart64_13.dll",
    "include/crt/host_config.h",
    "include/cuda_runtime.h",
    "include/cccl/cuda/std/version",
    "lib/x64/cudart.lib",
    "nvvm/bin/cicc.exe",
    "nvvm/libdevice/libdevice.10.bc",
)
INSPECTION_FILES = ("bin/cuobjdump.exe", "bin/nvdisasm.exe")


def download_manifest() -> dict:
    with urlopen(VENDOR + MANIFEST, timeout=60) as response:
        raw = response.read(1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("CUDA 13.5.0 redistribution manifest SHA-256 mismatch")
    return json.loads(raw)


def fetch_archive(archives: Path, relative: str, sha256: str, size: int) -> Path:
    archive = archives / PurePosixPath(relative).name
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        with (
            urlopen(VENDOR + relative, timeout=60) as response,
            partial.open("xb") as sink,
        ):
            remaining = size
            while block := response.read(min(remaining + 1, 1024 * 1024)):
                if len(block) > remaining:
                    raise ValueError(f"Oversized CUDA component: {archive.name}")
                sink.write(block)
                remaining -= len(block)
            if remaining:
                raise ValueError(f"Incomplete CUDA component: {archive.name}")
        partial.rename(archive)
    if archive.stat().st_size != size:
        raise ValueError(f"CUDA component size mismatch: {archive.name}")
    with archive.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"CUDA component SHA-256 mismatch: {archive.name}")
    return archive


def stage_archive(archive: Path, toolkit: Path) -> None:
    with ZipFile(archive) as source:
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in entry.filename
                or ":" in entry.filename
                or not path.parts
                or path.parts[0] != archive.stem
            ):
                raise ValueError(f"Unexpected CUDA component path: {entry.filename}")
            if (
                entry.is_dir()
                or len(path.parts) < 3
                or path.parts[1] not in TOOLKIT_DIRECTORIES
            ):
                continue
            target = toolkit.joinpath(*path.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as data, target.open("xb") as sink:
                shutil.copyfileobj(data, sink)


def provision(toolkit: Path, archives: Path, *, inspection_tools: bool = False) -> dict:
    manifest = download_manifest()
    toolkit.mkdir(parents=True)
    archives.mkdir(parents=True, exist_ok=True)
    components = {}
    requested = COMPONENTS + INSPECTION_COMPONENTS if inspection_tools else COMPONENTS
    for name in requested:
        component = manifest[name][ARCHITECTURE]
        archive = fetch_archive(
            archives,
            component["relative_path"],
            component["sha256"],
            int(component["size"]),
        )
        stage_archive(archive, toolkit)
        components[name] = {**component, "version": manifest[name]["version"]}
        print(f"Verified {archive.name} {component['sha256']}", flush=True)
    required = REQUIRED_FILES + INSPECTION_FILES if inspection_tools else REQUIRED_FILES
    for name in required:
        if not (toolkit / name).is_file():
            raise FileNotFoundError(toolkit / name)
    return {
        "manifest": VENDOR + MANIFEST,
        "manifest_sha256": MANIFEST_SHA256,
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toolkit", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--with-inspection-tools", action="store_true")
    args = parser.parse_args()
    result = provision(
        args.toolkit, args.archives, inspection_tools=args.with_inspection_tools
    )
    args.receipt.write_bytes(
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    main()
