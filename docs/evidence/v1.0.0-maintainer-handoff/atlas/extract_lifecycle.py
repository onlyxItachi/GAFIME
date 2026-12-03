"""Extract public CUDA cold-phase samples and environment fields from a cache."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


DEVICES = {
    "t4": ("Tesla T4", "Turing"),
    "l4": ("NVIDIA L4", "Ada Lovelace"),
    "a100": ("A100-SXM4-80GB", "Ampere"),
    "blackwell": ("RTX PRO 6000 Blackwell", "Blackwell"),
}
PHASES = (
    "python_import",
    "dynamic_library_load",
    "runtime_context_initialization",
    "first_allocation",
    "first_upload",
    "first_execution",
    "target_update",
    "explicit_cleanup",
)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract(cache, output):
    samples, environments, sources = [], [], []
    common_workload = None
    for device, (label, architecture) in DEVICES.items():
        directory = cache / device
        receipt = read_json(directory / "DRIVE_SYNC_RECEIPT.json")
        receipts = {row["relative_path"]: row["sha256"] for row in receipt["files"]}
        inputs = {}
        for name in (
            "allocation_inventory.json",
            "v1_environment_provenance.json",
            "v047_environment_provenance.json",
            "cuda-cold.json",
        ):
            path = directory / name
            sha = digest(path)
            if name in receipts and sha != receipts[name]:
                raise ValueError(f"{device}/{name} failed receipt verification")
            sources.append(
                dict(
                    device=device,
                    original_file=name,
                    sha256=sha,
                    in_sync_receipt=str(name in receipts).lower(),
                )
            )
            inputs[name] = read_json(path)
        inventory = inputs["allocation_inventory.json"]
        gpu, cpu = inventory["primary_gpu"], inventory["cpu"]
        v1 = inputs["v1_environment_provenance.json"]
        legacy = inputs["v047_environment_provenance.json"]
        if (legacy["packages"]["gafime"], v1["packages"]["gafime"]) != (
            "0.4.7",
            "1.0.0",
        ):
            raise ValueError(f"Unexpected versions for {device}")
        environments.append(
            dict(
                device=device,
                label=label,
                architecture=architecture,
                compute_capability=gpu["compute_cap"],
                driver_version=gpu["driver_version"],
                vram_mib=gpu["memory_total_mib"],
                host_ram_bytes=cpu["ram_total_bytes"],
                allowed_cpu_count=cpu["allowed_cpu_count"],
                host_cpu=cpu["cpu_model"],
                cpython=inventory["python"]["version"],
                polars=v1["packages"]["polars"],
                numpy=v1["packages"]["numpy"],
            )
        )
        data = inputs["cuda-cold.json"]
        if data["backend"] != "cuda" or not data["fresh_subprocess_per_sample"]:
            raise ValueError(f"Incompatible process model for {device}")
        if common_workload is None:
            common_workload = data["workload"]
        if data["workload"] != common_workload:
            raise ValueError(f"Unmatched workload for {device}")
        counts = Counter()
        for record in data["records"]:
            if record["worker_returncode"] != 0:
                raise ValueError(f"Unexpected failed worker for {device}")
            for phase in PHASES:
                entry = record["phases"][phase]
                if entry["status"] != "observed" or entry["included_in"] is not None:
                    continue
                duration = entry["duration_ns"]
                if type(duration) is not int or duration <= 0:
                    raise ValueError(f"Invalid observed timing {device}/{phase}")
                counts[record["profile"], phase] += 1
                samples.append(
                    dict(
                        device=device,
                        profile=record["profile"],
                        sample=record["sample_index"],
                        phase=phase,
                        duration_ns=duration,
                    )
                )
        if not counts or set(counts.values()) != {data["repetitions_per_profile"]}:
            raise ValueError(f"Incomplete phase sample groups for {device}")
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "lifecycle-samples.csv", samples)
    write_table(output / "lifecycle-environments.csv", environments)
    write_table(output / "lifecycle-sources.csv", sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "data"
    )
    args = parser.parse_args()
    extract(args.input_dir, args.output_dir)
