"""Extract public chart tables from selected profiler exports and local CI evidence.

Keep the original inputs in a private cache. See profile-sources.csv for the
required logical layout and source attribution. No GPU execution is required.
"""

import argparse
import csv
import hashlib
import json
import re
import sqlite3
from pathlib import Path


GPUS = ("l4", "a100", "blackwell")
PRECISIONS = ("fp32", "mixed", "fp64")
COLAB_COMMIT = "8e2aac9375f5577548f9bfbfb9726f0a26627708"
FROZEN_COMMIT = "06d82a4082e96f0821abe0e323ea91f4c7ee6744"
COLAB_INDEX = (
    f"https://github.com/onlyxItachi/GAFIME/blob/{COLAB_COMMIT}"
    "/docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json"
)
ROCM_INDEX = (
    "https://github.com/onlyxItachi/GAFIME/blob/"
    "85895910b48d3a5ae4205f3f5ffe220d91563451"
    "/docs/evidence/v1.0.0-pre-colab/verification.json"
)
METAL_JOB = (
    "https://github.com/onlyxItachi/GAFIME/actions/runs/45857406975/job/140039289065"
)
PROFILES = {
    "continuous_kernel": ("v1_256k_x32", 262144, 496),
    "mutual_info_kernel": ("v1_mi_64k_x32", 65536, 276),
    "spearman_kernel": ("v1_spearman_cached_4k_x32", 4096, 32),
}
NCU_METRICS = (
    "duration_seconds",
    "achieved_occupancy_pct",
    "sm_throughput_pct",
    "l1_hit_rate_pct",
    "l2_hit_rate_pct",
    "dram_pct_of_peak",
    "dram_bytes_total",
    "local_spill_load_bytes",
    "local_spill_store_bytes",
    "registers_per_thread",
    "shared_mem_static_bytes",
    "shared_mem_dynamic_bytes",
    "fp32_flops",
    "fp64_flops",
)
SASS_RESOURCES = re.compile(
    r"    (?P<route>.+): kernels=(?P<variants>\d+) sass=(?P<sass>[\d.]+) "
    r"reg=(?P<registers>[\d.]+) shared=(?P<shared>[\d.]+) "
    r"stack=(?P<stack>[\d.]+) local=(?P<local>[\d.]+)$"
)


def write_csv(path, records):
    if not records:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def read_ncu(path, gpu, source):
    inputs = json.loads(path.read_text(encoding="utf-8"))
    for kernel, (experiment, rows, blocks) in PROFILES.items():
        precisions = PRECISIONS if kernel == "continuous_kernel" else ("mixed",)
        for precision in precisions:
            run = f"prof_ncu__{experiment}__{precision}"
            profile = inputs["runs"][run]["ncu"]
            if profile["status"] != "measured":
                raise ValueError(f"Unmeasured profile {gpu} {run}")
            records = [
                launch
                for entry in profile["kernels"]
                if f" {kernel}<" in entry["kernel_name"]
                for launch in entry["launches"]
                if launch["grid_size"] == f"({blocks}, 1, 1)"
            ]
            if len(records) != 5:
                raise ValueError(f"Expected five matched launches for {gpu} {run}")
            for launch, sample in enumerate(records, 1):
                yield {
                    "gpu": gpu,
                    "precision": precision,
                    "experiment": run,
                    "kernel": kernel,
                    "rows": rows,
                    "features": 32,
                    "grid_blocks": blocks,
                    "launch": launch,
                    **{field: sample[field] for field in NCU_METRICS},
                    "source": source,
                }


def read_nsys(path, gpu, precision, source):
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        hardware = db.execute(
            "SELECT name, l2CacheSize, smCount, computeMajor, computeMinor FROM TARGET_INFO_GPU"
        ).fetchone()
        device, l2_capacity, sms, major, minor = hardware
        kernels = db.execute(
            """SELECT names.value, COUNT(*), SUM(events.end - events.start)
               FROM CUPTI_ACTIVITY_KIND_KERNEL events
               JOIN StringIds names ON names.id = events.shortName
               GROUP BY names.value ORDER BY names.value"""
        ).fetchall()
        copies = db.execute(
            """SELECT kinds.label, COUNT(*), SUM(events.end - events.start), SUM(events.bytes)
               FROM CUPTI_ACTIVITY_KIND_MEMCPY events
               JOIN ENUM_CUDA_MEMCPY_OPER kinds ON kinds.id = events.copyKind
               GROUP BY kinds.label ORDER BY kinds.label"""
        ).fetchall()
        sets = db.execute(
            "SELECT COUNT(*), SUM(end - start), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMSET"
        ).fetchone()
    for activity, name, count, duration, bytes_moved in [
        *(("kernel", name, count, duration, None) for name, count, duration in kernels),
        *(
            ("copy", name, count, duration, moved)
            for name, count, duration, moved in copies
        ),
        ("memset", "Memory set", *sets),
    ]:
        if not count:
            continue
        yield {
            "gpu": gpu,
            "device_name": device,
            "compute_capability": f"{major}.{minor}",
            "nsys_reported_l2_bytes": l2_capacity,
            "sm_count": sms,
            "precision": precision,
            "rows": 262144,
            "features": 32,
            "activity": activity,
            "name": name,
            "events": count,
            "sum_activity_ns": duration,
            "bytes_moved": bytes_moved,
            "source": source,
        }


def read_sass(path, source):
    architecture = None
    for line in path.read_text(encoding="utf-8").splitlines():
        arch_line = re.fullmatch(r"  architecture: (sm_\d+)", line)
        if arch_line:
            architecture = arch_line[1]
        resources = SASS_RESOURCES.fullmatch(line)
        if resources is None:
            continue
        record = {
            "architecture": architecture,
            "route": resources["route"],
            "variants": int(resources["variants"]),
        }
        units = {
            "sass": "sass_bytes",
            "registers": "registers_per_thread",
            "shared": "shared_bytes",
            "stack": "stack_bytes",
            "local": "local_bytes",
        }
        for field, unit in units.items():
            bounds = resources[field].split("..")
            record[f"{unit}_min"] = int(bounds[0])
            record[f"{unit}_max"] = int(bounds[-1])
        yield {**record, "source": source}


def read_metal_log(path):
    log = path.read_text(encoding="utf-8-sig")
    if FROZEN_COMMIT not in log or "macos-26-arm64" not in log:
        raise ValueError("Metal log does not identify the frozen Apple Silicon job")
    text = re.sub(r"(?m)^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z ", "", log)
    payload = re.search(r'(?m)^\{\n  "backends":', text)
    if not payload:
        raise ValueError("Missing Metal precision harness output")
    run, _ = json.JSONDecoder().raw_decode(text[payload.start() :])
    return run


def read_native(run, device, tested_backend, source):
    if run["status"] != "passed" or set(run["backends"]) != {"core", tested_backend}:
        raise ValueError(f"Expected passing Core/{tested_backend} harness receipt")
    for row in run["timings"]:
        yield {
            "device_context": device,
            "source_sha": FROZEN_COMMIT,
            "backend": row["backend"],
            "precision": row["precision"],
            "family": row["case"],
            "graph": int(row["graph"]),
            "input_rows": row["rows"],
            "interaction_rows": row["interaction_rows"],
            "permutation_rows": row["permutation_rows"],
            "stability_rows": row["stability_rows"],
            "seconds": row["seconds"],
            "cross_backend_comparisons": run["counts"]["cross_backend_comparisons"],
            "source": source,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "drive_cache", type=Path, help="Cache with l4/, a100/ and blackwell/ exports"
    )
    cli.add_argument("--rocm-json", type=Path, required=True)
    cli.add_argument("--metal-log", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path(__file__).with_name("data"))
    args = cli.parse_args()
    cache = args.drive_cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = []

    def register(label, path, reference, kind):
        sources.append(
            {
                "source": label,
                "source_file": path.name,
                "evidence_type": kind,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_bytes": path.stat().st_size,
                "public_reference": reference,
            }
        )
        return label

    ncu_rows = []
    nsys_rows = []
    for gpu in GPUS:
        ncu = cache / gpu / "ncu_roofline_summary.json"
        source = register(f"{gpu}-ncu", ncu, COLAB_INDEX, "Drive Nsight Compute export")
        ncu_rows.extend(read_ncu(ncu, gpu, source))
        for precision in PRECISIONS:
            trace = cache / gpu / f"nsys_v1_256k_x32_{precision}.sqlite"
            source = register(
                f"{gpu}-nsys-{precision}",
                trace,
                COLAB_INDEX,
                "Drive Nsight Systems SQLite",
            )
            nsys_rows.extend(read_nsys(trace, gpu, precision, source))

    report = cache / "blackwell" / "v1_static_kernel_report.stdout.txt"
    source = register(
        "v1-sass",
        report,
        COLAB_INDEX,
        "Drive static wheel binary resource report",
    )
    sass = list(read_sass(report, source))
    rocm = json.loads(args.rocm_json.read_text(encoding="utf-8"))
    source = register(
        "radeon-890m", args.rocm_json, ROCM_INDEX, "Local frozen wheel receipt"
    )
    native = list(read_native(rocm, "AMD Radeon 890M (local)", "rocm", source))
    metal = read_metal_log(args.metal_log)
    source = register(
        "apple-silicon", args.metal_log, METAL_JOB, "Official native-platform job log"
    )
    native.extend(
        read_native(metal, "Apple Silicon (hosted macOS 26)", "metal", source)
    )

    for name, records in (
        ("ncu", ncu_rows),
        ("nsys", nsys_rows),
        ("static", sass),
        ("native", native),
        ("sources", sources),
    ):
        write_csv(args.output / f"profile-{name}.csv", records)


if __name__ == "__main__":
    main()
