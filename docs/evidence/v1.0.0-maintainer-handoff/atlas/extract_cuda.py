"""Verify selected Drive receipts and project the CUDA/Core atlas measurements."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEVICES = ("T4", "L4", "A100", "Blackwell")
FIXTURES = ("openml_cpu_act_197", "openml_house_16h_574", "sklearn_friedman1_32768x24")
INDEX = (
    "https://github.com/onlyxItachi/GAFIME/blob/8e2aac9375f5577548f9bfbfb9726f0a26627708/"
    "docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json"
)
RECORDS = re.compile(
    r"^(scale__scale_(rows|features|arity)|"
    r"scale__blackwell_(flagship_(24m|16m|8m)|g4_96gb)|cpu_threads__)"
)


def verified_json(cache, device, relative_path, receipt, sources):
    raw = (cache / device / relative_path.replace("v047_ab/cuda/", "ab/")).read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    item = receipt[relative_path]
    if sha256 != item["sha256"] or len(raw) != item["size_bytes"]:
        raise ValueError(f"Drive checksum mismatch for {device}/{relative_path}")
    sources.append(
        dict(
            device=device,
            original_relative_path=relative_path,
            bytes=len(raw),
            sha256=sha256,
            verification=item.get("verification", "Drive sync receipt"),
            evidence_index=INDEX,
        )
    )
    return json.loads(raw)


def read_ab(read, device, fixture, ab_samples, ab_cells):
    prefix = f"v047_ab/cuda/{fixture}"
    earlier = read(f"{prefix}/aggregate_v047.json")
    later = read(f"{prefix}/aggregate_v1_compiled.json")
    compare = read(f"{prefix}/compare_v047_vs_v1_compiled.json")
    if (
        not compare["candidate_identity_match"]
        or earlier["dataset"]["sha256"] != later["dataset"]["sha256"]
        or earlier["work"] != later["work"]
        or earlier["provenance"]["gafime_version"] != "0.4.7"
        or later["provenance"]["gafime_version"] != "1.0.0"
    ):
        raise ValueError(f"A/B identity mismatch for {device}/{fixture}")
    baseline = earlier["repeated_eager"]
    candidate = later["compiled"]["replay"]
    ratios = {}
    for timing, key in (("report_ns", "report"), ("total_ns", "full")):
        baseline_median = statistics.median(x[timing] for x in baseline["samples"])
        candidate_median = statistics.median(x[timing] for x in candidate["samples"])
        ratio = baseline_median / candidate_median
        if not math.isclose(
            ratio, compare[f"compiled_{key}_speedup_vs_baseline_eager"]
        ):
            raise ValueError(f"A/B comparison mismatch for {device}/{fixture}/{key}")
        ratios[f"{key}_speedup"] = ratio
    ab_cells.append(
        dict(
            device=device,
            fixture=fixture,
            rows=later["dataset"]["rows"],
            features=later["dataset"]["features"],
            candidates=later["work"]["candidates"],
            candidate_rows=later["work"]["candidate_sample_pairs"],
            **ratios,
        )
    )
    for version, aggregate, data in (
        ("0.4.7", earlier, baseline),
        ("1.0.0", later, candidate),
    ):
        processes = aggregate["aggregate_processes"]
        samples_per_worker, remainder = divmod(len(data["samples"]), processes)
        if remainder or samples_per_worker != 5 or processes != 3:
            raise ValueError(
                f"Unexpected A/B sampling design for {device}/{fixture}/{version}"
            )
        for i, sample in enumerate(data["samples"]):
            worker, repeat = divmod(i, samples_per_worker)
            compile_samples = later["compiled"]["compile_samples_ns"]
            ab_samples.append(
                dict(
                    device=device,
                    fixture=fixture,
                    version=version,
                    mode="eager" if version == "0.4.7" else "compiled",
                    worker=worker + 1,
                    sample=repeat + 1,
                    report_ns=sample["report_ns"],
                    total_ns=sample["total_ns"],
                    materialize_ns=sample["materialize_ns"],
                    compile_ns=compile_samples[worker]
                    if version == "1.0.0" and repeat == 0
                    else None,
                )
            )


def read_record(record, device, scale_cells, scale_samples):
    workload = record["workload"]
    case = workload["workload_id"]
    name = record["experiment_id"]
    dimensions = dict(
        device=device,
        experiment=name,
        case=case,
        backend=record["backend"],
        precision=record["precision"],
        rows=workload["rows"],
        features=workload["features"],
        arity=workload["max_arity"],
        per_arity_cap=workload["max_combinations_per_k"],
        threads=int(name.split("__")[2][1:])
        if name.startswith("cpu_threads__")
        else None,
    )
    timing = record.get("timing", {})
    replay = timing.get("compiled_replay", {})
    update = timing.get("target_update_plus_replay", {})
    behavior = record.get("memory_behavior", {})
    storage = behavior.get("source_derived_storage", {})
    preflight = record.get("preflight_memory_check", {})
    samples = (record.get("gpu_telemetry") or {}).get("mem_used_mib", {})
    measured_peak = samples.get("max") if samples.get("status") == "measured" else None
    if record["status"] == "passed":
        if (
            not timing["eligible_for_performance_claims"]
            or record["variant"] != "v1.0.0-frozen"
            or record["execution_class"] != "unprofiled_timing"
        ):
            raise ValueError(f"{device}/{name} is not an eligible frozen timing record")
        if replay["count"] != len(replay["raw_samples"]):
            raise ValueError(f"Replay sample count mismatch for {device}/{name}")
        if not math.isclose(statistics.median(replay["raw_samples"]), replay["median"]):
            raise ValueError(f"Replay median mismatch for {device}/{name}")
        if (
            workload["observed_candidate_count"] * workload["rows"]
            != workload["observed_candidate_rows"]
        ):
            raise ValueError(f"Candidate-row accounting mismatch for {device}/{name}")
    scale_cells.append(
        dict(
            **dimensions,
            status=record["status"],
            usable_host_bytes=preflight.get("available_host_bytes"),
            required_host_bytes=preflight.get("required_host_bytes"),
            preflight_passed=preflight.get("ok"),
            candidates=workload.get("observed_candidate_count"),
            candidate_rows=workload.get("observed_candidate_rows"),
            warmups=record["provenance"].get("warmups"),
            samples=replay.get("count"),
            compile_ns=timing.get("cold_compile_ns"),
            replay_median_ns=replay.get("median"),
            replay_p25_ns=replay.get("p25"),
            replay_p75_ns=replay.get("p75"),
            replay_ci95_low_ns=replay.get("median_ci95_low"),
            replay_ci95_high_ns=replay.get("median_ci95_high"),
            target_update_replay_median_ns=update.get("median"),
            target_update_replay_p25_ns=update.get("p25"),
            target_update_replay_p75_ns=update.get("p75"),
            host_rss_delta_peak_bytes=behavior.get("host_rss_delta_peak_bytes"),
            device_delta_peak_bytes=behavior.get("observed_device_delta_peak_bytes"),
            device_retained_after_close_bytes=behavior.get(
                "observed_device_retained_after_close_bytes"
            ),
            device_sampled_peak_mib=measured_peak,
            device_memory_samples=samples.get("count"),
            logical_input_bytes=storage.get("logical_input_bytes"),
            estimated_native_resident_bytes=storage.get(
                "estimated_native_resident_bytes"
            ),
        )
    )
    for phase, series in (("replay", replay), ("target_update_plus_replay", update)):
        for i, sample in enumerate(series.get("raw_samples", []), start=1):
            scale_samples.append(
                dict(
                    device=device,
                    experiment=name,
                    phase=phase,
                    sample=i,
                    elapsed_ns=int(sample),
                )
            )


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="private cache containing one directory per device"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    sources, ab_samples, ab_cells, scale_samples, scale_cells = [], [], [], [], []
    for device in DEVICES:
        index = args.cache / device / "DRIVE_SYNC_RECEIPT.json"
        receipt = {
            item["relative_path"]: item
            for item in json.loads(index.read_bytes())["files"]
        }
        # The L4 supplemental sync receipt does not cover the earlier A/B run.
        if device == "L4":
            metadata = args.cache / device / "AB_DRIVE_METADATA.json"
            for item in json.loads(metadata.read_bytes()):
                receipt.setdefault(
                    item["relative_path"],
                    {**item, "verification": "Drive file metadata"},
                )

        def read(relative_path):
            return verified_json(args.cache, device, relative_path, receipt, sources)

        for fixture in FIXTURES:
            read_ab(read, device, fixture, ab_samples, ab_cells)
        for relative_path in sorted(receipt):
            path = Path(relative_path)
            if (
                path.parent == Path("records")
                and path.suffix == ".json"
                and RECORDS.match(path.name)
            ):
                read_record(read(relative_path), device, scale_cells, scale_samples)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("ab-samples", ab_samples),
        ("ab-cells", ab_cells),
        ("scaling-samples", scale_samples),
        ("scaling-cells", scale_cells),
        ("sources", sources),
    ):
        write_rows(args.out / f"cuda-{name}.csv", rows)


if __name__ == "__main__":
    main()
