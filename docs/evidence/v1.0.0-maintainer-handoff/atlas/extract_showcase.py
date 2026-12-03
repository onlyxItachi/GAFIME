"""Extract publishable Shifts Weather aggregates and relative-time traces.

Run with the directory holding the selected original a100/ and blackwell/
measurement files. The generated tables contain no dataset values or expressions.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
SEEDS = {"a100": (201, 202, 203, 204, 205), "blackwell": (201, 301, 302, 303, 304)}
TRACE_FIELDS = (
    "power_w",
    "temp_c",
    "sm_clock_mhz",
    "mem_clock_mhz",
    "gpu_util_pct",
    "mem_util_pct",
    "vram_used_mib",
    "vram_total_mib",
)
RECEIPT_INDEX = {
    "candidate_archive_manifest.json": "candidate_archive/candidate_archive_manifest.json",
    "scientific_validation_report.json": "scientific_validation_report.json",
}
PINNED_EVIDENCE = (
    "https://github.com/onlyxItachi/GAFIME/blob/8e2aac9375f5577548f9bfbfb9726f0a26627708"
    "/docs/evidence/v1.0.0-showcase-shifts-weather/"
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace_rows(csv_text, gpu, seed, stage):
    start = None
    for line in csv.reader(csv_text.splitlines(), skipinitialspace=True):
        timestamp = datetime.strptime(line[0], "%Y/%m/%d %H:%M:%S.%f")
        if start is None:
            start = timestamp
        yield {
            "gpu": gpu,
            "seed": seed,
            "stage": stage,
            "elapsed_s": f"{(timestamp - start).total_seconds():.3f}",
            **dict(zip(TRACE_FIELDS, line[1:-1], strict=True)),
        }


def summarize_pass(record, gpu, seed, trace):
    if record["pass_seed"] != seed or record["metric_names"] != ["mutual_info"]:
        raise ValueError(f"Unexpected showcase pass {gpu} seed {seed}")
    if record["candidate_rows"] != record["n_candidates_evaluated"] * record["n_rows"]:
        raise ValueError(f"Candidate-row count mismatch for {gpu} seed {seed}")
    if sum(record["arity_counts"].values()) != record["n_candidates_evaluated"]:
        raise ValueError(f"Arity count mismatch for {gpu} seed {seed}")
    telemetry = record["telemetry_analyze"]
    reliable = telemetry.get("sampler_mode") == "os_subprocess_1hz_gil_free"
    if reliable != bool(trace) or (trace and len(trace) != telemetry["n_samples"]):
        raise ValueError(f"Analyze telemetry scope mismatch for {gpu} seed {seed}")
    return {
        "gpu": gpu,
        "seed": seed,
        "rows": record["n_rows"],
        "features": record["n_features"],
        "precision": record["precision"],
        "mi_bins": record["mi_bins"],
        "max_arity": record["max_comb_size"],
        "candidates": record["n_candidates_evaluated"],
        "candidate_rows": record["candidate_rows"],
        "compile_s": record["compile_s"],
        "analyze_s": record["analyze_s"],
        "arrow_export_s": record["arrow_export_s"],
        "diagnostic_export_s": record["diag_export_s"],
        "geval_s": f"{record['candidate_rows'] / record['analyze_s'] / 1e9:.6f}",
        "overflow": record["n_candidates_overflow"],
        "nonfinite_scores": record["n_candidates_nonfinite_score"],
        "telemetry_samples": telemetry["n_samples"],
        "telemetry_scope": "subprocess_about_1hz"
        if reliable
        else "three_samples_omitted",
        "sample_integrated_energy_wh": telemetry["energy_wh"] if reliable else "",
        "process_rss_mib": telemetry["proc_mem"].get("rss_mib", ""),
        "process_rss_high_water_mib": telemetry["proc_mem"].get("hwm_mib", ""),
        **{
            f"{metric}_{stat}": telemetry[metric][stat] if reliable else ""
            for metric in TRACE_FIELDS[:-1]
            for stat in ("mean", "max")
        },
    }


def extract(source, output):
    inputs = {}

    def read(relative):
        data = (source / relative).read_bytes()
        inputs[relative] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        return data.decode("utf-8")

    receipt = json.loads(read("a100/SHOWCASE_RECEIPT.json"))
    archive = json.loads(read("a100/candidate_archive_manifest.json"))
    study = json.loads(read("a100/scientific_validation_report.json"))
    blackwell = json.loads(read("blackwell/g4_blackwell_5seed_summary.json"))
    for local, index in RECEIPT_INDEX.items():
        if inputs[f"a100/{local}"] != receipt["compact_artifact_sha256"][index]:
            raise ValueError(f"A100 receipt digest mismatch for {local}")

    pass_rows = []
    telemetry_rows = []
    for gpu, seeds in SEEDS.items():
        for seed in seeds:
            record = json.loads(read(f"{gpu}/pass_{seed}_summary.json"))
            trace = []
            if (gpu, seed) != ("a100", 201):
                trace = list(
                    trace_rows(
                        read(f"{gpu}/gpu_telemetry_pass_{seed}.csv"),
                        gpu,
                        seed,
                        "analyze",
                    )
                )
            pass_rows.append(summarize_pass(record, gpu, seed, trace))
            telemetry_rows.extend(trace)
            if gpu == "blackwell":
                telemetry_rows.extend(
                    trace_rows(
                        read(f"{gpu}/gpu_telemetry_compile_pass_{seed}.csv"),
                        gpu,
                        seed,
                        "compile",
                    )
                )

    workload_fields = (
        "rows",
        "features",
        "precision",
        "mi_bins",
        "max_arity",
        "candidates",
    )
    if len({tuple(row[key] for key in workload_fields) for row in pass_rows}) != 1:
        raise ValueError("Incompatible showcase configurations")

    campaign_rows = []
    for gpu in SEEDS:
        passes = [r for r in pass_rows if r["gpu"] == gpu]
        observed = [r for r in passes if r["sample_integrated_energy_wh"] != ""]
        row_count = sum(r["candidate_rows"] for r in passes)
        analyze_s = sum(r["analyze_s"] for r in passes)
        expected = (
            archive["aggregate_telemetry"]["total_candidate_rows_evaluated"]
            if gpu == "a100"
            else blackwell["total_candidate_rows"]
        )
        if row_count != expected:
            raise ValueError(f"Campaign total mismatch for {gpu}")
        campaign_rows.append(
            {
                "gpu": gpu,
                "passes": len(passes),
                "candidate_rows": row_count,
                "compile_s": f"{sum(r['compile_s'] for r in passes):.4f}",
                "analyze_s": f"{analyze_s:.4f}",
                "geval_s": f"{row_count / analyze_s / 1e9:.6f}",
                "observed_telemetry_passes": len(observed),
                "sample_integrated_energy_wh": f"{sum(r['sample_integrated_energy_wh'] for r in observed):.5f}",
                "mean_sampled_pass_energy_wh": f"{mean(r['sample_integrated_energy_wh'] for r in observed):.5f}",
                **{
                    f"sampled_peak_{metric}": max(r[f"{metric}_max"] for r in observed)
                    for metric in ("power_w", "temp_c", "vram_used_mib")
                },
            }
        )

    parity = blackwell["seed_201_parity_vs_a100"]
    shared = [row for row in pass_rows if row["seed"] == parity["pass_seed"]]
    if (
        len(shared) != 2
        or not parity["exact_candidate_set_match"]
        or any(row["candidates"] != parity["matched_candidates"] for row in shared)
    ):
        raise ValueError("Shared showcase seed candidate-set mismatch")
    parity_row = {
        key: parity[key]
        for key in (
            "pass_seed",
            "status",
            "exact_candidate_set_match",
            "matched_candidates",
            "bit_exact_mi_count",
            "max_abs_diff",
        )
    }
    utility_rows = [
        {"model": model, **record}
        for model, records in study["predictive_utility_ablations"].items()
        for record in records
    ]
    retention = [
        {
            "split": split,
            **{
                key: value
                for key, value in record.items()
                if isinstance(value, (int, float))
            },
        }
        for split, record in study["temporal_holdout_mi_retention"].items()
    ]
    redundancy = [
        {"metric": key, "count": value}
        for key, value in study["redundancy_and_synergy_audit"].items()
        if isinstance(value, int)
    ]
    arities = [
        {"arity": arity, "count": count}
        for arity, count in archive["top1000_arity_distribution"].items()
    ]
    audit = study["redundancy_and_synergy_audit"]
    if sum(row["count"] for row in arities) != audit["n_top1000"]:
        raise ValueError("Incomplete top-1000 arity totals")
    if (
        audit["n_clusters_abs_r_ge_095"] + audit["n_redundant_variants_at_095"]
        != audit["n_top1000"]
    ):
        raise ValueError("Redundancy totals do not partition the top-1000")

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in {
        "campaigns": campaign_rows,
        "passes": pass_rows,
        "telemetry": telemetry_rows,
        "seed-parity": [parity_row],
        "utility": utility_rows,
        "retention": retention,
        "redundancy": redundancy,
        "top1000-arity": arities,
    }.items():
        write_csv(output / f"showcase-{name}.csv", rows)
    provenance = {
        "original_input_sha256": inputs,
        "published_evidence_index": [
            PINNED_EVIDENCE + "SHOWCASE_RESULTS.md",
            PINNED_EVIDENCE + "SHOWCASE_MANIFEST.json",
        ],
    }
    (output / "showcase-sources.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory containing a100/ and blackwell/ originals"
    )
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    extract(args.source, args.output)


if __name__ == "__main__":
    main()
