"""Offline mixed MI launch evidence and bounded row-sharding experiments."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path


# Restrict the probe to the recorded one-candidate-per-block kernel.
# Require static bins, runtime arity and the mixed numeric profile.
KERNEL = re.compile(r"void mutual_info_kernel<float, double, double, 0, (\d+)>\(.+\)")
LIMITS = ("blocks", "registers", "shared_mem", "warps")
CROSSCHECK = {
    "registers_per_thread": ("launch__registers_per_thread", "register/thread"),
    "shared_mem_static_bytes": ("launch__shared_mem_per_block_static", "byte/block"),
    "shared_mem_dynamic_bytes": ("launch__shared_mem_per_block_dynamic", "byte/block"),
    "achieved_occupancy_pct": (
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "%",
    ),
    "sm_throughput_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "l2_hit_rate_pct": ("lts__t_sector_hit_rate.pct", "%"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(rows, bins, blocks, sms, limits, budget):
    """Suggest one trial near one resident wave under explicit sizing limits."""
    for n in (rows, bins, blocks, sms, *limits.values(), budget):
        require(type(n) is int and n > 0, "positive integer geometry required")
    require(set(LIMITS) <= limits.keys(), "missing occupancy limit")
    require(rows < 2**32 and 2 <= bins <= 96, "unsupported count domain")
    slots = sms * min(limits.values())
    cells = blocks * bins**2
    # At least one candidate-row per private counter on average. This is
    # an initialization cost guard for the trial, never a binning policy.
    desired = (slots + blocks // 2) // blocks
    by_work = rows // (bins**2)
    # Budget a uint32 partial per shard and a separate uint64 global joint.
    by_space = (budget - cells * 8) // (cells * 4)
    shards = max(1, min(desired, by_work, by_space))
    partial_bytes = 4 * cells * shards if shards > 1 else 0
    return {
        "resident_block_slots": slots,
        "waves": round(blocks / slots, 5),
        "trial_shards": shards,
        "min_rows_per_shard": rows // shards,
        "joint_workspace_bytes": partial_bytes + (8 * cells if shards > 1 else 0),
        "partial_write_read_bytes": 2 * partial_bytes,
    }


def extract(raw, summary, run, rows, budget):
    reference = json.loads(summary)["runs"][run]["ncu"]
    require(reference["status"] == "measured", "unmeasured run")
    kernels = [
        k for k in reference["kernels"] if "mutual_info_kernel" in k["kernel_name"]
    ]
    require(len(kernels) == 1, "expected one mixed MI specialization")
    kernel = kernels[0]
    match = KERNEL.fullmatch(kernel["kernel_name"])
    require(match, "unexpected MI specialization")
    bins = int(match[1])
    launches = kernel["launches"]
    require(0 < len(launches) == kernel["invocation_count"], "missing summary launch")

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    units = next(reader)
    require(None not in units and None not in units.values(), "ragged units")
    require(len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate counter")
    known_limits = {f"launch__occupancy_limit_{k}" for k in (*LIMITS, "barriers")}
    for key in units:
        if key.startswith("launch__occupancy_limit_"):
            require(key in known_limits, "unknown occupancy limit")
    selected = []
    seen = set()
    for row in reader:
        require(None not in row and None not in row.values(), "ragged CSV")
        if "mutual_info_kernel" not in row["Kernel Name"]:
            continue
        require(row["ID"].isdigit() and row["ID"] not in seen, "bad launch index")
        seen.add(row["ID"])
        selected.append(row)
    require(len(selected) == len(launches), "missing or extra MI launch")

    device = None
    measured = []
    proposals = {}
    for row, launch in zip(selected, launches, strict=True):

        def metric(key, unit="", cast=int):
            require(
                units.get(key) == unit, f"missing counter or unexpected units for {key}"
            )
            return cast(row[key])

        require(
            row["Kernel Name"] == launch["kernel_name"] == kernel["kernel_name"],
            "kernel identity differs",
        )
        require(re.fullmatch(r"\d+\.\d+", row["CC"]), "invalid capability")
        blocks = metric("launch__grid_size")
        threads = metric("launch__block_size")
        sms = metric("launch__sm_count", "SM")
        require(sms == metric("device__attribute_multiprocessor_count"), "SM mismatch")
        require(0 < threads <= 1024 and threads % 32 == 0, "unexpected thread count")
        if int(row["CC"].split(".")[0]) >= 9 or "launch__cluster_size" in units:
            require(
                metric("launch__cluster_size") == 0, "cluster scheduling unsupported"
            )
        for dimension, count in (("Grid", blocks), ("Block", threads)):
            field = dimension + " Size"
            require(
                row[field]
                == launch[field.lower().replace(" ", "_")]
                == f"({count}, 1, 1)",
                "unexpected launch dimensions",
            )
        limits = {
            k: metric(f"launch__occupancy_limit_{k}", "block")
            for k in (*LIMITS, "barriers")
            if f"launch__occupancy_limit_{k}" in units
        }
        values = {}
        for name, (key, unit) in CROSSCHECK.items():
            n = metric(key, unit, float if unit == "%" else int)
            require(0 <= n and (unit != "%" or n <= 100), "invalid counter")
            require(n == launch[name], f"summary mismatch for {name}")
            values[name] = n
        ns = metric("gpu__time_duration.sum", "ns")
        require(
            ns > 0 and abs(ns - launch["duration_seconds"] * 1e9) < 0.5,
            "duration mismatch",
        )
        resources = {
            "cc": row["CC"],
            "sms": sms,
            "threads": threads,
            "l2_bytes": metric("device__attribute_l2_cache_size"),
            "allocated_shared_bytes": metric(
                "launch__shared_mem_per_block_allocated", "byte/block"
            ),
            "block_limits": limits,
            **{key: values.pop(key) for key in CROSSCHECK if not key.endswith("_pct")},
        }
        require(
            resources["l2_bytes"] > 0 and resources["registers_per_thread"] > 0,
            "bad resources",
        )
        shared = (
            resources["shared_mem_static_bytes"] + resources["shared_mem_dynamic_bytes"]
        )
        require(
            resources["allocated_shared_bytes"] >= shared >= bins**2 * 4,
            "bad histogram size",
        )
        require(
            device is None or resources == device, "mixed device or launch resources"
        )
        device = resources
        candidate = plan(rows, bins, blocks, sms, limits, budget)
        waves = metric("launch__waves_per_multiprocessor", cast=float)
        require(
            math.isfinite(waves)
            and waves >= 0
            and abs(candidate["waves"] - waves) <= 0.00501,
            "wave mismatch",
        )
        measured.append({"blocks": blocks, "ns": ns, **values})
        proposals[str(blocks)] = candidate

    return {
        "raw_csv_sha256": hashlib.sha256(raw).hexdigest(),
        "summary_sha256": hashlib.sha256(summary).hexdigest(),
        "assumed_rows": rows,
        "histogram_budget_bytes": budget,
        "bins": bins,
        "resources": device,
        "measured": measured,
        "derived_by_blocks": proposals,
    }


def read(path):
    with path.open("rb") as source:
        data = source.read(8 * 1024**2 + 1)
    require(len(data) <= 8 * 1024**2, "profile export exceeds 8 MiB")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--budget", type=int, default=32 * 1024**2)
    args = parser.parse_args()
    result = extract(
        read(args.raw), read(args.summary), args.run, args.rows, args.budget
    )
    print(json.dumps(result, indent=2, allow_nan=False))
