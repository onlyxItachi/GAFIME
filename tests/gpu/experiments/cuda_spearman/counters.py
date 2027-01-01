"""Project NCU raw CSV onto launch and instruction or shared-memory counters.

Offline use only. Available as a module or with one path to the raw NCU CSV.
Hardware and spelling checks describe the retained Ada recordings.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

WARPS = "smsp__inst_executed.sum"
THREADS = "smsp__thread_inst_executed.sum"
SHARED = tuple(f"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{op}.sum"
               for op in ("ld", "st")) + tuple(
    f"l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{op}.sum" for op in ("ld", "st"))
PANEL = (128, 256, 512, 1024, 2048, 4096)
PROFILES = ("fp32", "mixed", "fp64")
LAUNCHES = ("target", "direct", "cached", "scan", "radix", "scanAudit", "radixAudit")
DEVICE = "NVIDIA GeForce RTX 4060 Laptop GPU"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def cells():
    for n in PANEL:
        for p, profile in enumerate(PROFILES, 1):
            x = "double" if p == 3 else "float"
            r = "float" if p == 1 else "double"
            for j, name in enumerate(LAUNCHES):
                if j == 0:
                    symbol = f"build_target_ranks_kernel<{x}>"
                elif j <= 2:
                    symbol = f"spearman_kernel<{x}, {r}, {r}, {j-1}, {j-1}>"
                else:
                    symbol = f"s104::score<{p}, {(j-3)%2}, {max(n // 256, 2)}, {int(j >= 5)}>"
                yield n, profile, name, (n + 255)//256 if not j else 16, symbol


def extract(path):
    raw = Path(path).read_bytes()
    lines = raw.decode("utf-8").splitlines()
    warnings = ("==WARNING== Note: Running with uncontrolled GPU caches.",
                "==WARNING== Note: Running with unmodified GPU clocks.")
    require(len(lines) == 132 and all(line.startswith(prefix) for line, prefix in zip(
        lines, (*warnings, "==PROF== Connected to process ", "==PROF== Disconnected from process "))),
        "expected panel with clocks and caches unchanged")
    reader = csv.DictReader(io.StringIO("\n".join(lines[4:])), strict=True)
    units = next(reader)
    require(len(units) == len(reader.fieldnames) and units[WARPS] == "inst", "schema")
    shared = SHARED[0] in units
    metrics = (WARPS, *SHARED) if shared else (WARPS, THREADS)
    require((THREADS in units) != shared and all(k in units for k in metrics), "metric group")
    data, identity = [], set()
    for index, (row, case) in enumerate(zip(reader, cells(), strict=True)):
        n, profile, arm, grid, symbol = case
        identity.add((row["Process ID"], row["Context"], row["Stream"]))
        require(None not in row and row["ID"] == str(index) and row["Process Name"] == "spearman104"
                and row["Kernel Name"].startswith(f"void {symbol}("), (index, symbol))
        require(row["CC"] == "8.9" and row["Device"] == "0"
                and row["device__attribute_display_name"] == DEVICE
                and row["device__attribute_multiprocessor_count"] == "24"
                and row["Block Size"] == "(256, 1, 1)" and row["Grid Size"] == f"({grid}, 1, 1)"
                and row["profiler__replayer_passes"] == "1"
                and row["profiler__replayer_passes_type_warmup"] == "0", (index, "launch"))
        values = [int(row[x]) for x in metrics]
        require(values[0] > 0 and min(values) >= 0, (index, "counter"))
        data.append([n, profile, arm, *values])
    require(len(identity) == 1, "multiple contexts")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "metrics": list(metrics), "data": data}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -IBS counters.py metric.csv")
    print(json.dumps(extract(sys.argv[1]), separators=(",", ":")))
