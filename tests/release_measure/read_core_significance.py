"""Validate and summarize counterbalanced output from time_core_significance.py.

Compare whole-process peak RSS, eager and steady resident report-return
latency separately. All entries use fresh processes. Within each pair the
earlier line ran first. Input generation, output hashing and handle close
are outside the timers, but included in process high water.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

VARY = {
    "source",
    "native",
    "ns",
    "eager_ns",
    "first_ns",
    "compile_ns",
    "warmup_ns",
    "initial_kib",
    "eager_kib",
    "peak_kib",
}


def verify(records, baseline, candidate, runner):
    """Return groups of paired samples. Reject missing, repeated or mismatched arms."""
    if baseline == candidate or len(records) == 0 or len(records) % 2:
        raise ValueError("two different revisions and complete pairs are required")
    groups = {}
    libraries = {}
    source = (baseline, candidate)
    host = None
    for a, b in zip(records[::2], records[1::2], strict=True):
        if {a["source"], b["source"]} != set(source):
            raise ValueError("unpaired revisions")
        if a.keys() != b.keys() or any(a[k] != b[k] for k in a.keys() - VARY):
            raise ValueError("the workload, runner, host settings or report changed")
        case = tuple(
            a[k]
            for k in (
                "rows",
                "columns",
                "arity",
                "precision",
                "binary",
                "permutations",
                "bootstrap",
                "top",
                "samples",
            )
        )
        group = groups.setdefault(
            case,
            dict(fixed={k: a[k] for k in a.keys() - VARY}, arms=[[], []], order=[]),
        )
        if any(a[k] != v for k, v in group["fixed"].items()):
            raise ValueError("within-case input or result drift")
        for r in (a, b):
            for k in ("source", "native", "runner", "x", "y", "output"):
                if not re.fullmatch(
                    r"[0-9a-f]{40}" if k == "source" else r"[0-9a-f]{64}", r[k]
                ):
                    raise ValueError(f"malformed {k}")
            if (
                r["runner"] != runner
                or libraries.setdefault(r["source"], r["native"]) != r["native"]
            ):
                raise ValueError("different script or inconsistent native binary")
            current = (r["cpu"], r["rayon"], r["python"], r["numpy"])
            if host is None:
                host = current
            if host != current:
                raise ValueError("different host settings")
            width = sum(math.comb(r["columns"], k) for k in range(1, r["arity"] + 1))
            if r["family"] != width or r["selected"] != min(width, r["top"]):
                raise ValueError("wrong family or selection")
            if (
                len(r["ns"]) != r["samples"]
                or not r["ns"]
                or not all(
                    type(n) is int and n > 0
                    for n in r["ns"] + [r[k] for k in VARY - {"source", "native", "ns"}]
                )
            ):
                raise ValueError("invalid timings or resident sizes")
            if not r["initial_kib"] <= r["eager_kib"] <= r["peak_kib"]:
                raise ValueError("inconsistent process high water")
            group["arms"][source.index(r["source"])].append(r)
        group["order"].append(a["source"])
    # This experiment compares two native implementations. A stale build
    # copied under a new revision label would also produce identical reports.
    if libraries[baseline] == libraries[candidate]:
        raise ValueError("both arms used the same native extension")
    for v in groups.values():
        counts = Counter(v["order"])
        if counts[baseline] != counts[candidate] or counts[baseline] < 1:
            raise ValueError("each arm must run first equally often per workload")
    return groups


def summary(groups):
    for case, group in groups.items():
        data = {"workload": case, "pairs": len(group["order"])}
        for metric in ("peak_kib", "eager_ns", "compile_ns", "first_ns", "ns"):
            data[metric] = [
                median(
                    median(row[metric]) if metric == "ns" else row[metric]
                    for row in arm
                )
                for arm in group["arms"]
            ]
        yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    runner = Path(__file__).with_name("time_core_significance.py")
    groups = verify(
        [json.loads(r) for r in args.file.read_text().splitlines()],
        args.baseline,
        args.candidate,
        hashlib.sha256(runner.read_bytes()).hexdigest(),
    )
    for data in summary(groups):
        print(json.dumps(data))
