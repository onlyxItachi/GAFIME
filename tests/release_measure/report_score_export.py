"""Time two host score export routes against one completed native report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys

from perf_13_precision_profiles import (
    WORKLOADS,
    _config,
    _cpu_identity,
    _dataset_identity,
    _git_provenance,
    _git_state,
    _make_dataset,
    _native_record_statistics,
    _time_call,
    _workload_payload,
)
from perf_14_public_ingest import file_identity, verify_loaded_native, verify_wheel


def source_identity(root, path, expected=None):
    git = _git_provenance(root, source_path=path)
    state = _git_state(str(root))
    if git["status"] != "trusted" or state["status"] != "clean":
        raise ValueError(f"expected a clean tracked checkout at {root}")
    if expected is not None and git["commit"] != expected:
        raise ValueError("source checkout does not match the supplied build revision")
    return git


def compare_report(np, report, workload, precision, seed, warmups, repeats):
    expected_shape = (workload.expected_candidates, len(workload.metrics))
    dtype = np.dtype("float32" if precision == "fp32" else "float64")
    rows = report.interactions

    def boxed():
        return np.asarray(
            [[item.metrics[metric] for metric in workload.metrics] for item in rows],
            dtype=dtype,
        )

    def snapshot():
        values, shape = rows.metric_snapshot()
        return np.asarray(values).reshape(shape)

    def assert_matched():
        reference = boxed()
        candidate = snapshot()
        if any(
            value.shape != expected_shape
            or value.dtype != dtype
            or not value.flags.c_contiguous
            for value in (reference, candidate)
        ):
            raise ValueError(
                "score export result disagrees with the typed output shape"
            )
        expected_bytes = reference.tobytes()
        if expected_bytes != candidate.tobytes():
            raise ValueError("score exports disagree on candidate value bits")
        return hashlib.sha256(expected_bytes).hexdigest()

    score_sha256 = assert_matched()
    order = [("snapshot", "boxed"), ("boxed", "snapshot")] * (repeats // 2)
    random.Random(seed).shuffle(order)
    routes = {"snapshot": snapshot, "boxed": boxed}
    for trial in range(warmups):
        for route in order[trial % len(order)]:
            routes[route]()

    samples = []
    for pair in order:
        record = {"order": pair, "durations_ns": {}}
        for route in pair:
            result, duration = _time_call(routes[route])
            record["durations_ns"][route] = duration
            del result
        samples.append(record)

    if score_sha256 != assert_matched():
        raise ValueError("exported score contents changed during measurement")
    return {
        "score_sha256": score_sha256,
        "candidate_ids_sha256": hashlib.sha256(
            "\0".join(item.candidate_id for item in rows).encode()
        ).hexdigest(),
        "result_dtype": dtype.name,
        "result_shape": expected_shape,
        "samples": samples,
        "distributions": {
            route: _native_record_statistics(
                [sample["durations_ns"][route] for sample in samples],
                seed=seed,
                unit="ns",
            )
            for route in routes
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument(
        "--workload", choices=("small-latency", "medium-mixed"), default="medium-mixed"
    )
    parser.add_argument(
        "--precision", choices=("fp32", "mixed", "fp64"), default="mixed"
    )
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 200 or args.repeats % 2:
        parser.error("--repeats must be even and in 2..200")
    if not 1 <= args.warmups <= 200 or not 0 <= args.seed < 2**64:
        parser.error(
            "--warmups must be in 1..200 and --seed fit an unsigned 64-bit integer"
        )

    import gafime
    from gafime import gafime_py
    import numpy as np

    script = Path(__file__).resolve()
    source_root = args.source_root.resolve()
    source = source_identity(
        source_root, source_root / "python/gafime/reporting/report.py", args.source_sha
    )
    harness = source_identity(script.parents[2], script)
    verified = verify_wheel(
        args.wheel.resolve(), gafime.__version__, Path(gafime.__file__).resolve().parent
    )
    verify_loaded_native(Path(gafime_py.__file__), verified)
    workload = WORKLOADS[args.workload]
    matrix, target, names, _ = _make_dataset(
        np, workload, "native", args.precision, args.seed
    )
    config = _config(gafime, workload, "core", args.precision, 0, args.seed)
    artifact = gafime.compile(matrix, target, names, config=config)
    try:
        report = artifact.analyze()
    finally:
        artifact.close()
    if (report.backend.selected_backend, report.backend.effective_precision) != (
        "core",
        args.precision,
    ):
        raise ValueError("prepared report did not run on the requested Core precision")

    timing = compare_report(
        np, report, workload, args.precision, args.seed, args.warmups, args.repeats
    )
    payload = {
        "schema": "gafime.core-report-score-export-diagnostic.v1",
        "scope": "warmed, paired CPU score exports from the same completed report",
        "timed": [
            "typed score ndarray construction",
            "consumer view or materialization",
        ],
        "excluded": [
            "imports",
            "input generation",
            "compilation",
            "analysis",
            "device transfers",
        ],
        "workload": _workload_payload(workload),
        "input_identity": _dataset_identity(matrix, target, names),
        "source": source,
        "source_sha_binding": (
            "supplied source SHA is an attestation; an independent wheel build "
            "receipt must bind the source to the artifact"
        ),
        "harness": harness,
        "wheel": verified["wheel"],
        "native_module": file_identity(Path(gafime_py.__file__)),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu": _cpu_identity(),
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
        },
        "command": [sys.executable, *sys.argv],
        "precision": args.precision,
        "seed": args.seed,
        "warmups_per_route": args.warmups,
        "repeats_per_route": args.repeats,
        "timing": timing,
    }
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
