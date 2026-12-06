#!/usr/bin/env python3
"""Compare resident Pearson with materialization plus host Pearson."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

import gafime


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def host_pearson(signal: bytes, target: np.ndarray, profile: str) -> float:
    storage = "<f8" if profile == "fp64" else "<f4"
    reduction = np.float32 if profile == "fp32" else np.float64
    values = np.frombuffer(signal, dtype=storage).astype(reduction, copy=False)
    labels = target.astype(reduction, copy=False)
    values = values - values.mean()
    labels = labels - labels.mean()
    numerator = np.dot(values, labels)
    denominator = np.sqrt(np.dot(values, values) * np.dot(labels, labels))
    return float(numerator / denominator)


def measure(backend: str, profile: str, rows: int, pairs: int) -> dict:
    storage = np.float64 if profile == "fp64" else np.float32
    rng = np.random.default_rng(201)
    data = rng.uniform(-1, 1, (rows, 2)).astype(storage)
    target = np.ascontiguousarray(data[:, 0])
    # The optional descriptor uses the source experiment's fixed IDs:
    # square(a), identity(b), addition, and tanh on the combined signal.
    terms = ((0, 6, 0.0, None), (1, 0, 0.0, None))
    combiners = (1,)
    output = (4, 0.0)
    config = gafime.EngineConfig(
        backend=backend,
        precision=profile,
        metric_names=("pearson",),
        permutation_tests=0,
    )
    artifact = gafime.compile(data, target, feature_names=["a", "b"], config=config)
    try:
        handle = artifact.native_handle

        def resident():
            return handle._score_local_resident_recipe_pearson(terms, combiners, output)

        def through_host():
            signal = handle._apply_local_resident_recipe(terms, combiners, output)
            return host_pearson(signal, target, profile)

        reference = through_host()
        score = resident()
        tolerance = 2e-6 if profile == "fp32" else 2e-13
        if not np.isclose(score, reference, rtol=tolerance, atol=tolerance):
            raise ValueError(f"Pearson mismatch for {backend}/{profile} ({rows} rows)")
        samples = []
        functions = {"resident": resident, "materialize_and_host": through_host}
        for pair in range(pairs):
            order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
            durations = {}
            for label in order:
                start = perf_counter_ns()
                functions[label]()
                durations[label] = perf_counter_ns() - start
            samples.append({"order": order, "wall_ns": durations})
        return {
            "rows": rows,
            "columns": 2,
            "precision": profile,
            "resident_pearson": score,
            "host_pearson": reference,
            "samples": samples,
        }
    finally:
        artifact.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("--wheel-source-sha", required=True)
    parser.add_argument("--payload-source-sha", required=True)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=16)
    args = parser.parse_args()
    if not 2 <= args.pairs <= 64 or args.pairs % 2:
        parser.error("pairs must be an even integer from 2 to 64")
    payload = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"])
    print(
        json.dumps(
            {
                "backend": args.backend,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "wheel_source_sha": args.wheel_source_sha,
                "payload_source_sha": args.payload_source_sha,
                "wheel_archive_sha256": file_sha256(args.wheel),
                "payload_library_sha256": file_sha256(payload),
                "operating_system": platform.release(),
                "seed": 201,
                "boundary": "warm compiled calls through Python return, including host Pearson where selected",
                "cases": [
                    measure(args.backend, profile, rows, args.pairs)
                    for rows in (65_536, 262_144)
                    for profile in ("fp32", "mixed", "fp64")
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
