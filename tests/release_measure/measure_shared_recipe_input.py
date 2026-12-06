#!/usr/bin/env python3
"""Measure compile and replay across exact installed Core recipe wheels."""

import argparse
from hashlib import file_digest, sha256
import json
import platform
import struct
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from gafime.recipes import FeatureRecipe, FeatureTerm, compile_recipes


def checksum(report):
    digest = sha256()
    for candidate in report:
        if candidate.fitted is None:
            raise ValueError(f"unexpected invalid row {candidate.invalid_row}")
        digest.update(candidate.fitted.to_json().encode())
        for _, value in candidate.scores:
            digest.update(struct.pack("<d", value))
    return digest.hexdigest()


def case(rows, width, count, repeated, profile):
    names = tuple(f"x{i}" for i in range(width))
    rng = np.random.default_rng(201)
    dtype = np.float64 if profile == "fp64" else np.float32
    matrix = rng.uniform(-1.0, 1.0, (rows, width)).astype(dtype)
    target = np.ascontiguousarray(matrix[:, 0])
    recipes = []
    for i in range(count):
        other = 1 + i % (width - 1)
        name = names[0] if repeated else names[other]
        recipe = FeatureRecipe(
            (
                FeatureTerm(name, "softplus", center=True),
                FeatureTerm(names[other], "square"),
            ),
            ("add" if i < width - 1 else "subtract",),
        )
        recipes.append(recipe)
    compile_ns = []
    first_ns = []
    replay_ns = []
    expected = None
    for _ in range(2):
        start = perf_counter_ns()
        compiled = compile_recipes(matrix, target, names, recipes, precision=profile)
        compile_ns.append(perf_counter_ns() - start)
        try:
            start = perf_counter_ns()
            start_report = compiled.analyze()
            first_ns.append(perf_counter_ns() - start)
            score_hash = checksum(start_report)
            if expected is not None and score_hash != expected:
                raise ValueError("Fresh artifact reports differ")
            expected = score_hash
            for _ in range(7):
                start = perf_counter_ns()
                report = compiled.analyze()
                replay_ns.append(perf_counter_ns() - start)
                if checksum(report) != expected:
                    raise ValueError("Replay report differs from first use")
        finally:
            compiled.close()
    return dict(
        rows=rows,
        width=width,
        candidates=count,
        repeated=repeated,
        precision=profile,
        compile_ns=compile_ns,
        first_ns=first_ns,
        replay_ns=replay_ns,
        report_sha256=expected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    with args.wheel.open("rb") as wheel:
        wheel_sha = file_digest(wheel, "sha256").hexdigest()
    print(
        json.dumps(
            dict(
                source=args.source,
                wheel_sha256=wheel_sha,
                python=platform.python_version(),
                numpy=np.__version__,
                cases=[
                    case(rows, 13, count, repeated, profile)
                    for rows, count, repeated in (
                        (32_768, 4, True),
                        (32_768, 12, False),
                        (131_072, 24, True),
                    )
                    for profile in ("fp32", "mixed", "fp64")
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
