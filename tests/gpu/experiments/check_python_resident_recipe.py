#!/usr/bin/env python3
"""Check recipe materialization on a real compiled GAFIME matrix."""

from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Callable

import gafime


def expect_value_error(call: Callable[[], object], fragment: str) -> None:
    try:
        call()
    except ValueError as error:
        if fragment not in str(error):
            raise
    else:
        raise AssertionError(f"expected ValueError mentioning {fragment!r}")


def check_pearson(score: float, target: list[float], profile: str) -> None:
    signal = [1.125, 0.875, 0.125, 3.375]
    mx, my = math.fsum(signal) / len(signal), math.fsum(target) / len(target)
    x = [value - mx for value in signal]
    y = [value - my for value in target]
    expected = math.fsum(a * b for a, b in zip(x, y)) / math.sqrt(
        math.fsum(a * a for a in x) * math.fsum(b * b for b in y)
    )
    tolerance = 2e-6 if profile == "fp32" else 2e-14
    if not math.isclose(score, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"Pearson {profile} value {score} differs from {expected}")
    if profile == "fp32":
        assert struct.unpack("<f", struct.pack("<f", score))[0] == score


def check(backend: str, mode: str, profile: str, pearson: bool) -> None:
    features = [[1.0, 1.0], [2.0, 0.0], [3.0, 2.0], [4.0, 4.0]]
    target = [3.0, 2.0, -1.0, -4.0]
    artifact = gafime.compile(
        features,
        target,
        config=gafime.EngineConfig(
            backend=backend,
            precision=profile,
            random_seed=201,
            metric_names=("pearson",),
            permutation_tests=0,
            num_repeats=1,
        ),
    )
    centered = ((0, "identity", 0.0, 2.5), (1, "identity", 0.0, 1.75))
    divide = ((0, "identity", 0.0, None), (1, "identity", 0.0, None))
    identity = ("identity", 0.0)
    relu = ("relu", 0.0)
    handle = artifact.native_handle
    output = None
    try:
        artifact.analyze()
        run = getattr(handle, "_apply_local_resident_recipe", None)
        score = getattr(handle, "_score_local_resident_recipe_pearson", None)
        if mode == "standard-wheel":
            assert run is None and score is None
            return
        if not callable(run):
            raise AssertionError("local native Python experiment method missing")
        if pearson and not callable(score):
            raise AssertionError("local native Python Pearson method missing")
        if mode == "standard-payload":
            expect_value_error(
                lambda: run(centered, ("multiply",), relu),
                "gafime_gpu_query_recipe_apply_v1 is missing",
            )
            if pearson:
                expect_value_error(
                    lambda: score(centered, ("multiply",), relu),
                    "gafime_gpu_query_recipe_pearson_v1 is missing",
                )
            artifact.analyze()
            return
        if backend == "cpu":
            expect_value_error(
                lambda: run(centered, ("multiply",), relu), "backend is unavailable"
            )
            if pearson:
                expect_value_error(
                    lambda: score(centered, ("multiply",), relu),
                    "backend is unavailable",
                )
            return
        expected = struct.pack(
            "<4d" if profile == "fp64" else "<4f", 1.125, 0.875, 0.125, 3.375
        )
        output = run(centered, ("multiply",), relu)
        assert isinstance(output, bytes) and output == expected
        if pearson:
            if mode == "apply-only":
                expect_value_error(
                    lambda: score(centered, ("multiply",), relu),
                    "gafime_gpu_query_recipe_pearson_v1 is missing",
                )
            else:
                check_pearson(score(centered, ("multiply",), relu), target, profile)
                expect_value_error(
                    lambda: score(divide, ("divide",), identity), "rejected row 1"
                )
        expect_value_error(lambda: run(divide, ("divide",), identity), "rejected row 1")
        expect_value_error(
            lambda: run(centered, (), relu), "invalid local recipe arity"
        )
        expect_value_error(
            lambda: run(centered, ("multiply",), ("unknown", 0.0)),
            "unknown local recipe transform",
        )
        expect_value_error(
            lambda: run(centered, ("unknown",), relu), "unknown local recipe combiner"
        )
        updated_target = list(reversed(target))
        artifact.update_target(updated_target)
        assert run(centered, ("multiply",), relu) == expected
        if pearson and mode != "apply-only":
            check_pearson(score(centered, ("multiply",), relu), updated_target, profile)
        artifact.analyze()
    finally:
        artifact.close()
    assert output == expected
    expect_value_error(
        lambda: run(centered, ("multiply",), relu), "compiled artifact is closed"
    )
    if pearson:
        expect_value_error(
            lambda: score(centered, ("multiply",), relu), "compiled artifact is closed"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda", "rocm"))
    parser.add_argument(
        "mode", choices=("opt-in", "apply-only", "standard-wheel", "standard-payload")
    )
    parser.add_argument("--pearson", action="store_true")
    args = parser.parse_args()
    if args.mode == "apply-only" and not args.pearson:
        parser.error("apply-only control requires --pearson")
    for profile in ("fp32", "mixed", "fp64"):
        check(args.backend, args.mode, profile, args.pearson)
        print(f"{args.backend} {args.mode} {profile} PASS")


if __name__ == "__main__":
    main()
