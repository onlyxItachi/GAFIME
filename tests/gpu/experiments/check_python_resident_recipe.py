#!/usr/bin/env python3
"""Check recipe materialization on a real compiled GAFIME matrix."""

from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Callable

import gafime


def expect_error(
    call: Callable[[], object], fragment: str, error_type=ValueError
) -> None:
    try:
        call()
    except error_type as error:
        if fragment not in str(error):
            raise
    else:
        raise AssertionError(f"expected {error_type.__name__} mentioning {fragment!r}")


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
    centered = ((0, "identity", 0.0, True), (1, "identity", 0.0, True))
    means = (2.5, 1.75)
    divide = ((0, "identity", 0.0, False), (1, "identity", 0.0, False))
    identity = ("identity", 0.0)
    relu = ("relu", 0.0)
    none = (None, None)
    recipe = (centered, ("multiply",), relu)
    invalid = (divide, ("divide",), identity)
    handle = artifact.native_handle
    run = handle._apply_fitted_resident_recipe
    score = handle._score_fitted_resident_recipe_pearson
    output = None
    try:
        artifact.analyze()
        if mode == "standard-wheel" and backend != "cpu":
            expect_error(
                lambda: run(recipe, means), "supported backend", NotImplementedError
            )
            if pearson:
                expect_error(
                    lambda: score(recipe, means),
                    "supported backend",
                    NotImplementedError,
                )
            artifact.analyze()
            return
        if mode == "standard-payload" and backend != "cpu":
            expect_error(
                lambda: run(recipe, means),
                "gafime_gpu_query_recipe_apply_v1 is missing",
                NotImplementedError,
            )
            if pearson:
                expect_error(
                    lambda: score(recipe, means),
                    "gafime_gpu_query_recipe_pearson_v1 is missing",
                    NotImplementedError,
                )
            artifact.analyze()
            return
        expected = struct.pack(
            "<4d" if profile == "fp64" else "<4f", 1.125, 0.875, 0.125, 3.375
        )
        output = run(recipe, means)
        assert isinstance(output, bytes) and output == expected
        if pearson:
            if mode == "apply-only":
                expect_error(
                    lambda: score(recipe, means),
                    "gafime_gpu_query_recipe_pearson_v1 is missing",
                    NotImplementedError,
                )
            else:
                check_pearson(score(recipe, means), target, profile)
                expect_error(lambda: score(invalid, none), "row 1")
        expect_error(lambda: run(invalid, none), "row 1")
        expect_error(lambda: run((centered, (), relu), means), "invalid recipe arity")
        expect_error(
            lambda: run((centered, ("multiply",), ("unknown", 0.0)), means),
            "unknown recipe transform",
        )
        expect_error(
            lambda: run((centered, ("unknown",), relu), means),
            "unknown recipe combiner",
        )
        updated_target = list(reversed(target))
        artifact.update_target(updated_target)
        assert run(recipe, means) == expected
        if pearson and mode != "apply-only":
            check_pearson(score(recipe, means), updated_target, profile)
        artifact.analyze()
    finally:
        artifact.close()
    assert output == expected
    expect_error(lambda: run(recipe, means), "compiled artifact is closed")
    if pearson:
        expect_error(lambda: score(recipe, means), "compiled artifact is closed")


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
