#!/usr/bin/env python3
"""Check recipe materialization on a real compiled GAFIME matrix."""

from __future__ import annotations

import argparse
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


def check(backend: str, mode: str, profile: str) -> None:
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
    centered = ((0, 0, 0.0, 2.5), (1, 0, 0.0, 1.75))
    divide = ((0, 0, 0.0, None), (1, 0, 0.0, None))
    identity = (0, 0.0)
    relu = (11, 0.0)
    handle = artifact.native_handle
    output = None
    try:
        artifact.analyze()
        run = getattr(handle, "_apply_local_resident_recipe", None)
        if mode == "standard-wheel":
            if run is not None:
                raise AssertionError("standard wheel exposes a local experiment method")
            return
        if not callable(run):
            raise AssertionError("local native Python experiment method missing")
        if mode == "standard-payload":
            expect_value_error(
                lambda: run(centered, (0,), relu),
                "gafime_gpu_query_recipe_apply_v1 is missing",
            )
            artifact.analyze()
            return
        if backend == "cpu":
            expect_value_error(
                lambda: run(centered, (0,), relu), "backend is unavailable"
            )
            return
        expected = struct.pack(
            "<4d" if profile == "fp64" else "<4f", 1.125, 0.875, 0.125, 3.375
        )
        output = run(centered, (0,), relu)
        assert isinstance(output, bytes) and output == expected
        expect_value_error(lambda: run(divide, (3,), identity), "rejected row 1")
        expect_value_error(
            lambda: run(centered, (), relu), "invalid local recipe arity"
        )
        expect_value_error(
            lambda: run(centered, (0,), (99, 0.0)), "unknown local recipe transform"
        )
        expect_value_error(
            lambda: run(centered, (6,), relu), "unknown local recipe combiner"
        )
        artifact.update_target(list(reversed(target)))
        assert run(centered, (0,), relu) == expected
        artifact.analyze()
    finally:
        artifact.close()
    assert output == expected
    expect_value_error(lambda: run(centered, (0,), relu), "compiled artifact is closed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda", "rocm"))
    parser.add_argument(
        "mode", choices=("opt-in", "standard-wheel", "standard-payload")
    )
    args = parser.parse_args()
    for profile in ("fp32", "mixed", "fp64"):
        check(args.backend, args.mode, profile)
        print(f"{args.backend} {args.mode} {profile} PASS")


if __name__ == "__main__":
    main()
