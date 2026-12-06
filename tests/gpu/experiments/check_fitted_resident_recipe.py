#!/usr/bin/env python3
"""Verify fitted recipe export, reordered columns and real resident scoring."""

import argparse
import math
import struct

import gafime
from gafime.errors import V1UnsupportedError
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe, score_recipes


def check(
    backend: str,
    precision: str,
    standard_wheel: bool = False,
    missing_pipeline: bool = False,
) -> None:
    recipe = FeatureRecipe(
        (FeatureTerm("a", center=True), FeatureTerm("b", center=True)),
        ("multiply",),
        "relu",
    )
    (score,) = score_recipes(
        [[1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [4.0, 8.0]],
        [1.0, 3.0, 2.0, 4.0],
        ["a", "b"],
        [recipe],
        metrics=("pearson",),
        precision=precision,
    )
    assert score.fitted is not None
    fitted = FittedRecipe.from_json(score.fitted.to_json())
    assert fitted.means == (2.5, 6.5)
    new_rows = [[1.0, 1.0], [0.0, 2.0], [2.0, 3.0], [4.0, 4.0]]
    names = ["b", "a"]
    expected = fitted.apply(new_rows, names)
    assert expected == [8.25, 3.25, 0.0, 0.0]
    width = "d" if precision == "fp64" else "f"
    config = gafime.EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson",),
        permutation_tests=0,
    )
    compiled = gafime.compile(new_rows, expected, feature_names=names, config=config)
    try:
        if (standard_wheel and backend != "core") or missing_pipeline:
            assert compiled._source_feature_names == tuple(names)
            for operation in (fitted.apply_to_compiled, fitted.pearson_on_compiled):
                try:
                    operation(compiled)
                except V1UnsupportedError:
                    pass
                else:
                    raise AssertionError("unavailable GPU recipe route accepted")
            compiled.analyze()
            return
        # Display metadata is mutable. Resolution must use the original,
        # ordered feature names that accompanied this acquired matrix.
        compiled.feature_names[:] = ["a", "b"]
        output = fitted.apply_to_compiled(compiled)
        assert output == struct.pack(f"<4{width}", *expected)
        assert math.isclose(fitted.pearson_on_compiled(compiled), 1.0, abs_tol=1e-6)
        compiled.update_target([-value for value in expected])
        assert math.isclose(fitted.pearson_on_compiled(compiled), -1.0, abs_tol=1e-6)
        assert fitted.apply_to_compiled(compiled) == output
        compiled.update_target([math.nan, *expected[1:]])
        try:
            fitted.pearson_on_compiled(compiled)
        except ValueError:
            pass
        else:
            raise AssertionError("fitted Pearson accepted a nonfinite target")
        assert fitted.apply_to_compiled(compiled) == output
        compiled.update_target([-value for value in expected])
        assert math.isclose(fitted.pearson_on_compiled(compiled), -1.0, abs_tol=1e-6)
        mismatch = "fp32" if precision == "fp64" else "fp64"
        wrong_profile = FittedRecipe(recipe, fitted.means, precision=mismatch)
        try:
            wrong_profile.apply_to_compiled(compiled)
        except ValueError as error:
            assert "precision" in str(error)
        else:
            raise AssertionError("accepted mismatched fitted and resident profiles")
        invalid = FittedRecipe(
            FeatureRecipe((FeatureTerm("a", "log", center=True),)),
            (10.0,),
            precision=precision,
        )
        try:
            invalid.pearson_on_compiled(compiled)
        except ValueError as error:
            assert "row 0" in str(error)
        else:
            raise AssertionError("accepted invalid fitted logarithm")
        assert fitted.apply_to_compiled(compiled) == output
        assert math.isclose(fitted.pearson_on_compiled(compiled), -1.0, abs_tol=1e-6)
    finally:
        compiled.close()
    assert output == struct.pack(f"<4{width}", *expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("core", "cuda", "rocm", "metal"))
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--standard-wheel", action="store_true")
    controls.add_argument("--missing-pipeline", action="store_true")
    args = parser.parse_args()
    if args.missing_pipeline and args.backend != "metal":
        parser.error("--missing-pipeline requires an ordinary Metal shader library")
    profiles = ("fp32",) if args.backend == "metal" else ("fp32", "mixed", "fp64")
    for precision in profiles:
        check(args.backend, precision, args.standard_wheel, args.missing_pipeline)
        print(f"{args.backend} fitted resident {precision} PASS")


if __name__ == "__main__":
    main()
