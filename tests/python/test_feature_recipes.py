"""Independent numerical and lifecycle oracles for the native recipe route."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

pytest.importorskip("gafime.gafime_py")

from gafime import ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402
from gafime.recipes import (  # noqa: E402
    FeatureRecipe,
    FeatureTerm,
    FittedRecipe,
    RecipeAdmission,
    compile_discovery,
    compile_recipes,
    generate_recipes,
    materialize_recipes,
    score_recipes,
)


@pytest.mark.parametrize(
    ("operation", "x", "expected"),
    [
        ("identity", -3, -3),
        ("log", 2, math.log(2)),
        ("exp", 2, math.exp(2)),
        ("sqrt", 4, 2),
        ("tanh", 2, math.tanh(2)),
        ("sigmoid", -2, 1 / (1 + math.exp(2))),
        ("square", -3, 9),
        ("negate", -3, 3),
        ("abs", -3, 3),
        ("inverse", -4, -0.25),
        ("cube", -3, -27),
        ("relu", -3, 0),
        ("leaky_relu", -3, -0.3),
        ("gelu_tanh", 1, 0.5 * (1 + math.tanh(math.sqrt(2 / math.pi) * 1.044715))),
        ("silu", -2, -2 / (1 + math.exp(2))),
        ("softplus", 2, math.log(1 + math.exp(2))),
    ],
)
@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_every_transform_materializes(operation, x, expected, precision):
    term = FeatureTerm(
        "a", operation, parameter=0.1 if operation == "leaky_relu" else 0
    )
    fitted = FittedRecipe(FeatureRecipe((term,)), (None,), precision=precision)
    assert fitted.apply([[x]], ["a"]) == pytest.approx([expected])
    post = FeatureRecipe(
        (FeatureTerm("a"),), output=operation, output_parameter=term.parameter
    )
    fitted_post = FittedRecipe(post, (None,), precision=precision)
    assert fitted_post.apply([[x]], ["a"]) == pytest.approx([expected])


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        ("multiply", 12),
        ("add", 7),
        ("subtract", 1),
        ("divide", 4 / 3),
        ("maximum", 4),
        ("minimum", 3),
    ],
)
@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_every_combiner_respects_order(operator, expected, precision):
    recipe = FeatureRecipe((FeatureTerm("x"), FeatureTerm("y")), (operator,))
    fitted = FittedRecipe(recipe, (None, None), precision=precision)
    assert fitted.apply([[4, 3]], ["x", "y"]) == pytest.approx([expected])


def test_composition_score_fit_and_export_replay_on_reordered_new_columns():
    X = [[1, 4, 1], [2, 9, 4], [3, 16, 2], [4, 25, 10]]
    y = [1, 8, 4, -2]
    recipe = FeatureRecipe(
        (
            FeatureTerm("a", "log"),
            FeatureTerm("b", "sqrt"),
            FeatureTerm("c", center=True),
        ),
        ("multiply", "subtract"),
    )
    means = sum(row[2] for row in X) / len(X)
    expected = [math.log(a) * math.sqrt(b) - (c - means) for a, b, c in X]
    (result,) = score_recipes(
        X, y, ["a", "b", "c"], [recipe], metrics=("pearson", "r2")
    )
    assert result.invalid_row is None
    assert result.fitted.means == (None, None, means)
    corr = float(np.corrcoef(expected, y)[0, 1])
    assert dict(result.scores) == pytest.approx({"pearson": corr, "r2": corr**2})
    assert result.fitted.apply(X, ["a", "b", "c"]) == pytest.approx(expected)

    serialized = result.fitted.to_json()
    recovered = FittedRecipe.from_json(serialized)
    assert recovered == result.fitted
    assert recovered.to_json() == serialized
    assert recovered.apply(
        [[1000, 36, 5, 0], [0, 49, 6, 99]], ["unused", "b", "a", "c"]
    ) == pytest.approx([math.log(5) * 6 + means, math.log(6) * 7 - (99 - means)])


def test_candidate_domain_failure_continues_at_next_candidate():
    inverse = FeatureRecipe((FeatureTerm("x", "inverse"),))
    square = FeatureRecipe((FeatureTerm("x", "square"),))
    X = [[1], [0], [3]]
    invalid, valid = score_recipes(X, [1, 0, 9], ["x"], [inverse, square])
    assert invalid.recipe == inverse and invalid.invalid_row == 1
    assert invalid.fitted is None and invalid.scores == ()
    assert dict(valid.scores)["pearson"] == pytest.approx(1)
    with pytest.raises(ValueError, match="row 1"):
        FittedRecipe(inverse, (None,)).apply(X, ["x"])


@pytest.mark.parametrize(
    ("operation", "x"),
    [
        ("log", -1),
        ("log", 0),
        ("sqrt", -1),
        ("exp", 1000),
        ("cube", 1e200),
        ("identity", math.inf),
        ("identity", math.nan),
    ],
)
def test_invalid_or_nonfinite_arithmetic_rejected(operation, x):
    recipe = FeatureRecipe((FeatureTerm("x", operation),))
    with pytest.raises(ValueError, match="row 0"):
        FittedRecipe(recipe, (None,)).apply([[x]], ["x"])


def test_division_zero_intermediate_overflow_and_stable_extremes():
    divide = FeatureRecipe((FeatureTerm("x"), FeatureTerm("y")), ("divide",))
    with pytest.raises(ValueError, match="row 0"):
        FittedRecipe(divide, (None, None)).apply([[4, -0.0]], ["x", "y"])
    multiply = FeatureRecipe(
        (FeatureTerm("x"), FeatureTerm("x"), FeatureTerm("y")), ("multiply", "multiply")
    )
    with pytest.raises(ValueError, match="row 0"):
        FittedRecipe(multiply, (None, None, None)).apply([[1e200, 0]], ["x", "y"])
    for operation, expected in (("sigmoid", [0, 1]), ("softplus", [0, 1000])):
        unary = FeatureRecipe((FeatureTerm("x", operation),))
        assert FittedRecipe(unary, (None,)).apply([[-1000], [1000]], ["x"]) == expected


def test_generation_preflights_the_full_ordered_inventory():
    args = {"transforms": ("identity", "square"), "combiners": ("multiply", "subtract")}
    recipes = generate_recipes(["a", "b", "c"], **args)
    assert len(recipes) == 30
    assert len(set(recipes)) == 30
    assert recipes == generate_recipes(["a", "b", "c"], **args)
    assert recipes[0] == FeatureRecipe((FeatureTerm("a"),))
    assert recipes[6] == FeatureRecipe(
        (FeatureTerm("a"), FeatureTerm("b")), ("multiply",)
    )
    with pytest.raises(ValueError, match="max_candidates"):
        generate_recipes(["a", "b", "c"], max_candidates=29, **args)


def test_generation_composes_all_declared_positions_in_reproducible_order():
    options = {
        "interaction_arities": (3,),
        "transforms": ("log", "sqrt"),
        "combiners": ("multiply", "subtract"),
        "output_transforms": ("identity", "relu"),
        "include_unary": False,
    }
    names = ["a", "b", "c"]
    candidates = generate_recipes(names, max_candidates=64, **options)
    assert len(candidates) == len(set(candidates)) == 64
    assert candidates == generate_recipes(iter(names), **options)
    desired = FeatureRecipe(
        (FeatureTerm("a", "log"), FeatureTerm("b", "sqrt"), FeatureTerm("c", "sqrt")),
        ("multiply", "subtract"),
        "relu",
    )
    assert desired in candidates
    (result,) = score_recipes(
        [[1.0, 4.0, 4.0], [4.0, 9.0, 1.0], [9.0, 16.0, 1.0]],
        [0.0, 3.0, 9.0],
        names,
        [desired],
        metrics=("pearson",),
        precision="mixed",
    )
    assert result.fitted is not None
    assert FittedRecipe.from_json(result.fitted.to_json()).apply(
        [[4.0, 4.0, 1.0]], names
    ) == pytest.approx([math.log(4.0) * 2 - 1.0], rel=1e-6)
    with pytest.raises(ValueError, match="max_candidates"):
        generate_recipes(names, max_candidates=63, **options)


def test_generation_supports_arity_five_and_output_only_unary():
    names = ["a", "b", "c", "d", "e"]
    mixed_arities = generate_recipes(
        names, interaction_arities=(5, 4), include_unary=False, max_candidates=6
    )
    assert [len(candidate.terms) for candidate in mixed_arities] == [5] + [4] * 5
    assert [term.feature for term in mixed_arities[0].terms] == names
    (unary,) = generate_recipes(
        ["a"], interaction_arities=(), output_transforms=("leaky_relu",)
    )
    assert unary == FeatureRecipe((FeatureTerm("a"),), (), "leaky_relu", 0.01)


@pytest.mark.parametrize("arities", ((True,), (1,), (6,), (2, 2), range(1_000)))
def test_generation_rejects_invalid_or_unbounded_arities(arities):
    with pytest.raises(ValueError, match="arities"):
        generate_recipes(["a", "b", "c"], interaction_arities=arities)


def test_schema_shape_and_version_fail_closed():
    recipe = FeatureRecipe((FeatureTerm("source", center=True),))
    fitted = FittedRecipe(recipe, (0.12345678901234567,))
    data = json.loads(fitted.to_json())
    for case in (
        {"version": True},
        {"version": 2},
        {"precision": "mixed"},
        {"means": [math.nan]},
        {"extra": 0},
    ):
        with pytest.raises(ValueError):
            FittedRecipe.from_json(json.dumps(data | case))
    for field, bad in (
        ("terms", {"0": data["terms"][0]}),
        ("combiners", {}),
        ("means", {"0": data["means"][0]}),
    ):
        with pytest.raises(ValueError, match="JSON arrays"):
            FittedRecipe.from_json(json.dumps(data | {field: bad}))
    with pytest.raises(ValueError, match="duplicate"):
        FittedRecipe.from_json(
            fitted.to_json().replace('"version":1', '"version":1,"version":2')
        )
    with pytest.raises(ValueError, match="missing"):
        fitted.apply([[1]], ["different"])
    with pytest.raises(ValueError, match="unique"):
        fitted.apply([[1, 2]], ["source", "source"])
    with pytest.raises(ValueError, match="width"):
        fitted.apply([[1, 2]], ["source"])
    with pytest.raises(ValueError, match="target length"):
        score_recipes([[1], [2]], [1], ["source"], [recipe])
    with pytest.raises(ValueError, match="finite target"):
        score_recipes([[1], [2]], [1, math.nan], ["source"], [recipe])


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_native_metrics_match_the_same_signal_on_continuous_route(precision):
    X = np.arange(1, 65, dtype=np.float64).reshape(-1, 1)
    y = (X[:, 0] * 13 % 71) + X[:, 0] * 0.1
    recipe = FeatureRecipe((FeatureTerm("a", "log"),))
    metrics = ("pearson", "spearman", "r2", "mutual_info")
    (scored,) = score_recipes(
        X, y, ["a"], [recipe], metrics=metrics, precision=precision
    )
    signal = np.array(scored.fitted.apply(X, ["a"])).reshape(-1, 1)
    engine = GafimeEngine(
        EngineConfig(
            backend="core",
            precision=precision,
            metric_names=metrics,
            mi_bins=32,
            num_repeats=1,
            permutation_tests=0,
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=1),
        )
    )
    report = engine.analyze(signal, y, ["log_a"])
    assert dict(scored.scores) == report.interactions[0].metrics


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_fitting_precision_and_typed_round_trip(precision):
    recipe = FeatureRecipe((FeatureTerm("a", center=True),))
    X = [[2**24], [1], [-(2**24)]]
    (scored,) = score_recipes(X, [1, 2, 3], ["a"], [recipe], precision=precision)
    fitted = scored.fitted
    assert fitted.precision == precision
    center = {"fp32": 0.0, "mixed": float(np.float32(1 / 3)), "fp64": 1 / 3}[precision]
    assert fitted.means == (center,)
    restored = FittedRecipe.from_json(fitted.to_json())
    assert restored == fitted
    expected = (
        1 - center if precision == "fp64" else float(np.float32(1) - np.float32(center))
    )
    assert restored.apply([[1]], ["a"]) == [expected]


@pytest.mark.parametrize(
    ("precision", "bits"),
    (("fp32", 32), ("mixed", 32), ("fp64", 64)),
)
def test_fitted_integer_means_must_be_exact_before_float_conversion(precision, bits):
    recipe = FeatureRecipe((FeatureTerm("x", center=True),))
    mean = 2**53
    fitted = FittedRecipe(recipe, (mean,), precision=precision)
    saved = json.loads(fitted.to_json())
    assert saved["means"] == [mean]
    with pytest.raises(ValueError, match=f"exact binary{bits}"):
        FittedRecipe(recipe, (mean + 1,), precision=precision)
    saved["means"] = [mean + 1]
    with pytest.raises(ValueError, match=f"exact binary{bits}"):
        FittedRecipe.from_json(json.dumps(saved))


@pytest.mark.parametrize(
    ("precision", "difference"), (("fp32", 0.0), ("mixed", 0.0), ("fp64", 1.0))
)
def test_intermediate_precision_is_applied_before_the_next_combiner(
    precision, difference
):
    recipe = FeatureRecipe(
        (FeatureTerm("a"), FeatureTerm("b"), FeatureTerm("a")),
        ("add", "subtract"),
    )
    fitted = FittedRecipe(recipe, (None, None, None), precision=precision)
    assert fitted.apply([[2**24, 1]], ["a", "b"]) == [difference]


@pytest.mark.parametrize("precision", ("fp32", "mixed"))
def test_narrow_lane_has_its_own_domain_overflow_and_ingest_admission(precision):
    inverse = FeatureRecipe((FeatureTerm("a", "inverse"),))
    square = FeatureRecipe((FeatureTerm("b", "square"),))
    results = score_recipes(
        [[1, 1], [1e-50, 1e20], [2, 2]],
        [1, 4, 2],
        ["a", "b"],
        [inverse, square],
        precision=precision,
    )
    assert [result.invalid_row for result in results] == [1, 1]
    with pytest.raises(ValueError, match="fp32 range"):
        score_recipes([[1e200]], [1], ["a"], [inverse], precision=precision)
    with pytest.raises(ValueError, match="exact binary32"):
        FittedRecipe(
            FeatureRecipe((FeatureTerm("a", center=True),)),
            (1 / 3,),
            precision=precision,
        )


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_compiled_recipe_owns_input_and_reuses_means_after_target_update(precision):
    X = [[1, 2], [4, 1], [7, 3], [8, 5]]
    y = [1, 5, 7, -3]
    recipes = [
        FeatureRecipe((FeatureTerm("x", center=True),)),
        FeatureRecipe((FeatureTerm("y", "square"),)),
        FeatureRecipe((FeatureTerm("x", "log", center=True),)),
    ]
    names = ["x", "y"]
    expected = score_recipes(X, y, names, recipes, precision=precision)
    second_target = [-2, 1, 5, 9]
    expected_updated = score_recipes(
        X, second_target, names, recipes, precision=precision
    )
    with compile_recipes(
        iter(X), iter(y), names, recipes, precision=precision
    ) as compiled:
        X[0][0] = 1e300
        y[0] = math.nan
        assert compiled.analyze() == expected
        assert compiled.analyze() == expected
        with pytest.raises(ValueError, match="target length"):
            compiled.replace_target([1])
        with pytest.raises(ValueError, match="finite target"):
            compiled.replace_target([1, 2, math.nan, 4])
        assert compiled.analyze() == expected
        compiled.replace_target(iter(second_target))
        second_target[0] = math.nan
        assert compiled.analyze() == expected_updated
        assert [candidate.fitted for candidate in expected] == [
            candidate.fitted for candidate in expected_updated
        ]
    assert compiled.closed
    compiled.close()
    with pytest.raises(RuntimeError, match="closed"):
        compiled.analyze()


def test_target_conversion_keeps_old_state_until_commit_and_cannot_reopen():
    recipe = FeatureRecipe((FeatureTerm("x"),))
    with compile_recipes([[1], [3], [6]], [1, 4, 2], ["x"], [recipe]) as compiled:
        old_scores = compiled.analyze()

        def replacement():
            yield -1
            assert compiled.analyze() == old_scores
            yield -2
            yield -6

        compiled.replace_target(replacement())
        assert compiled.analyze() != old_scores

        def closes_during_conversion():
            yield 2
            compiled.close()
            yield 4
            yield 6

        with pytest.raises(RuntimeError, match="closed"):
            compiled.replace_target(closes_during_conversion())
        assert compiled.closed


def test_independent_compiled_recipes_can_analyze_on_distinct_threads():
    recipe = FeatureRecipe((FeatureTerm("x", "tanh"),))
    with (
        compile_recipes([[1], [2], [3], [5]], [1, 4, 2, 9], ["x"], [recipe]) as left,
        compile_recipes([[2], [5], [1], [9]], [1, 3, 2, -4], ["x"], [recipe]) as right,
        ThreadPoolExecutor(max_workers=2) as threads,
    ):
        first = threads.submit(left.analyze)
        second = threads.submit(right.analyze)
        assert first.result(timeout=10) == left.analyze()
        assert second.result(timeout=10) == right.analyze()


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_resident_identity_column_preserves_native_scores_and_rejection(precision):
    recipes = (
        FeatureRecipe((FeatureTerm("finite"),)),
        FeatureRecipe((FeatureTerm("finite", "negate"),), output="negate"),
        FeatureRecipe((FeatureTerm("nonfinite"),)),
    )
    X = [[-0.0, -2], [6, 5], [9.125, math.inf], [3, math.nan]]
    y = [2, 4, -1, 11]
    names = ["finite", "nonfinite"]
    metrics = ("pearson", "r2", "spearman", "mutual_info")
    with compile_recipes(
        X, y, names, recipes, precision=precision, metrics=metrics
    ) as compiled:
        direct, transformed, invalid = compiled.analyze()
        assert direct.scores == transformed.scores
        assert direct.fitted.apply(X, names) == transformed.fitted.apply(X, names)
        assert invalid.invalid_row == 2
        assert invalid.fitted is None


def test_shared_admission_uses_declared_candidate_rows():
    budget = RecipeAdmission(max_candidate_rows=4)
    recipe = FeatureRecipe((FeatureTerm("x"),))
    y = [1, 4, 2, 9]
    X = [[1], [2], [3], [5]]
    with compile_recipes(X, y, ["x"], [recipe], admission=budget) as compiled:
        assert compiled.analyze() == score_recipes(X, y, ["x"], [recipe])
        assert budget.max_candidate_rows == 4
        assert budget.active_candidate_rows == 0
        other = FeatureRecipe((FeatureTerm("x", "square"),))
        with pytest.raises(ValueError, match="exceeds its shared admission budget"):
            compile_recipes(X, y, ["x"], [recipe, other], admission=budget)
        assert compiled.analyze() == score_recipes(X, y, ["x"], [recipe])
    with pytest.raises(ValueError, match="positive integer"):
        RecipeAdmission(0)


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
@pytest.mark.parametrize("acquisition", ("nested", "arrow"))
def test_fitted_recipe_replays_on_existing_core_owner(precision, acquisition):
    from gafime import gafime_py, v1_adapter

    rows = [[5.75, 2.0, 3.0], [7.0, 3.5, 2.0], [4.25, 5.0, -0.0], [1.0, 9.25, 0.0]]
    names = ["b", "a", "c"]
    target = [3.25, -2.5, 5.125, 8]
    config = EngineConfig(
        backend="core", precision=precision, metric_names=("pearson",), random_seed=33
    )
    if acquisition == "arrow":
        import polars as pl

        payload = v1_adapter._config_payload(config)
        acquired = gafime_py._acquire_arrow_input(
            payload,
            pl.DataFrame(rows, schema=names, orient="row"),
            pl.DataFrame({"y": target}),
        )
        handle = gafime_py._compile_acquired_continuous(payload, acquired)
        artifact = v1_adapter.NativeCompiledGafime(
            config, names.copy(), handle, "gafime-py"
        )
    else:
        artifact = GafimeEngine(config).compile(rows, target, names)

    try:
        if acquisition == "arrow":
            with pytest.raises(ValueError, match="consum"):
                gafime_py._compile_acquired_continuous(payload, acquired)
        recipe = FeatureRecipe(
            (FeatureTerm("a", "log", center=True), FeatureTerm("b", "sqrt")),
            ("multiply",),
            output="tanh",
        )
        fitted = FittedRecipe.from_json(
            FittedRecipe(recipe, (1.0, None), precision=precision).to_json()
        )
        expected = fitted.apply(rows, names)
        lane = "d" if precision == "fp64" else "f"
        expected_bytes = struct.pack(f"<{len(rows)}{lane}", *expected)
        identity = FeatureRecipe((FeatureTerm("signal"),))

        def reference(current_target):
            (result,) = score_recipes(
                [[value] for value in expected],
                current_target,
                ["signal"],
                (identity,),
                precision=precision,
                metrics=("pearson",),
            )
            return struct.pack("<d", dict(result.scores)["pearson"])

        artifact.feature_names[:] = ["wrong", "names", "ignored"]
        output = fitted.apply_to_compiled(artifact)
        assert output == expected_bytes
        original = struct.pack("<d", fitted.pearson_on_compiled(artifact))
        assert original == reference(target)
        replacement = [-value for value in target]
        artifact.update_target(replacement)
        updated = struct.pack("<d", fitted.pearson_on_compiled(artifact))
        assert updated == reference(replacement)
        assert updated != original

        identity_c = FeatureRecipe((FeatureTerm("c"),))
        fitted_c = FittedRecipe(identity_c, (None,), precision=precision)
        saved_bytes = fitted_c.apply_to_compiled(artifact)
        assert saved_bytes == struct.pack(
            f"<{len(rows)}{lane}", *(row[2] for row in rows)
        )
        (expected_c,) = score_recipes(
            rows,
            replacement,
            names,
            (identity_c,),
            metrics=("pearson",),
            precision=precision,
        )
        assert struct.pack("<d", fitted_c.pearson_on_compiled(artifact)) == struct.pack(
            "<d", dict(expected_c.scores)["pearson"]
        )

        invalid = FittedRecipe(
            FeatureRecipe((FeatureTerm("c", "inverse"),)), (None,), precision=precision
        )
        for operation in (invalid.apply_to_compiled, invalid.pearson_on_compiled):
            with pytest.raises(ValueError, match="overflow error at row 2$"):
                operation(artifact)

        mismatched = FittedRecipe(
            recipe, (1.0, None), precision="fp32" if precision == "fp64" else "fp64"
        )
        with pytest.raises(ValueError, match="precision must match"):
            mismatched.apply_to_compiled(artifact)
        assert fitted.apply_to_compiled(artifact) == output
        assert struct.pack("<d", fitted.pearson_on_compiled(artifact)) == updated

        def check_thread_affinity():
            # Keep the rejected call's traceback out of the Future. Otherwise a
            # cycle can release the thread-bound owner during GC on a worker.
            with pytest.raises(RuntimeError, match="thread-affine"):
                fitted.apply_to_compiled(artifact)

        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(check_thread_affinity).result(timeout=10)
    finally:
        artifact.close()

    assert output == expected_bytes
    assert saved_bytes == struct.pack(f"<{len(rows)}{lane}", *(row[2] for row in rows))
    with pytest.raises(RuntimeError, match="closed"):
        fitted.apply_to_compiled(artifact)


def test_fitted_resident_core_rejects_nonfinite_target_and_generated_state():
    config = EngineConfig(backend="core", precision="fp32", metric_names=("pearson",))
    rows = [[1], [2], [4], [8], [16]]
    target = [2, 3, 7, 10, 15]
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("a"),)), (None,), precision="fp32")
    artifact = GafimeEngine(config).compile(rows, target, ["a"])
    try:
        with pytest.raises(ValueError, match="invalid fitted recipe means"):
            artifact.native_handle._apply_fitted_resident_recipe(
                (((0, "identity", 0.0, True),), (), ("identity", 0.0)), (0.1,)
            )
        with pytest.raises(TypeError):
            artifact.native_handle._apply_fitted_resident_recipe(
                (((0, "identity", 0.0, True),), (), ("identity", 0.0)), (1,)
            )
        artifact.update_target([*target[:-1], math.nan])
        with pytest.raises(ValueError, match="requires a finite target"):
            fitted.pearson_on_compiled(artifact)
        assert fitted.apply_to_compiled(artifact) == struct.pack(
            "<5f", *(r[0] for r in rows)
        )
        artifact.update_target(target)
        assert fitted.pearson_on_compiled(artifact) > 0.0
    finally:
        artifact.close()

    nonfinite = GafimeEngine(config).compile(
        [[1], [2], [math.inf], [math.nan], [16]], target, ["a"]
    )
    try:
        for operation in (fitted.apply_to_compiled, fitted.pearson_on_compiled):
            with pytest.raises(ValueError, match="overflow error at row 2$"):
                operation(nonfinite)
    finally:
        nonfinite.close()

    generated_config = EngineConfig(
        backend="core",
        precision="fp32",
        metric_names=("pearson",),
        enable_time_series_functions=True,
        time_series_lags=(1,),
        time_series_windows=(),
    )
    generated = GafimeEngine(generated_config).compile(rows, target, ["a"])
    try:
        for operation in (fitted.apply_to_compiled, fitted.pearson_on_compiled):
            with pytest.raises(ValueError, match="require a continuous artifact"):
                operation(generated)
        generated.update_target(target[::-1])
        with pytest.raises(ValueError, match="require a continuous artifact"):
            fitted.apply_to_compiled(generated)
    finally:
        generated.close()


def test_fitted_replay_rejects_decision_path_artifacts_with_no_base_candidates():
    config = EngineConfig(
        backend="core",
        precision="fp64",
        enable_decision_path_functions=True,
        budget=ComputeBudget(max_feature_candidate=0),
    )
    artifact = GafimeEngine(config).compile([[1], [2], [4]], [2, 5, 1], ["a"])
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("a"),)), (None,))
    descriptor = (((0, "identity", 0.0, False),), (), ("identity", 0.0))
    try:
        for operation in (fitted.apply_to_compiled, fitted.pearson_on_compiled):
            with pytest.raises(ValueError, match="require a continuous artifact"):
                operation(artifact)
        with pytest.raises(ValueError, match="require a continuous artifact"):
            artifact.native_handle._apply_fitted_resident_recipe(descriptor, (None,))
    finally:
        artifact.close()


def test_fitted_replay_requires_names_for_the_full_resident_width():
    from gafime.v1_adapter import NativeCompiledGafime

    config = EngineConfig(backend="core", precision="fp64")
    artifact = GafimeEngine(config).compile(
        [[1, 2], [3, 4], [5, 6]], [3, 2, 1], ["a", "b"]
    )
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("a"),)), (None,))
    try:
        incomplete = NativeCompiledGafime(
            config, ["a"], artifact.native_handle, "gafime-py"
        )
        with pytest.raises(ValueError, match="resident matrix width"):
            fitted.apply_to_compiled(incomplete)
        assert fitted.apply_to_compiled(artifact) == struct.pack("<3d", 1, 3, 5)
    finally:
        artifact.close()


@pytest.mark.parametrize(
    "evaluate", [score_recipes, compile_recipes, compile_discovery]
)
def test_scoring_preserves_target_iterator_failure_at_exact_length(evaluate):
    recipe = FeatureRecipe((FeatureTerm("x"),))

    def target():
        yield from [1, 4, 2]
        raise OSError("target sequence read failed")

    with pytest.raises(OSError, match="target sequence read failed"):
        evaluate([[1], [3], [5]], target(), ["x"], [recipe])


@pytest.mark.parametrize(
    "evaluate", [score_recipes, compile_recipes, compile_discovery]
)
def test_recipe_scoring_checks_row_budget_before_overage_or_target(evaluate):
    recipes = [
        FeatureRecipe((FeatureTerm("x", "leaky_relu", parameter=i / 1024),))
        for i in range(1024)
    ]
    max_rows = 10_000_000 // len(recipes)

    def rows():
        for _ in range(max_rows):
            yield [1.0]
        # The outer iterator must see an excess row to distinguish an exact fit.
        yield object()
        pytest.fail("input continued after row budget")

    class UnreadableTarget:
        def __iter__(self):
            pytest.fail("target read before input row budget was satisfied")

    with pytest.raises(ValueError, match="recipe scoring budget exceeded"):
        evaluate(rows(), UnreadableTarget(), ["x"], recipes)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_batch_polars_retains_width_order_and_owned_values(precision):
    import polars as pl

    recipe = FeatureRecipe(
        (FeatureTerm("a", "log", center=True), FeatureTerm("b", "sqrt")),
        ("divide",),
        output="leaky_relu",
        output_parameter=0.25,
    )
    first = FittedRecipe.from_json(
        FittedRecipe(recipe, (1.0, None), precision=precision).to_json()
    )
    second = FittedRecipe(
        FeatureRecipe((FeatureTerm("b", "square"),)), (None,), precision=precision
    )
    source = np.array([[1.5, 4.0], [2.0, 9.0], [5.0, 16.0]])[:, ::-1]
    names = ["b", "a"]
    expected = [first.apply(source, names), second.apply(source, names)]
    result = materialize_recipes(
        source, names, [("composed", first), ("cuadrado²", second)]
    )
    source[:] = -1
    del source, first, second
    frame = pl.Series(result).struct.unnest()
    del result
    dtype = pl.Float64 if precision == "fp64" else pl.Float32
    assert frame.columns == ["composed", "cuadrado²"]
    assert frame.dtypes == [dtype, dtype]
    assert frame["composed"].to_list() == expected[0]
    assert frame["cuadrado²"].to_list() == expected[1]


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_batch_exports_shared_owned_buffers_to_pyarrow(precision):
    pa = pytest.importorskip("pyarrow")

    class SinglePass:
        consumed = False

        def __iter__(self):
            assert not self.consumed
            self.consumed = True
            return iter([[1.0, -0.0], [1.0 + 2**-40, 0.0]])

    first = FittedRecipe(
        FeatureRecipe((FeatureTerm("x"),)), (None,), precision=precision
    )
    second = FittedRecipe(
        FeatureRecipe((FeatureTerm("y"),)), (None,), precision=precision
    )
    result = materialize_recipes(
        SinglePass(), ["x", "y"], [("visible", first), ("signed", second)]
    )
    array = pa.array(result)
    repeated = pa.array(result)
    batch = pa.RecordBatch.from_struct_array(array)
    del array, result
    dtype = pa.float64() if precision == "fp64" else pa.float32()
    assert batch.schema == pa.schema(
        [
            pa.field("visible", dtype, nullable=False),
            pa.field("signed", dtype, nullable=False),
        ]
    )
    for index in range(2):
        assert (
            batch.column(index).buffers()[1].address
            == repeated.field(index).buffers()[1].address
        )
    assert batch.column(0).to_pylist() == [
        1.0,
        1.0 + (2**-40 if precision == "fp64" else 0),
    ]
    assert [math.copysign(1.0, value) for value in batch.column(1).to_pylist()] == [
        -1.0,
        1.0,
    ]


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_batch_reads_polars_arrow_without_python_rows(precision):
    import polars as pl

    centered = FittedRecipe(
        FeatureRecipe((FeatureTerm("a", center=True), FeatureTerm("b")), ("add",)),
        (1.0, None),
        precision=precision,
    )
    square_root = FittedRecipe(
        FeatureRecipe((FeatureTerm("b", "sqrt"),)), (None,), precision=precision
    )
    names = ["b", "a"]
    source = pl.concat(
        [
            pl.DataFrame({"b": [4, 9], "a": [1.5, 2.0]}),
            pl.DataFrame({"b": [16], "a": [5.0]}),
        ],
        rechunk=False,
    )

    class Provider:
        def __init__(self, frame):
            self.frame = frame
            self.calls = 0

        def __iter__(self):
            pytest.fail("explicit Arrow input tried to read Python rows")

        def __arrow_c_stream__(self, requested_schema):
            assert requested_schema is None
            self.calls += 1
            return self.frame.__arrow_c_stream__(requested_schema)

    provider = Provider(source)
    entries = [("centered", centered), ("root", square_root)]
    output = materialize_recipes(provider, iter(names), entries, input_format="arrow")
    assert provider.calls == 1
    source.replace_column(0, pl.Series("b", [-1, -1, -1]))
    del provider, source
    frame = pl.Series(output).struct.unnest()
    del output
    dtype = np.float64 if precision == "fp64" else np.float32
    assert frame.columns == ["centered", "root"]
    assert frame.dtypes == [pl.Float64 if precision == "fp64" else pl.Float32] * 2
    for name, exact in [("centered", [4.5, 10.0, 20.0]), ("root", [2.0, 3.0, 4.0])]:
        assert (
            frame[name].to_numpy().tobytes() == np.asarray(exact, dtype=dtype).tobytes()
        )


def test_recipe_batch_keeps_row_dispatch_explicit():
    import polars as pl

    class Source:
        def __iter__(self):
            return iter([[4.0]])

        def __arrow_c_stream__(self, _requested_schema):
            pytest.fail("default row input tried to request an Arrow stream")

    recipe = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,))
    assert pl.Series(
        materialize_recipes(Source(), ["x"], [("value", recipe)])
    ).struct.field("value").to_list() == [4.0]
    with pytest.raises(ValueError, match="input_format"):
        materialize_recipes(Source(), ["x"], [("value", recipe)], input_format="auto")


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_batch_arrow_records_preserve_offsets_and_invalid_row(precision):
    pa = pytest.importorskip("pyarrow")
    fitted = FittedRecipe(
        FeatureRecipe((FeatureTerm("x", "sqrt"),)), (None,), precision=precision
    )
    parent = pa.record_batch([pa.array([-1.0, 4.0, 9.0, 16.0, -1.0])], names=["x"])

    def materialize(batches):
        reader = pa.RecordBatchReader.from_batches(parent.schema, batches)
        return materialize_recipes(
            reader, ["x"], [("root", fitted)], input_format="arrow"
        )

    batches = [parent.slice(1, 1), parent.slice(4, 0), parent.slice(2, 2)]
    exported = pa.array(materialize(batches)).field("root")
    expected = np.asarray(
        [2.0, 3.0, 4.0], dtype=np.float64 if precision == "fp64" else np.float32
    )
    assert exported.to_numpy().dtype == expected.dtype
    assert exported.to_numpy().tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match='"root" domain or overflow error at row 2'):
        materialize([*batches[:-1], parent.slice(3, 2), parent.slice(0, 1)])
    with pytest.raises(ValueError, match="at least one sample"):
        materialize([parent.slice(4, 0)])


@pytest.mark.parametrize(
    ("names", "fields"),
    [(["x"], ["other"]), (["x"], ["x", "extra"]), (["x", "y"], ["y", "x"])],
)
def test_recipe_batch_arrow_checks_declared_schema_before_reading_records(
    names, fields
):
    pa = pytest.importorskip("pyarrow")
    recipe = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,))

    def unreadable():
        pytest.fail("mismatched Arrow schema reached record acquisition")
        yield  # pragma: no cover

    schema = pa.schema([(name, pa.float64()) for name in fields])
    reader = pa.RecordBatchReader.from_batches(schema, unreadable())
    with pytest.raises(ValueError, match="must match feature names in order"):
        materialize_recipes(reader, names, [("value", recipe)], input_format="arrow")


@pytest.mark.parametrize(
    ("storage", "values", "exception", "match"),
    [
        ("float64", [1.0, None], ValueError, "null feature"),
        ("float64", [1.0, 1e200], ValueError, "outside fp32 range"),
        ("string", ["1", "2"], NotImplementedError, "does not support"),
    ],
)
def test_recipe_batch_arrow_retains_typed_acquisition_validation(
    storage, values, exception, match
):
    pa = pytest.importorskip("pyarrow")
    frame = pa.table({"x": pa.array(values, type=getattr(pa, storage)())})
    recipe = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,), precision="fp32")
    with pytest.raises(exception, match=match):
        materialize_recipes(frame, ["x"], [("value", recipe)], input_format="arrow")


@pytest.mark.parametrize(
    ("width", "count", "budget"),
    [
        (1, 1024, "recipe materialization budget"),
        (1001, 1, "recipe input value budget"),
    ],
)
def test_recipe_batch_arrow_admits_cumulative_size_before_over_limit_copy(
    width, count, budget
):
    pa = pytest.importorskip("pyarrow")
    names = [f"x{i}" for i in range(width)]
    recipe = FittedRecipe(
        FeatureRecipe((FeatureTerm("x0"),)), (None,), precision="fp32"
    )
    cap = 10_000_000 // max(width, count)
    read = []

    def records():
        try:
            valid = pa.array([1.0])
            read.append("valid")
            yield pa.record_batch([valid] * width, names=names)
            rejected = pa.array([1e200] * cap)
            read.append("over limit")
            yield pa.record_batch([rejected] * width, names=names)
            pytest.fail("Arrow acquisition continued after exceeding its budget")
        finally:
            read.append("closed")

    schema = pa.schema([(name, pa.float64()) for name in names])

    class Provider:
        def __arrow_c_stream__(self, requested_schema):
            reader = pa.RecordBatchReader.from_batches(schema, records())
            return reader.__arrow_c_stream__(requested_schema)

    with pytest.raises(ValueError, match=budget):
        materialize_recipes(
            Provider(),
            names,
            ((str(i), recipe) for i in range(count)),
            input_format="arrow",
        )
    assert read == ["valid", "over limit", "closed"]


def test_recipe_batch_reports_earliest_invalid_row_and_output_ties():
    late = FittedRecipe(FeatureRecipe((FeatureTerm("a", "log"),)), (None,))
    early = FittedRecipe(FeatureRecipe((FeatureTerm("b", "inverse"),)), (None,))
    tied = FittedRecipe(FeatureRecipe((FeatureTerm("b", "log"),)), (None,))
    names = ["a", "b"]
    source = [[4.0, 4.0], [4.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match='"early" domain or overflow error at row 1'):
        materialize_recipes(
            source, names, [("late", late), ("early", early), ("tied", tied)]
        )
    with pytest.raises(ValueError, match='"tied" domain or overflow error at row 1'):
        materialize_recipes(source, names, [("tied", tied), ("early", early)])

    square = FittedRecipe(FeatureRecipe((FeatureTerm("a", "square"),)), (None,))
    with pytest.raises(ValueError, match='"square" domain or overflow error at row 1'):
        materialize_recipes([[1.0], [1e200]], ["a"], [("square", square)])


def test_recipe_batch_rejects_invalid_definitions_before_reading_input():
    class Unreadable:
        def __iter__(self):
            pytest.fail("invalid request reached input acquisition")

        def __arrow_c_stream__(self, _requested_schema):
            pytest.fail("invalid request reached Arrow acquisition")

    recipe = FeatureRecipe((FeatureTerm("x"),))
    a = FittedRecipe(recipe, (None,), precision="fp32")
    b = FittedRecipe(recipe, (None,), precision="mixed")
    for entries, message in [
        ([], "at least one"),
        ([("a", a), ("b", b)], "same precision"),
        ([("a", a), ("a", a)], "duplicate Arrow"),
        ([("", a)], "invalid Arrow"),
        ([("a\0b", a)], "invalid Arrow"),
        ([("a" * 257, a)], "invalid Arrow"),
        ([("a", recipe)], "FittedRecipe"),
        ([(str(i), a) for i in range(1025)], "exceeds its limit of 1024"),
    ]:
        with pytest.raises(ValueError, match=message):
            materialize_recipes(Unreadable(), ["x"], entries)
    with pytest.raises(ValueError, match="recipe feature 'x' is missing"):
        materialize_recipes(Unreadable(), ["wrong"], [("a", a)])
    with pytest.raises(ValueError, match="same precision"):
        materialize_recipes(
            Unreadable(), ["x"], [("a", a), ("b", b)], input_format="arrow"
        )


def test_recipe_batch_rejects_row_budget_before_converting_over_limit_row():
    rows_read = 0
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,))

    def input_rows():
        nonlocal rows_read
        for _ in range(10_000_000 // 1024):
            rows_read += 1
            yield [1.0]
        yield object()
        pytest.fail("input continued after row budget")

    with pytest.raises(ValueError, match="recipe materialization budget exceeded"):
        materialize_recipes(
            input_rows(), ["x"], ((str(i), fitted) for i in range(1024))
        )
    assert rows_read == 10_000_000 // 1024


def test_recipe_row_budget_preserves_iterator_failure_at_exact_boundary():
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,))

    def rows():
        for _ in range(10_000_000 // 1024):
            yield [1.0]
        raise RuntimeError("source stopped unexpectedly")

    with pytest.raises(RuntimeError, match="source stopped unexpectedly"):
        materialize_recipes(rows(), ["x"], ((str(i), fitted) for i in range(1024)))


@pytest.mark.parametrize("precision", ("fp32", "mixed", "fp64"))
def test_live_recipe_scores_preserve_positions_and_fitted_state(precision):
    x = [[1, 2], [2, 5], [4, -1], [7, 3], [9, 4]]
    y = [3, 4, 7, 9, 0]
    family = (
        FeatureRecipe((FeatureTerm("a"),)),
        FeatureRecipe((FeatureTerm("b", "sqrt"),)),
        FeatureRecipe((FeatureTerm("a", center=True), FeatureTerm("b")), ("add",)),
    )
    budget = RecipeAdmission(len(x) * len(family))
    with compile_recipes(
        x,
        y,
        ["a", "b"],
        family,
        admission=budget,
        precision=precision,
        metrics=("pearson", "r2", "spearman", "mutual_info"),
    ) as compiled:
        expected = compiled.analyze()
        for size in (1, 2, 3, 1024):
            chunks = tuple(compiled.batches(size))
            assert all(1 <= len(chunk) <= size for chunk in chunks)
            assert tuple(score for chunk in chunks for score in chunk) == expected
        with pytest.raises(ValueError, match="batch position"):
            compiled._native.batch(compiled._native.generation(), len(family), 1)
        for invalid in (False, 0, -1, 1025, 2.0, None):
            with pytest.raises(ValueError, match="limit"):
                compiled.batches(invalid)
        stream = compiled.batches(2)
        retained = next(stream)
        assert retained[1].invalid_row == 2
        assert budget.active_candidate_rows == 0
        # A paused consumer keeps neither the lock nor any admission permit.
        assert compiled.analyze() == expected
        stream.close()
        assert list(stream) == []
        assert compiled.analyze() == expected
    assert retained == expected[:2]
    assert retained[0].fitted.apply([[12, 4]], ["a", "b"]) == [12.0]


def test_pull_generation_and_cross_thread_target_replacement():
    family = generate_recipes(["a"], transforms=("identity", "square", "abs"))
    y = [1, 4, 2, 9]
    with compile_recipes([[1], [2], [3], [5]], y, ["a"], family) as compiled:
        expected = compiled.analyze()
        untouched = compiled.batches(1)
        stream = compiled.batches(1)
        assert next(stream) == expected[:1]
        with pytest.raises(ValueError, match="finite target"):
            compiled.replace_target([1, 2, 3, math.inf])
        assert next(stream) == expected[1:2]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(compiled.replace_target, y[::-1]).result(timeout=10)
            pool.submit(compiled.replace_target, y).result(timeout=10)
        for stale in (stream, untouched):
            with pytest.raises(RuntimeError, match="target changed"):
                next(stale)
            assert list(stale) == []
        assert next(compiled.batches(3)) == expected
        pending = compiled.batches(1)
        assert next(pending) == expected[:1]
    with pytest.raises(RuntimeError, match="closed"):
        next(pending)
    with pytest.raises(RuntimeError, match="closed"):
        compiled.batches()


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_array_snapshots_preserve_row_semantics_and_lifetimes(precision):
    dtype = np.float64 if precision == "fp64" else np.float32
    X = np.asarray([[1, -0.0], [4, 1], [7, 3], [8, 5], [16, 6]], dtype=dtype)
    y = np.asarray([1, 5, 7, -3, 2], dtype=dtype)
    names = ["a", "b"]
    recipes = [
        FeatureRecipe((FeatureTerm("a", center=True),)),
        FeatureRecipe((FeatureTerm("b"),)),
        FeatureRecipe((FeatureTerm("b", "inverse"),)),
    ]
    metrics = ("pearson", "mutual_info", "spearman")
    kwargs = dict(metrics=metrics, precision=precision)
    expected = score_recipes(X.tolist(), y.tolist(), names, recipes, **kwargs)
    assert score_recipes(X, y, names, recipes, **kwargs) == expected
    # Preserve every signed zero and fitted mean through standalone application.
    identity = FittedRecipe(recipes[1], (None,), precision=precision)
    assert (
        np.array(identity.apply(X, names), dtype=dtype).tobytes() == X[:, 1].tobytes()
    )
    update = y[::-1].copy()
    changed = score_recipes(X.tolist(), update.tolist(), names, recipes, **kwargs)
    with compile_recipes(X, y, names, recipes, **kwargs) as compiled:
        X.fill(np.nan)
        y.fill(np.nan)
        assert compiled.analyze() == expected
        with pytest.raises(ValueError, match="finite target"):
            compiled.replace_target(y)
        assert compiled.analyze() == expected
        update.flags.writeable = False
        compiled.replace_target(update)
        update.flags.writeable = True
        update.fill(np.inf)
        assert compiled.analyze() == changed


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_array_layout_and_custom_iteration_compatibility(precision):
    dtype = np.dtype("f8" if precision == "fp64" else "f4")
    x = np.arange(16, dtype=dtype).reshape(8, 2)
    y = np.arange(8, dtype=dtype)
    names = ["a", "b"]
    family = [FeatureRecipe((FeatureTerm("a", center=True),))]
    raw = bytearray(x.nbytes + 1)
    unaligned = np.frombuffer(raw, offset=1, dtype=dtype).reshape(x.shape)
    unaligned[:] = x
    opposite = dtype.newbyteorder("S")
    x.flags.writeable = False
    for src, target in [
        (x, y),
        (unaligned, y),
        (x[::-1], y[::-1]),
        (x.astype(opposite), y.astype(opposite)),
        (np.asfortranarray(x), y),
        (x.astype(np.int32), y.astype(np.int32)),
    ]:
        assert score_recipes(
            src, target, names, family, precision=precision
        ) == score_recipes(
            src.tolist(), target.tolist(), names, family, precision=precision
        )

    class IteratorWins(np.ndarray):
        def __iter__(self):
            yield self[0]
            raise LookupError("the caller owns iteration")

    for src, target in [(x.view(IteratorWins), y), (x, y.view(IteratorWins))]:
        with pytest.raises(LookupError, match="caller owns"):
            score_recipes(src, target, names, family, precision=precision)


def test_dense_recipe_limits_precede_target_read_and_conversion_overflow():
    class Unreadable:
        def __iter__(self):
            pytest.fail("target read before admission")

    family = [FeatureRecipe((FeatureTerm("x"),))]
    config = EngineConfig(
        backend="core", precision="mixed", budget=ComputeBudget(max_comb_size=1)
    )
    X = np.arange(9, dtype=np.float32).reshape(9, 1)
    with pytest.raises(ValueError, match="projection_bytes budget exceeded"):
        compile_discovery(
            X, Unreadable(), ["x"], family, config=config, projection_bytes=32
        )
    # The wider source must retain the checked conversion route.
    wide = X.astype(np.float64)
    wide[0, 0] = np.nextafter(float(np.finfo(np.float32).max), np.inf)
    with pytest.raises(ValueError, match="outside fp32 range"):
        score_recipes(wide, Unreadable(), ["x"], family, precision="mixed")


@pytest.mark.parametrize(
    ("precision", "source"),
    [("mixed", "f8"), ("fp32", "f8"), ("fp64", "f4"), ("fp32", "f4"), ("fp64", "f8")],
)
def test_recipe_array_chunk_edges_and_export_lifetimes(precision, source):
    import gc
    import weakref

    # Cross a chunk boundary inside a row, then again in the target.
    X = (np.arange(8195 * 3, dtype=source) % 97).reshape(-1, 3).copy()
    X[0, 0] = -0.0
    X[2730, 2] = 1 + 2**-24
    y = np.arange(8195, dtype=source) % 19
    names = ["a", "b", "c"]
    family = [FeatureRecipe((FeatureTerm(name),)) for name in names]
    expected = score_recipes(X.tolist(), y.tolist(), names, family, precision=precision)
    for index, recipe in enumerate(family):
        out = FittedRecipe(recipe, (None,), precision=precision).apply(X, names)
        dtype = "f8" if precision == "fp64" else "f4"
        assert (
            np.asarray(out, dtype=dtype).tobytes()
            == X[:, index].astype(dtype).tobytes()
        )

    with compile_recipes(X, y, names, family, precision=precision) as resident:
        old = [weakref.ref(a) for a in (X, y)]
        del X, y
        gc.collect()
        assert all(ref() is None for ref in old)
        assert resident.analyze() == expected
        replacement = np.ones(8195, dtype=source)
        replacement[8192] = np.nan
        ref = weakref.ref(replacement)
        with pytest.raises(ValueError, match="finite target"):
            resident.replace_target(replacement)
        del replacement
        gc.collect()
        assert ref() is None
        assert resident.analyze() == expected


def test_recipe_array_rejects_late_overflow_and_retains_first_error():
    x = np.ones((8200, 1), dtype=np.float64)
    y = np.arange(len(x), dtype=np.float64)
    y[8192] = np.nextafter(float(np.finfo(np.float32).max), np.inf)
    family = [FeatureRecipe((FeatureTerm("x"),))]
    with pytest.raises(ValueError, match="y contains a value outside fp32 range"):
        compile_recipes(x, y, ["x"], family, precision="mixed")
    x[0, 0] = y[8192]
    cfg = EngineConfig(
        backend="core", precision="fp32", budget=ComputeBudget(max_comb_size=1)
    )
    with pytest.raises(ValueError, match="X contains a value outside fp32 range"):
        compile_discovery(x, y, ["x"], family, config=cfg, projection_bytes=64)


@pytest.mark.parametrize("value", [np.array(1.0), np.array(1), np.array("a")])
def test_zero_dimensional_recipe_arrays_keep_iterator_errors(value):
    family = [FeatureRecipe((FeatureTerm("x"),))]
    with pytest.raises(ValueError, match="X must be an iterable numeric sequence"):
        score_recipes(value, [1], ["x"], family)
    with pytest.raises(TypeError, match="iteration over a 0-d array"):
        score_recipes([[1]], value, ["x"], family)
    with compile_recipes([[1], [2]], [1, 2], ["x"], family) as resident:
        before = resident.analyze()
        with pytest.raises(TypeError, match="iteration over a 0-d array"):
            resident.replace_target(value)
        assert resident.analyze() == before


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_singleton_axes_convert_across_storage_widths(precision):
    # Exercise both directions of conversion. NumPy can normalize a singleton
    # axis's zero stride on export, so check public results for the views.
    source, storage = (
        (np.float32, np.float64) if precision == "fp64" else (np.float64, np.float32)
    )
    values = np.array([1 + 3 * 2**-24, -0.0, 3.0], dtype=source)
    column = values[:, None]
    y = np.array([1, 2, 3], dtype=source)
    family = [FeatureRecipe((FeatureTerm("x"),))]
    expected = score_recipes(
        column.tolist(), y.tolist(), ["x"], family, precision=precision
    )
    assert score_recipes(column, y, ["x"], family, precision=precision) == expected
    with compile_recipes(column, y, ["x"], family, precision=precision) as compiled:
        assert compiled.analyze() == expected
    config = EngineConfig(
        backend="core", precision=precision, budget=ComputeBudget(max_comb_size=1)
    )
    with compile_discovery(column, y, ["x"], family, config=config) as discovery:
        assert discovery.fitted == (expected[0].fitted,)

    row = values[None, :]
    names = ["x", "b", "c"]
    fitted = FittedRecipe(family[0], (None,), precision=precision)
    assert fitted.apply(row, names) == [float(storage(values[0]))]
    target = np.array(2.0, dtype=source)[None]
    reference = score_recipes(
        row.tolist(), target.tolist(), names, family, precision=precision
    )
    with compile_recipes(row, target, names, family, precision=precision) as compiled:
        assert compiled.analyze() == reference
        pending = compiled.batches()
        compiled.replace_target(np.broadcast_to(np.array(3.0, dtype=source), (1,)))
        with pytest.raises(RuntimeError, match="target changed"):
            next(pending)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_recipe_singleton_axes_keep_conversion_errors_and_target(precision):
    def same_failure(call, array, message):
        with pytest.raises(ValueError, match=message) as reference:
            call(array.tolist())
        with pytest.raises(ValueError) as actual:
            call(array)
        assert actual.value.args == reference.value.args

    source = np.float32 if precision == "fp64" else np.float64
    recipe = FeatureRecipe((FeatureTerm("x"),))
    fitted = FittedRecipe(recipe, (None,), precision=precision)
    failures = [(np.nan, "at row 1", "finite target")]
    if precision != "fp64":
        overflow = np.nextafter(float(np.finfo(np.float32).max), np.inf)
        failures.append(
            (
                overflow,
                "X contains a value outside fp32",
                "y contains a value outside fp32",
            )
        )

    with compile_recipes(
        [[1.0]], [2.0], ["x"], [recipe], precision=precision
    ) as compiled:
        before = compiled.analyze()
        pending = compiled.batches()
        for value, x_error, y_error in failures:
            column = np.array([1.0, value], dtype=source)[:, None]
            same_failure(lambda x: fitted.apply(x, ["x"]), column, x_error)
            target = np.array(value, dtype=source)[None]
            same_failure(compiled.replace_target, target, y_error)
        assert next(pending) == compiled.analyze() == before
