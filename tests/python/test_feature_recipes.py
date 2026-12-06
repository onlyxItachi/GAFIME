"""Independent numerical and lifecycle oracles for the native recipe route."""

from __future__ import annotations

import json
import math
import os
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


@pytest.mark.parametrize("evaluate", [score_recipes, compile_recipes])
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


def test_recipe_row_budget_preserves_iterator_failure_at_exact_boundary():
    fitted = FittedRecipe(FeatureRecipe((FeatureTerm("x"),)), (None,))

    def rows():
        for _ in range(10_000_000 // 1024):
            yield [1.0]
        raise RuntimeError("source stopped unexpectedly")

    with pytest.raises(RuntimeError, match="source stopped unexpectedly"):
        materialize_recipes(rows(), ["x"], ((str(i), fitted) for i in range(1024)))
