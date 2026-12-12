"""Compiled recipe discovery, independent signal oracles and ordinary report parity."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

pytest.importorskip("gafime.gafime_py")

from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402
from gafime.errors import V1UnsupportedError  # noqa: E402
from gafime.recipes import (  # noqa: E402
    FeatureRecipe,
    FeatureTerm,
    FittedRecipe,
    compile_discovery,
    generate_recipes,
    score_recipes,
)


def _compare_reports(actual, expected):
    assert actual.interactions.is_native_backed
    assert actual.feature_names == expected.feature_names
    assert list(actual.interactions) == list(expected.interactions)
    assert list(actual.permutations) == list(expected.permutations)
    assert list(actual.stability) == list(expected.stability)
    assert actual.decision == expected.decision
    assert list(actual.interactions.top_k(2, "pearson")) == list(
        expected.interactions.top_k(2, "pearson")
    )


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_discovery_reports_match_ordinary_engine_on_independent_projection(precision):
    # Set explicitly for a physical installed-payload check. The default suite
    # requires only Core. Never convert a requested device failure to a skip.
    backend = os.environ.get("GAFIME_TEST_RECIPE_DISCOVERY_BACKEND", "core")
    config = EngineConfig(
        backend=backend,
        budget=ComputeBudget(max_comb_size=1),
        precision=precision,
        num_repeats=3,
        permutation_tests=5,
        random_seed=201,
        significance_top_n=2,
        mi_bins=16,
    )
    a = np.arange(-32, 32, dtype=np.float64)
    b = (a + 33) % 11 + 1
    X = np.column_stack([a, b])
    # Integer and half-integer values are exact at both pointwise widths.
    projected = np.column_stack([a, (a + 0.5) * b**2, np.maximum(0, b - a)])
    y = projected[:, 1].copy()
    second_target = b + a**2
    recipes = [
        FeatureRecipe((FeatureTerm("a", "sqrt"),)),
        FeatureRecipe((FeatureTerm("a"),)),
        FeatureRecipe((FeatureTerm("a", "inverse"),)),
        FeatureRecipe(
            (FeatureTerm("a", center=True), FeatureTerm("b", "square")),
            ("multiply",),
        ),
        FeatureRecipe(
            (FeatureTerm("b"), FeatureTerm("a")), ("subtract",), output="relu"
        ),
        FeatureRecipe((FeatureTerm("a", "log"),)),
    ]
    names = ["recipe[1]", "recipe[3]", "recipe[4]"]
    engine = GafimeEngine(config)
    expected = engine.analyze(projected, y, names)
    with compile_discovery(
        X, y, ["a", "b"], recipes, config=config, flags=CompileFlags(export=True)
    ) as selection:
        X.fill(0)
        y.fill(0)
        assert selection.declaration_indices == (1, 3, 4)
        assert selection.rejected == ((0, 0), (2, 32), (5, 0))
        assert selection.fitted[1].means == (-0.5, None)
        assert [f.recipe for f in selection.fitted] == [recipes[i] for i in (1, 3, 4)]
        assert all(f.precision == precision for f in selection.fitted)
        observed = selection.artifact.analyze()
        assert observed.backend.selected_backend == backend
        assert observed.backend.effective_precision == precision
        assert len(observed.permutations) == len(observed.stability) == 2
        assert "Core projected 3" in observed.warnings[0]
        _compare_reports(observed, expected)
        best = observed.interactions.top_k(1, "pearson")[0]
        assert best.combo == (1,)
        assert best.metrics["pearson"] == pytest.approx(1.0, abs=1e-6)
        assert best.feature_names == ("recipe[3]",)
        assert len(selection.artifact.export_arrow()) == 2
        updated = selection.artifact.update_target(second_target).analyze()
        _compare_reports(updated, engine.analyze(projected, second_target, names))
    _compare_reports(observed, expected)
    restored = FittedRecipe.from_json(selection.fitted[best.combo[0]].to_json())
    assert restored.apply([[2.0, 1.0]], ["b", "a"]) == [6.0]
    with pytest.raises(RuntimeError, match="closed"):
        selection.artifact.analyze()


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_generated_compositions_keep_explicit_recipe_identity(precision):
    names = ["a", "b", "c"]
    rows = [[i + 1, (i % 3) + 1, 2 * i + 3] for i in range(48)]
    target = [i % 5 + i * 0.5 for i in range(len(rows))]
    recipes = generate_recipes(
        names,
        transforms=("identity", "log"),
        combiners=("multiply", "add"),
        output_transforms=("identity", "softplus"),
        interaction_arities=(2, 3),
    )
    config = EngineConfig(
        budget=ComputeBudget(max_comb_size=1),
        backend="core",
        precision=precision,
        metric_names=("pearson", "r2", "mutual_info", "spearman"),
        mi_bins=32,
        num_repeats=1,
        permutation_tests=0,
    )
    reference = score_recipes(
        rows, target, names, recipes, precision=precision, metrics=config.metric_names
    )
    with compile_discovery(
        iter(rows), iter(target), names, iter(recipes), config=config
    ) as discovery:
        assert not discovery.rejected
        assert discovery.fitted == tuple(row.fitted for row in reference)
        report = discovery.artifact.analyze()
        assert len(report.interactions) == len(recipes)
        for result in report.interactions:
            (index,) = result.combo
            assert result.metrics == dict(reference[index].scores)
        with ThreadPoolExecutor(max_workers=1) as executor:
            with pytest.raises(RuntimeError, match="thread"):
                executor.submit(discovery.artifact.analyze).result()


@pytest.mark.parametrize(
    "config",
    [
        EngineConfig(backend="core"),
        EngineConfig(
            backend="core",
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=1),
        ),
        EngineConfig(
            backend="core",
            budget=ComputeBudget(max_comb_size=1, max_feature_candidate=1),
        ),
        EngineConfig(backend="core", enable_decision_path_functions=True),
        EngineConfig(backend="core", enable_time_series_functions=True),
        EngineConfig(backend="metal", precision="fp64"),
    ],
)
def test_incompatible_discovery_rejected_before_acquisition(config):
    def unreadable():
        pytest.fail("numeric input read before configuration rejection")
        yield

    with pytest.raises(
        (ValueError, V1UnsupportedError), match="max_comb_size|continuous|precision"
    ):
        compile_discovery(
            unreadable(),
            unreadable(),
            ["a"],
            generate_recipes(["a"], transforms=("identity", "sqrt")),
            config=config,
        )


def test_projection_fails_closed_without_a_valid_family_or_target():
    recipe = FeatureRecipe((FeatureTerm("x", "sqrt"),))
    config = EngineConfig(backend="core", budget=ComputeBudget(max_comb_size=1))
    with pytest.raises(ValueError, match="no valid recipes"):
        compile_discovery([[-1]], [1], ["x"], [recipe], config=config)
    with pytest.raises(ValueError, match="finite target"):
        compile_discovery([[1]], [float("inf")], ["x"], [recipe], config=config)
    with pytest.raises(ValueError, match="duplicate recipe"):
        compile_discovery([[1]], [1], ["x"], [recipe, recipe], config=config)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_paired_discovery_owns_ordered_snapshot_after_arrow_release(precision):
    import weakref

    import polars as pl

    names = ["b", "a"]
    recipes = [
        FeatureRecipe((FeatureTerm("a", center=True), FeatureTerm("b")), ("divide",))
    ]
    config = EngineConfig(
        backend="core",
        budget=ComputeBudget(max_comb_size=1),
        precision=precision,
        num_repeats=1,
        permutation_tests=0,
    )
    owners = []

    def batches():
        for start in [1, 9, 17]:
            assert all(owner() is None for owner in owners)
            data = pl.DataFrame(
                {
                    "b": [2] * 8,
                    "a": list(range(start, start + 8)),
                    "target": list(range(start * 3, (start + 8) * 3, 3)),
                }
            )
            owners.append(weakref.ref(data))
            yield data
            del data

    with compile_discovery(
        batches(), "target", names, recipes, config=config, input_format="paired_arrow"
    ) as session:
        assert len(owners) == 3 and all(owner() is None for owner in owners)
        assert session.fitted[0].means == (12.5, None)
        assert session.fitted[0].apply([[14.5, 2]], ["a", "b"]) == [1.0]
        assert session.artifact.analyze().interactions[0].metrics[
            "pearson"
        ] == pytest.approx(1.0, abs=1e-6)


def test_paired_discovery_admits_cumulative_rows_before_converting_extra_batch():
    import polars as pl

    config = EngineConfig(backend="core", budget=ComputeBudget(max_comb_size=1))
    recipes = [
        FeatureRecipe((FeatureTerm("x", "leaky_relu", parameter=i / 1024),))
        for i in range(1024)
    ]
    limit = 10_000_000 // len(recipes)

    def batches():
        yield pl.DataFrame({"x": [1.0] * limit, "target": [2.0] * limit})
        # Conversion of x would fail before admission if checks ran too late.
        yield pl.DataFrame({"x": [1.0e100], "target": [3.0]})
        pytest.fail("read beyond the first excess batch")

    with pytest.raises(ValueError, match="recipe scoring budget exceeded"):
        compile_discovery(
            batches(),
            "target",
            ["x"],
            recipes,
            config=config,
            input_format="paired_arrow",
        )
    with pytest.raises(ValueError, match="column layout changed"):
        compile_discovery(
            batches(),
            "target",
            ["z"],
            generate_recipes(["z"]),
            config=config,
            input_format="paired_arrow",
        )


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_input_rounding_can_reject_one_recipe_without_renumbering_bindings(precision):
    rows = [[1e-48, 2], [2, 4], [3, 1]]
    config = EngineConfig(
        backend="core",
        budget=ComputeBudget(max_comb_size=1),
        precision=precision,
        num_repeats=1,
        permutation_tests=0,
    )
    recipes = [
        FeatureRecipe((FeatureTerm("a", "inverse"),)),
        FeatureRecipe((FeatureTerm("b"),)),
    ]
    with compile_discovery(
        rows, [1, 4, 3], ["a", "b"], recipes, config=config
    ) as session:
        assert session.rejected == (() if precision == "fp64" else ((0, 0),))
        assert session.declaration_indices == ((0, 1) if precision == "fp64" else (1,))
        assert session.artifact.feature_names[-1] == "recipe[1]"
        assert session.fitted[-1].recipe == recipes[-1]
