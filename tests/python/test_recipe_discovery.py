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


# Device projection requires an explicit source-build opt-in. The original
# backend-only control still scores Core-projected signals on the device.
_BACKEND = os.environ.get("GAFIME_TEST_RECIPE_DISCOVERY_BACKEND", "core")
_MODE = os.environ.get("GAFIME_TEST_RECIPE_DISCOVERY_PROJECTION", "core")
if _MODE not in {"core", "backend", "standard-wheel"}:
    raise ValueError("invalid recipe discovery test projection")
_PROFILES = ("fp32",) if _BACKEND == "metal" else ("fp32", "mixed", "fp64")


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


@pytest.mark.parametrize("precision", _PROFILES)
def test_discovery_reports_match_ordinary_engine_on_independent_projection(precision):
    backend = _BACKEND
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
        X,
        y,
        ["a", "b"],
        recipes,
        config=config,
        flags=CompileFlags(export=True),
        **({"projection": "backend"} if _MODE == "backend" else {}),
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
        projector = backend if _MODE == "backend" else "core"
        assert selection.projection_backend == projector
        assert f"{projector} projected 3" in observed.warnings[0].lower()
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


@pytest.mark.parametrize("precision", _PROFILES)
def test_paired_composition_projects_the_expected_typed_signal(precision):
    import polars as pl

    backend = _BACKEND if _MODE == "backend" else "core"
    graph = backend in {"cuda", "rocm"}
    config = EngineConfig(
        backend=backend,
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        num_repeats=1,
        permutation_tests=0,
    )
    # Cross an Arrow batch boundary and the 256/512-row kernel boundaries.
    rows = np.arange(513)
    a = 1.0 + rows % 4
    b = np.full(len(rows), 4.0)
    c = (rows % 9) * 0.25
    invalid = np.ones(len(rows))
    invalid[[257, 512]] = [0, -1]
    raw = np.log(a) * np.sqrt(b) - (c - 1.0)
    expected = np.where(raw < 0, raw * 0.25, raw)
    frame = pl.DataFrame({"a": a, "b": b, "c": c, "bad": invalid, "y": expected})
    recipes = [
        FeatureRecipe((FeatureTerm("bad", "inverse"),)),
        FeatureRecipe(
            (
                FeatureTerm("a", "log"),
                FeatureTerm("b", "sqrt"),
                FeatureTerm("c", center=True),
            ),
            ("multiply", "subtract"),
            output="leaky_relu",
            output_parameter=0.25,
        ),
        FeatureRecipe((FeatureTerm("bad", "sqrt"),)),
    ]
    with compile_discovery(
        frame.iter_slices(137),
        "y",
        ["a", "b", "c", "bad"],
        recipes,
        config=config,
        flags=CompileFlags(graph=graph),
        input_format="paired_arrow",
        projection="backend" if _MODE == "backend" else "core",
    ) as session:
        assert session.projection_backend == backend
        assert session.declaration_indices == (1,)
        assert session.rejected == ((0, 257), (2, 512))
        assert session.fitted[0].means == (None, None, 1.0)
        # Inspect the compact, resident matrix itself. A Pearson score alone
        # would miss affine errors in the materialized feature.
        identity = FittedRecipe(
            FeatureRecipe((FeatureTerm("recipe[1]"),)), (None,), precision=precision
        )
        dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
        actual = np.frombuffer(identity.apply_to_compiled(session.artifact), dtype)
        tolerance = 8 * np.finfo(dtype).eps
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
        for sign in (1, -1):
            if sign < 0:
                session.artifact.update_target(-expected)
            report = session.artifact.analyze()
            assert report.backend.selected_backend == backend
            assert session.artifact.graph_replayed is graph
            score = report.interactions[0].metrics["pearson"]
            assert score == pytest.approx(sign, abs=1e-6)


@pytest.mark.parametrize("projection", [None, True, "auto", "cuda", ["core"]])
def test_unknown_projection_is_rejected_before_input(projection):
    with pytest.raises(ValueError, match="projection"):
        compile_discovery(None, None, [], [], projection=projection)


@pytest.mark.parametrize("backend", ["core", "cpu", "auto", "gpu"])
def test_device_projection_requires_explicit_device(backend):
    config = EngineConfig(backend=backend, budget=ComputeBudget(max_comb_size=1))
    with pytest.raises(V1UnsupportedError, match="explicit CUDA"):
        compile_discovery(None, None, [], [], config=config, projection="backend")


@pytest.mark.parametrize("backend", ["cuda", "rocm", "metal"])
@pytest.mark.parametrize(
    "boundary_kind",
    ["stub", "standard-wheel"] if _MODE == "standard-wheel" else ["stub"],
)
def test_backend_projection_never_falls_back_when_unavailable(
    monkeypatch, backend, boundary_kind
):
    from types import SimpleNamespace
    from gafime import v1_adapter

    config = EngineConfig(
        backend=backend, precision="fp32", budget=ComputeBudget(max_comb_size=1)
    )

    def missing_feature(*args, projection_bytes):
        assert args[-1] is True and projection_bytes is None
        raise NotImplementedError(
            "backend projection requires a local-resident-recipe-experiment build"
        )

    if boundary_kind == "stub":
        boundary = SimpleNamespace(_compile_recipe_discovery=missing_feature)
        monkeypatch.setattr(
            v1_adapter, "_load_boundary_for_backend", lambda _: boundary
        )

    def unreadable():
        pytest.fail("unsupported projection consumed an input")
        yield

    with pytest.raises(V1UnsupportedError, match="local-resident-recipe-experiment"):
        compile_discovery(
            unreadable(),
            unreadable(),
            ["a"],
            generate_recipes(["a"]),
            config=config,
            projection="backend",
        )


@pytest.mark.parametrize(
    "message,expected",
    [
        ("backend projection unsupported: missing query", V1UnsupportedError),
        ("unimplemented data provider", NotImplementedError),
    ],
)
def test_backend_projection_distinguishes_payload_from_provider_errors(
    message, expected, monkeypatch
):
    from types import SimpleNamespace
    from gafime import v1_adapter

    def compile_native(*args, **kwargs):
        raise NotImplementedError(message)

    boundary = SimpleNamespace(_compile_recipe_discovery=compile_native)
    monkeypatch.setattr(v1_adapter, "_load_boundary_for_backend", lambda _: boundary)
    config = EngineConfig(backend="cuda", budget=ComputeBudget(max_comb_size=1))
    with pytest.raises(expected, match=message):
        compile_discovery(
            [[1]],
            [1],
            ["a"],
            generate_recipes(["a"]),
            config=config,
            projection="backend",
        )


def test_default_projection_preserves_input_errors():
    def unreadable():
        raise NotImplementedError("unimplemented data provider")
        yield

    config = EngineConfig(backend="core", budget=ComputeBudget(max_comb_size=1))
    with pytest.raises(NotImplementedError, match="unimplemented data provider"):
        compile_discovery(
            unreadable(), unreadable(), ["a"], generate_recipes(["a"]), config=config
        )


def test_unexpected_scoring_backend_closes_the_returned_handle(monkeypatch):
    from types import SimpleNamespace
    from gafime import v1_adapter

    closed = []
    handle = SimpleNamespace(selected_backend="core", close=lambda: closed.append(True))
    boundary = SimpleNamespace(
        _compile_recipe_discovery=lambda *args, **kwargs: (handle, [])
    )
    monkeypatch.setattr(v1_adapter, "_load_boundary_for_backend", lambda _: boundary)
    config = EngineConfig(backend="cuda", budget=ComputeBudget(max_comb_size=1))
    with pytest.raises(V1UnsupportedError, match="backends do not match"):
        compile_discovery(
            [[1]],
            [1],
            ["a"],
            generate_recipes(["a"]),
            config=config,
            projection="backend",
        )
    assert closed == [True]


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


@pytest.mark.parametrize(
    "projection_bytes", [True, 1.5, 0, -1, 512 * 1024**2 + 1, 1 << 128]
)
def test_invalid_projection_budget_precedes_declarations_and_input(projection_bytes):
    with pytest.raises(ValueError, match="projection_bytes"):
        compile_discovery(None, None, None, None, projection_bytes=projection_bytes)


def test_generation_widens_only_by_explicit_request_without_truncating():
    names = [f"x{i}" for i in range(1025)]
    options = {"interaction_arities": ()}
    with pytest.raises(ValueError, match="max_candidates"):
        generate_recipes(names, **options)
    with pytest.raises(ValueError, match="max_candidates"):
        generate_recipes(names, max_candidates=100_001, **options)
    declarations = generate_recipes(names, max_candidates=1025, **options)
    assert [recipe.terms[0].feature for recipe in declarations] == names
    # One declaration can still use all five features.
    assert (
        len(
            generate_recipes(
                names[:5],
                include_unary=False,
                interaction_arities=(5,),
                max_candidates=1,
            )
        )
        == 1
    )


def test_wide_discovery_keeps_declaration_identity_and_ordinary_scoring():
    from gafime.recipes import compile_recipes

    names = [f"x{i}" for i in range(46)]
    count = 1081
    family = generate_recipes(names, max_candidates=count)
    assert len(family) == count
    for evaluate in (compile_discovery, score_recipes, compile_recipes):
        with pytest.raises(ValueError, match="limit of 1024"):
            evaluate(None, None, names, family)

    def scoring_config(limit):
        return EngineConfig(
            backend="core",
            precision="mixed",
            metric_names=("pearson",),
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=limit),
            num_repeats=1,
            permutation_tests=0,
            random_seed=201,
        )

    source = np.arange(8 * len(names)).reshape(8, -1) % 17
    target = source[:, -2] * source[:, -1]
    required = len(source) * count * 4
    with pytest.raises(ValueError, match="limit of 1080"):
        compile_discovery(
            None,
            None,
            names,
            family,
            config=scoring_config(count - 1),
            projection_bytes=required,
        )
    config = scoring_config(count)
    with compile_discovery(
        source, target, names, family, config=config, projection_bytes=required
    ) as discovery:
        assert discovery.declaration_indices == tuple(range(count))
        assert not discovery.rejected
        projected = np.column_stack(
            [*source.T]
            + [
                source[:, left] * source[:, right]
                for left in range(len(names))
                for right in range(left + 1, len(names))
            ]
        )
        expected = GafimeEngine(config).analyze(
            projected, target, [f"recipe[{i}]" for i in range(count)]
        )
        actual = discovery.artifact.analyze()
        assert len(actual.interactions) == count
        _compare_reports(actual, expected)


@pytest.mark.parametrize("precision", _PROFILES)
@pytest.mark.parametrize("transport", ["rows", "paired_arrow"])
def test_budget_counts_rejections_and_admits_full_rows_before_conversion(
    precision, transport
):
    import polars as pl

    config = EngineConfig(
        backend=_BACKEND if _MODE == "backend" else "core",
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        num_repeats=1,
        permutation_tests=0,
    )
    declarations = generate_recipes(["a"], transforms=("log", "identity"))
    required = 3 * len(declarations) * (8 if precision == "fp64" else 4)
    options = dict(
        feature_names=["a"],
        recipes=declarations,
        input_format=transport,
        config=config,
        projection="backend" if _MODE == "backend" else "core",
    )

    def rows():
        yield [-1.0]
        yield [0.0]
        yield object()  # Reading any value of the first excess row would fail.
        pytest.fail("read beyond the excess row")

    def target():
        pytest.fail("target read before projection admission")
        yield

    def batches():
        yield pl.DataFrame({"a": [-1.0, 0.0], "y": [2.0, 3.0]})
        yield pl.DataFrame(
            {"a": [None], "y": [4.0]}, schema={"a": pl.Float64, "y": pl.Float64}
        )
        pytest.fail("read beyond the excess batch")

    over = (rows(), target()) if transport == "rows" else (batches(), "y")
    with pytest.raises(ValueError, match="projection_bytes budget exceeded"):
        compile_discovery(*over, projection_bytes=required - 1, **options)

    frame = pl.DataFrame({"a": [-1.0, 0.0, 1.0], "y": [2.0, 3.0, 4.0]})
    exact = (
        ([[-1.0], [0.0], [1.0]], [2.0, 3.0, 4.0])
        if transport == "rows"
        else (frame.iter_slices(2), "y")
    )
    with compile_discovery(*exact, projection_bytes=required, **options) as discovery:
        assert discovery.rejected == ((0, 0),)
        assert discovery.declaration_indices == (1,)
        report = discovery.artifact.analyze()
        assert report.interactions[0].metrics["pearson"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("precision", _PROFILES)
def test_admission_keeps_late_nan_and_invalid_mean_rejections_distinct(precision):
    x = np.arange(16.0).reshape(8, 2)
    x[6, 0] = np.nan
    recipes = [
        FeatureRecipe((FeatureTerm("a", center=True),)),
        FeatureRecipe((FeatureTerm("a"),)),
        FeatureRecipe((FeatureTerm("b"),)),
    ]
    config = EngineConfig(
        backend=_BACKEND, precision=precision, budget=ComputeBudget(max_comb_size=1)
    )
    with compile_discovery(
        x,
        np.arange(8.0),
        ["a", "b"],
        recipes,
        config=config,
        projection="backend" if _MODE == "backend" else "core",
        projection_bytes=8 * 3 * (8 if precision == "fp64" else 4),
    ) as selected:
        assert selected.rejected == ((0, 0), (1, 6))
        assert selected.declaration_indices == (2,)


@pytest.mark.parametrize("precision", _PROFILES)
@pytest.mark.parametrize("center_last", [False, True])
def test_last_operand_controls_projection_fitting_even_with_zero_mean(
    precision, center_last
):
    backend = _BACKEND if _MODE == "backend" else "core"
    config = EngineConfig(
        backend=backend,
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
    )
    dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
    a = np.arange(8, dtype=dtype)
    b = a - 3.5
    x = np.column_stack([a, b, a])
    x[5, 2] = np.nan
    recipes = [
        FeatureRecipe((FeatureTerm("b"),)),
        FeatureRecipe((FeatureTerm("bad"),)),
        FeatureRecipe(
            (FeatureTerm("a", "square"), FeatureTerm("b", center=center_last)),
            ("add",),
            output="relu",
        ),
    ]
    # Centering b leaves every value unchanged but must be recorded in the fit.
    projected = np.column_stack([b, np.maximum(a * a + b, 0)])
    names = ["recipe[0]", "recipe[2]"]
    y = projected[:, 1].copy()
    expected = GafimeEngine(config).analyze(projected, y, names)
    with compile_discovery(
        x,
        y,
        ["a", "b", "bad"],
        recipes,
        config=config,
        projection="backend" if _MODE == "backend" else "core",
        projection_bytes=x.nbytes,
    ) as selected:
        x.fill(0)
        y.fill(0)
        assert selected.projection_backend == backend
        assert selected.declaration_indices == (0, 2)
        assert selected.rejected == ((1, 5),)
        assert selected.fitted[0].means == (None,)
        assert selected.fitted[1].means == (None, 0.0 if center_last else None)
        for column, name in enumerate(names):
            identity = FittedRecipe(
                FeatureRecipe((FeatureTerm(name),)), (None,), precision=precision
            )
            actual = identity.apply_to_compiled(selected.artifact)
            assert actual == projected[:, column].tobytes()
        _compare_reports(selected.artifact.analyze(), expected)


@pytest.mark.parametrize("precision", _PROFILES)
def test_dense_centers_stay_bound_to_each_compiled_snapshot(precision):
    backend = _BACKEND if _MODE == "backend" else "core"
    graph = backend in {"cuda", "rocm"}
    config = EngineConfig(
        backend=backend,
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
    )
    dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
    # All four columns vary symmetrically about distinct integer means.
    axes = np.array(
        [
            [-4, 4] * 4,
            [-3, -2, -1, 0, 0, 1, 2, 3],
            [-1, -1, 1, 1] * 2,
            [-8] * 4 + [8] * 4,
        ],
        dtype=dtype,
    )
    a, b, c, d = axes
    names = ["a", "b", "c", "d"]
    offsets = np.array([11, 21, 37, 41], dtype=dtype)
    source = np.empty((8, 4), dtype=dtype)
    ca, cb, cc, cd = (FeatureTerm(name, center=True) for name in names)
    recipes = [
        FeatureRecipe((cd,)),
        FeatureRecipe((FeatureTerm("b", "inverse", center=True),)),
        FeatureRecipe((ca, cb, cd), ("add", "multiply")),
        # One declaration consumes both raw and centered c and repeats a.
        FeatureRecipe(
            (ca, FeatureTerm("c"), cd, ca, cc), ("multiply", "add", "subtract", "add")
        ),
    ]

    def fit(shift, order):
        source[:] = (axes.T + offsets + shift)[:, order]
        return compile_discovery(
            source,
            d,
            [names[i] for i in order],
            recipes,
            config=config,
            flags=CompileFlags(graph=graph),
            projection="backend" if _MODE == "backend" else "core",
            projection_bytes=source.nbytes,
        )

    def check(session, shift, sign):
        assert session.projection_backend == backend
        assert session.declaration_indices == (0, 2, 3)
        assert session.rejected == ((1, 3),)
        ma, mb, mc, md = (offsets + shift).tolist()
        assert [item.means for item in session.fitted] == [
            (md,),
            (ma, mb, md),
            (ma, None, md, ma, mc),
        ]
        # A wrong mean can preserve correlation. Check the compact bytes too.
        for index, expected in zip(
            (0, 2, 3), (d, (a + b) * d, a * (c + mc) + d - a + c)
        ):
            identity = FeatureRecipe((FeatureTerm(f"recipe[{index}]"),))
            reader = FittedRecipe(identity, (None,), precision=precision)
            assert reader.apply_to_compiled(session.artifact) == expected.tobytes()
        report = session.artifact.analyze()
        assert report.backend.selected_backend == backend
        assert session.artifact.graph_replayed is graph
        assert report.interactions[0].metrics["pearson"] == pytest.approx(
            sign, abs=1e-6
        )

    # Refit different column bindings in the same input allocation. Neither
    # replacing a target nor rejecting a short one may refit either matrix.
    with fit(0, [0, 1, 2, 3]) as first, fit(64, [2, 3, 1, 0]) as second:
        source.fill(np.nan)
        check(first, 0, 1)
        first.artifact.update_target(-d)
        with pytest.raises(ValueError, match="target length"):
            first.artifact.update_target(d[:-1])
        check(first, 0, -1)
        check(second, 64, 1)
        first.artifact.update_target(d)
        check(first, 0, 1)


@pytest.mark.parametrize("precision", _PROFILES)
def test_compact_permutation_only_keeps_unreported_null_winner(precision):
    backend = _BACKEND if _MODE == "backend" else "core"
    graph = backend in {"cuda", "rocm"}
    config = EngineConfig(
        backend=backend,
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson", "r2"),
        num_repeats=1,
        permutation_tests=3,
        random_seed=201,
        significance_top_n=1,
        permutation_p_threshold=0.25,
    )
    dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
    a, b, c = np.array(
        [
            [1, 1, 1, -1, -1, -1, 1, -1],
            [1, -1, 1, 1, -1, 1, -1, -1],
            [-1, -1, 1, -1, 1, 1, 1, -1],
        ],
        dtype=dtype,
    )
    # Equal source and declaration widths. In reused storage the first
    # survivor overwrites c, whose original fit the final recipe still needs.
    source = np.column_stack(
        (c + 11, a + 13, a * b + 17, np.arange(8, dtype=dtype) - 3)
    )
    ca = FeatureTerm("a", center=True)
    recipes = [
        FeatureRecipe((ca,)),
        FeatureRecipe((FeatureTerm("bad", "inverse"),)),
        FeatureRecipe((ca, FeatureTerm("ab", center=True)), ("multiply",)),
        FeatureRecipe((FeatureTerm("c", center=True),)),
    ]
    projected = np.column_stack((a, b, c))
    names = ["recipe[0]", "recipe[2]", "recipe[3]"]
    # Seed 201, new-to-original row indices for the Rust and CUDA ABI 1.1
    # Fisher-Yates draws. Each axis is balanced with squared norm eight.
    # Only the unreported c ties the observed magnitude, with correlation -1.
    for draws in (
        [[1, 4, 7, 5, 6, 3, 0, 2], [6, 4, 7, 5, 0, 1, 2, 3], [2, 1, 7, 0, 5, 3, 4, 6]],
        [[6, 2, 3, 0, 4, 5, 7, 1], [6, 7, 0, 4, 1, 2, 5, 3], [3, 7, 6, 0, 4, 2, 1, 5]],
    ):
        dots = a[draws] @ projected
        assert sorted(abs(dots).max(axis=1)) == [4, 4, 8]
        assert min(dots[:, 2]) == -8 and abs(dots[:, :2]).max() < 8
        assert list(abs(b[draws] @ projected).max(axis=1)) == [4, 4, 4]

    engine = GafimeEngine(config)
    with compile_discovery(
        source,
        a,
        ["c", "a", "ab", "bad"],
        recipes,
        config=config,
        flags=CompileFlags(graph=graph),
        projection="backend" if _MODE == "backend" else "core",
        projection_bytes=source.nbytes,
    ) as session:
        source.fill(np.nan)
        assert session.projection_backend == backend
        assert session.declaration_indices == (0, 2, 3)
        assert session.rejected == ((1, 3),)
        assert [f.means for f in session.fitted] == [(13,), (13, 17), (11,)]
        handle = session.artifact
        for step, winner in enumerate((0, 1, 0)):
            target = (a, b)[winner]
            if step:
                handle.update_target(target)
                assert not handle.graph_replayed
            expected = engine.analyze(projected, target, names)
            for _ in range(2):  # A second analysis checks restoration after maxT.
                report = handle.analyze()
                _compare_reports(report, expected)
                assert handle.graph_replayed is graph
                assert not report.stability
                (tested,) = report.permutations
                assert tested.combo == (winner,)
                assert tested.candidate_id == report.interactions[winner].candidate_id
                p = 0.5 if winner == 0 else 0.25
                assert tested.p_values == {"pearson": p, "r2": p}
                assert report.decision.signal_detected is (winner == 1)
        for j, name in enumerate(names):
            identity = FeatureRecipe((FeatureTerm(name),))
            reader = FittedRecipe(identity, (None,), precision=precision)
            assert reader.apply_to_compiled(handle) == projected[:, j].tobytes()


@pytest.mark.parametrize("precision", _PROFILES)
def test_raw_uncentered_projection_preserves_target_then_column_validation(precision):
    from gafime import gafime_py, v1_adapter

    config = EngineConfig(
        backend=_BACKEND if _MODE == "backend" else "core",
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
    )
    payload = v1_adapter._config_payload(config)
    payload["compile_flags"] = {"graph": False, "export": False}
    # Public names cannot denote an out-of-range column. The raw tuple can.
    descriptors = tuple(
        (((column, "square", 0.0, False),), (), ("identity", 0.0)) for column in (0, 1)
    )
    for y, reason in [
        ([1.0, np.inf], "finite target"),
        ([1.0, 2.0], "arity or column"),
    ]:
        with pytest.raises(ValueError, match=reason):
            gafime_py._compile_recipe_discovery(
                payload, [[1.0], [2.0]], y, 1, descriptors, None, _MODE == "backend"
            )
