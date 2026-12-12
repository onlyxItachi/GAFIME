"""CPU-side controls for pull-based CUDA discovery delivery."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import pytest

if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from gafime import ComputeBudget, EngineConfig  # noqa: E402
from gafime.errors import V1UnsupportedError  # noqa: E402
from gafime.recipes import (  # noqa: E402
    CompiledDiscovery,
    FeatureRecipe,
    FeatureTerm,
    FittedRecipe,
    compile_discovery,
)
from gafime.v1_adapter import NativeCompiledGafime  # noqa: E402


class _Signal:
    """A weak-referenceable stand-in, with no simulated device behavior."""


def _selection():
    calls = []

    def export(descriptor, means):
        calls.append((descriptor, means))
        return _Signal()

    handle = SimpleNamespace(
        cols=2, selected_backend="cuda", _apply_local_cuda_recipe_dlpack=export
    )
    artifact = NativeCompiledGafime(
        EngineConfig(backend="cuda"), ["recipe[1]", "recipe[3]"], handle, "fixture"
    )
    fitted = tuple(
        FittedRecipe(FeatureRecipe((FeatureTerm("a", op),)), (None,), precision="mixed")
        for op in ("square", "exp")
    )
    return CompiledDiscovery(artifact, fitted, (1, 3), ((0, 1), (2, 2))), calls


@pytest.mark.parametrize(
    "indices", [[], [True], [0, False], [-1], [2], [0, 3], [1, 1], [0, 1, 0], [1.5]]
)
def test_invalid_selection_never_dispatches(indices):
    search, calls = _selection()
    with search, pytest.raises(ValueError, match="compact feature"):
        search.iter_cuda_features(indices)
    assert not calls


def test_selection_reads_at_most_one_excess_index():
    search, calls = _selection()

    def unbounded():
        yield from (0, 1, 0)
        pytest.fail("index selection was not bounded")

    with search, pytest.raises(ValueError, match="limit of 2"):
        search.iter_cuda_features(unbounded())
    assert not calls


def test_pull_exports_only_requested_compact_columns_and_retains_no_signal():
    search, calls = _selection()
    with search:
        order = [1, 0]
        signals = search.iter_cuda_features(iter(order))
        order.reverse()
        search.artifact.feature_names.reverse()
        assert not calls
        declaration, signal = next(signals)
        assert declaration == 3
        assert calls == [
            ((((1, "identity", 0.0, False),), (), ("identity", 0.0)), (None,))
        ]
        owner = weakref.ref(signal)
        del signal
        assert owner() is None
        signals.close()
        assert len(calls) == 1


def test_pull_requires_open_owner_thread_at_each_request():
    search, calls = _selection()
    with search, ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match="thread"):
            worker.submit(search.iter_cuda_features, [0]).result()
        wrong_thread = search.iter_cuda_features([0])
        with pytest.raises(RuntimeError, match="thread"):
            worker.submit(next, wrong_thread).result()
        assert not calls
        signals = search.iter_cuda_features([0, 1])
        assert next(signals)[0] == 1
    with pytest.raises(RuntimeError, match="closed"):
        next(signals)
    with pytest.raises(RuntimeError, match="closed"):
        search.iter_cuda_features([0])
    assert len(calls) == 1


def test_invalidated_during_index_iteration():
    search, calls = _selection()

    def cancelled():
        yield 1
        search.artifact.close()

    with pytest.raises(RuntimeError, match="closed"):
        search.iter_cuda_features(cancelled())
    assert not calls


def test_unsupported_extension_payload_and_native_close_propagate():
    search, _ = _selection()
    handle = search.artifact.native_handle
    del handle._apply_local_cuda_recipe_dlpack
    with pytest.raises(V1UnsupportedError, match="local-cuda-recipe-dlpack"):
        search.iter_cuda_features([0])

    def unavailable(*args):
        raise NotImplementedError("missing typed query")

    handle._apply_local_cuda_recipe_dlpack = unavailable
    with pytest.raises(V1UnsupportedError, match="missing typed query"):
        next(search.iter_cuda_features([0]))
    search.artifact._ensure_open()

    def failed(*args):
        handle.closed = True
        raise RuntimeError("device failed")

    handle._apply_local_cuda_recipe_dlpack = failed
    with pytest.raises(RuntimeError, match="device failed"):
        next(search.iter_cuda_features([0]))
    with pytest.raises(RuntimeError, match="closed"):
        search.iter_cuda_features([0])


@pytest.mark.parametrize("backend", ["core", "metal", "rocm"])
def test_non_cuda_handles_never_dispatch(backend):
    search, calls = _selection()
    search.artifact.native_handle.selected_backend = backend
    with search, pytest.raises(V1UnsupportedError, match="CUDA scoring"):
        search.iter_cuda_features([0])
    assert not calls


def test_ordinary_core_analysis_remains_available_after_failed_export():
    if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1":
        pytest.importorskip("gafime.gafime_py")
    config = EngineConfig(
        backend="core",
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        num_repeats=1,
        permutation_tests=0,
    )
    recipe = FeatureRecipe((FeatureTerm("a", "square"),))
    with compile_discovery(
        [[1], [2], [3]], [1, 4, 9], ["a"], [recipe], config=config
    ) as search:
        with pytest.raises(V1UnsupportedError, match="CUDA scoring"):
            search.iter_cuda_features([0])
        assert search.artifact.analyze().interactions[0].metrics[
            "pearson"
        ] == pytest.approx(1.0)
