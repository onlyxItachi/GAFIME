from __future__ import annotations

from array import array
import sys
from pathlib import Path

import pytest

_PYTHON_SRC = Path(__file__).resolve().parents[2] / "python"
if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

from gafime import EngineConfig  # noqa: E402
from gafime.reporting import DiagnosticReport, InteractionResult  # noqa: E402
from gafime.reporting.report import NativeContinuousInteractions  # noqa: E402


def test_manually_constructed_report_preserves_v05_sequence_api() -> None:
    report = DiagnosticReport(
        config=EngineConfig(),
        feature_names=["a", "b"],
        interactions=[
            InteractionResult(
                combo=(0,), feature_names=("a",), metrics={"pearson": 0.25}
            ),
            InteractionResult(
                combo=(1,), feature_names=("b",), metrics={"pearson": -0.75}
            ),
        ],
    )

    assert report.interactions.is_native_backed is False
    assert report.interactions.native_handle is None
    assert report.interactions.native_indices is None
    assert report.interactions.top_k(1)[0].combo == (1,)


class _FakeNativeReport:
    _metrics = ((0.99,), (0.4,), (0.8,))

    def __len__(self) -> int:
        return len(self._metrics)

    def metric_values(self, index: int) -> tuple[float, ...]:
        return self._metrics[index]

    def candidate_id(self, index: int) -> int:
        return index

    def interaction_components(self, index: int):
        return [index], list(self._metrics[index]), index

    def ranked_indices(self, **_kwargs):
        raise AssertionError("a ranked view must not rerank the full native table")


def test_ranking_native_view_stays_within_existing_indices() -> None:
    view = NativeContinuousInteractions(
        _FakeNativeReport(),
        ("a", "b", "c"),
        ("pearson",),
        indices=(1, 2),
    )

    reranked = view.top_k(1)

    assert reranked.native_indices == (2,)
    assert reranked[0].combo == (2,)


@pytest.mark.parametrize("family", ["time_series", "decision_path"])
@pytest.mark.parametrize(("start", "generated"), [(0, True), (2, True), (3, False)])
def test_generated_suffix_uses_resolved_sequence_indices(family, start, generated):
    class SuffixReport(_FakeNativeReport):
        def interaction_components(self, index):
            return [0, -1], [0.25], index

    names = [0, 1, 2]
    view = NativeContinuousInteractions(
        SuffixReport(),
        names,
        ("pearson",),
        indices=(0,),
        generated_feature_start=start,
        generated_family=family,
    )
    names.clear()
    assert view[0].feature_names == ("0", "2")
    assert view.top_k(1)[0].family == (family if generated else "interaction")


def test_native_rows_freeze_aliased_indices_and_names() -> None:
    class MutableName(str):
        text = "first"

        def __str__(self):
            return self.text

    class Report(_FakeNativeReport):
        def interaction_components(self, index):
            return indices, [0.25], index

        def interaction_components_batch(self, start, count):
            return [self.interaction_components(i) for i in range(len(self))]

    name = MutableName("raw")
    names = ["base", name]
    indices = [0, 1]
    view = NativeContinuousInteractions(Report(), names, ("pearson",))
    direct = view[0]
    batch = next(iter(view))
    indices[:] = [True, -2]
    name.text = "later"
    names.clear()
    for row in (direct, batch):
        assert row.combo == (0, 1)
        assert row.expression == "base*first"
    for row in (view[0], next(iter(view))):
        assert row.combo == (1, 0)
        assert all(type(index) is int for index in row.combo)
        assert row.expression == "first*base"
    indices[:] = [0, 2]
    with pytest.raises(IndexError):
        next(iter(view))


def test_native_index_callbacks_cannot_retarget_another_component() -> None:
    class Components(list):
        pass

    class MutatingIndex:
        def __init__(self, source):
            self.source = source

        def __index__(self):
            self.source[1] = 0
            return 0

    class Report(_FakeNativeReport):
        def interaction_components(self, index):
            indices = Components([None, 1])
            indices[0] = MutatingIndex(indices)
            return indices, [0.5], index

        def interaction_components_batch(self, start, count):
            return [
                self.interaction_components(i)
                for i in range(start, min(len(self), start + count))
            ]

    view = NativeContinuousInteractions(
        Report(),
        ["raw", "generated"],
        ("pearson",),
        generated_feature_start=1,
        generated_family="time_series",
    )
    for result in (view[0], next(iter(view))):
        assert result.combo == (0, 1)
        assert result.expression == "raw*generated"
        assert result.family == "time_series"


def test_generated_batch_honors_the_sequence_index_protocol() -> None:
    class Last:
        def __index__(self):
            return -1

    class BatchedReport(_FakeNativeReport):
        def interaction_components(self, index):
            return [Last()], [0.5], index

        def interaction_components_batch(self, start, count):
            return [
                ([Last()], [0.5], row) for row in range(start, min(3, start + count))
            ]

    view = NativeContinuousInteractions(
        BatchedReport(),
        ["raw", "generated"],
        ("pearson",),
        generated_feature_start=1,
        generated_family="time_series",
    )
    assert [item.family for item in view] == ["time_series"] * 3
    assert list(view) == view[:]
    assert view[Last()] == view[2]
    assert view[0].combo == (1,)
    with pytest.raises(TypeError):
        _ = view[0.0]


def test_native_family_uses_generated_column_boundary_not_feature_spelling() -> None:
    view = NativeContinuousInteractions(
        _FakeNativeReport(),
        ("sales_lag1", "path[raw]", "sales_lag1"),
        ("pearson",),
        indices=(0, 1, 2),
        generated_feature_start=2,
        generated_family="time_series",
    )

    assert [item.family for item in view] == [
        "interaction",
        "interaction",
        "time_series",
    ]
    assert view.top_k(3)[0].family == "interaction"


@pytest.mark.parametrize("family", ["time_series", "decision_path"])
def test_lazy_generated_suffix_freezes_the_boundary_and_family(family):
    class Boundary(int):
        active = 1

        def __le__(self, other):
            return self.active <= other

        def __ge__(self, other):
            return self.active >= other

    class Label(str):
        def __format__(self, spec):
            return self.current

    class Batch(_FakeNativeReport):
        def interaction_components_batch(self, start, count):
            return [
                self.interaction_components(i)
                for i in range(start, min(len(self), start + count))
            ]

        def ranked_indices(self, **_kwargs):
            return [0, 2, 1]

    start = Boundary(1)
    label = Label(family)
    label.current = family
    view = NativeContinuousInteractions(
        Batch(),
        ("raw", "first", "second"),
        ("pearson",),
        generated_feature_start=start,
        generated_family=label,
    )
    ordered = view.top_k(3)
    start.active = 2
    label.current = "interaction"
    assert view[1].family == family
    assert [row.candidate_id for row in view] == [
        "interaction:0",
        f"{family}:1",
        f"{family}:2",
    ]
    for ranked in (ordered, view.top_k(3)):
        assert ranked[2].candidate_id == f"{family}:1"
        assert type(ranked[2].family) is str


class _EqualScoreNativeReport(_FakeNativeReport):
    _metrics = ((0.5,), (0.5,))
    _candidate_ids = (10, 2)

    def candidate_id(self, index: int) -> int:
        return self._candidate_ids[index]

    def interaction_components(self, index: int):
        return [index], list(self._metrics[index]), self._candidate_ids[index]


class _DiagnosticNativeReport(_FakeNativeReport):
    rows = 3
    interaction_diagnostics_available = True
    interaction_diagnostics = ((1, False), (0, False), (0, False))


@pytest.mark.parametrize(
    ("precision", "expected"),
    [("fp32", array("f", (1.0 / 3.0,))[0]), ("mixed", 1.0 / 3.0), ("fp64", 1.0 / 3.0)],
)
def test_overflow_ratio_uses_profile_public_result_width_and_survives_views(
    precision, expected
) -> None:
    view = NativeContinuousInteractions(
        _DiagnosticNativeReport(),
        ("a", "b", "c"),
        ("pearson",),
        indices=(0,),
        precision=precision,
    )

    assert view[0].interaction_overflow_ratio == expected
    assert view.top_k(1)[0].interaction_overflow_ratio == expected


def test_reranking_native_view_breaks_score_ties_by_numeric_candidate_id() -> None:
    view = NativeContinuousInteractions(
        _EqualScoreNativeReport(),
        ("ten", "two"),
        ("pearson",),
        indices=(0, 1),
    )

    reranked = view.ranked(metric_name="pearson")

    assert reranked.native_indices == (1, 0)
    assert [item.candidate_id for item in reranked] == [
        "interaction:2",
        "interaction:10",
    ]


def test_reranking_native_view_rejects_unknown_metric_name() -> None:
    view = NativeContinuousInteractions(
        _EqualScoreNativeReport(),
        ("ten", "two"),
        ("pearson",),
        indices=(0, 1),
    )

    with pytest.raises(ValueError):
        view.ranked(metric_name="unknown")
