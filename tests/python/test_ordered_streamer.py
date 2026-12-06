"""Regression coverage for the ordered Polars file acquisition boundary."""

from functools import wraps

import pytest
from gafime.io import GafimeStreamer, benchmark_streaming


@pytest.fixture
def polars():
    return pytest.importorskip("polars")


@pytest.fixture(params=["csv", "parquet", "ipc"])
def file_rows(tmp_path, request, polars):
    path = tmp_path / f"source.{request.param}"
    frame = polars.DataFrame(
        {
            "row_id": [10, 1, 7, 2, 60, 3, 44],
            "target": [1001, 52, 521, 1, 27, 1000, 421],
            "*": [1.25, 8.75, 13.5, 92.0, 7.0, 33.25, 79.5],
            "^row_id$": [506, 551, 321, 67, 7, 94, 112],
        }
    )
    if request.param == "csv":
        frame.write_csv(path)
    elif request.param == "parquet":
        frame.write_parquet(path, row_group_size=2)
    else:
        frame.write_ipc(path, compression="zstd")
    return path, frame


@pytest.mark.parametrize("precision", ["mixed", "fp64"])
def test_frames_and_list_batches_agree_on_source_order(
    file_rows, polars, precision, monkeypatch
):
    path, source = file_rows
    streamer = GafimeStreamer(
        path, target_cols=["^row_id$", "*"], y_col="target", precision=precision
    )
    dtype = polars.Float64 if precision == "fp64" else polars.Float32
    projected = source[["^row_id$", "*", "target"]]
    expected = projected.cast(dtype)
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("Polars frame handoff boxed rows into Python values")

        patch.setattr(polars.DataFrame, "rows", forbidden)
        patch.setattr(polars.DataFrame, "to_dicts", forbidden)
        patch.setattr(polars.DataFrame, "iter_rows", forbidden)
        frames = list(streamer.stream_frames(batch_size=3, include_target=True))
    assert [frame.height for frame in frames] == [3, 3, 1]
    assert polars.concat(frames).equals(projected)
    assert [frame.columns for frame in frames] == [["^row_id$", "*", "target"]] * 3
    assert all(frame.dtypes == projected.dtypes for frame in frames)

    feature_rows = [list(row) for row in expected[["^row_id$", "*"]].iter_rows()]
    assert [row for batch in streamer.stream(3) for row in batch] == feature_rows
    combined = list(streamer.stream_with_target(3))
    assert [row for batch, _ in combined for row in batch] == feature_rows
    assert [row for _, targets in combined for row in targets] == expected[
        "target"
    ].to_list()
    assert [len(targets) for _, targets in combined] == [3, 3, 1]


def test_supported_ordered_api_uses_one_scan_and_no_row_count(
    file_rows, polars, monkeypatch
):
    path, source = file_rows
    collect = getattr(polars.LazyFrame, "collect_batches", None)
    if collect is None:
        pytest.skip("installed Polars has no ordered batch API")
    calls = []

    @wraps(collect)
    def counted(frame, **kwargs):
        calls.append(kwargs)
        return collect(frame, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("ordered route submitted a sliced query or full row count")

    monkeypatch.setattr(polars.LazyFrame, "collect_batches", counted)
    monkeypatch.setattr(polars.LazyFrame, "slice", forbidden)
    monkeypatch.setattr(GafimeStreamer, "total_rows", property(forbidden))
    streamer = GafimeStreamer(path, y_col="target")
    frames = list(streamer.stream_frames(2, include_target=True))
    assert polars.concat(frames).equals(source[["row_id", "*", "^row_id$", "target"]])
    assert calls == [
        {
            "chunk_size": 2,
            "maintain_order": True,
            "lazy": True,
            "engine": "streaming",
        }
    ]


@pytest.mark.parametrize("partial_api", [False, True])
def test_unavailable_ordered_api_uses_bounded_slices(
    file_rows, polars, monkeypatch, partial_api
):
    path, source = file_rows
    calls = []
    slice_frame = polars.LazyFrame.slice

    def counted(frame, offset, length):
        calls.append((offset, length))
        return slice_frame(frame, offset, length)

    def incomplete(frame, *, chunk_size):
        pytest.fail("incompatible ordered API was called")

    monkeypatch.setattr(
        polars.LazyFrame,
        "collect_batches",
        incomplete if partial_api else None,
        raising=False,
    )
    monkeypatch.setattr(polars.LazyFrame, "slice", counted)
    streamer = GafimeStreamer(path, target_cols=["*"], y_col="target")
    frames = list(streamer.stream_frames(3, include_target=True))
    assert [frame.height for frame in frames] == [3, 3, 1]
    assert polars.concat(frames).equals(source[["*", "target"]])
    assert calls == [(0, 3), (3, 3), (6, 1)]
    assert streamer._total_rows == 7


@pytest.mark.parametrize("failure", [None, "parser error"])
def test_ordered_stream_releases_the_iterator_on_close_and_failure(
    tmp_path, polars, monkeypatch, failure
):
    path = tmp_path / "source.csv"
    frame = polars.DataFrame({"a": [1, 2, 3, 4, 5], "target": [0, 1, 0, 1, 0]})
    frame.write_csv(path)
    events = []

    class Batches:
        def __iter__(self):
            return self

        def __next__(self):
            events.append("next")
            if failure:
                raise ValueError(failure)
            return frame

        def stop(self):
            events.append("stop")

    def collecting(reader, *, chunk_size, maintain_order, lazy, engine):
        events.append("start")
        return Batches()

    def forbidden(*args, **kwargs):
        pytest.fail("source failure triggered a second execution")

    monkeypatch.setattr(polars.LazyFrame, "collect_batches", collecting, raising=False)
    monkeypatch.setattr(GafimeStreamer, "total_rows", property(forbidden))
    streamer = GafimeStreamer(path, y_col="target")
    if failure:
        with pytest.raises(ValueError, match=failure):
            next(streamer.stream_frames(2, include_target=True))
    else:
        batches = streamer.stream_frames(2, include_target=True)
        # The outward batch bound also holds when the provider yields too many rows.
        assert next(batches).height == 2
        batches.close()
    assert events == ["start", "next", "stop"]


def test_bounded_diagnostic_only_requests_the_requested_batches(
    tmp_path, polars, monkeypatch
):
    path = tmp_path / "source.csv"
    frame = polars.DataFrame({"a": [1, 2, 3, 4, 5]})
    frame.write_csv(path)
    closed = []

    def capturing(streamer, batch_size=None):
        try:
            yield frame.head(batch_size).rows()
            pytest.fail("diagnostic read more frames than requested")
        finally:
            closed.append(True)

    monkeypatch.setattr(GafimeStreamer, "stream", capturing)
    assert benchmark_streaming(path, batch_size=2, n_batches=1) == {
        "batches": 1,
        "rows": 2,
    }
    assert closed == [True]


def test_provider_chunk_boundaries_do_not_change_public_batch_sizes(
    tmp_path, polars, monkeypatch
):
    path = tmp_path / "source.csv"
    frame = polars.DataFrame({"x": list(range(7)), "y": list(range(20, 27))})
    frame.write_csv(path)

    def collecting(reader, *, chunk_size, maintain_order, lazy, engine):
        projected = frame.select(reader.collect_schema().names())
        return iter([projected.slice(0, 2), projected.slice(2, 4), projected.slice(6)])

    monkeypatch.setattr(polars.LazyFrame, "collect_batches", collecting, raising=False)
    streamer = GafimeStreamer(path, y_col="y")
    frames = list(streamer.stream_frames(3, include_target=True))
    assert [part.height for part in frames] == [3, 3, 1]
    assert polars.concat(frames).equals(frame)
    assert [len(batch) for batch in streamer.stream(3)] == [3, 3, 1]
    assert [len(target) for _, target in streamer.stream_with_target(3)] == [3, 3, 1]
    assert benchmark_streaming(path, batch_size=3, n_batches=1) == {
        "batches": 1,
        "rows": 3,
    }


def test_frame_handoff_preserves_finite_source_values_for_checked_ingestion(
    tmp_path, polars
):
    path = tmp_path / "wide.parquet"
    polars.DataFrame({"x": [1e100], "y": [-1e100]}).write_parquet(path)
    streamer = GafimeStreamer(path, y_col="y", precision="mixed")
    frames = list(streamer.stream_frames(1, include_target=True))
    assert len(frames) == 1
    assert frames[0].dtypes == [polars.Float64, polars.Float64]
    assert frames[0].row(0) == (1e100, -1e100)


def test_empty_projection_and_lookup_errors_preserve_compatibility(tmp_path, polars):
    path = tmp_path / "source.csv"
    polars.DataFrame({"y": [0, 1, 1]}).write_csv(path)
    streamer = GafimeStreamer(path, y_col="y")
    assert list(streamer.stream(2)) == [[], []]
    assert list(streamer.stream_with_target(2)) == [
        ([[], []], [0.0, 1.0]),
        ([[]], [1.0]),
    ]
    with pytest.raises(polars.exceptions.DuplicateError, match="repeats"):
        list(GafimeStreamer(path, target_cols=["y"], y_col="y").stream_with_target(2))
    with pytest.raises(polars.exceptions.ColumnNotFoundError, match="bogus"):
        list(GafimeStreamer(path, target_cols=["bogus"]).stream_frames(2))
