"""Polars streaming helpers for GAFIME's public file-input boundary.

The ordered batch path is selected by capability. Polars versions without
the batch API keep the sliced collection path.
"""

from __future__ import annotations

from contextlib import closing
from inspect import signature
from pathlib import Path
from typing import Generator, List, Optional, Union

from .dataloader import _IPC_SUFFIXES

try:
    import polars as pl
    from polars import selectors as cs
except ImportError:  # pragma: no cover - package metadata requires Polars
    pl = None


class GafimeStreamer:
    """Stream numeric CSV, Parquet or Arrow IPC batches through Polars.

    ``target_cols`` selects feature columns (the historical name is retained);
    otherwise every column except ``y_col`` is used.  ``precision`` controls
    the resident batch dtype: fp64 for ``fp64`` and fp32 for ``fp32``/``mixed``.
    The list interfaces retain the historical result shapes. ``stream_frames``
    yields Polars batches for numeric interchange. The streamer does not
    execute GAFIME or retain a backend session.
    """

    DEFAULT_VRAM_GB = 6.0
    VRAM_HEADROOM = 0.20
    BYTES_PER_FLOAT32 = 4
    BYTES_PER_FLOAT64 = 8

    def __init__(
        self,
        file_path: Union[str, Path],
        target_cols: Optional[List[str]] = None,
        y_col: Optional[str] = None,
        *,
        precision: str = "mixed",
    ) -> None:
        if pl is None:
            raise ImportError("Polars is required for GafimeStreamer.")
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        self.target_cols = target_cols
        self.y_col = y_col
        from ._precision import normalize_precision

        self.precision = normalize_precision(precision)
        self._lazy_df = self._create_lazy_reader()
        self._schema = self._lazy_df.collect_schema()
        self._all_columns = list(self._schema.names())
        self._feature_cols = (
            list(target_cols)
            if target_cols is not None
            else [column for column in self._all_columns if column != y_col]
        )
        self.n_features = len(self._feature_cols)
        self._total_rows: Optional[int] = None

    def _create_lazy_reader(self):
        suffix = self.file_path.suffix.lower()
        if suffix == ".parquet":
            return pl.scan_parquet(self.file_path)
        if suffix == ".csv":
            return pl.scan_csv(self.file_path)
        if suffix in _IPC_SUFFIXES:
            # Match the single file schema. Explicitly disable memory mapping
            # on Polars versions that still expose the option.
            parameters = signature(pl.scan_ipc).parameters
            options = {"hive_partitioning": False}
            if "memory_map" in parameters:
                options["memory_map"] = False
            if "glob" in parameters:
                options["glob"] = False
            return pl.scan_ipc(self.file_path, **options)
        raise ValueError("Unsupported file format. Use CSV, Parquet, or Arrow IPC.")

    @property
    def total_rows(self) -> int:
        """Return the lazily computed total input row count."""

        if self._total_rows is None:
            self._total_rows = int(self._lazy_df.select(pl.len()).collect().item())
        return self._total_rows

    def estimate_optimal_batch_size(
        self,
        vram_budget_gb: float = DEFAULT_VRAM_GB,
        include_output: bool = True,
        n_combos: int = 256,
    ) -> int:
        """Estimate a row batch size from a simple memory budget model.

        ``include_output`` adds ``n_combos`` result values per row in the
        selected public-result width.  The estimate is a convenience heuristic,
        not a device allocation guarantee, and is rounded to a minimum/multiple
        of 1024 rows.
        """

        usable_bytes = vram_budget_gb * (1024**3) * (1.0 - self.VRAM_HEADROOM)
        bytes_per_value = (
            self.BYTES_PER_FLOAT64
            if self.precision == "fp64"
            else self.BYTES_PER_FLOAT32
        )
        bytes_per_row = self.n_features * bytes_per_value
        if include_output:
            result_bytes = (
                self.BYTES_PER_FLOAT32
                if self.precision == "fp32"
                else self.BYTES_PER_FLOAT64
            )
            bytes_per_row += int(n_combos) * result_bytes
        return max(1024, int(usable_bytes / max(bytes_per_row, 1)) // 1024 * 1024)

    def stream(
        self,
        batch_size: Optional[int] = None,
        vram_budget_gb: float = DEFAULT_VRAM_GB,
    ) -> Generator[List[List[float]], None, None]:
        """Yield feature-only Python row batches in source order.

        An explicit ``batch_size`` must be positive. Invalid values fail before
        the source row count is evaluated or a batch is read.
        """

        with closing(self.stream_frames(batch_size, vram_budget_gb)) as batches:
            for frame in batches:
                yield self._frame_to_rows(
                    self._cast_resident(frame), self._feature_cols
                )

    def stream_with_target(
        self,
        batch_size: Optional[int] = None,
        vram_budget_gb: float = DEFAULT_VRAM_GB,
    ) -> Generator[tuple[List[List[float]], List[float]], None, None]:
        """Yield ``(features, target)`` row batches in source order.

        ``y_col`` must have been supplied at construction time. An explicit
        ``batch_size`` must be positive and is validated before reading.
        """
        if self.y_col is None:
            raise ValueError("y_col must be specified for stream_with_target().")
        with closing(
            self.stream_frames(batch_size, vram_budget_gb, include_target=True)
        ) as batches:
            for frame in batches:
                frame = self._cast_resident(frame)
                yield (
                    self._frame_to_rows(frame, self._feature_cols),
                    [float(value) for value in frame[self.y_col].to_list()],
                )

    def stream_frames(
        self,
        batch_size: Optional[int] = None,
        vram_budget_gb: float = DEFAULT_VRAM_GB,
        *,
        include_target: bool = False,
    ) -> Generator[pl.DataFrame, None, None]:
        """Yield Polars frames in source order with up to ``batch_size`` rows.

        When requested, the target is the last column in the same projection
        as the features. The file reader's inferred dtypes are preserved for
        checked ingestion. For a nonempty projection, only the final frame
        may have fewer rows than the requested size. Polars owns frame
        storage and parser buffering.
        """
        if batch_size is None:
            batch_size = self.estimate_optimal_batch_size(vram_budget_gb)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        columns = list(self._feature_cols)
        if include_target:
            if self.y_col is None:
                raise ValueError("y_col must be specified when include_target is true.")
            columns.append(self.y_col)
        reader = self._project_columns(columns)
        if columns:
            ordered = self._ordered_batches(reader, batch_size)
            if ordered is not None:
                with closing(ordered) as batches:
                    yield from self._bounded_frames(batches, columns, batch_size)
                return

        # Preserve sliced collection for old Polars and empty projections.
        total = self.total_rows
        for offset in range(0, total, batch_size):
            frame = reader.slice(offset, min(batch_size, total - offset)).collect()
            if columns and frame.columns != columns:
                raise ValueError("stream column layout changed")
            yield frame

    def _project_columns(self, columns: list[str]):
        if len(set(columns)) != len(columns):
            raise pl.exceptions.DuplicateError("stream projection repeats a column")
        missing = [name for name in columns if name not in self._all_columns]
        if missing:
            raise pl.exceptions.ColumnNotFoundError(
                f"stream columns not found: {missing}"
            )

        # One selector per column preserves caller order. The optional-name
        # form matches literal names even before Polars 1.x fixed strict
        # selectors interpreting '*' and regex-like strings as expressions.
        return self._lazy_df.select(
            [cs.by_name(name, require_all=False) for name in columns]
        )

    @staticmethod
    def _bounded_frames(batches, columns: List[str], batch_size: int):
        pending = []
        rows_pending = 0
        for frame in batches:
            if frame.columns != columns:
                raise ValueError("stream column layout changed")
            offset = 0
            while offset < frame.height:
                size = min(batch_size - rows_pending, frame.height - offset)
                pending.append(
                    frame if size == frame.height else frame.slice(offset, size)
                )
                offset += size
                rows_pending += size
                if rows_pending == batch_size:
                    output = (
                        pending[0]
                        if len(pending) == 1
                        else pl.concat(pending, rechunk=False)
                    )
                    pending = []
                    rows_pending = 0
                    yield output
        if pending:
            yield pending[0] if len(pending) == 1 else pl.concat(pending, rechunk=False)

    @staticmethod
    def _ordered_batches(reader, batch_size: int):
        collect = getattr(reader, "collect_batches", None)
        if not callable(collect):
            return None
        options = {
            "chunk_size": batch_size,
            "maintain_order": True,
            "lazy": True,
            "engine": "streaming",
        }
        try:
            signature(collect).bind(**options)
        except (TypeError, ValueError):
            return None

        def batches():
            iterator = collect(**options)
            try:
                for frame in iterator:
                    yield frame
            finally:
                stop = getattr(iterator, "stop", None)
                if not callable(stop):
                    stop = getattr(iterator, "close", None)
                if callable(stop):
                    stop()
                # Polars 1.44 and 2.2 stop producing when their iterator's
                # receiver is dropped. Release it even on a suspended read.
                del iterator

        return batches()

    @staticmethod
    def _frame_to_rows(frame, columns: List[str]) -> List[List[float]]:
        if not columns:
            return [[] for _ in range(frame.height)]
        return [[float(value) for value in row] for row in frame[columns].iter_rows()]

    def _cast_resident(self, frame):
        dtype = pl.Float64 if self.precision == "fp64" else pl.Float32
        return frame.cast(dtype)


def create_streamer(*args, **kwargs) -> GafimeStreamer:
    """Compatibility factory forwarding all arguments to ``GafimeStreamer``."""

    return GafimeStreamer(*args, **kwargs)


def benchmark_streaming(file_path, batch_size=None, n_batches=5):
    """Consume at most ``n_batches`` and return simple batch/row counts.

    This compatibility helper measures iteration shape only; it does not run a
    backend or make a performance claim. ``n_batches`` must be positive and is
    validated before the input is opened.
    """

    if n_batches <= 0:
        raise ValueError("n_batches must be positive.")
    streamer = GafimeStreamer(file_path)
    count = 0
    rows = 0
    with closing(streamer.stream(batch_size=batch_size)) as batches:
        for batch in batches:
            rows += len(batch)
            count += 1
            if count >= n_batches:
                break
    return {"batches": count, "rows": rows}


__all__ = ["GafimeStreamer", "benchmark_streaming", "create_streamer"]
