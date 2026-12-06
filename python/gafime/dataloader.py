"""Polars-backed data loading for GAFIME's top-level API.

``gafime.dataload(path, target)`` reads a parquet/CSV/Arrow file with Polars,
preserves the source numeric dtype until ingest, and runs the engine. Polars is
the *external* loader; GAFIME still owns all compute memory internally. The
Polars import is lazy so importing this module never requires Polars. Package
metadata selects Polars 1.3+ on Python 3.10 and Polars 2.2+ on Python 3.11 and
newer, within the applicable major version.

Arrow transfers the source values to checked Rust acquisition independently of
the requested execution configuration. GAFIME owns the selected-profile numeric
snapshot; acquisition is not a promise of zero-copy resident storage.
"""

from __future__ import annotations

from contextlib import closing
from glob import has_magic
from pathlib import Path
from typing import Any, List, Sequence

from .config import EngineConfig
from .reporting import DiagnosticReport

_PARQUET = {".parquet", ".pq"}
_CSV = {".csv", ".tsv", ".txt"}
_IPC_SUFFIXES = frozenset({".ipc", ".arrow", ".feather"})
# Request about 8 MiB of maximum-width primitive values per collected batch.
_ARROW_BATCH_VALUES = 1 << 20
# CSV decoding can overlap the yielded batch with the parser's next batch.
# Request about 2 MiB of maximum-width payload to reduce that overlap.
_CSV_ARROW_BATCH_VALUES = 1 << 18


def _resolve_feature_columns(
    columns: Sequence[str],
    target: str,
    features: Sequence[str] | None,
) -> List[str]:
    """Pick the feature columns from a frame's schema (pure, Polars-free)."""
    if not isinstance(target, str):
        raise ValueError("target must name exactly one column")
    columns = list(columns)
    target_count = columns.count(target)
    if target_count == 0:
        raise ValueError(f"target column {target!r} not found in {columns}")
    if target_count != 1:
        raise ValueError(f"target column {target!r} must appear exactly once")
    if features is None:
        selected = [name for name in columns if name != target]
    else:
        missing = [name for name in features if name not in columns]
        if missing:
            raise ValueError(f"feature columns not found: {missing}")
        if target in features:
            raise ValueError(f"target {target!r} cannot also be a feature column")
        selected = list(features)
    if not selected:
        raise ValueError("no feature columns resolved (need at least one feature)")
    return selected


def _read_frame(path: Path, **read_kwargs: Any):
    """Read a file into a Polars DataFrame, dispatched by suffix."""
    import polars as pl

    suffix = path.suffix.lower()
    if suffix in _PARQUET:
        return pl.read_parquet(path, **read_kwargs)
    if suffix in _CSV:
        return pl.read_csv(path, **read_kwargs)
    if suffix in _IPC_SUFFIXES:
        return pl.read_ipc(path, **read_kwargs)
    raise ValueError(
        f"unsupported file type {suffix!r}; use parquet, csv, or arrow/ipc"
    )


def _load_paired_file(
    path: Path,
    config: EngineConfig,
    target: str,
    features: Sequence[str] | None,
) -> DiagnosticReport | None:
    import polars as pl

    from .io import GafimeStreamer
    from .v1_adapter import (
        _analyze_prepared_frame_acquisition,
        _load_boundary_for_backend,
        _native_arrow_columns_supported,
        _prepare_paired_frames_with_native_acquisition,
    )

    if not callable(getattr(pl.LazyFrame, "collect_batches", None)) or not callable(
        getattr(pl.DataFrame, "__arrow_c_stream__", None)
    ):
        return None
    boundary = _load_boundary_for_backend(config.backend)
    if not callable(getattr(boundary, "_acquire_paired_arrow_batches", None)):
        return None

    streamer = GafimeStreamer(path, precision=config.precision)
    schema = streamer._schema
    columns = [*_resolve_feature_columns(schema.names(), target, features), target]
    # A CSV projection can hide a parse error in an omitted column. Keep the
    # eager validator when the requested columns do not cover its full schema.
    is_csv = path.suffix.lower() == ".csv"
    if is_csv and len(set(columns)) != len(schema):
        return None
    dtypes = [schema[name] for name in columns]
    if not _native_arrow_columns_supported(dtypes):
        return None
    query = streamer._project_columns(columns)
    batch_values = _CSV_ARROW_BATCH_VALUES if is_csv else _ARROW_BATCH_VALUES
    batches = streamer._ordered_batches(query, max(1, batch_values // len(columns)))
    if batches is None:
        return None
    with closing(batches):
        prepared = _prepare_paired_frames_with_native_acquisition(
            config, boundary, batches, columns, dtypes
        )
    return _analyze_prepared_frame_acquisition(config, boundary, prepared)


def dataload(
    path: str | Path,
    target: str,
    features: Sequence[str] | None = None,
    *,
    config: EngineConfig | None = None,
    **read_kwargs: Any,
) -> DiagnosticReport:
    """Load a dataset with Polars and run GAFIME on it.

    Parameters
    ----------
    path: parquet, CSV/TSV/text, or Arrow-IPC/Feather file.
    target: name of the single target column.
    features: feature column names (default: every column except the target).
    config: engine configuration (default: ``EngineConfig()``).
    read_kwargs: forwarded to the matching Polars reader.

    Returns
    -------
    DiagnosticReport
        The same report produced by ``GafimeEngine(config).analyze``.

    Notes
    -----
    Source values are preserved until checked ingest into the selected resident
    dtype. Numeric Arrow batches feed the normal configured planner/executor
    without whole-dataset Python row materialization. Other compatible scalar
    types use bounded native acquisition. Missing/duplicate columns,
    unsupported suffixes, impossible precision/backend requests, and ordinary
    engine input failures are rejected rather than silently changing policy.
    """
    from .v1_adapter import (
        _analyze_prepared_frame_acquisition,
        _load_boundary_for_backend,
        _prepare_frames_with_native_acquisition,
        _validate_precision_config,
        analyze_arrow_with_v1_boundary,
    )

    effective_config = config or EngineConfig()
    # Validate the complete request before importing Polars, reading a file, or
    # coercing any values. In particular, explicit Metal mixed/fp64 requests
    # fail closed without an fp32 intermediate.
    _validate_precision_config(effective_config)

    path = Path(path)
    # Reader options belong to the eager Polars API. Only the default-options
    # single-file route can substitute the matching lazy reader.
    if (
        not read_kwargs
        and path.suffix.lower() in {".csv", ".parquet", *_IPC_SUFFIXES}
        and not has_magic(str(path))
        and path.is_file()
    ):
        paired = _load_paired_file(path, effective_config, target, features)
        if paired is not None:
            return paired
    frame = _read_frame(path, **read_kwargs)
    feature_cols = _resolve_feature_columns(frame.columns, target, features)

    # Preserve finite f64 values until checked ingest. A Polars Float32 cast
    # here would erase finite overflow by turning it into an allowed source
    # infinity. Preserve source chunks too: native acquisition consumes batches
    # incrementally, so a full-frame rechunk copy is not required here.
    # These are resolved literal names, not Polars expressions. ``select`` can
    # expand '*' / regex-like names and score the wrong columns; name indexing
    # preserves their order/chunks without starting an expression query planner.
    feature_frame = frame[feature_cols]
    target_frame = frame[[target]]

    boundary = _load_boundary_for_backend(effective_config.backend)
    if callable(getattr(boundary, "_acquire_arrow_input", None)):
        prepared = _prepare_frames_with_native_acquisition(
            effective_config, boundary, feature_frame, target_frame, feature_cols
        )
        # Native acquisition has finished and released its Arrow callbacks.
        # Nothing in preparation borrows these loader-owned frames. Drop every
        # local foreign owner before Core transpose / GPU upload / family
        # expansion so parsed input does not remain live throughout execution.
        del frame, feature_frame, target_frame
        return _analyze_prepared_frame_acquisition(effective_config, boundary, prepared)

    # Acquisition does not choose a separate CPU/no-significance execution policy.
    return analyze_arrow_with_v1_boundary(
        effective_config, feature_frame, target_frame, feature_cols
    )
