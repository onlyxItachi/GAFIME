from __future__ import annotations

import atexit
from array import array
from collections import OrderedDict
from dataclasses import KW_ONLY, dataclass, field, replace
import hashlib
import importlib
import math
import operator
import os
import sys
import threading
from types import ModuleType
from typing import Any, Iterable, List, Sequence

from ._payloads import discover_payloads
from ._precision import (
    backend_precision_error,
    normalize_precision,
)
from .config import ComputeBudget, EngineConfig
from .errors import V1UnsupportedError
from .reporting import (
    BackendInfo,
    Decision,
    DiagnosticReport,
    NativeContinuousInteractions,
    PermutationResult,
    StabilityResult,
)
from .reporting.report import _ReportFeatureNames


_BOUNDARY_MODULE_ENV = "GAFIME_V1_BOUNDARY_MODULE"
_BOUNDARY_MODULES = ("gafime.gafime_py", "gafime_py")
_ANALYZE_CACHE_ENV = "GAFIME_V1_ANALYZE_CACHE_SIZE"
_DEFAULT_ANALYZE_CACHE_SIZE = 2
_F32_MAX = float.fromhex("0x1.fffffep+127")
_PAYLOAD_SELECTION_ENV_VARS = (
    "GAFIME_CUDA_V1_LIB",
    "GAFIME_ROCM_V1_LIB",
    "GAFIME_METAL_V1_LIB",
    "GAFIME_METAL_V1_METALLIB",
)


@dataclass
class _AnalyzeCacheEntry:
    artifact: Any
    target_digest: bytes
    lock: threading.RLock = field(default_factory=threading.RLock)
    owner_thread: threading.Thread = field(default_factory=threading.current_thread)
    owner_thread_id: int = field(default_factory=threading.get_ident)


class _AnalyzeCacheState:
    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[Any, ...], _AnalyzeCacheEntry] = OrderedDict()

    def close(self, *, owner_thread_teardown: bool = False) -> None:
        entries = list(self.entries.values())
        self.entries.clear()
        _close_analyze_cache_entries(
            entries,
            suppress=True,
            owner_thread_teardown=owner_thread_teardown,
        )

    def __del__(self) -> None:
        try:
            # CPython clears threading.local values on the owning OS thread
            # after replacing its Thread object with a _DummyThread.
            self.close(owner_thread_teardown=True)
        except BaseException:
            pass


class _AnalyzeCacheLocal(threading.local):
    def __init__(self) -> None:
        self.state = _AnalyzeCacheState()


@dataclass
class _CachedCoercedInput:
    features: Any
    target: Any
    rows: int
    cols: int
    feature_names: List[str]
    precision: str
    feature_digest: bytes | None
    target_digest: bytes | None
    feature_snapshot: bytes | None = None
    target_snapshot: bytes | None = None

    def feature_list(self) -> List[float]:
        return _numeric_storage_to_list(self.features)

    def target_list(self) -> List[float]:
        return _numeric_storage_to_list(self.target)

    def feature_bytes(self) -> bytes:
        if self.feature_snapshot is not None:
            return self.feature_snapshot
        return _numeric_storage_to_le_bytes(self.features, self.precision)

    def target_bytes(self) -> bytes:
        if self.target_snapshot is not None:
            return self.target_snapshot
        return _numeric_storage_to_le_bytes(self.target, self.precision)


@dataclass
class _CachedAcquiredInput:
    """Metadata for one immutable, native-owned acquisition.

    The handle is consumed on a miss or target replacement. Only its compact
    fingerprints cross into the Python cache; numeric storage never does.
    """

    native_input: object
    rows: int
    cols: int
    feature_names: List[str]
    precision: str
    feature_digest: bytes
    target_digest: bytes


_ANALYZE_CACHE_LOCAL = _AnalyzeCacheLocal()


def _current_analyze_cache() -> OrderedDict[tuple[Any, ...], _AnalyzeCacheEntry]:
    return _ANALYZE_CACHE_LOCAL.state.entries


def analyze_with_v1_boundary(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None = None,
) -> DiagnosticReport:
    _validate_precision_config(config)
    if _continuous_analyze_cache_enabled(config):
        return _analyze_continuous_with_resident_cache(config, X, y, feature_names)
    if (
        not config.enable_time_series_functions
        and not config.enable_decision_path_functions
    ):
        report = _analyze_continuous_one_shot(config, X, y, feature_names)
        if report is not None:
            return report
    artifact = compile_with_v1_boundary(config, X, y, feature_names)
    try:
        return artifact.analyze()
    finally:
        artifact.close()


def _analyze_continuous_one_shot(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None,
) -> DiagnosticReport | None:
    """Execute stateless eager analysis without constructing a Python artifact.

    Older custom boundary modules may expose only ``compile_continuous``; they
    retain the compatibility path above. The shipped Rust boundary exposes this
    dedicated one-shot entrypoint.
    """
    boundary = _load_boundary_for_backend(config.backend)
    analyze_buffers = getattr(boundary, "analyze_continuous_buffers", None)
    if callable(analyze_buffers):
        coerced = _coerce_row_major_f32_for_cache(
            X, y, feature_names, precision=config.precision
        )
        native_report = analyze_buffers(
            _config_payload(config),
            coerced.feature_bytes(),
            coerced.target_bytes(),
            rows=coerced.rows,
            cols=coerced.cols,
        )
        return _diagnostic_from_native_report(
            config,
            native_report,
            coerced.feature_names,
            _continuous_cap_warnings(config, coerced.cols),
        )
    analyze = getattr(boundary, "analyze_continuous", None)
    if not callable(analyze):
        return None
    nested_shape = _native_nested_shape(X, y, feature_names, precision=config.precision)
    analyze_rows = getattr(boundary, "analyze_continuous_rows", None)
    if nested_shape is not None and callable(analyze_rows):
        _, cols, names = nested_shape
        try:
            native_report = analyze_rows(_config_payload(config), X, y)
        except (TypeError, OverflowError) as exc:
            raise ValueError(
                "X and y must contain values representable in "
                f"precision={config.precision!r}."
            ) from exc
        return _diagnostic_from_native_report(
            config,
            native_report,
            names,
            _continuous_cap_warnings(config, cols),
        )
    features, target, rows, cols, names = _coerce_row_major_f32(
        X, y, feature_names, precision=config.precision
    )
    native_report = analyze(
        _config_payload(config),
        features,
        target,
        rows=rows,
        cols=cols,
    )
    return _diagnostic_from_native_report(
        config,
        native_report,
        names,
        _continuous_cap_warnings(config, cols),
    )


def _continuous_analyze_cache_enabled(config: EngineConfig) -> bool:
    capacity = _analyze_cache_capacity()
    if capacity <= 0:
        _evict_analyze_cache_if_disabled()
        return False
    if config.enable_time_series_functions or config.enable_decision_path_functions:
        return False
    if not bool(config.budget.keep_in_vram):
        return False
    return True


def _analyze_continuous_with_resident_cache(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None,
) -> DiagnosticReport:
    boundary = _load_boundary_for_backend(config.backend)
    native = _try_acquire_contiguous_numpy_input(config, boundary, X, y, feature_names)
    if native is not None:
        payload, acquired = native
        return _analyze_continuous_resident_input(
            config, boundary, acquired, payload=payload
        )
    coerced = _coerce_row_major_f32_for_cache(
        X,
        y,
        feature_names,
        precision=config.precision,
        include_digests=True,
    )
    return _analyze_continuous_resident_input(config, boundary, coerced)


def _try_acquire_contiguous_numpy_input(
    config: EngineConfig,
    boundary: ModuleType,
    X: object,
    y: object,
    feature_names: Iterable[str] | None,
) -> tuple[dict[str, object], _CachedAcquiredInput] | None:
    acquire = getattr(boundary, "_acquire_contiguous_float_buffers", None)
    if not callable(acquire) or not callable(
        getattr(boundary, "_compile_acquired_continuous", None)
    ):
        return None
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        return None
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None
    dtype = np.dtype("float64" if config.precision == "fp64" else "float32")
    # Exact ndarray types prevent array overrides from executing between the
    # eligibility check and native capture. The buffer validates its own layout.
    if (
        type(X) is not np.ndarray
        or type(y) is not np.ndarray
        or X.ndim != 2
        or y.shape != (X.shape[0],)
        or 0 in X.shape
        or X.dtype != dtype
        or y.dtype != dtype
        or not X.flags.c_contiguous
        or not y.flags.c_contiguous
        or not X.flags.aligned
        or not y.flags.aligned
    ):
        return None

    payload = _config_payload(config)
    acquired = acquire(payload, X, y)
    # Names are caller-controlled and may execute Python code. Convert them only
    # after the numeric buffers have been captured into the owned state.
    names = _coerce_feature_names(feature_names, int(acquired.cols))
    return payload, _cached_acquired_input(acquired, names, config.precision)


def _analyze_continuous_resident_input(
    config: EngineConfig,
    boundary: ModuleType,
    coerced: _CachedCoercedInput | _CachedAcquiredInput,
    *,
    payload: dict[str, object] | None = None,
) -> DiagnosticReport:
    """Reuse the existing LRU with either transport or native-owned input.

    Both fingerprints bind the validated snapshot actually used by execution.
    Acquisition changes do not introduce a second cache or backend policy.
    """
    assert coerced.feature_digest is not None
    assert coerced.target_digest is not None
    if payload is None:
        payload = _config_payload(config)
    cache_payload = payload
    if config.random_seed is None:
        cache_payload = {**payload, "random_seed": None}
    # Resident feature storage is keyed by content plus the selected Python/native
    # boundary, payload environment, and execution configuration; Python object
    # identity would miss in-place mutations. The target digest is deliberately
    # separate: target-only changes reuse the feature matrix through update_target.
    cache_key = (
        id(boundary),
        str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
        _payload_selection_identity(),
        _freeze_cache_value(cache_payload),
        tuple(coerced.feature_names),
        int(coerced.rows),
        int(coerced.cols),
        coerced.feature_digest,
    )
    cache = _current_analyze_cache()

    entry = cache.get(cache_key)
    if entry is not None:
        cache.move_to_end(cache_key)
    _close_analyze_cache_entries(_prune_analyze_cache(cache))

    if entry is not None:
        try:
            with entry.lock:
                if entry.owner_thread is not threading.current_thread():
                    raise RuntimeError(
                        "resident GAFIME artifacts are thread-affine and cannot "
                        "be reused from another thread."
                    )
                if getattr(entry.artifact, "_closed", False):
                    entry = None
                else:
                    if entry.target_digest != coerced.target_digest:
                        if isinstance(coerced, _CachedAcquiredInput):
                            entry.artifact._update_target_from_acquired(
                                coerced.native_input
                            )
                        else:
                            entry.artifact._update_target_from_cache(coerced)
                        entry.target_digest = coerced.target_digest
                    return entry.artifact.analyze()
        except BaseException:
            if cache.get(cache_key) is entry:
                cache.pop(cache_key)
            if entry is not None:
                _close_analyze_cache_entries([entry], suppress=True)
            raise

        if entry is None:
            stale = cache.get(cache_key)
            if stale is not None and getattr(stale.artifact, "_closed", False):
                cache.pop(cache_key)

    compile_buffers = getattr(boundary, "compile_continuous_buffers", None)
    if isinstance(coerced, _CachedAcquiredInput):
        handle = boundary._compile_acquired_continuous(payload, coerced.native_input)
    elif callable(compile_buffers):
        handle = compile_buffers(
            payload,
            coerced.feature_bytes(),
            coerced.target_bytes(),
            rows=coerced.rows,
            cols=coerced.cols,
        )
    else:
        handle = boundary.compile_continuous(
            payload,
            coerced.feature_list(),
            coerced.target_list(),
            rows=coerced.rows,
            cols=coerced.cols,
        )
    artifact = NativeCompiledGafime(
        config=config,
        feature_names=coerced.feature_names,
        native_handle=handle,
        boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
        export=False,
        warnings=_continuous_cap_warnings(config, coerced.cols),
    )
    try:
        report = artifact.analyze()
    except BaseException:
        try:
            artifact.close()
        except BaseException:
            pass
        raise

    new_entry = _AnalyzeCacheEntry(
        artifact=artifact,
        target_digest=coerced.target_digest,
    )
    previous = cache.pop(cache_key, None)
    cache[cache_key] = new_entry
    evicted = _prune_analyze_cache(cache)
    if previous is not None:
        _close_analyze_cache_entry(previous)
    _close_analyze_cache_entries(evicted)
    return report


def _close_analyze_cache_entry(
    entry: _AnalyzeCacheEntry, *, owner_thread_teardown: bool = False
) -> None:
    if owner_thread_teardown:
        if entry.owner_thread_id != threading.get_ident():
            raise RuntimeError(
                "resident GAFIME artifacts must be closed by their owning thread."
            )
    elif entry.owner_thread is not threading.current_thread():
        raise RuntimeError(
            "resident GAFIME artifacts must be closed by their owning thread."
        )
    with entry.lock:
        if owner_thread_teardown:
            close = getattr(entry.artifact, "_close_from_owner_thread_teardown", None)
            if callable(close):
                close()
                return
        entry.artifact.close()


def _close_analyze_cache_entries(
    entries: Iterable[_AnalyzeCacheEntry],
    *,
    suppress: bool = False,
    owner_thread_teardown: bool = False,
) -> None:
    first_error: BaseException | None = None
    for entry in entries:
        try:
            _close_analyze_cache_entry(
                entry, owner_thread_teardown=owner_thread_teardown
            )
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None and not suppress:
        raise first_error


def _analyze_cache_capacity() -> int:
    raw = os.environ.get(_ANALYZE_CACHE_ENV)
    if raw is None:
        return _DEFAULT_ANALYZE_CACHE_SIZE
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_ANALYZE_CACHE_SIZE


def _prune_analyze_cache(
    cache: OrderedDict[tuple[Any, ...], _AnalyzeCacheEntry],
) -> List[_AnalyzeCacheEntry]:
    evicted: List[_AnalyzeCacheEntry] = []
    capacity = _analyze_cache_capacity()
    while len(cache) > capacity:
        _, entry = cache.popitem(last=False)
        evicted.append(entry)
    return evicted


def _evict_analyze_cache_if_disabled() -> None:
    if _analyze_cache_capacity() > 0:
        return
    cache = _current_analyze_cache()
    entries = list(cache.values())
    cache.clear()
    _close_analyze_cache_entries(entries)


def _numeric_array_digest(values: array, precision: str) -> bytes:
    if sys.byteorder == "little":
        return _numeric_buffer_digest(
            len(values), memoryview(values).cast("B"), precision
        )
    packed = array(values.typecode, values)
    packed.byteswap()
    return _numeric_buffer_digest(len(packed), memoryview(packed).cast("B"), precision)


def _numeric_buffer_digest(
    count: int, data: bytes | memoryview, precision: str
) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(normalize_precision(precision).encode("ascii"))
    digest.update(b"\0")
    digest.update(int(count).to_bytes(8, "little", signed=False))
    digest.update(data)
    return digest.digest()


def _append_numeric(values: array, value: object, label: str, precision: str) -> None:
    out = _finite_for_precision(value, label, precision)
    try:
        values.append(out)
    except OverflowError as exc:
        raise ValueError(
            f"{label} contains a value outside {precision} storage range."
        ) from exc
    if math.isfinite(out) and not math.isfinite(values[-1]):
        values.pop()
        raise ValueError(
            f"{label} contains a value that is non-finite after {precision} conversion."
        )


def _continuous_cap_warnings(config: EngineConfig, cols: int) -> List[str]:
    budget = config.budget
    # Keep the recurrence in unbounded Python integers even if the shape
    # came from a fixed-width integer scalar.
    candidate_cols = operator.index(_feature_candidate_count(cols, budget))
    max_per_arity = int(budget.max_combinations_per_k)
    warnings: List[str] = []
    if (
        budget.max_feature_candidate == -1
        and candidate_cols < cols
        and candidate_cols == 1_024
    ):
        warnings.append(
            "max_feature_candidate=-1 without explicit limits; "
            "applying practical safety cap of 1024 features."
        )
    max_arity = int(budget.max_comb_size)
    top_features = int(budget.top_features_for_higher_k)
    if top_features < 1 and max_arity > 1:
        warnings.append(
            "top_features_for_higher_k < 1; higher-order combos will be empty."
        )
    if max_arity > candidate_cols:
        warnings.append("max_comb_size exceeds feature count; will cap to n_features.")
    if candidate_cols > max_per_arity:
        warnings.append("Unary combinations capped by max_combinations_per_k.")

    top_features = max(0, top_features)
    if max_arity < 2 or max_per_arity < 1 or top_features < 2:
        return warnings

    # Binomial coefficients rise to the middle, then mirror. Once k
    # reaches the inclusive warning threshold, so does every arity up to
    # n - k. Stop before constructing enormous middle coefficients.
    n = min(candidate_cols, max_per_arity, top_features)
    count = 1
    for k in range(1, min(max_arity, n // 2) + 1):
        count = count * (n - k + 1) // k
        if count >= max_per_arity:
            for arity in range(max(2, k), min(max_arity, n - k) + 1):
                warnings.append(
                    f"k={arity} combinations capped by max_combinations_per_k."
                )
            break
    return warnings


def _feature_candidate_count(cols: int, budget: ComputeBudget) -> int:
    value = budget.max_feature_candidate
    if value is None:
        return cols
    value = int(value)
    if value < -1:
        raise ValueError(
            "max_feature_candidate must be >= 0 or -1 for power-user mode."
        )
    if value >= 0:
        return min(cols, value)
    defaults = ComputeBudget()
    explicit_limits = any(
        getattr(budget, name) != getattr(defaults, name)
        for name in (
            "max_comb_size",
            "max_combinations_per_k",
            "top_features_for_higher_k",
            "max_time_series_candidates",
            "top_k_features_for_time_series",
        )
    )
    return cols if explicit_limits else min(cols, 1_024)


def _payload_selection_identity() -> tuple[tuple[str, str | None], ...]:
    return tuple((name, os.environ.get(name)) for name in _PAYLOAD_SELECTION_ENV_VARS)


def _freeze_cache_value(value: object) -> object:
    if isinstance(value, dict):
        return tuple(
            (str(key), _freeze_cache_value(item)) for key, item in sorted(value.items())
        )
    if isinstance(value, list):
        return tuple(_freeze_cache_value(item) for item in value)
    return value


def _clear_analyze_cache_for_tests() -> None:
    _ANALYZE_CACHE_LOCAL.state.close()


atexit.register(_clear_analyze_cache_for_tests)


def analyze_time_series_with_v1_boundary(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None = None,
) -> DiagnosticReport:
    """Analyze the time_series family through the native expand+mine path."""
    _validate_precision_config(config)
    boundary = _load_boundary_for_backend(config.backend)
    if not hasattr(boundary, "analyze_time_series"):
        raise V1UnsupportedError("native boundary lacks analyze_time_series")
    features, target, rows, cols, names = _coerce_row_major_f32(
        X, y, feature_names, precision=config.precision
    )
    payload = _config_payload(
        config
        if config.enable_decision_path_functions
        else replace(config, enable_time_series_functions=False)
    )
    native_report, all_names = boundary.analyze_time_series(
        payload,
        features,
        target,
        rows,
        cols,
        names,
        [int(lag) for lag in config.time_series_lags],
        [int(window) for window in config.time_series_windows],
        True,
    )
    generated_start = _generated_feature_start(config, cols, len(all_names))
    return _diagnostic_from_native_report(
        config,
        native_report,
        list(all_names),
        _generated_warnings("time_series", len(all_names), generated_start),
        generated_feature_start=generated_start,
    )


def analyze_decision_path_with_v1_boundary(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None = None,
) -> DiagnosticReport:
    """Analyze the decision_path family through native discovery and scoring."""
    _validate_precision_config(config)
    _validate_decision_path_config(config)
    boundary = _load_boundary_for_backend(config.backend)
    if not hasattr(boundary, "analyze_decision_path"):
        raise V1UnsupportedError("native boundary lacks analyze_decision_path")
    features, target, rows, cols, names = _coerce_row_major_f32(
        X, y, feature_names, precision=config.precision
    )
    payload = _config_payload(
        config
        if config.enable_time_series_functions
        else replace(config, enable_decision_path_functions=False)
    )
    native_report, all_names = boundary.analyze_decision_path(
        payload,
        features,
        target,
        rows,
        cols,
        names,
        int(config.decision_path_max_depth),
        int(config.decision_path_rounds),
        int(config.decision_path_max_paths),
        int(config.decision_path_max_bins),
        int(config.decision_path_min_leaf),
        float(config.decision_path_learning_rate),
    )
    generated_start = _generated_feature_start(config, cols, len(all_names))
    return _diagnostic_from_native_report(
        config,
        native_report,
        list(all_names),
        _generated_warnings("decision_path", len(all_names), generated_start),
        generated_feature_start=generated_start,
    )


def compile_with_v1_boundary(
    config: EngineConfig,
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None = None,
    *,
    flags=None,
) -> "NativeCompiledGafime":
    _validate_precision_config(config)
    graph, export = _compile_flag_values(flags)
    _validate_graph_request(config, graph)
    if config.enable_decision_path_functions:
        _validate_decision_path_config(config)
    compile_flags = {
        "graph": graph,
        "export": export,
    }

    boundary = _load_boundary_for_backend(config.backend)
    if (
        not config.enable_time_series_functions
        and not config.enable_decision_path_functions
    ):
        compile_buffers = getattr(boundary, "compile_continuous_buffers", None)
        if callable(compile_buffers):
            coerced = _coerce_row_major_f32_for_cache(
                X, y, feature_names, precision=config.precision
            )
            payload = _config_payload(config)
            payload["compile_flags"] = compile_flags
            handle = compile_buffers(
                payload,
                coerced.feature_bytes(),
                coerced.target_bytes(),
                rows=coerced.rows,
                cols=coerced.cols,
            )
            if graph:
                _require_native_graph_activation(handle)
            return NativeCompiledGafime(
                config=config,
                feature_names=coerced.feature_names,
                native_handle=handle,
                boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
                graph_requested=graph,
                export=export,
                warnings=_continuous_cap_warnings(config, coerced.cols),
            )
        nested_shape = _native_nested_shape(
            X, y, feature_names, precision=config.precision
        )
        compile_rows = getattr(boundary, "compile_continuous_rows", None)
        if nested_shape is not None and callable(compile_rows):
            _, cols, names = nested_shape
            payload = _config_payload(config)
            payload["compile_flags"] = compile_flags
            try:
                handle = compile_rows(payload, X, y)
            except (TypeError, OverflowError) as exc:
                raise ValueError(
                    f"X and y must contain values representable in precision={config.precision!r}."
                ) from exc
            if graph:
                _require_native_graph_activation(handle)
            return NativeCompiledGafime(
                config=config,
                feature_names=names,
                native_handle=handle,
                boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
                graph_requested=graph,
                export=export,
                warnings=_continuous_cap_warnings(config, cols),
            )

    features, target, rows, cols, names = _coerce_row_major_f32(
        X, y, feature_names, precision=config.precision
    )
    generated_feature_start = None
    if config.enable_time_series_functions:
        if not hasattr(boundary, "compile_time_series"):
            raise V1UnsupportedError("native boundary lacks compile_time_series")
        payload = _config_payload(
            config
            if config.enable_decision_path_functions
            else replace(config, enable_time_series_functions=False)
        )
        payload["compile_flags"] = compile_flags
        handle, all_names = boundary.compile_time_series(
            payload,
            features,
            target,
            rows,
            cols,
            names,
            [int(lag) for lag in config.time_series_lags],
            [int(window) for window in config.time_series_windows],
            True,
        )
        names = list(all_names)
        generated_feature_start = _generated_feature_start(config, cols, len(names))
        warnings = _generated_warnings(
            "time_series", len(names), generated_feature_start
        )
    elif config.enable_decision_path_functions:
        if not hasattr(boundary, "compile_decision_path"):
            raise V1UnsupportedError("native boundary lacks compile_decision_path")
        payload = _config_payload(
            config
            if config.enable_time_series_functions
            else replace(config, enable_decision_path_functions=False)
        )
        payload["compile_flags"] = compile_flags
        handle, all_names = boundary.compile_decision_path(
            payload,
            features,
            target,
            rows,
            cols,
            names,
            int(config.decision_path_max_depth),
            int(config.decision_path_rounds),
            int(config.decision_path_max_paths),
            int(config.decision_path_max_bins),
            int(config.decision_path_min_leaf),
            float(config.decision_path_learning_rate),
        )
        names = list(all_names)
        generated_feature_start = _generated_feature_start(config, cols, len(names))
        warnings = _generated_warnings(
            "decision_path", len(names), generated_feature_start
        )
    else:
        payload = _config_payload(config)
        payload["compile_flags"] = compile_flags
        handle = boundary.compile_continuous(
            payload,
            features,
            target,
            rows=rows,
            cols=cols,
        )
        warnings = _continuous_cap_warnings(config, cols)
    if graph:
        _require_native_graph_activation(handle)
    return NativeCompiledGafime(
        config=config,
        feature_names=names,
        native_handle=handle,
        boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
        graph_requested=graph,
        export=export,
        warnings=warnings,
        _generated_feature_start=generated_feature_start,
    )


_METRIC_IDS = {"pearson": 1, "spearman": 2, "mutual_info": 3, "r2": 4}


def _validate_decision_path_config(config: EngineConfig) -> None:
    if config.decision_path_max_depth < 1:
        raise ValueError("decision_path_max_depth must be >= 1.")
    if config.decision_path_rounds < 1:
        raise ValueError("decision_path_rounds must be >= 1.")
    if config.decision_path_max_paths < 1:
        raise ValueError("decision_path_max_paths must be >= 1.")
    if config.decision_path_max_bins < 0:
        raise ValueError(
            "decision_path_max_bins must be >= 0; use 0 for exhaustive splits."
        )
    if config.decision_path_min_leaf < 1:
        raise ValueError("decision_path_min_leaf must be >= 1.")
    if config.decision_path_learning_rate <= 0:
        raise ValueError("decision_path_learning_rate must be > 0.")
    if config.decision_path_top_k_features < 0:
        raise ValueError("decision_path_top_k_features must be >= 0.")


def _decision_path_params_for_combo(
    native_report: object,
    combo: Sequence[int],
    native_candidate_id: int,
    candidate_id: str,
) -> dict[str, object]:
    if len(combo) != 1:
        return {}
    getter = getattr(native_report, "decision_path_params", None)
    if not callable(getter):
        return {}
    native_params = getter(int(combo[0]))
    if native_params is None:
        return {}
    params = dict(native_params)
    params["native_candidate_id"] = int(native_candidate_id)
    params["candidate_id"] = str(candidate_id)
    return params


class _NativeDecisionPathInteractions(NativeContinuousInteractions):
    def _result_from_components(
        self,
        combo_values,
        metric_values,
        native_candidate_id,
        *,
        source_index: int,
        diagnostic=None,
    ):
        result = super()._result_from_components(
            combo_values,
            metric_values,
            native_candidate_id,
            source_index=source_index,
            diagnostic=diagnostic,
        )
        if result.family != "decision_path":
            return result
        params = _decision_path_params_for_combo(
            self._native_report,
            result.combo,
            int(native_candidate_id),
            result.candidate_id,
        )
        return replace(result, params=params)


def _native_interactions(
    config: EngineConfig,
    native_report: object,
    feature_names: Sequence[str],
    *,
    generated_feature_start: int | None = None,
) -> NativeContinuousInteractions:
    interaction_type = (
        _NativeDecisionPathInteractions
        if config.enable_decision_path_functions
        else NativeContinuousInteractions
    )
    return interaction_type(
        native_report,
        feature_names,
        config.metric_names,
        precision=getattr(native_report, "precision", config.precision),
        generated_feature_start=generated_feature_start,
        generated_family=_generated_family(config)
        if generated_feature_start is not None
        else None,
    )


def _generated_family(config: EngineConfig) -> str | None:
    if config.enable_decision_path_functions:
        return "decision_path"
    if config.enable_time_series_functions:
        return "time_series"
    return None


def _generated_warnings(
    family: str, expanded: int, generated_start: int | None
) -> list[str]:
    # The native expansion retains the eligible prefix of the source matrix.
    # A capped prefix may be shorter than the input even after expansion.
    base = expanded if generated_start is None else generated_start
    if family == "time_series":
        return [f"time_series expanded {base} base features to {expanded}."]
    return [
        f"decision_path discovered {expanded - base} conjunction path(s) from {base} features."
    ]


def _generated_feature_start(
    config: EngineConfig,
    source_feature_count: int,
    expanded_feature_count: int,
) -> int | None:
    if _generated_family(config) is None:
        return None
    base_count = _feature_candidate_count(source_feature_count, config.budget)
    if base_count == 0 or expanded_feature_count <= base_count:
        return None
    return base_count


def _family_for_combo(
    config: EngineConfig,
    combo: Sequence[int],
    generated_feature_start: int | None,
) -> str:
    generated_family = _generated_family(config)
    if generated_family is not None and generated_feature_start is not None:
        if any(index >= generated_feature_start for index in combo):
            return generated_family
    return "interaction"


def _diagnostic_from_native_report(
    config: EngineConfig,
    native_report: Any,
    feature_names: Sequence[str],
    warnings: Sequence[str],
    *,
    generated_feature_start: int | None = None,
) -> DiagnosticReport:
    # Keep the public list mutable and isolated from lazy rows and
    # significance. Snapshot the same names only once per native result.
    snapshot = _ReportFeatureNames(feature_names)
    interactions = _native_interactions(
        config,
        native_report,
        snapshot,
        generated_feature_start=generated_feature_start,
    )
    stability, permutations, decision = _significance_from_native(
        native_report,
        snapshot,
        config,
        generated_feature_start=interactions._generated_feature_start,
    )
    report_warnings = list(warnings)
    if bool(getattr(native_report, "interaction_diagnostics_available", False)):
        affected = getattr(native_report, "interaction_overflow_candidate_count", None)
        maximum = getattr(native_report, "interaction_overflow_max_rows", None)
        if affected is None or maximum is None:
            native_diagnostics = getattr(native_report, "interaction_diagnostics", None)
            overflow_counts = (
                [int(item[0]) for item in native_diagnostics]
                if native_diagnostics is not None
                else []
            )
            affected = sum(count > 0 for count in overflow_counts)
            maximum = max(overflow_counts, default=0)
        affected = int(affected)
        maximum = int(maximum)
        if affected:
            report_warnings.append(
                f"Finite-input {config.precision} interaction materialization overflowed for "
                f"{affected} surfaced candidate(s); the worst candidate lost "
                f"{maximum} of {int(getattr(native_report, 'rows', 0))} sample rows. "
                "Scores cannot recover those values; inspect "
                "InteractionResult.interaction_overflow_rows."
            )
    return DiagnosticReport(
        config=config,
        feature_names=list(snapshot),
        interactions=interactions,
        stability=stability,
        permutations=permutations,
        warnings=report_warnings,
        decision=decision,
        backend=_backend_info(native_report, config),
    )


def analyze_arrow_with_v1_boundary(
    config: EngineConfig,
    feature_frame: object,
    target_frame: object,
    feature_names: Sequence[str],
) -> DiagnosticReport:
    """Acquire frame values natively, then use the normal configured executor.

    Arrow is an acquisition protocol, not a backend or significance policy.
    Ordinary numeric columns use checked native Arrow acquisition. Unusual
    compatible scalar types use a bounded native row iterator instead. Older
    custom boundary modules retain their existing compatibility route.
    """
    _validate_precision_config(config)
    boundary = _load_boundary_for_backend(config.backend)
    if callable(getattr(boundary, "_acquire_arrow_input", None)):
        return _analyze_frames_with_native_acquisition(
            config, boundary, feature_frame, target_frame, feature_names
        )
    target = _validate_arrow_target_frame(target_frame)
    if (
        _raw_arrow_config_supported(config)
        and _raw_arrow_dtypes_supported(config.precision, feature_frame, target_frame)
        and hasattr(boundary, "analyze_continuous_arrow")
    ):
        try:
            metric_ids = [_METRIC_IDS[str(name)] for name in config.metric_names]
        except KeyError as exc:
            raise ValueError(f"unsupported metric for Arrow ingest: {exc}") from exc
        # Reuse the ordinary config path's per-analysis entropy policy. The
        # native parser retains every word of arbitrary-size Python integers.
        random_seed = _config_payload(config)["random_seed"]
        # Older custom boundaries still require one batch. Do not impose their
        # rechunk copy on the current incremental acquisition path above.
        feature_rechunk = getattr(feature_frame, "rechunk", None)
        target_rechunk = getattr(target_frame, "rechunk", None)
        legacy_features = (
            feature_rechunk() if callable(feature_rechunk) else feature_frame
        )
        legacy_target = target_rechunk() if callable(target_rechunk) else target_frame
        native_report = boundary.analyze_continuous_arrow(
            legacy_features,
            legacy_target,
            precision=config.precision,
            max_arity=int(config.budget.max_comb_size),
            max_combinations_per_k=int(config.budget.max_combinations_per_k),
            metric_ids=metric_ids,
            random_seed=random_seed,
        )
        report = _diagnostic_from_native_report(
            config,
            native_report,
            feature_names,
            _continuous_cap_warnings(config, len(feature_names)),
        )
        report.decision = Decision(
            bool(report.interactions), "v1 continuous Arrow ingest path executed."
        )
        return report

    iter_rows = getattr(feature_frame, "iter_rows", None)
    if not callable(iter_rows):
        raise V1UnsupportedError(
            "configured Arrow analysis requires a frame exposing iter_rows(); "
            "the raw Arrow shortcut cannot honor this EngineConfig."
        )
    rows = iter_rows()
    if config.enable_time_series_functions:
        return analyze_time_series_with_v1_boundary(config, rows, target, feature_names)
    if config.enable_decision_path_functions:
        return analyze_decision_path_with_v1_boundary(
            config, rows, target, feature_names
        )
    return analyze_with_v1_boundary(config, rows, target, feature_names)


@dataclass
class _PreparedFrameAcquisition:
    payload: dict[str, object]
    acquired: object
    names: List[str]
    legacy_arrow_report: bool


def _frame_execution_payload(config: EngineConfig) -> dict[str, object]:
    if config.enable_decision_path_functions:
        _validate_decision_path_config(config)
    # Existing family entrypoints receive the continuous execution config and
    # their own descriptors. Preserve that split, including rejection when both
    # families are requested, rather than adding an Arrow-specific planner.
    execution_config = config
    if (
        config.enable_time_series_functions
        and not config.enable_decision_path_functions
    ):
        execution_config = replace(config, enable_time_series_functions=False)
    elif (
        config.enable_decision_path_functions
        and not config.enable_time_series_functions
    ):
        execution_config = replace(config, enable_decision_path_functions=False)
    return _config_payload(execution_config)


def _prepare_paired_frames_with_native_acquisition(
    config: EngineConfig,
    boundary: ModuleType,
    batches: object,
    columns: list[str],
    dtypes: Sequence[object],
) -> _PreparedFrameAcquisition:
    payload = _frame_execution_payload(config)
    acquired = boundary._acquire_paired_arrow_batches(payload, batches, columns)
    names = _coerce_feature_names(columns[:-1], int(acquired.cols))
    legacy_arrow_report = _raw_arrow_config_supported(
        config
    ) and _raw_arrow_columns_supported(config.precision, dtypes)
    return _PreparedFrameAcquisition(payload, acquired, names, legacy_arrow_report)


def _prepare_frames_with_native_acquisition(
    config: EngineConfig,
    boundary: ModuleType,
    feature_frame: object,
    target_frame: object,
    feature_names: Sequence[str],
) -> _PreparedFrameAcquisition:
    payload = _frame_execution_payload(config)
    if _native_arrow_dtypes_supported(feature_frame, target_frame):
        # Frame height is allocation metadata only; Rust still validates the
        # complete stream counts before publishing the owned acquisition.
        expected_rows = getattr(feature_frame, "height", None)
        acquired = boundary._acquire_arrow_input(
            payload, feature_frame, target_frame, expected_rows=expected_rows
        )
    else:
        # Compatibility conversion is deliberately row-bounded in Rust. Never
        # send this iterator through _sequence(), which collects the whole file.
        target = _validate_arrow_target_frame(target_frame)
        iter_rows = getattr(feature_frame, "iter_rows", None)
        acquire_rows = getattr(boundary, "_acquire_rows_input", None)
        if not callable(iter_rows) or not callable(acquire_rows):
            raise V1UnsupportedError(
                "this frame requires bounded native scalar acquisition support."
            )
        acquired = acquire_rows(payload, iter_rows(), iter(target))
    cols = int(acquired.cols)
    names = _coerce_feature_names(feature_names, cols)
    legacy_arrow_report = _raw_arrow_config_supported(
        config
    ) and _raw_arrow_dtypes_supported(config.precision, feature_frame, target_frame)
    return _PreparedFrameAcquisition(payload, acquired, names, legacy_arrow_report)


def _cached_acquired_input(
    acquired: Any, names: list[str], precision: str
) -> _CachedAcquiredInput:
    return _CachedAcquiredInput(
        native_input=acquired,
        rows=int(acquired.rows),
        cols=int(acquired.cols),
        feature_names=names,
        precision=precision,
        feature_digest=bytes(acquired.feature_digest),
        target_digest=bytes(acquired.target_digest),
    )


def _analyze_prepared_frame_acquisition(
    config: EngineConfig,
    boundary: ModuleType,
    prepared: _PreparedFrameAcquisition,
) -> DiagnosticReport:
    # Preparation retains only the checked Rust-owned snapshot and metadata.
    # File callers can release foreign frames before resident allocation/plan
    # creation, rather than overlap a parsed file with two native layouts.
    payload = prepared.payload
    acquired = prepared.acquired
    names = prepared.names
    legacy_arrow_report = prepared.legacy_arrow_report
    if _continuous_analyze_cache_enabled(config) and not legacy_arrow_report:
        coerced = _cached_acquired_input(acquired, names, config.precision)
        report = _analyze_continuous_resident_input(
            config, boundary, coerced, payload=payload
        )
        return report
    handle, all_names, report_warnings, generated_feature_start = (
        _compile_prepared_frame_handle(config, boundary, prepared)
    )
    try:
        # Eager family/uncached calls use the one seed already parsed above.
        # Resident cached calls keep their established per-analysis reseeding.
        report = _diagnostic_from_native_report(
            config,
            handle.analyze(),
            all_names,
            report_warnings,
            generated_feature_start=generated_feature_start,
        )
        if legacy_arrow_report:
            report.decision = Decision(
                bool(report.interactions), "v1 continuous Arrow ingest path executed."
            )
        return report
    finally:
        handle.close()


def _compile_prepared_frame_handle(
    config: EngineConfig,
    boundary: ModuleType,
    prepared: _PreparedFrameAcquisition,
) -> tuple[object, list[str], list[str], int | None]:
    payload = prepared.payload
    acquired = prepared.acquired
    names = prepared.names
    cols = int(acquired.cols)
    generated_feature_start = None
    if config.enable_time_series_functions:
        handle, all_names = boundary._compile_acquired_time_series(
            payload,
            acquired,
            names,
            [int(lag) for lag in config.time_series_lags],
            [int(window) for window in config.time_series_windows],
            True,
        )
        all_names = list(all_names)
        generated_feature_start = _generated_feature_start(config, cols, len(all_names))
        report_warnings = _generated_warnings(
            "time_series", len(all_names), generated_feature_start
        )
    elif config.enable_decision_path_functions:
        handle, all_names = boundary._compile_acquired_decision_path(
            payload,
            acquired,
            names,
            int(config.decision_path_max_depth),
            int(config.decision_path_rounds),
            int(config.decision_path_max_paths),
            int(config.decision_path_max_bins),
            int(config.decision_path_min_leaf),
            float(config.decision_path_learning_rate),
        )
        all_names = list(all_names)
        generated_feature_start = _generated_feature_start(config, cols, len(all_names))
        report_warnings = _generated_warnings(
            "decision_path", len(all_names), generated_feature_start
        )
    else:
        handle = boundary._compile_acquired_continuous(payload, acquired)
        all_names = names
        report_warnings = _continuous_cap_warnings(config, cols)
    return handle, all_names, report_warnings, generated_feature_start


def compile_paired_arrow_batches_with_v1_boundary(
    config: EngineConfig,
    batches: Iterable[object],
    feature_names: Iterable[str],
    target: str,
    *,
    flags=None,
) -> "NativeCompiledGafime":
    _validate_precision_config(config)
    graph, export = _compile_flag_values(flags)
    _validate_graph_request(config, graph)
    payload = _frame_execution_payload(config)
    payload["compile_flags"] = {"graph": graph, "export": export}

    if isinstance(feature_names, (str, bytes)) or not isinstance(target, str):
        raise TypeError(
            "Arrow feature_names must be an iterable of strings and target a string."
        )
    names = list(feature_names)
    if any(not isinstance(name, str) for name in names):
        raise TypeError("Arrow feature_names must contain only strings.")

    boundary = _load_boundary_for_backend(config.backend)
    acquire = getattr(boundary, "_acquire_paired_arrow_batches", None)
    if not callable(acquire):
        raise V1UnsupportedError(
            "native boundary lacks paired Arrow batch acquisition."
        )
    acquired = acquire(payload, batches, [*names, target])
    prepared = _PreparedFrameAcquisition(payload, acquired, names, False)
    handle, names, warnings, generated_feature_start = _compile_prepared_frame_handle(
        config, boundary, prepared
    )
    if graph:
        _require_native_graph_activation(handle)
    return NativeCompiledGafime(
        config=config,
        feature_names=names,
        native_handle=handle,
        boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
        graph_requested=graph,
        export=export,
        warnings=warnings,
        _generated_feature_start=generated_feature_start,
    )


def _analyze_frames_with_native_acquisition(
    config: EngineConfig,
    boundary: ModuleType,
    feature_frame: object,
    target_frame: object,
    feature_names: Sequence[str],
) -> DiagnosticReport:
    prepared = _prepare_frames_with_native_acquisition(
        config, boundary, feature_frame, target_frame, feature_names
    )
    return _analyze_prepared_frame_acquisition(config, boundary, prepared)


@dataclass
class NativeCompiledGafime:
    """Caller-owned, thread-affine resident native analysis artifact.

    Create artifacts with :func:`gafime.compile` or
    :meth:`gafime.GafimeEngine.compile`; the dataclass constructor exposes
    native adapter state for compatibility and is not a normal user entry
    point.  The artifact owns its matrix, target, plan/session, and optional
    graph/export state until :meth:`close`.  Analyze, target updates, export,
    property access that touches native state, and close must all occur on the
    creation thread.  There is no context-manager protocol; use ``try/finally``.
    """

    config: EngineConfig
    feature_names: List[str]
    native_handle: object
    boundary_name: str
    _: KW_ONLY
    graph_requested: bool = False
    export: bool = False
    warnings: List[str] = field(default_factory=list)
    _generated_feature_start: int | None = field(default=None, repr=False)
    _closed: bool = False
    _last_report: DiagnosticReport | None = None
    _native_report: Any = None
    _graph_replayed: bool = False
    _owner_thread: threading.Thread = field(
        default_factory=threading.current_thread, init=False, repr=False
    )
    _owner_thread_id: int = field(
        default_factory=threading.get_ident, init=False, repr=False
    )
    _source_feature_names: tuple[str, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._source_feature_names = tuple(self.feature_names)

    @property
    def flags(self):
        """Return the effective immutable :class:`gafime.CompileFlags` view."""

        from .compile.flags import CompileFlags

        return CompileFlags(
            graph=self.graph_requested,
            export=self.export,
        )

    @property
    def backend(self) -> BackendInfo:
        """Return selected placement and numeric facts, or fail if closed."""

        self._ensure_open()
        return _backend_info(self.native_handle, self.config)

    @classmethod
    def from_engine(
        cls,
        engine,
        X: Iterable[Iterable[float]],
        y: Iterable[float],
        feature_names: Iterable[str] | None = None,
        *,
        flags=None,
    ) -> "NativeCompiledGafime":
        """Compatibility constructor forwarding to ``engine.compile(...)``."""

        return engine.compile(X, y, feature_names=feature_names, flags=flags)

    @property
    def graph_replayed(self) -> bool:
        """Whether the most recent analysis proved requested graph replay."""

        self._ensure_open()
        return self._graph_replayed

    @property
    def continuous_metric_cache_hits(self) -> int:
        """Return the native continuous metric-cache hit counter."""

        self._ensure_open()
        return int(getattr(self.native_handle, "continuous_metric_cache_hits", 0))

    @property
    def continuous_metric_cache_builds(self) -> int:
        """Return the native continuous metric-cache build counter."""

        self._ensure_open()
        return int(getattr(self.native_handle, "continuous_metric_cache_builds", 0))

    @property
    def candidate_table_cache_hits(self) -> int:
        """Return the native prepared candidate-table cache hit counter."""

        self._ensure_open()
        return int(getattr(self.native_handle, "candidate_table_cache_hits", 0))

    def analyze(self) -> DiagnosticReport:
        """Execute the prepared analysis and return a new report.

        The matrix stays resident.  ``random_seed=None`` requests a fresh
        native stochastic stream on each call.  A requested graph must confirm
        replay, and a native failure that closes the handle makes the wrapper
        unusable rather than silently rebuilding or falling back.
        """

        self._ensure_open()
        self._graph_replayed = False
        if self.config.random_seed is None:
            reseed = getattr(self.native_handle, "reseed", None)
            if not callable(reseed):
                raise V1UnsupportedError(
                    "random_seed=None requires native compiled artifact reseed(seed) support."
                )
            try:
                reseed(_fresh_random_seed())
            except BaseException:
                self._close_after_native_failure()
                raise
            self._refresh_generated_feature_names()
        try:
            native_report = self.native_handle.analyze()
        except BaseException:
            self._close_after_native_failure()
            raise
        if self.graph_requested:
            replayed = _native_graph_replayed(native_report, self.native_handle)
            if replayed is not True:
                raise V1UnsupportedError(
                    "CompileFlags(graph=True) was requested, but the native report "
                    "did not confirm graph replay."
                )
            self._graph_replayed = True
        self._native_report = native_report
        report = _diagnostic_from_native_report(
            self.config,
            native_report,
            self.feature_names,
            self.warnings,
            generated_feature_start=self._generated_feature_start,
        )
        self._last_report = report
        return report

    def update_target(self, y: Iterable[float]) -> "NativeCompiledGafime":
        """Resident-session reuse: replace the target and re-use the resident
        matrix on the next analyze() — the features stay uploaded (on GPU) or held
        (on CPU), so only y crosses the boundary. Generated-family artifacts
        reselect sources and rebuild target-dependent expansions as needed,
        refreshing their public identities after the native commit.
        Target length/range must match the compiled contract. Returns self for
        chaining."""
        self._ensure_open()
        target = _coerce_target_storage(y, precision=self.config.precision)
        self._update_target_storage(target)
        return self

    def _update_target_from_cache(self, acquired: _CachedCoercedInput) -> None:
        """Use the selected-width target whose bytes supplied the cache digest."""
        self._ensure_open()
        self._update_target_storage(acquired.target, snapshot=acquired.target_snapshot)

    def _update_target_storage(
        self, target: object, *, snapshot: bytes | None = None
    ) -> None:
        update_buffer = getattr(self.native_handle, "update_target_buffer", None)
        try:
            if callable(update_buffer):
                if snapshot is None:
                    snapshot = _numeric_storage_to_le_bytes(
                        target, self.config.precision
                    )
                update_buffer(snapshot)
            else:
                self.native_handle.update_target(_numeric_storage_to_list(target))
        except BaseException:
            self._close_after_native_failure()
            raise
        self._refresh_generated_feature_names()

    def _update_target_from_acquired(self, acquired: object) -> None:
        """Move a checked native target without reserializing its values."""
        self._ensure_open()
        try:
            self.native_handle._update_target_acquired(acquired)
        except BaseException:
            self._close_after_native_failure()
            raise
        self._refresh_generated_feature_names()

    def _refresh_generated_feature_names(self) -> None:
        # The native update/reseed has committed. No old report may be
        # exported if obtaining the new generated identities fails afterwards.
        self._native_report = None
        self._last_report = None
        self._graph_replayed = False
        if (
            self.config.enable_decision_path_functions
            or self.config.enable_time_series_functions
        ):
            # Replacing the target can change the expansion, but the source
            # prefix of this resident artifact is fixed at compilation.
            prefix = self._generated_feature_start
            if prefix is None:
                prefix = len(self.feature_names)
            self._generated_feature_start = None
            try:
                native_names = getattr(self.native_handle, "feature_names", None)
                if native_names is None:
                    raise V1UnsupportedError(
                        "compiled generated-family rebuild did not expose its "
                        "rediscovered feature identities."
                    )
                names = [str(name) for name in native_names]
                generated_start = getattr(
                    self.native_handle, "generated_feature_start", ...
                )
                # None and the endpoint both denote an unexpanded matrix.
                base = len(names) if generated_start is None else generated_start
                if type(base) is not int or base != prefix or base > len(names):
                    raise V1UnsupportedError(
                        "compiled generated-family rebuild lost the source prefix."
                    )
                warnings = _generated_warnings(
                    "decision_path"
                    if self.config.enable_decision_path_functions
                    else "time_series",
                    len(names),
                    generated_start,
                )
            except BaseException:
                # The native artifact may still be healthy, but its public
                # identity cannot be completed. Retire both owners and preserve
                # the metadata failure even if best-effort cleanup also fails.
                try:
                    self._close_native()
                except BaseException:
                    pass
                raise
            self.feature_names = names
            self._generated_feature_start = generated_start
            self.warnings = warnings

    def __arrow_c_array__(self, requested_schema=None):
        """Zero-copy Arrow C Data Interface export of the compact result table.
        Requires the artifact to have been compiled with CompileFlags(export=True).
        Polars 2 and PyArrow can consume the (schema, array) capsule pair.
        Arrow-rs owns the FFI release callbacks."""
        if not self.export:
            raise V1UnsupportedError(
                "result export requires compiling with CompileFlags(export=True)."
            )
        self._ensure_open()
        if self._native_report is None:
            self.analyze()
        if self._native_report is None:  # analyze() always sets it; guard for typing
            raise RuntimeError("native report is unavailable for export.")
        return self._native_report.__arrow_c_array__(requested_schema)

    def export_arrow(self, requested_schema=None):
        """Export the compact result table through the Arrow C Data Interface.

        Compilation must have used ``CompileFlags(export=True)``.  The first
        call analyzes lazily if needed; Arrow release callbacks retain native
        ownership.  This is result export, not zero-copy input ingest.
        """
        return self.__arrow_c_array__(requested_schema)

    def close(self) -> None:
        """Release resident native state on the artifact's creation thread.

        Closing is idempotent.  Later native-state access raises
        :class:`RuntimeError`; reports returned before close remain readable.
        """

        self._ensure_owner_thread()
        self._close_native()

    def _close_from_owner_thread_teardown(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError(
                "NativeCompiledGafime must be closed by its owning thread."
            )
        self._close_native()

    def _close_native(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._native_report = None
        self._last_report = None
        self._graph_replayed = False
        close = getattr(self.native_handle, "close", None)
        if close is not None:
            close()

    def _close_after_native_failure(self) -> None:
        if not getattr(self.native_handle, "closed", False):
            return
        try:
            self._close_native()
        except BaseException:
            pass

    def _ensure_open(self) -> None:
        self._ensure_owner_thread()
        if self._closed:
            raise RuntimeError("NativeCompiledGafime is closed.")

    def _ensure_owner_thread(self) -> None:
        if threading.current_thread() is not self._owner_thread:
            raise RuntimeError(
                "NativeCompiledGafime is thread-affine; use and close it on the "
                "thread where it was compiled."
            )


def _load_boundary_for_backend(backend: str | None) -> ModuleType:
    discover_payloads(backend)
    return _load_boundary()


def _load_boundary() -> ModuleType:
    explicit = os.environ.get(_BOUNDARY_MODULE_ENV)
    names = (explicit,) if explicit else _BOUNDARY_MODULES
    failures: List[str] = []
    for name in names:
        if not name:
            continue
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            failures.append(f"{name}: {exc}")
            continue
        if not hasattr(module, "compile_continuous"):
            failures.append(f"{name}: missing compile_continuous")
            continue
        return module
    detail = "; ".join(failures) if failures else "no module names configured"
    raise RuntimeError(f"GAFIME v1 Python boundary is unavailable: {detail}")


def _coerce_row_major_f32(
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None,
    *,
    precision: str,
) -> tuple[List[float], List[float], int, int, List[str]]:
    precision = normalize_precision(precision)
    rows = _matrix_rows(X)
    if not rows:
        raise ValueError("X must contain at least one sample.")
    cols = len(rows[0])
    if cols == 0:
        raise ValueError("X must contain at least one feature.")

    flat: List[float] = []
    for row_idx, row in enumerate(rows):
        if len(row) != cols:
            raise ValueError(f"X row {row_idx} has length {len(row)}; expected {cols}.")
        flat.extend(
            _finite_for_precision(value, f"X[{row_idx}]", precision) for value in row
        )

    target = [
        _finite_for_precision(value, "y", precision) for value in _sequence(y, "y")
    ]
    if len(target) != len(rows):
        raise ValueError("X and y must have the same number of samples.")

    if feature_names is None:
        names = [f"f{i}" for i in range(cols)]
    else:
        names = [str(name) for name in feature_names]
        if len(names) != cols:
            raise ValueError("feature_names length must match X's feature count.")

    return flat, target, len(rows), cols, names


def _native_nested_shape(
    X: object,
    y: object,
    feature_names: Iterable[str] | None,
    *,
    precision: str,
) -> tuple[int, int, List[str]] | None:
    """Validate nested sequences while preserving them for direct PyO3 ingest."""
    if not isinstance(X, (list, tuple)) or not isinstance(y, (list, tuple)):
        return None
    if not X:
        raise ValueError("X must contain at least one sample.")
    first_row = X[0]
    if not isinstance(first_row, (list, tuple)):
        return None
    cols = len(first_row)
    if cols == 0:
        raise ValueError("X must contain at least one feature.")
    for row_idx, row in enumerate(X):
        if not isinstance(row, (list, tuple)):
            return None
        if len(row) != cols:
            raise ValueError(f"X row {row_idx} has length {len(row)}; expected {cols}.")
        for value in row:
            _finite_for_precision(value, f"X[{row_idx}]", precision)
    if len(y) != len(X):
        raise ValueError("X and y must have the same number of samples.")
    for value in y:
        _finite_for_precision(value, "y", precision)
    return len(X), cols, _coerce_feature_names(feature_names, cols)


def _coerce_row_major_f32_for_cache(
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str] | None,
    *,
    precision: str,
    include_digests: bool = False,
) -> _CachedCoercedInput:
    precision = normalize_precision(precision)
    numpy_coerced = _try_coerce_numpy_row_major_f32_for_cache(
        X,
        y,
        feature_names,
        precision=precision,
        include_digests=include_digests,
    )
    if numpy_coerced is not None:
        return numpy_coerced

    if hasattr(X, "to_dicts") and hasattr(X, "columns"):
        columns = [str(col) for col in X.columns]
        row_iterable = ([row[col] for col in columns] for row in X.to_dicts())
    else:
        row_iterable = _sequence(X, "X")

    typecode = "d" if precision == "fp64" else "f"
    features = array(typecode)
    rows = 0
    cols: int | None = None
    for row_idx, row in enumerate(row_iterable):
        row_values = _sequence(row, f"X[{row_idx}]")
        if cols is None:
            cols = len(row_values)
            if cols == 0:
                raise ValueError("X must contain at least one feature.")
        elif len(row_values) != cols:
            raise ValueError(
                f"X row {row_idx} has length {len(row_values)}; expected {cols}."
            )
        for value in row_values:
            _append_numeric(features, value, f"X[{row_idx}]", precision)
        rows += 1

    if rows == 0:
        raise ValueError("X must contain at least one sample.")
    if cols is None:
        raise ValueError("X must contain at least one feature.")

    target = array(typecode)
    for value in _sequence(y, "y"):
        _append_numeric(target, value, "y", precision)
    if len(target) != rows:
        raise ValueError("X and y must have the same number of samples.")

    names = _coerce_feature_names(feature_names, cols)
    return _CachedCoercedInput(
        features=features,
        target=target,
        rows=rows,
        cols=cols,
        feature_names=names,
        precision=precision,
        feature_digest=_numeric_array_digest(features, precision)
        if include_digests
        else None,
        target_digest=_numeric_array_digest(target, precision)
        if include_digests
        else None,
    )


def _try_coerce_numpy_row_major_f32_for_cache(
    X: object,
    y: object,
    feature_names: Iterable[str] | None,
    *,
    precision: str,
    include_digests: bool,
) -> _CachedCoercedInput | None:
    if hasattr(X, "to_dicts") and hasattr(X, "columns"):
        return None
    try:
        import numpy as np  # type: ignore
    except Exception:
        return None
    try:
        source_features = np.asarray(X)
        source_target = np.asarray(y)
    except (TypeError, ValueError, OverflowError):
        return None
    if source_features.ndim != 2 or source_target.ndim != 1:
        return None
    if (
        np.issubdtype(source_features.dtype, np.complexfloating)
        or np.issubdtype(source_target.dtype, np.complexfloating)
        or not (
            np.issubdtype(source_features.dtype, np.number)
            or np.issubdtype(source_features.dtype, np.bool_)
        )
        or not (
            np.issubdtype(source_target.dtype, np.number)
            or np.issubdtype(source_target.dtype, np.bool_)
        )
    ):
        return None

    rows, cols = int(source_features.shape[0]), int(source_features.shape[1])
    if rows == 0:
        raise ValueError("X must contain at least one sample.")
    if cols == 0:
        raise ValueError("X must contain at least one feature.")
    if int(source_target.shape[0]) != rows:
        raise ValueError("X and y must have the same number of samples.")

    feature_snapshot = target_snapshot = None
    if include_digests:
        # NumPy coercion may alias caller storage, including a writable memmap.
        # Freeze transport data before validation/hash so a later external write
        # cannot associate one content key with a different native matrix.
        # Acquisition is not atomic against a writer, or across X and y.
        feature_snapshot = source_features.tobytes(order="C")
        target_snapshot = source_target.tobytes(order="C")
        source_features = np.frombuffer(
            feature_snapshot, dtype=source_features.dtype
        ).reshape(rows, cols)
        source_target = np.frombuffer(target_snapshot, dtype=source_target.dtype)

    source_features_finite = np.isfinite(source_features)
    source_target_finite = np.isfinite(source_target)
    if precision != "fp64":
        if bool(
            np.any(
                source_features_finite
                & ((source_features > _F32_MAX) | (source_features < -_F32_MAX))
            )
        ):
            raise ValueError("X contains a value outside fp32 range.")
        if bool(
            np.any(
                source_target_finite
                & ((source_target > _F32_MAX) | (source_target < -_F32_MAX))
            )
        ):
            raise ValueError("y contains a value outside fp32 range.")

    numpy_dtype = "<f8" if precision == "fp64" else "<f4"
    with np.errstate(over="ignore", invalid="ignore"):
        features = np.asarray(source_features, dtype=numpy_dtype)
        target = np.asarray(source_target, dtype=numpy_dtype)
    storage_range = "fp64" if precision == "fp64" else "fp32"
    if bool(np.any(source_features_finite & ~np.isfinite(features))):
        raise ValueError(
            f"X contains a value outside {storage_range} range "
            f"(selected storage for precision={precision!r})."
        )
    if bool(np.any(source_target_finite & ~np.isfinite(target))):
        raise ValueError(
            f"y contains a value outside {storage_range} range "
            f"(selected storage for precision={precision!r})."
        )
    features = np.ascontiguousarray(features, dtype=numpy_dtype)
    target = np.ascontiguousarray(target, dtype=numpy_dtype)
    if include_digests:
        # Matching-dtype inputs reuse their source snapshot: no copy followed by
        # another full-size transport copy on the common path. Conversion still
        # uses the established range checks and never quantizes fp64 through f32.
        if features is not source_features:
            feature_snapshot = features.tobytes(order="C")
        if target is not source_target:
            target_snapshot = target.tobytes(order="C")
        features = np.frombuffer(feature_snapshot, dtype=numpy_dtype).reshape(
            rows, cols
        )
        target = np.frombuffer(target_snapshot, dtype=numpy_dtype)
    names = _coerce_feature_names(feature_names, cols)
    return _CachedCoercedInput(
        features=features,
        target=target,
        rows=rows,
        cols=cols,
        feature_names=names,
        precision=precision,
        feature_digest=(
            _numeric_buffer_digest(rows * cols, feature_snapshot, precision)
            if feature_snapshot is not None
            else None
        ),
        target_digest=(
            _numeric_buffer_digest(rows, target_snapshot, precision)
            if target_snapshot is not None
            else None
        ),
        feature_snapshot=feature_snapshot,
        target_snapshot=target_snapshot,
    )


def _coerce_target_storage(values: Iterable[float], *, precision: str) -> object:
    precision = normalize_precision(precision)
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None
    if np is not None:
        try:
            source = np.asarray(values)
        except (TypeError, ValueError, OverflowError):
            source = None
        if (
            source is not None
            and source.ndim == 1
            and (
                np.issubdtype(source.dtype, np.number)
                or np.issubdtype(source.dtype, np.bool_)
            )
            and not np.issubdtype(source.dtype, np.complexfloating)
        ):
            finite = np.isfinite(source)
            if precision != "fp64" and bool(
                np.any(finite & ((source > _F32_MAX) | (source < -_F32_MAX)))
            ):
                raise ValueError("y contains a value outside fp32 range.")
            numpy_dtype = "<f8" if precision == "fp64" else "<f4"
            with np.errstate(over="ignore", invalid="ignore"):
                target = np.ascontiguousarray(source, dtype=numpy_dtype)
            if bool(np.any(finite & ~np.isfinite(target))):
                storage_range = "fp64" if precision == "fp64" else "fp32"
                raise ValueError(
                    f"y contains a value outside {storage_range} range "
                    f"(selected storage for precision={precision!r})."
                )
            return target

    target = array("d" if precision == "fp64" else "f")
    for value in _sequence(values, "y"):
        _append_numeric(target, value, "y", precision)
    return target


def _numeric_storage_to_list(values: object) -> List[float]:
    ravel = getattr(values, "ravel", None)
    if ravel is not None:
        return ravel(order="C").tolist()
    tolist = getattr(values, "tolist", None)
    if tolist is not None:
        return tolist()
    return list(values)  # type: ignore[arg-type]


def _numeric_storage_to_le_bytes(values: object, precision: str) -> bytes:
    if isinstance(values, array):
        packed = array("d" if normalize_precision(precision) == "fp64" else "f", values)
        if sys.byteorder != "little":
            packed.byteswap()
        return packed.tobytes()
    return memoryview(values).cast("B").tobytes()


def _coerce_feature_names(feature_names: Iterable[str] | None, cols: int) -> List[str]:
    if feature_names is None:
        return [f"f{i}" for i in range(cols)]
    names = [str(name) for name in feature_names]
    if len(names) != cols:
        raise ValueError("feature_names length must match X's feature count.")
    return names


def _matrix_rows(X: object) -> List[List[float]]:
    if hasattr(X, "to_dicts") and hasattr(X, "columns"):
        columns = [str(col) for col in X.columns]
        return [[row[col] for col in columns] for row in X.to_dicts()]
    return [list(row) for row in _sequence(X, "X")]


def _sequence(values: object, label: str) -> Sequence:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be numeric, not a string.")
    if hasattr(values, "__len__") and hasattr(values, "__getitem__"):
        return values  # type: ignore[return-value]
    try:
        return list(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{label} must be an iterable numeric sequence.") from exc


def _finite_f32(value: object, label: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} contains a non-numeric value.") from exc
    except OverflowError as exc:
        raise ValueError(f"{label} contains a value outside fp32 range.") from exc
    if math.isfinite(out) and abs(out) > _F32_MAX:
        raise ValueError(f"{label} contains a value outside fp32 range.")
    return out


def _finite_for_precision(value: object, label: str, precision: str) -> float:
    if normalize_precision(precision) != "fp64":
        return _finite_f32(value, label)
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} contains a value outside fp64 range.") from exc


def _fresh_random_seed() -> int:
    return int.from_bytes(os.urandom(32), "little")


def _validate_precision_config(config: EngineConfig) -> str:
    precision = normalize_precision(config.precision)
    unsupported_reason = backend_precision_error(str(config.backend), precision)
    if unsupported_reason is not None:
        raise V1UnsupportedError(
            f"unsupported precision request precision={precision!r}: "
            f"{unsupported_reason}."
        )
    return precision


def _config_payload(config: EngineConfig) -> dict[str, object]:
    precision = _validate_precision_config(config)
    budget = config.budget
    if (
        budget.max_feature_candidate is not None
        and int(budget.max_feature_candidate) < -1
    ):
        raise ValueError(
            "max_feature_candidate must be >= 0 or -1 for power-user mode."
        )
    random_seed = config.random_seed
    if random_seed is None:
        # Legacy `random.Random(None)` consumed fresh OS entropy for every
        # analysis. A fresh integer also prevents resident-cache reuse from
        # silently turning that request into deterministic seed zero.
        random_seed = _fresh_random_seed()
    return {
        "backend": str(config.backend),
        "device_id": int(config.device_id),
        "precision": precision,
        "metric_names": [str(name) for name in config.metric_names],
        "num_repeats": int(config.num_repeats),
        "permutation_tests": int(config.permutation_tests),
        "random_seed": random_seed,
        "mi_bins": int(config.mi_bins),
        "mi_approximate": bool(config.mi_approximate),
        "stability_std_threshold": float(config.stability_std_threshold),
        "permutation_p_threshold": float(config.permutation_p_threshold),
        "significance_top_n": int(config.significance_top_n),
        "enable_time_series_functions": bool(config.enable_time_series_functions),
        "enable_decision_path_functions": bool(config.enable_decision_path_functions),
        "time_series_lags": [int(value) for value in config.time_series_lags],
        "time_series_windows": [int(value) for value in config.time_series_windows],
        "decision_path_max_depth": int(config.decision_path_max_depth),
        "decision_path_rounds": int(config.decision_path_rounds),
        "decision_path_max_paths": int(config.decision_path_max_paths),
        "decision_path_max_bins": int(config.decision_path_max_bins),
        "decision_path_min_leaf": int(config.decision_path_min_leaf),
        "decision_path_learning_rate": float(config.decision_path_learning_rate),
        "decision_path_top_k_features": int(config.decision_path_top_k_features),
        "budget": {
            "max_comb_size": int(budget.max_comb_size),
            "max_combinations_per_k": int(budget.max_combinations_per_k),
            "top_features_for_higher_k": int(budget.top_features_for_higher_k),
            "max_generated_features": int(budget.max_generated_features),
            "keep_in_vram": bool(budget.keep_in_vram),
            "vram_budget_mb": int(budget.vram_budget_mb),
            "max_time_series_candidates": int(budget.max_time_series_candidates),
            "top_k_features_for_time_series": int(
                budget.top_k_features_for_time_series
            ),
            "max_feature_candidate": budget.max_feature_candidate,
        },
    }


def _compile_flag_values(flags: object | None) -> tuple[bool, bool]:
    if flags is None:
        return False, False
    if hasattr(flags, "plan"):
        raise TypeError(
            "compile flag 'plan' was removed; native planning is always owned by Rust"
        )
    values = tuple(
        getattr(flags, name, default)
        for name, default in (
            ("graph", False),
            ("export", False),
        )
    )
    if not all(isinstance(value, bool) for value in values):
        raise TypeError("compile flags graph and export must be bool values")
    return values  # type: ignore[return-value]


def _validate_graph_request(config: EngineConfig, graph: bool) -> None:
    if not graph:
        return
    backend = str(config.backend).lower()
    if backend in {"cpu", "core", "rust", "v1-rust-cpu", "metal"}:
        raise V1UnsupportedError(
            f"CompileFlags(graph=True) is unsupported on backend {config.backend!r}."
        )


def _require_native_graph_activation(native_handle: object) -> None:
    device = str(getattr(native_handle, "device", "unknown")).lower()
    if device not in {"cuda", "rocm", "hip"}:
        close = getattr(native_handle, "close", None)
        if callable(close):
            close()
        raise V1UnsupportedError(
            f"CompileFlags(graph=True) resolved to unsupported backend {device!r}."
        )
    requested = getattr(native_handle, "graph_requested", None)
    if callable(requested):
        requested = requested()
    if requested is not True:
        close = getattr(native_handle, "close", None)
        if callable(close):
            close()
        raise V1UnsupportedError(
            "the native boundary does not expose activated graph execution for "
            "CompileFlags(graph=True)."
        )


def _native_graph_replayed(native_report: object, native_handle: object) -> bool | None:
    for source in (native_report, native_handle):
        replayed = getattr(source, "graph_replayed", None)
        if replayed is not None:
            value = replayed() if callable(replayed) else replayed
            return value if isinstance(value, bool) else None
        replays = getattr(source, "graph_replays", None)
        if replays is not None:
            value = replays() if callable(replays) else replays
            if isinstance(value, bool) or not isinstance(value, int):
                return None
            return value > 0
    return None


def _raw_arrow_dtypes_supported(precision: str, *frames: object) -> bool:
    """Admit only already-matching Polars/Arrow schema types to raw ingest.

    This inspects schema metadata, never numeric values. Missing or unknown
    metadata takes the configured ingest route instead of guessing a dtype.
    """
    for frame in frames:
        if not _raw_arrow_columns_supported(precision, _frame_dtypes(frame)):
            return False
    return True


def _frame_dtypes(frame: object):
    dtypes = getattr(frame, "dtypes", None)
    return (
        dtypes
        if dtypes is not None
        else getattr(getattr(frame, "schema", None), "types", None)
    )


def _raw_arrow_columns_supported(
    precision: str, dtypes: Sequence[object] | None
) -> bool:
    expected = ("Float64", "double") if precision == "fp64" else ("Float32", "float")
    return bool(dtypes) and all(str(dtype) in expected for dtype in dtypes)


_NATIVE_ARROW_DTYPES = frozenset(
    {
        "Float32",
        "Float64",
        "float",
        "double",
        "Boolean",
        "bool",
        *(f"Int{width}" for width in (8, 16, 32, 64)),
        *(f"UInt{width}" for width in (8, 16, 32, 64)),
        *(f"int{width}" for width in (8, 16, 32, 64)),
        *(f"uint{width}" for width in (8, 16, 32, 64)),
    }
)


def _native_arrow_columns_supported(dtypes: Sequence[object] | None) -> bool:
    return bool(dtypes) and all(str(dtype) in _NATIVE_ARROW_DTYPES for dtype in dtypes)


def _native_arrow_dtypes_supported(*frames: object) -> bool:
    """Select primitive acquisition by schema, without inspecting values."""
    return all(
        callable(getattr(frame, "__arrow_c_stream__", None))
        and _native_arrow_columns_supported(_frame_dtypes(frame))
        for frame in frames
    )


def _raw_arrow_config_supported(config: EngineConfig) -> bool:
    if str(config.backend) not in {"cpu", "core", "rust", "v1-rust-cpu"}:
        return False
    if config.permutation_tests != 0 or config.num_repeats != 1:
        return False
    if config.enable_time_series_functions or config.enable_decision_path_functions:
        return False
    # The convenience entrypoint cannot pass these fields through Rust's full
    # config parser. Only their defaults can use it; non-default and invalid
    # requests must reach the ordinary configured validation path, even when
    # the corresponding metric/significance work is not requested.
    if (
        config.stability_std_threshold != 0.10
        or config.permutation_p_threshold != 0.05
        or config.significance_top_n != 50
        or config.mi_bins != 96
    ):
        return False
    if "mutual_info" in config.metric_names and config.mi_approximate:
        return False
    # This is shortcut representability, not input validation: leave rejection
    # and exception policy to the configured boundary rather than PyO3's typed
    # convenience arguments. Do not normalize unusual count types here.
    max_arity = config.budget.max_comb_size
    max_combinations = config.budget.max_combinations_per_k
    if (
        type(max_arity) is not int
        or not 0 < max_arity < (1 << 32)
        or type(max_combinations) is not int
        or not 0 < max_combinations < (1 << 64)
    ):
        return False
    default_budget = ComputeBudget()
    supported_budget = replace(
        default_budget,
        max_comb_size=config.budget.max_comb_size,
        max_combinations_per_k=config.budget.max_combinations_per_k,
    )
    return config.budget == supported_budget and config.device_id == 0


def _validate_arrow_target_frame(target_frame: object) -> object:
    width = _arrow_frame_width(target_frame)
    if width != 1:
        raise ValueError("Arrow target input must contain exactly one column.")

    get_columns = getattr(target_frame, "get_columns", None)
    if callable(get_columns):
        columns = list(get_columns())
        if len(columns) != 1:
            raise ValueError("Arrow target input must contain exactly one column.")
        target = columns[0]
    else:
        column = getattr(target_frame, "column", None)
        if not callable(column):
            raise V1UnsupportedError(
                "Arrow target validation requires get_columns() or column(0)."
            )
        target = column(0)

    null_count = getattr(target, "null_count", None)
    if callable(null_count):
        null_count = null_count()
    if null_count is None:
        raise V1UnsupportedError(
            "Arrow target validation requires a null_count surface."
        )
    if int(null_count) != 0:
        raise ValueError("Arrow target column must not contain null values.")
    return target


def _arrow_frame_width(frame: object) -> int | None:
    for name in ("width", "num_columns"):
        value = getattr(frame, name, None)
        if value is not None:
            value = value() if callable(value) else value
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    for name in ("column_names", "columns"):
        value = getattr(frame, name, None)
        if value is not None:
            try:
                return len(value)
            except TypeError:
                return None
    return None


def _significance_from_native(
    native_report: Any,
    feature_names: Sequence[str],
    config: EngineConfig,
    *,
    generated_feature_start: int | None = None,
) -> tuple[List[StabilityResult], List[PermutationResult], Decision]:
    """Build only the significance dimensions requested by ``config``.

    Permutation-only and stability-only runs gate their decisions on that single
    enabled dimension. When both are enabled, both thresholds must pass for the
    same candidate/metric. Requested but absent native significance is an explicit
    contract error rather than an interactions-only success.
    """
    permutation_enabled = int(config.permutation_tests) > 0
    stability_enabled = int(config.num_repeats) > 1
    significance_requested = permutation_enabled or stability_enabled
    if not significance_requested:
        detected = len(native_report) > 0
        return (
            [],
            [],
            Decision(
                detected,
                "v1 continuous native path executed (no significance computed).",
            ),
        )

    has_significance = getattr(native_report, "has_significance", None)
    available = bool(
        has_significance() if callable(has_significance) else has_significance
    )
    if not available:
        if len(native_report) > 0:
            requested = []
            if permutation_enabled:
                requested.append("permutation")
            if stability_enabled:
                requested.append("stability")
            raise V1UnsupportedError(
                "native report did not provide requested "
                + " and ".join(requested)
                + " results."
            )
        return (
            [],
            [],
            Decision(
                False,
                "no candidates were available for requested significance evaluation.",
            ),
        )

    metric_names = tuple(str(name) for name in config.metric_names)
    names = _ReportFeatureNames(feature_names)
    rows = _native_significance_rows(native_report)
    pvalues = (
        _native_significance_matrix(
            native_report, "significance_pvalues", "permutation", len(rows)
        )
        if permutation_enabled
        else None
    )
    means = (
        _native_significance_matrix(
            native_report, "significance_means", "stability mean", len(rows)
        )
        if stability_enabled
        else None
    )
    stds = (
        _native_significance_matrix(
            native_report, "significance_stds", "stability std", len(rows)
        )
        if stability_enabled
        else None
    )

    precision = normalize_precision(config.precision)
    p_threshold = _significance_threshold(config.permutation_p_threshold, precision)
    std_threshold = _significance_threshold(config.stability_std_threshold, precision)
    stability: List[StabilityResult] = []
    permutations: List[PermutationResult] = []
    signal = False

    for position, row in enumerate(rows):
        combo = names.combo(native_report.combo(row))
        candidate_feature_names = tuple(names[idx] for idx in combo)
        family = _family_for_combo(config, combo, generated_feature_start)
        expression = "*".join(candidate_feature_names)
        native_candidate_id = int(native_report.candidate_id(row))
        candidate_id = f"{family}:{native_candidate_id}"
        params = _decision_path_params_for_combo(
            native_report,
            combo,
            native_candidate_id,
            candidate_id,
        )
        p_values: dict[str, float] = {}
        observed_metrics: dict[str, float] = {}
        metrics_mean: dict[str, float] = {}
        metrics_std: dict[str, float] = {}
        if permutation_enabled:
            if pvalues is None:
                raise V1UnsupportedError("native permutation results are unavailable.")
            p_values = _named_significance_values(
                metric_names, pvalues[position], "permutation"
            )
            if not all(
                math.isfinite(value) and 0.0 <= value <= 1.0
                for value in p_values.values()
            ):
                raise V1UnsupportedError(
                    "native permutation results must contain finite p-values in [0, 1]."
                )
            permutations.append(
                PermutationResult(
                    combo=combo,
                    p_values=p_values,
                    family=family,
                    expression=expression,
                    params=params,
                    candidate_id=candidate_id,
                )
            )
        if stability_enabled:
            if means is None or stds is None:
                raise V1UnsupportedError("native stability results are unavailable.")
            observed_metrics = _named_significance_values(
                metric_names,
                native_report.metric_values(row),
                "observed",
            )
            metrics_mean = _named_significance_values(
                metric_names, means[position], "stability mean"
            )
            metrics_std = _named_significance_values(
                metric_names, stds[position], "stability std"
            )
            if not all(
                math.isfinite(value) for value in metrics_mean.values()
            ) or not all(
                math.isfinite(value) and value >= 0.0 for value in metrics_std.values()
            ):
                raise V1UnsupportedError(
                    "native stability results contain non-finite means or invalid standard deviations."
                )
            stability.append(
                StabilityResult(
                    combo=combo,
                    metrics_mean=metrics_mean,
                    metrics_std=metrics_std,
                    family=family,
                    expression=expression,
                    params=params,
                    candidate_id=candidate_id,
                )
            )
        for name in metric_names:
            passes = []
            if permutation_enabled:
                passes.append(p_values[name] <= p_threshold)
            if stability_enabled:
                passes.append(
                    math.isfinite(observed_metrics[name])
                    and observed_metrics[name] != 0.0
                    and metrics_mean[name] != 0.0
                    and metrics_std[name] <= std_threshold
                )
            if passes and all(passes):
                signal = True

    if permutation_enabled and stability_enabled:
        if signal:
            message = (
                f"signal detected: candidate(s) passed permutation p<={p_threshold:g} "
                f"and stability std<={std_threshold:g}."
            )
        else:
            message = (
                "no significant interaction: none passed the permutation p-value and "
                "stability thresholds."
            )
    elif permutation_enabled:
        if signal:
            message = (
                f"signal detected: candidate(s) passed permutation p<={p_threshold:g}."
            )
        else:
            message = "no significant interaction: none passed the permutation p-value threshold."
    elif stability_enabled:
        if signal:
            message = (
                "stable signal detected: candidate(s) had non-zero effects and "
                f"passed stability std<={std_threshold:g}."
            )
        else:
            message = (
                "no stable interaction: none had non-zero observed/mean effects "
                "within the stability threshold."
            )
    return stability, permutations, Decision(signal, message)


def _significance_threshold(value: object, precision: str) -> float:
    """Represent a host-side decision threshold in its reduction/result lane."""

    threshold = float(value)
    if normalize_precision(precision) == "fp32":
        return array("f", (threshold,))[0]
    return threshold


def _native_significance_rows(native_report: object) -> List[int]:
    getter = getattr(native_report, "significance_rows", None)
    if not callable(getter):
        raise V1UnsupportedError("native report lacks significance_rows().")
    rows = [int(row) for row in getter()]
    if len(set(rows)) != len(rows):
        raise V1UnsupportedError("native significance rows contain duplicates.")
    if any(row < 0 or row >= len(native_report) for row in rows):
        raise V1UnsupportedError("native significance row is outside the report.")
    return rows


def _native_significance_matrix(
    native_report: object,
    method_name: str,
    label: str,
    expected_rows: int,
) -> List[Sequence[float]]:
    getter = getattr(native_report, method_name, None)
    if not callable(getter):
        raise V1UnsupportedError(f"native report lacks {method_name}().")
    values = list(getter())
    if len(values) != expected_rows:
        raise V1UnsupportedError(
            f"native {label} row count {len(values)} does not match significance "
            f"row count {expected_rows}."
        )
    return values


def _named_significance_values(
    metric_names: Sequence[str],
    values: Sequence[float],
    label: str,
) -> dict[str, float]:
    values = list(values)
    if len(values) != len(metric_names):
        raise V1UnsupportedError(
            f"native {label} metric count {len(values)} does not match requested "
            f"metric count {len(metric_names)}."
        )
    return dict(zip(metric_names, values))


def _backend_info(
    native_handle: object, config: EngineConfig | None = None
) -> BackendInfo:
    name = str(getattr(native_handle, "backend_name", "v1-rust-cpu"))
    device = str(getattr(native_handle, "device", "cpu"))
    is_gpu = bool(getattr(native_handle, "is_gpu", False))
    selected_backend = getattr(native_handle, "selected_backend", None)
    execution_placement = getattr(native_handle, "execution_placement", None)
    selected = (
        str(selected_backend)
        if selected_backend is not None
        else {
            "cpu": "core",
            "cuda": "cuda",
            "rocm": "rocm",
            "hip": "rocm",
            "metal": "metal",
        }.get(device)
    )
    requested_precision = normalize_precision(
        config.precision if config is not None else "mixed"
    )
    effective_precision = normalize_precision(
        getattr(native_handle, "precision", requested_precision)
    )
    storage_dtype = "float64" if effective_precision == "fp64" else "float32"
    interaction_arithmetic = str(
        getattr(native_handle, "interaction_arithmetic", storage_dtype)
    )
    reduction_dtype = "float32" if effective_precision == "fp32" else "float64"
    result_dtype = "float32" if effective_precision == "fp32" else "float64"
    metric_accumulators = {
        metric: reduction_dtype
        for metric in ("pearson", "r2", "spearman", "mutual_info")
    }
    scale_normalization = (
        "adaptive_high_dynamic"
        if selected in {"cuda", "rocm", "metal"}
        else f"centered_{reduction_dtype}_reduction"
    )
    return BackendInfo(
        name=name,
        device=device,
        is_gpu=is_gpu,
        memory_total_mb=None,
        memory_free_mb=None,
        selected_backend=selected,
        execution_placement=(
            str(execution_placement) if execution_placement is not None else None
        ),
        requested_precision=requested_precision,
        effective_precision=effective_precision,
        storage_dtype=storage_dtype,
        interaction_arithmetic=interaction_arithmetic,
        reduction_dtype=reduction_dtype,
        result_dtype=result_dtype,
        metric_accumulators=metric_accumulators,
        scale_normalization=scale_normalization,
        compensated_summation=False,
        interaction_diagnostics_available=bool(
            getattr(native_handle, "interaction_diagnostics_available", False)
        ),
    )
