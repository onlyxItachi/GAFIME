"""Native tabular feature recipes, fitted replay and ordinary discovery."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from itertools import combinations, islice, product
from typing import TYPE_CHECKING, Generator, Iterable, Literal, Protocol, TypeVar

from ._precision import SUPPORTED_PRECISIONS, normalize_precision
from .config import ComputeBudget, EngineConfig
from .errors import V1UnsupportedError

if TYPE_CHECKING:
    from .compile.flags import CompileFlags
    from .v1_adapter import NativeCompiledGafime

__all__ = [
    "CandidateScore",
    "CompiledDiscovery",
    "CompiledRecipes",
    "FeatureRecipe",
    "FeatureTerm",
    "FittedRecipe",
    "RecipeAdmission",
    "compile_discovery",
    "compile_recipes",
    "generate_recipes",
    "materialize_recipes",
    "score_recipes",
]

_MAX_TERMS = 5
_MAX_CANDIDATES = 1024
_MAX_DISCOVERY_CANDIDATES = 100_000
_MAX_PROJECTION_BYTES = 512 * 1024 * 1024
_MAX_FEATURES = 100_000
_MAX_NAME_LENGTH = 256
_MAX_JSON_CHARACTERS = 32_768
_GENERATED_LEAKY_RELU_SLOPE = 0.01
_FORMAT = "gafime.feature_recipe"
_TRANSFORMS = frozenset(
    {
        "identity",
        "log",
        "exp",
        "sqrt",
        "tanh",
        "sigmoid",
        "square",
        "negate",
        "abs",
        "inverse",
        "cube",
        "relu",
        "leaky_relu",
        "gelu_tanh",
        "silu",
        "softplus",
    }
)
_COMBINERS = frozenset({"multiply", "add", "subtract", "divide", "maximum", "minimum"})
_METRICS = frozenset({"pearson", "r2", "spearman", "mutual_info"})
_T = TypeVar("_T")


class _ArrowStreamProvider(Protocol):
    def __arrow_c_stream__(self, requested_schema: object = None, /) -> object: ...


class _CudaSignal(Protocol):
    def __dlpack_device__(self) -> tuple[int, int]: ...

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> object: ...


def _bounded(values: Iterable[_T], limit: int, label: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence, not a string")
    result = tuple(islice(values, limit + 1))
    if len(result) > limit:
        raise ValueError(f"{label} exceeds its limit of {limit}")
    return result


def _feature_name(name: object) -> None:
    if type(name) is not str or not name or len(name) > _MAX_NAME_LENGTH:
        raise ValueError(
            "feature names must be nonempty strings of at most 256 characters"
        )


def _indices(
    feature_names: Iterable[str], limit: int = _MAX_FEATURES
) -> dict[str, int]:
    names = _bounded(feature_names, limit, "feature names")
    for name in names:
        _feature_name(name)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature names must be nonempty and unique")
    return {name: index for index, name in enumerate(names)}


def _parameter(name: str, parameter: float) -> float:
    if type(name) is not str or name not in _TRANSFORMS:
        raise ValueError("unknown recipe transform")
    if type(parameter) not in (int, float) or not 0 <= parameter <= 1:
        raise ValueError("transform parameter must be a finite number from zero to one")
    if name != "leaky_relu" and parameter != 0:
        raise ValueError("only leaky_relu accepts a nonzero parameter")
    return float(parameter) if parameter else 0.0


def _names(
    values: Iterable[str], supported: frozenset[str], label: str
) -> tuple[str, ...]:
    names = _bounded(values, len(supported), label)
    if not names or any(type(v) is not str or v not in supported for v in names):
        raise ValueError(f"unknown or empty {label}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate {label}")
    return names


@dataclass(frozen=True)
class FeatureTerm:
    """A named input, optionally mean-centered before its unary transform."""

    feature: str
    transform: str = "identity"
    center: bool = False
    parameter: float = 0.0

    def __post_init__(self) -> None:
        _feature_name(self.feature)
        if type(self.center) is not bool:
            raise TypeError("center must be a bool")
        object.__setattr__(
            self, "parameter", _parameter(self.transform, self.parameter)
        )


@dataclass(frozen=True)
class FeatureRecipe:
    """One to five input terms, a left fold of combiners, and a final transform."""

    terms: tuple[FeatureTerm, ...]
    combiners: tuple[str, ...] = ()
    output: str = "identity"
    output_parameter: float = 0.0

    def __post_init__(self) -> None:
        terms = _bounded(self.terms, _MAX_TERMS, "recipe terms")
        combiners = _bounded(self.combiners, _MAX_TERMS - 1, "recipe combiners")
        if not terms or any(type(term) is not FeatureTerm for term in terms):
            raise ValueError("recipes require one to five FeatureTerm objects")
        if len(combiners) != len(terms) - 1 or any(
            type(name) is not str or name not in _COMBINERS for name in combiners
        ):
            raise ValueError("recipes require one valid combiner between terms")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "combiners", combiners)
        object.__setattr__(
            self, "output_parameter", _parameter(self.output, self.output_parameter)
        )

    def _descriptor(self, indices: dict[str, int]):
        try:
            terms = tuple(
                (indices[t.feature], t.transform, t.parameter, t.center)
                for t in self.terms
            )
        except KeyError as error:
            raise ValueError(f"recipe feature {error.args[0]!r} is missing") from error
        return terms, self.combiners, (self.output, self.output_parameter)


@dataclass(frozen=True)
class FittedRecipe:
    """An executable recipe with its training means and precision profile."""

    recipe: FeatureRecipe
    means: tuple[float | None, ...]
    precision: str = field(default="fp64", kw_only=True)

    def __post_init__(self) -> None:
        if type(self.recipe) is not FeatureRecipe:
            raise TypeError("recipe must be a FeatureRecipe")
        precision = normalize_precision(self.precision)
        means = _bounded(self.means, _MAX_TERMS, "fitted means")
        if len(means) != len(self.recipe.terms):
            raise ValueError("one fitted mean entry is required per term")
        checked = []
        for term, mean in zip(self.recipe.terms, means):
            if term.center:
                if type(mean) not in (int, float) or not -math.inf < mean < math.inf:
                    raise ValueError("centered terms require a finite fitted mean")
                try:
                    value = float(mean)
                except OverflowError as error:
                    raise ValueError(
                        "fitted means must be representable as FP64"
                    ) from error
                if precision == "fp64":
                    if value != mean:
                        raise ValueError("fitted means must be exact binary64 values")
                elif (
                    abs(value) > float.fromhex("0x1.fffffep+127")
                    or struct.unpack("<f", struct.pack("<f", value))[0] != mean
                ):
                    raise ValueError("fitted means must be exact binary32 values")
                checked.append(value)
            elif mean is None:
                checked.append(None)
            else:
                raise ValueError("uncentered terms require a null mean")
        object.__setattr__(self, "means", tuple(checked))
        object.__setattr__(self, "precision", precision)

    def apply(
        self, X: Iterable[Iterable[float]], feature_names: Iterable[str]
    ) -> list[float]:
        """Materialize one signal on new data by feature name without refitting."""
        indices = _indices(feature_names)
        descriptor = self.recipe._descriptor(indices)
        from .gafime_py import _apply_recipe

        return _apply_recipe(X, len(indices), descriptor, self.means, self.precision)

    def apply_to_compiled(self, artifact: NativeCompiledGafime) -> bytes:
        """Return owned little-endian bytes from the existing resident matrix.

        FP32 and mixed materialize binary32 values. FP64 materializes binary64.
        """
        return self._execute_compiled(artifact, "_apply_fitted_resident_recipe")

    def pearson_on_compiled(self, artifact: NativeCompiledGafime) -> float:
        """Score this fitted recipe against the current resident target."""
        return self._execute_compiled(artifact, "_score_fitted_resident_recipe_pearson")

    def _execute_compiled(self, artifact: NativeCompiledGafime, operation: str):
        from .v1_adapter import NativeCompiledGafime

        if not isinstance(artifact, NativeCompiledGafime):
            raise TypeError("expected a compiled GAFIME artifact")
        artifact._ensure_open()
        handle = artifact.native_handle
        execute = getattr(handle, operation, None)
        if not callable(execute):
            raise V1UnsupportedError("the native artifact cannot replay fitted recipes")
        if handle.precision != self.precision:
            raise ValueError("compiled artifact precision must match the fitted recipe")
        indices = _indices(artifact._source_feature_names)
        if len(indices) != handle.cols:
            raise ValueError(
                "recipe feature names must match the resident matrix width"
            )
        descriptor = self.recipe._descriptor(indices)
        return _execute_resident(artifact, execute, descriptor, self.means)

    def to_json(self) -> str:
        """Encode an executable versioned recipe, including its fitted state."""
        return json.dumps(
            {
                "format": _FORMAT,
                "version": 1,
                "precision": self.precision,
                "terms": [
                    {
                        "feature": term.feature,
                        "transform": term.transform,
                        "center": term.center,
                        "parameter": term.parameter,
                    }
                    for term in self.recipe.terms
                ],
                "combiners": self.recipe.combiners,
                "output": self.recipe.output,
                "output_parameter": self.recipe.output_parameter,
                "means": self.means,
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> FittedRecipe:
        """Load a version-one fitted recipe and reject unknown formats."""
        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            raise ValueError("expected a bounded recipe JSON string")
        try:
            data = json.loads(payload, object_pairs_hook=_unique_object)
            if type(data) is not dict or set(data) != {
                "format",
                "version",
                "precision",
                "terms",
                "combiners",
                "output",
                "output_parameter",
                "means",
            }:
                raise ValueError("invalid recipe JSON fields")
            if (
                data["format"] != _FORMAT
                or type(data["version"]) is not int
                or data["version"] != 1
                or data["precision"] not in SUPPORTED_PRECISIONS
            ):
                raise ValueError("unsupported recipe format, version or precision")
            if any(
                type(data[field]) is not list
                for field in ("terms", "combiners", "means")
            ):
                raise ValueError(
                    "recipe terms, combiners and means must be JSON arrays"
                )
            terms = _bounded(data["terms"], _MAX_TERMS, "recipe terms")
            if any(
                type(term) is not dict
                or set(term) != {"feature", "transform", "center", "parameter"}
                for term in terms
            ):
                raise ValueError("invalid recipe term fields")
            recipe = FeatureRecipe(
                tuple(FeatureTerm(**term) for term in terms),
                data["combiners"],
                data["output"],
                data["output_parameter"],
            )
            return cls(recipe, data["means"], precision=data["precision"])
        except (TypeError, RecursionError) as error:
            raise ValueError("invalid recipe JSON shape") from error


def _execute_resident(artifact, execute, descriptor, means):
    try:
        return execute(descriptor, means)
    except NotImplementedError as error:
        raise V1UnsupportedError(str(error)) from error
    except BaseException:
        artifact._close_after_native_failure()
        raise


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate recipe JSON field")
    return result


@dataclass(frozen=True)
class CandidateScore:
    """One candidate's metric scores or its first invalid row."""

    recipe: FeatureRecipe
    scores: tuple[tuple[str, float], ...]
    fitted: FittedRecipe | None
    invalid_row: int | None


def generate_recipes(
    feature_names: Iterable[str],
    *,
    transforms: Iterable[str] = ("identity",),
    combiners: Iterable[str] = ("multiply",),
    include_unary: bool = True,
    max_candidates: int = _MAX_CANDIDATES,
    interaction_arities: Iterable[int] = (2,),
    output_transforms: Iterable[str] = ("identity",),
) -> tuple[FeatureRecipe, ...]:
    """Generate a bounded ordered family of constructed tabular recipes.

    Each interaction uses distinct columns in feature-name order. For each requested
    arity, every term transform, combiner position and final transform is selected
    independently. Unary candidates come first if enabled. The default generates
    the same unary and pair choices as before. Explicit declarations can use other
    term orders or repeat a column. Generated leaky ReLU uses a slope of 0.01.
    Explicit max_candidates values up to 100,000 are for discovery with a
    projection_bytes budget. Generation never truncates the declared family.
    """
    if (
        type(max_candidates) is not int
        or not 1 <= max_candidates <= _MAX_DISCOVERY_CANDIDATES
    ):
        raise ValueError(
            f"max_candidates must be from 1 to {_MAX_DISCOVERY_CANDIDATES}"
        )
    if type(include_unary) is not bool:
        raise TypeError("include_unary must be a bool")
    # Choosing all five features can yield just one recipe. Keep the
    # historical input bound for smaller requests and widen only by opt-in.
    name_limit = min(_MAX_FEATURES, max(_MAX_CANDIDATES, max_candidates) + 1)
    names = tuple(_indices(feature_names, name_limit))
    transforms = _names(transforms, _TRANSFORMS, "transforms")
    combiners = _names(combiners, _COMBINERS, "combiners")
    output_transforms = _names(output_transforms, _TRANSFORMS, "output transforms")
    requested_arities = _bounded(
        interaction_arities, _MAX_TERMS - 1, "interaction arities"
    )
    if any(
        type(arity) is not int or not 2 <= arity <= _MAX_TERMS
        for arity in requested_arities
    ):
        raise ValueError("interaction arities must be integers from 2 to 5")
    if len(set(requested_arities)) != len(requested_arities):
        raise ValueError("duplicate interaction arities")
    arities = ((1,) if include_unary else ()) + requested_arities
    count = len(output_transforms) * sum(
        math.comb(len(names), arity)
        * len(transforms) ** arity
        * len(combiners) ** (arity - 1)
        for arity in arities
    )
    if not 1 <= count <= max_candidates:
        raise ValueError("generated recipe count is empty or exceeds max_candidates")
    terms = {
        name: tuple(
            FeatureTerm(
                name,
                op,
                parameter=_GENERATED_LEAKY_RELU_SLOPE if op == "leaky_relu" else 0,
            )
            for op in transforms
        )
        for name in names
    }
    outputs = tuple(
        (op, _GENERATED_LEAKY_RELU_SLOPE if op == "leaky_relu" else 0.0)
        for op in output_transforms
    )
    candidates = []
    for arity in arities:
        if arity > len(names):
            continue
        folds = tuple(product(combiners, repeat=arity - 1))
        for group in combinations(names, arity):
            for selected_terms in product(*(terms[name] for name in group)):
                for operators, (output, parameter) in product(folds, outputs):
                    candidates.append(
                        FeatureRecipe(selected_terms, operators, output, parameter)
                    )
    return tuple(candidates)


def materialize_recipes(
    X: Iterable[Iterable[float]] | _ArrowStreamProvider,
    feature_names: Iterable[str],
    recipes: Iterable[tuple[str, FittedRecipe]],
    *,
    input_format: Literal["rows", "arrow"] = "rows",
):
    """Apply named fitted recipes to one dataset and export an owned Arrow batch.

    Output columns follow the supplied order. All recipes use the same fitted
    precision. The Arrow fields hold Float32 for fp32 or mixed, and Float64 for
    fp64. A domain or overflow error rejects the whole batch at the earliest row.
    If multiple recipes reject the same row, the first output column identifies
    the error. Row indices start at zero.

    Set input_format="arrow" for a CPU Arrow C Stream provider whose column
    names exactly match feature_names in order. The default reads numeric rows.
    """
    if type(input_format) is not str or input_format not in ("rows", "arrow"):
        raise ValueError("input_format must be 'rows' or 'arrow'")
    names = _indices(feature_names)
    entries = _bounded(recipes, _MAX_CANDIDATES, "fitted recipes")
    if not entries:
        raise ValueError("expected at least one named FittedRecipe")

    seen: set[str] = set()
    precision = None
    descriptors = []
    for entry in entries:
        if (
            type(entry) is not tuple
            or len(entry) != 2
            or type(entry[1]) is not FittedRecipe
        ):
            raise ValueError("expected (column_name, FittedRecipe) pairs")
        name, fitted = entry
        if (
            type(name) is not str
            or not name
            or len(name) > _MAX_NAME_LENGTH
            or "\0" in name
        ):
            raise ValueError("invalid Arrow output column name")
        if name in seen:
            raise ValueError("duplicate Arrow output column name")
        seen.add(name)
        if precision is not None and precision != fitted.precision:
            raise ValueError("all fitted recipes must use the same precision")
        precision = fitted.precision
        descriptors.append((name, fitted.recipe._descriptor(names), fitted.means))

    from .gafime_py import _materialize_recipes

    arrow_names = tuple(names) if input_format == "arrow" else None
    return _materialize_recipes(
        X, len(names), tuple(descriptors), precision, arrow_names
    )


@dataclass(frozen=True)
class CompiledDiscovery:
    """Ordinary compiled artifact and immutable recipe bindings for its columns.

    For a row in an analysis or its significance tables, use `row.combo[0]`
    to index `fitted` and `declaration_indices`. Rejections are pairs of
    original declaration index and first invalid row. All indices start at zero.
    `projection_backend` identifies the pointwise evaluator. Training means
    always come from Core. The report identifies the scoring backend.
    Closing the artifact leaves its returned reports and fitted recipes usable.
    """

    artifact: NativeCompiledGafime
    fitted: tuple[FittedRecipe, ...]
    declaration_indices: tuple[int, ...]
    rejected: tuple[tuple[int, int], ...]
    projection_backend: str = "core"

    def iter_cuda_features(
        self, indices: Iterable[int]
    ) -> Generator[tuple[int, _CudaSignal], None, None]:
        """Pull selected resident columns as experimental CUDA DLPack producers.

        Supply nonempty, distinct compact indices such as row.combo[0].
        Each pull yields (original declaration index, one-shot producer).
        The CUDA scoring artifact must remain open on its owner thread for
        each pull. Returned signals are independent of it and of one another.
        Requires the opt-in Linux CUDA extension and matching export payload.
        """
        artifact = self.artifact
        artifact._ensure_open()
        handle = artifact.native_handle
        if handle.selected_backend != "cuda":
            raise V1UnsupportedError("feature delivery requires CUDA scoring")
        export = getattr(handle, "_apply_local_cuda_recipe_dlpack", None)
        if not callable(export):
            raise V1UnsupportedError(
                "CUDA feature delivery requires local-cuda-recipe-dlpack"
            )
        width = len(self.declaration_indices)
        if width != handle.cols or width != len(self.fitted):
            raise ValueError("discovery bindings do not match the projected width")
        selected = _bounded(indices, width, "compact feature indices")
        if not selected or any(
            type(i) is not int or not 0 <= i < width for i in selected
        ):
            raise ValueError("expected nonempty, in-range compact feature indices")
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate compact feature index")
        # A caller-supplied iterator can close the artifact during validation.
        artifact._ensure_open()
        # Address the frozen projection directly. Resolving all names on
        # every pull would cost O(selected columns * projected width).
        identity = FeatureRecipe((FeatureTerm("signal"),))

        def pull():
            for index in selected:
                artifact._ensure_open()
                if artifact.native_handle is not handle:
                    raise RuntimeError("discovery artifact changed during delivery")
                descriptor = identity._descriptor({"signal": index})
                yield (
                    self.declaration_indices[index],
                    _execute_resident(artifact, export, descriptor, (None,)),
                )

        return pull()

    def __enter__(self) -> CompiledDiscovery:
        self.artifact._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.artifact.close()


def compile_discovery(
    X: Iterable[Iterable[float]] | Iterable[_ArrowStreamProvider],
    y: Iterable[float] | str,
    feature_names: Iterable[str],
    recipes: Iterable[FeatureRecipe],
    *,
    config: EngineConfig | None = None,
    flags: CompileFlags | None = None,
    input_format: Literal["rows", "paired_arrow"] = "rows",
    projection: Literal["core", "backend"] = "core",
    projection_bytes: int | None = None,
) -> CompiledDiscovery:
    """Fit mathematical features once and run ordinary unary discovery.

    Supply explicit recipes or the output of `generate_recipes`. A custom
    config must allow every declaration and set budget.max_comb_size=1.
    Recipe arities from one to five are independent of this unary scoring
    plan. The selected backend scores the projected matrix, including its
    ordinary ranking, optional significance and target replacement lifecycle.
    Use a context manager or explicitly close the returned artifact.

    Core fits training means and evaluates the operators by default.
    Experimental projection="backend" requires an explicit GPU backend and
    a matching source build and payload. The device evaluates each recipe,
    returns accepted signals to the host and receives the compact scoring
    matrix. Core replay can differ in the final bits for device math functions.

    By default at most 1,024 declarations and ten million candidate rows
    are allowed. Set projection_bytes to bound the full typed matrix before
    rejection (up to 512 MiB), permitting up to 100,000 declarations within
    the scoring budget. This limit excludes source data and working storage.

    With input_format="paired_arrow", X supplies ordered Arrow C Stream
    providers with the declared features followed by the named target y.
    """
    from . import v1_adapter as adapter

    if type(input_format) is not str or input_format not in ("rows", "paired_arrow"):
        raise ValueError("input_format must be 'rows' or 'paired_arrow'")
    if type(projection) is not str or projection not in ("core", "backend"):
        raise ValueError("projection must be 'core' or 'backend'")
    if config is None:
        config = EngineConfig(budget=ComputeBudget(max_comb_size=1))
    if not isinstance(config, EngineConfig):
        raise TypeError("config must be an EngineConfig")
    projection_backend = "core"
    if projection == "backend":
        projection_backend = str(config.backend).strip().lower()
        if projection_backend == "hip":
            projection_backend = "rocm"
        if projection_backend not in ("cuda", "rocm", "metal"):
            raise V1UnsupportedError(
                "projection='backend' requires an explicit CUDA, ROCm or Metal backend"
            )
    if config.enable_decision_path_functions or config.enable_time_series_functions:
        raise V1UnsupportedError("recipe discovery requires the continuous family")
    payload = adapter._config_payload(config)
    graph, export = adapter._compile_flag_values(flags)
    adapter._validate_graph_request(config, graph)
    payload["compile_flags"] = {"graph": graph, "export": export}
    limit = _MAX_CANDIDATES
    if projection_bytes is not None:
        if (
            type(projection_bytes) is not int
            or not 1 <= projection_bytes <= _MAX_PROJECTION_BYTES
        ):
            raise ValueError(
                "projection_bytes must be a positive integer at most 512 MiB"
            )
        limit = min(
            _MAX_DISCOVERY_CANDIDATES, int(config.budget.max_combinations_per_k)
        )
        if limit <= 0:
            raise ValueError("max_combinations_per_k must be positive")
    names, declarations = _recipe_request(feature_names, recipes, limit)
    descriptors = tuple(recipe._descriptor(names) for recipe in declarations)
    arrow_names = None
    if input_format == "paired_arrow":
        _feature_name(y)
        arrow_names = tuple(names)
    boundary = adapter._load_boundary_for_backend(config.backend)
    compile_native = getattr(boundary, "_compile_recipe_discovery", None)
    if not callable(compile_native):
        raise V1UnsupportedError("native boundary lacks recipe discovery")
    try:
        handle, metadata = compile_native(
            payload,
            X,
            y,
            len(names),
            descriptors,
            arrow_names,
            projection == "backend",
            projection_bytes=projection_bytes,
        )
    except NotImplementedError as error:
        # Acquisition can propagate a caller's iterator error. Translate
        # only explicit capability failures from the projection boundary.
        if projection == "backend" and str(error).startswith(
            (
                "backend projection requires a local-resident-recipe-experiment build",
                "backend projection unsupported: ",
            )
        ):
            raise V1UnsupportedError(str(error)) from error
        raise
    if graph:
        adapter._require_native_graph_activation(handle)
    try:
        if projection == "backend" and handle.selected_backend != projection_backend:
            raise V1UnsupportedError("projection and scoring backends do not match")
        fitted = []
        indices = []
        rejected = []
        for index, (recipe, (means, row)) in enumerate(
            zip(declarations, metadata, strict=True)
        ):
            if row is not None:
                rejected.append((index, row))
            else:
                fitted.append(FittedRecipe(recipe, means, precision=config.precision))
                indices.append(index)
        if handle.cols != len(fitted):
            raise RuntimeError("recipe bindings do not match projected width")
        projector = (
            "Core" if projection == "core" else f"Experimental {projection_backend}"
        )
        artifact = adapter.NativeCompiledGafime(
            config=config,
            feature_names=[f"recipe[{index}]" for index in indices],
            native_handle=handle,
            boundary_name=str(getattr(boundary, "BOUNDARY_NAME", "gafime-py")),
            graph_requested=graph,
            export=export,
            warnings=[
                f"{projector} projected {len(fitted)} recipes for continuous scoring. "
                f"Rejected {len(rejected)} before ranking and significance."
            ],
        )
        return CompiledDiscovery(
            artifact, tuple(fitted), tuple(indices), tuple(rejected), projection_backend
        )
    except BaseException:
        handle.close()
        raise


def score_recipes(
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str],
    recipes: Iterable[FeatureRecipe],
    *,
    metrics: Iterable[str] = ("pearson",),
    mi_bins: int = 32,
    precision: str = "fp64",
) -> tuple[CandidateScore, ...]:
    """Fit and score explicit recipes in input order at the selected Core precision."""
    precision = normalize_precision(precision)
    cols, recipes, metrics, descriptors = _score_request(
        feature_names, recipes, metrics, mi_bins
    )
    from .gafime_py import _score_recipes

    rows = _score_recipes(X, y, cols, descriptors, metrics, mi_bins, precision)
    return _collect_scores(rows, recipes, metrics, precision)


def compile_recipes(
    X: Iterable[Iterable[float]],
    y: Iterable[float],
    feature_names: Iterable[str],
    recipes: Iterable[FeatureRecipe],
    *,
    metrics: Iterable[str] = ("pearson",),
    mi_bins: int = 32,
    precision: str = "fp64",
    admission: RecipeAdmission | None = None,
) -> CompiledRecipes:
    """Own a Core dataset and scoring declaration for repeated recipe analysis."""
    precision = normalize_precision(precision)
    if admission is not None and type(admission) is not RecipeAdmission:
        raise TypeError("admission must be a RecipeAdmission")
    cols, recipes, metrics, descriptors = _score_request(
        feature_names, recipes, metrics, mi_bins
    )
    from .gafime_py import _compile_recipes

    native = _compile_recipes(
        X,
        y,
        cols,
        descriptors,
        metrics,
        mi_bins,
        precision,
        None if admission is None else admission._native,
    )
    return CompiledRecipes(native, recipes, metrics, precision)


class RecipeAdmission:
    """Share a native candidate-row budget among explicit compiled Core handles."""

    __slots__ = ("_native",)

    def __init__(self, max_candidate_rows: int):
        if type(max_candidate_rows) is not int or max_candidate_rows <= 0:
            raise ValueError("max_candidate_rows must be a positive integer")
        from .gafime_py import _RecipeAdmission

        self._native = _RecipeAdmission(max_candidate_rows)

    @property
    def max_candidate_rows(self) -> int:
        return self._native.max_candidate_rows

    @property
    def active_candidate_rows(self) -> int:
        return self._native.active_candidate_rows


class CompiledRecipes:
    """Core resident recipes created by :func:`compile_recipes`."""

    __slots__ = ("_native", "_recipes", "_metrics", "_precision")

    def __init__(self, native, recipes, metrics, precision):
        self._native = native
        self._recipes = recipes
        self._metrics = metrics
        self._precision = precision

    @property
    def closed(self) -> bool:
        """Whether this object's resident storage has been released."""
        return self._native.closed

    def analyze(self) -> tuple[CandidateScore, ...]:
        """Score the ordered recipes on the currently held dataset."""
        rows = self._native.analyze()
        return _collect_scores(rows, self._recipes, self._metrics, self._precision)

    def batches(
        self, limit: int = 16
    ) -> Generator[tuple[CandidateScore, ...], None, None]:
        """Pull ordered Core scores for the target current at this call.

        A successful target replacement or close invalidates future pulls.
        Close the generator to cancel the unrequested suffix. Already returned
        scores remain owned. Each pull releases its work budget before yielding.
        """
        if type(limit) is not int or not 1 <= limit <= _MAX_CANDIDATES:
            raise ValueError(f"limit must be an integer from 1 to {_MAX_CANDIDATES}")
        native, recipes = self._native, self._recipes
        metrics, precision = self._metrics, self._precision
        generation = native.generation()

        def pull():
            first = 0
            while first < len(recipes):
                rows = native.batch(generation, first, limit)
                end = first + len(rows)
                yield _collect_scores(rows, recipes[first:end], metrics, precision)
                first = end

        return pull()

    def replace_target(self, y: Iterable[float]) -> None:
        """Own a new equal-length target without rebuilding feature storage."""
        self._native.replace_target(y)

    def close(self) -> None:
        """Release native data and scoring scratch immediately."""
        self._native.close()

    def __enter__(self) -> CompiledRecipes:
        if self.closed:
            raise RuntimeError("compiled recipes are closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _recipe_request(feature_names, recipes, limit=_MAX_CANDIDATES):
    indices = _indices(feature_names)
    recipes = _bounded(recipes, limit, "recipes")
    if not recipes or any(type(r) is not FeatureRecipe for r in recipes):
        raise ValueError("expected at least one FeatureRecipe")
    if len(set(recipes)) != len(recipes):
        raise ValueError("duplicate recipe")
    return indices, recipes


def _score_request(feature_names, recipes, metrics, mi_bins):
    indices, recipes = _recipe_request(feature_names, recipes)
    metrics = _names(metrics, _METRICS, "metrics")
    if type(mi_bins) is not int or not 2 <= mi_bins <= 96:
        raise ValueError("mi_bins must be an integer from 2 to 96")
    descriptors = tuple(recipe._descriptor(indices) for recipe in recipes)
    return len(indices), recipes, metrics, descriptors


def _collect_scores(rows, recipes, metrics, precision) -> tuple[CandidateScore, ...]:
    return tuple(
        CandidateScore(
            recipe,
            tuple(zip(metrics, values, strict=True)) if invalid_row is None else (),
            FittedRecipe(recipe, means, precision=precision)
            if invalid_row is None
            else None,
            invalid_row,
        )
        for recipe, (means, values, invalid_row) in zip(recipes, rows, strict=True)
    )
