# GAFIME Usage Guide

This is the concise operational guide to `GafimeEngine`, `EngineConfig`, and
`ComputeBudget`. Start with [README.md](README.md) for installation and the fast
path, use the [practice notebook](docs/notebooks/gafime_tutorial.ipynb) for a
guided walkthrough, and use the
[authoritative v1 API reference](docs/notebooks/gafime_v1_api_reference.ipynb)
for every public parameter, lifecycle, integration, result field, and
compatibility surface. Maintainer architecture remains normative in
[docs/contract.md](docs/contract.md); the
[historical full API notebook](docs/notebooks/gafime_full_api_reference_notebook.ipynb)
is pre-v1 evidence rather than current guidance.

This guide describes the `1.0.0` source target, not proof that this version
has been published or finally qualified. Check [release status](docs/releases/STATUS.md),
GitHub Releases, and PyPI before installing an exact public version.

## The Engine Configuration

When you instantiate GAFIME, you can pass a configuration object to strictly define its boundaries, random deterministic states, and validation thresholds.

```python
from gafime import GafimeEngine, EngineConfig, ComputeBudget

config = EngineConfig(
    budget=ComputeBudget(
        max_comb_size=2,                # Maximum interaction depth (1 = unary, 2 = pairs, 3 = trios)
        max_combinations_per_k=5000,    # Max combinations to search at each depth dimension
        top_features_for_higher_k=50,   # How many of the best unary features pass to the pairwise step
        keep_in_vram=True,              # Allows the selected backend's bounded resident cache
        vram_budget_mb=6144             # GPU admission budget when a GPU backend is selected
    ),
    metric_names=("pearson", "spearman", "mutual_info", "r2"), # Metrics to evaluate interactions against
    num_repeats=3,                      # Selected-candidate bootstrap repeat count
    stability_std_threshold=0.10,       # Maximum conditional bootstrap metric std
    permutation_tests=25,               # How many random target shuffles to perform for significance testing
    significance_top_n=50,              # Maximum selected interactions evaluated/reported for significance
    permutation_p_threshold=0.05,       # Maximum p-value allowed to consider a signal "real"
    mi_bins=96,                         # Adaptive maximum bins for mutual information
    backend="auto",                     # Uses the v1 resolver for Rust CPU or configured GPU payloads
    precision="mixed"                   # Keyword-only: fp32, mixed (default), or fp64
)

engine = GafimeEngine(config=config)
```

`precision` is the only independently configurable public precision surface:

- `fp32`: fp32 ingest/storage, pointwise arithmetic, reductions/statistics,
  ranking, and public results.
- `mixed` (default): fp32 ingest/storage and pointwise arithmetic, with fp64
  reductions/statistics, ranking, and public results.
- `fp64`: fp64 ingest/storage, pointwise arithmetic, reductions/statistics,
  ranking, and public results, with no fp32 intermediate.

Core, CUDA, and ROCm support all three profiles in the existing distribution
families. Metal supports `fp32` only. Explicit `backend="metal"` mixed/fp64
requests fail before input coercion, payload discovery, or allocation;
`backend="auto"` may exclude Metal and select Core for those profiles.
Historical `storage_dtype`/`compute_policy` keywords are no longer accepted,
even as a pair. Use `precision="fp32"`, `"mixed"`, or `"fp64"`; reported storage
and result dtypes remain capability metadata, not independent controls.

`mi_bins` is a ceiling. GAFIME selects the largest sample-safe histogram shape
from `2, 4, 8, 12, 16, 24, 32, 48, 64, 96` using the v0.4.1 density rule
`8 * bins^2 <= n_samples`; Metal is capped at 48, and 2 is the minimum fallback
for very small samples. Setting a value between templates rounds the ceiling
down, never up to 96.

`significance_top_n` is separate from
`budget.top_features_for_higher_k`. The former bounds significance/report
selection; the latter controls the unary shortlist used to generate
higher-order candidates.

Current v1 permutation significance uses family-wise Westfall-Young maxT.
Published v0.4.7 and `v0.5.0-legacy` used candidate-wise tests with one shared
Python RNG stream, so their stochastic p-values and final significance
decisions are not numerically interchangeable with current reports. Fixed-seed
one-shot, resident, and explicit-compiled runs within current v1 remain exact
parity contracts.

GPU maxT stays on the requested backend. CUDA uses its compact native
permutation ABI for target-independent families. Adaptive families, ROCm, Metal,
and older CUDA payloads repeat device screening and obtain complete-family maxima
through bounded device ranking; the observed target is restored before the
resident artifact can be reused.

Available public backend names are `"auto"`, `"core"`, `"cpu"`, `"cuda"`,
`"rocm"`, `"hip"`, and `"metal"`. `backend="gpu"` is rejected because it is
ambiguous in v1; request a vendor backend explicitly.

The canonical constructor accepts the first ten `EngineConfig` fields
positionally through `device_id`; precision, `mi_approximate` and generated-family
controls are keyword-only. `ComputeBudget` accepts only its first six fields
positionally. Removed v0.x keywords, including `enable_discrete_functions=False`,
raise `TypeError`; historical positional layouts are not reinterpreted.

## Maintained Native Helpers

`gafime.subfunctions` remains a lazy, explicitly exported native helper
namespace. `DataQualityAnalyzer` retains its behavior but warns on construction;
its future Polars replacement (#87, v1.1/v1.2) will be caller-opt-in, never silent
cleaning or deletion. `OTSEncoder` stays unchanged; backend-neutral OTS work is
deferred to #119. The three retired scheduler helpers and obsolete extension
lookup paths are not supported. See [the pruning disposition](docs/legacy-pruning.md).

## Compile Artifacts

`gafime.compile` creates an in-memory compiled artifact that owns the coerced
native data, Rust-owned plan, backend session, and optional result-export state.
Repeated `artifact.analyze()` calls reuse resident backend state where the
selected backend supports it.

For continuous eager analysis, `GAFIME_V1_ANALYZE_CACHE_SIZE=0` selects the
stateless one-shot boundary. A positive capacity enables the content-keyed eager
resident LRU when `keep_in_vram=True`. The LRU and its capacity are local to the
calling thread because the native PyO3 artifacts are thread-affine. Explicit
compiled artifacts do not use that LRU: they own their matrix and plan until
`close()`, and must be analyzed, updated, and closed on their creation thread. See
[docs/eager-resident-compiled-execution.md](docs/eager-resident-compiled-execution.md)
for lifetime, performance, and correctness details.

Native calls currently hold the Python GIL; other Python threads and Ctrl-C
handling may wait for the call to return. Core's internal candidate-level Rayon
parallelism is unaffected. This is not an asynchronous or cancellation API.

The current extension transports validated continuous inputs as contiguous
little-endian buffers in the selected resident dtype: fp32 for `fp32`/`mixed`
and fp64 for `fp64`. Representable NaN and infinity values are accepted; finite
values outside the selected storage range are rejected on every execution path.
Integer seeds retain all Python integer words for candidate planning. With
`random_seed=None`, each `analyze()` call receives a fresh stochastic stream,
including replay through an explicit compiled artifact.

```python
import gafime
from gafime import CompileFlags, ComputeBudget, EngineConfig

config = EngineConfig(
    backend="auto",
    metric_names=("pearson", "r2"),
    budget=ComputeBudget(
        max_comb_size=3,
        max_combinations_per_k=5000,
        top_features_for_higher_k=50,
    ),
    permutation_tests=0,
    num_repeats=1,
)

artifact = gafime.compile(
    X,
    y,
    feature_names=feature_names,
    config=config,
    flags=CompileFlags(export=True),
)
try:
    report = artifact.analyze()
    print(artifact.backend)
    print(report.interactions.top_k(5, metric_name="pearson"))
    arrow_capsules = artifact.export_arrow()
finally:
    artifact.close()
```

`CompileFlags(export=True)` enables Arrow C Data export for the compact native
result table. Backend graph capture/replay is owned by the selected native
payload and must not change result semantics or introduce silent fallback.

`artifact.flags` provides the effective `CompileFlags` view. Native planning
remains Rust-owned; use `export_arrow()` to export the compact result table.
Arrow result export is distinct from Arrow input ingestion.

## Decision Paths and Time-Series Candidates

GAFIME reports continuous interactions by default. Optional decision-path or
time-series family generation is enabled through `EngineConfig`:

```python
config = EngineConfig(
    metric_names=("pearson", "r2"),
    enable_decision_path_functions=True,
    permutation_tests=25,
    decision_path_max_depth=2,
    decision_path_max_paths=32,
)

ts_config = EngineConfig(
    metric_names=("pearson", "r2"),
    enable_time_series_functions=True,
    time_series_lags=(1, 2, 4, 8),
    time_series_windows=(4, 8, 16),
    budget=ComputeBudget(max_comb_size=2, max_time_series_candidates=1000),
)
```

Decision-path permutation maxT rediscovers paths independently for every
permuted target, rebuilds the expanded feature family, and rescans unary and
higher-order candidates. Bootstrap stability remains available through
`num_repeats` and keeps its conditional-on-selection interpretation.

The v0.4 discrete candidate family is no longer part of the current engine API.
Tree-like threshold and region structure now belongs to the native
`decision_path` family.

The top-level `DecisionPathCandidate` data object remains available for code
that stores or exchanges v0.5 path descriptors. Current analysis results are
still returned as `InteractionResult` records; the compatibility object does
not add a separate execution path.

## Compatibility Utilities

`GafimeSelector`, `GafimeStreamer`, and `generate_tutorial` are available from
the top-level package as in v0.4.7. `GafimeStreamer` reads batches from CSV,
Parquet, and Arrow IPC files through Polars. `generate_tutorial(path)` writes
a notebook using the current v1 API.

On the v1.1 development line, pip resolves `polars>=1.3,<2` on Python 3.10
and `polars>=2.2,<3` on Python 3.11 and newer. Install GAFIME normally to let
its package metadata select the matching dependency. The published v1.0 line
retains its Polars 1 requirement. See [issue #87](https://github.com/onlyxItachi/GAFIME/issues/87)
for the staged migration and [the ingest contract](docs/ingest-validation.md)
for ordering and ownership guarantees.

## Available Evaluation Metrics

The `EngineConfig` accepts a `metric_names` tuple. You can use any combination:

* **`pearson`**: Classical linear correlation. Great for continuous features vs continuous targets.
* **`spearman`**: Rank correlation. Perfect when you suspect monotonic (but non-linear) relationships.
* **`mutual_info`**: Non-negative dependency score. Core uses adaptive quantile
  MI unless `mi_approximate=True`; GPU scoring uses fixed equal-width adaptive
  templates under the backend's bin ceiling.
* **`r2`**: Pearson correlation squared and clamped to `[0, 1]`. It is not a
  fitted-regression coefficient of determination. Exact zero variance maps to
  zero; arithmetic failure remains NaN instead of being clamped into a score.

## Arithmetic Operators

The base `GafimeEngine` scores the combinations it plans internally via `engine.analyze(X, y)`. If you want to control how selected pairwise interactions are materialized (for example `multiply`, `add`, `subtract`, or `divide`), use the Scikit-Learn wrapper instead:

```python
import numpy as np
from gafime import GafimeSelector

X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 5.0]], dtype=float)
y = np.array([0.2, 0.5, 0.9], dtype=float)

selector = GafimeSelector(operator="multiply", metric="pearson", backend="auto")
selector.fit(X, y)
```

* **`multiply`**: $X_1 \times X_2$ (Most common).
* **`add`**: $X_1 + X_2$.
* **`subtract`**: $X_1 - X_2$.
* **`divide`**: $X_1 \div X_2$ (Uses a guarded positive epsilon denominator when $|X_2|$ is too small).

## Using the Underlying Report

The engine's `analyze` function returns a `DiagnosticReport` dataclass which is rich with information, allowing you to debug exactly why a pipeline thought a feature was interesting:

```python
import numpy as np
from gafime import GafimeEngine, EngineConfig

X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 5.0]], dtype=float)
y = np.array([0.2, 0.5, 0.9], dtype=float)

engine = GafimeEngine(config=EngineConfig())
report = engine.analyze(X, y)

print(f"Signal Detected: {report.decision.signal_detected}")

# View the conditional bootstrap metric standard deviation for the top interaction
print(report.stability[0].metrics_std)

# View finite-permutation family-wise maxT p-values when requested and supported
print(report.permutations[0].p_values)
```

`metrics_std` is computed by bootstrapping an already-selected candidate on the
same rows that selected it. It measures variability conditional on selection,
not out-of-sample or out-of-fold performance, and it does not correct selection
bias. Use an untouched holdout or nested cross-validation before treating a
selected interaction as generalizable.
