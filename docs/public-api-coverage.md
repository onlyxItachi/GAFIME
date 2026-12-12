# GAFIME v1 Public API Documentation Coverage

This is the authoritative coverage inventory for the current GAFIME v1 Python
surface. It is checked against the installed package and the generated
[v1 API reference](notebooks/gafime_v1_api_reference.ipynb). “Public” includes
explicit compatibility exports, but it does not imply that every result or
native-handle type should be constructed directly.

Coverage classes:

- **primary** — recommended application surface;
- **result model** — returned by a primary API and normally not user-constructed;
- **integration** — supported optional/file/tooling boundary;
- **compatibility** — retained for source compatibility but not preferred for new
  application code;
- **advanced compatibility** — low-level native or plan metadata whose direct use
  requires the caller to preserve documented invariants.

## Top-Level Package

| Symbol | Classification | Source documentation | Long-form reference | Executable coverage | Notes |
|---|---|---|---|---|---|
| `gafime.__version__` | result model | module metadata | environment and API index | CLI/Core smoke | PEP 440 runtime identity |
| `gafime.BackendInfo` | result model | class and fields | report/backend sections | Core report smoke | returned as `report.backend` |
| `gafime.BackendCapabilities` | result model | class, fields, `to_dict()` | capability section | Core capability smoke | returned by `backend_capabilities()` |
| `gafime.CapabilityValue` | result model | class and evidence semantics | capability section | Core capability smoke | `source` is runtime/package/static/unknown |
| `gafime.CompiledGafime` | compatibility | alias documentation | compiled section and API index | compile lifecycle smoke | exact alias of `NativeCompiledGafime` |
| `gafime.CompileFlags` | primary | class and fields | compiled section | compile lifecycle smoke | requests plan/graph/export; does not promise support |
| `gafime.ComputeBudget` | primary | class and every field | complete parameter table | Core smoke and field snapshot | `max_generated_features` is compatibility-reserved |
| `gafime.Decision` | result model | class and fields | report table | Core report smoke | threshold-derived report decision |
| `gafime.DecisionPathCandidate` | compatibility | class, fields, methods | decision-path and compatibility sections | focused descriptor test | portable v0.5 descriptor, not a second engine |
| `gafime.DiagnosticReport` | result model | class, fields, ranking/materialization caveat | report section | Core report smoke | `to_dict()` is deprecated |
| `gafime.EngineConfig` | primary | class and every field | complete parameter table | field/signature and Core smokes | precision/family controls are keyword-only |
| `gafime.FamilyCapability` | result model | class, fields, properties | family/capability sections | family smoke | separates generation from scoring placement |
| `gafime.FamilySignificanceSupport` | result model | class and fields | family/significance sections | family smoke | family-specific significance truth |
| `gafime.dataload` | integration | arguments, formats, return/failures | input section | installed Polars profiles and Arrow-IPC smoke | reads and analyzes one file through Polars |
| `gafime.GafimeEngine` | primary | constructor, `analyze`, `compile`, `compile_arrow_batches` | execution sections | Core/compiled smokes and paired Polars/PyArrow compilation tests | safe public execution boundary |
| `gafime.GafimeSelector` | integration | constructor and estimator methods | sklearn section | sklearn smoke | `n_jobs`/`verbose` are stored compatibility parameters; negative `k` fails validation |
| `gafime.GafimeStreamer` | integration | constructor, list and frame batch methods | input/streaming section | installed Polars profiles and ordered-batch regression tests | `stream_frames()` preserves source dtypes. Non-positive `batch_size` fails before evaluating the row count. |
| `gafime.GafimeV1Error` | result model | exception purpose | fail-closed section | expected-error smoke | base explicit v1 runtime error |
| `gafime.InteractionResult` | result model | class and every field | report table | Core report smoke | includes candidate/provenance/numeric diagnostics |
| `gafime.NativeCompiledGafime` | primary | factory-only construction and every public method/property | compiled lifecycle section | compile/update/close smoke | factory-returned, thread-affine lifecycle; explicit close; no context manager |
| `gafime.V1UnsupportedError` | result model | exception purpose | fail-closed section | expected-error smoke | well-formed but unavailable request |
| `gafime.available_families` | primary | return semantics | family sections | family smoke | returns the current immutable family tuple |
| `gafime.backend_capabilities` | primary | complete signature/probe/failure semantics | capability section | Core and expected-error smokes | `probe=False` never proves GPU availability |
| `gafime.compile` | primary | complete signature/lifecycle | compiled section | compile lifecycle smoke | preferred compiled-artifact factory |
| `gafime.family_capability` | primary | lookup/failure semantics | family sections | family smoke | exact-name lookup |
| `gafime.generate_tutorial` | integration | generator contract | documentation hierarchy | deterministic tutorial parity test | generates the compact practice notebook only |
| `gafime.require_family_supported` | primary | lookup/failure semantics | family sections | family smoke | fail-closed family admission |
| `gafime.subfunctions` | maintained advanced namespace | explicit lazy export contract | helper/API-index section | lazy/import/native helper tests | DQA deprecated on use; OTS retained; prefer top-level safe analysis APIs |

The table covers every name in `gafime.__all__` plus the public runtime version
attribute. CI fails if either side changes without updating this record and the
long-form generator.

## Native tabular recipes

The supported `gafime.recipes` namespace exposes `FeatureTerm`, `FeatureRecipe`,
`FittedRecipe`, `CandidateScore`, `generate_recipes`, `score_recipes`,
`CompiledRecipes`, `compile_recipes`, `RecipeAdmission`, `materialize_recipes`,
`CompiledDiscovery` and `compile_discovery`. Core projection feeds ordinary
continuous scoring, including significance, stability and target updates.
Projection on the selected accelerator requires an experimental source build.
The [recipe specification](feature-recipes.md) covers ordering, fitted JSON,
replay and capability boundaries. The installed-package regressions exercise each
operator, numerical scoring, rejection, generation admission and new-data replay.

## Public Configuration Fields

The reference and signature tests cover all fields of:

- `ComputeBudget`: `max_comb_size`, `max_combinations_per_k`,
  `top_features_for_higher_k`, `max_generated_features`, `keep_in_vram`,
  `vram_budget_mb`, `max_time_series_candidates`,
  `top_k_features_for_time_series`, `max_feature_candidate`;
- `EngineConfig`: `budget`, `metric_names`, `num_repeats`,
  `permutation_tests`, `random_seed`, `stability_std_threshold`,
  `permutation_p_threshold`, `mi_bins`, `backend`, `device_id`, `precision`,
  all time-series and decision-path controls, `significance_top_n`, and
  `mi_approximate`;
- `CompileFlags`: `graph`, `export` (both keyword-only).

Canonical configuration preserves the first six `ComputeBudget` fields and
first ten `EngineConfig` fields positionally; remaining fields are keyword-only.
Historical positional layouts and `storage_dtype`, `compute_policy`, and
`enable_discrete_functions` keywords (including false) are rejected, not remapped.
`backend_capabilities` accepts only the canonical keyword-only precision selector.

## Returned Objects and Public Methods

The reference describes the fields of `BackendInfo`, `InteractionResult`,
`StabilityResult`, `PermutationResult`, `Decision`, and `DiagnosticReport`.
It covers result-sequence iteration/indexing plus `ranked()` and `top_k()`, and
the complete supported lifecycle of `NativeCompiledGafime`: `flags`, `backend`,
`from_engine`, graph/cache diagnostics,
`analyze()`, `update_target()`, `__arrow_c_array__()`, `export_arrow()`, and
`close()`. `__arrow_c_array__()` is the supported Arrow C Data protocol;
application code normally calls `export_arrow()` explicitly.

Field coverage is exhaustive:

- `CapabilityValue`: `value`, `source`, `detail`;
- `BackendCapabilities`: `configured_backend`, `selected_backend`,
  `selection_status`, `selection_detail`, `probe_performed`, `native_boundary`,
  `native_version`, `families`, `graph_support`, `device_significance`,
  `host_significance_fallback`, `permutation_significance`,
  `stability_significance`, `mi_estimator`, `mi_bin_ceiling`,
  `precision_contract`, `payload_build_policy`, `arrow_ingest_mode`,
  `generated_family_graph_limit`, `device`, `probe_details`;
- `FamilySignificanceSupport`: `permutation`, `stability`, `detail`;
- `FamilyCapability`: `name`, `family_id`, `continuous_input`, `cpu_kernel`,
  `cuda_kernel`, `rocm_kernel`, `metal_kernel`, `python_candidate_loop`,
  `generation_placement`, `scoring_placement`, `graph_scope`,
  `native_compact_scoring`, `significance_support`;
- `DecisionPathCandidate`: `features`, `thresholds`, `signs`, `gain`,
  `support`, `round_id`, `native_candidate_id`, `candidate_id`;
- `BackendInfo`: `name`, `device`, `is_gpu`, `memory_total_mb`,
  `memory_free_mb`, `selected_backend`, `execution_placement`,
  `requested_precision`, `effective_precision`, `storage_dtype`,
  `interaction_arithmetic`, `reduction_dtype`, `result_dtype`,
  `metric_accumulators`, `scale_normalization`, `compensated_summation`,
  `interaction_diagnostics_available`;
- `InteractionResult`: `combo`, `feature_names`, `metrics`, `family`,
  `expression`, `params`, `candidate_id`, `interaction_overflow_rows`,
  `interaction_overflow_ratio`, `source_nonfinite`,
  `precision_diagnostics_available`;
- `StabilityResult`: `combo`, `metrics_mean`, `metrics_std`, `family`,
  `expression`, `params`, `candidate_id`;
- `PermutationResult`: `combo`, `p_values`, `family`, `expression`, `params`,
  `candidate_id`;
- `Decision`: `signal_detected`, `message`;
- `DiagnosticReport`: `config`, `feature_names`, `interactions`, `stability`,
  `permutations`, `warnings`, `decision`, `backend`.

## Explicit Module and Compatibility Exports

These names are indexed so their presence is deliberate rather than an
unexplained import accident.

| Module | Explicit exports | Disposition |
|---|---|---|
| `gafime.reporting` | `BackendInfo`, `Decision`, `DiagnosticReport`, `InteractionResult`, `NativeContinuousInteractions`, `NativeReportBuilder`, `PermutationResult`, `StabilityResult` | result models; native sequence and builder are advanced/compatibility |
| `gafime.decision_path` | `DecisionPathCandidate`, `decision_path_candidate_from_record`, `decision_path_candidate_from_result`, `decision_path_feature_names`, `describe_decision_path_candidate`, `evaluate_decision_path_candidate`, `score_decision_path_candidates` | portable descriptor compatibility helpers; not a second planner/executor |
| `gafime.io` | `GafimeStreamer`, `benchmark_streaming`, `create_streamer` | streamer is supported integration; functions are compatibility/diagnostic helpers |
| `gafime.compile` | `compile`, `CompileFlags`, `CompiledGafime`, `NativeCompiledGafime` | callable module and top-level aliases |

`NativeContinuousInteractions.metric_snapshot()` returns a typed CPU buffer
and its logical shape for the full native result sequence. See the [host metric
snapshot contract](eager-resident-compiled-execution.md#host-metric-snapshots).

`gafime.subfunctions` lazily forwards this explicit allowlist from
`gafime.gafime_py`: `BOUNDARY_NAME`, `CompiledContinuousArtifact`,
`ContinuousRecord`, `ContinuousReport`, `DataQualityAnalyzer`, `OTSEncoder`,
`analyze_continuous`, `analyze_continuous_arrow`, `analyze_continuous_buffers`,
`analyze_continuous_cpu`, `analyze_continuous_rows`, `analyze_decision_path`,
`analyze_time_series`, `compile_continuous`, `compile_continuous_buffers`,
`compile_continuous_rows`, `compile_decision_path`, `compile_time_series`, `core_mutual_info`,
`native_version`, and `runtime_capabilities`. These are advanced compatibility
exports. Import, `dir` and `__all__` do not load the extension; removed schedulers
and unlisted native/private names are not forwarded. Obsolete `gafime_cpu`
module lookup paths are removed. New analysis code should use `GafimeEngine`, `compile`,
`backend_capabilities`, `dataload`, and structured reports.
The [direct Core MI primitive](precision-contract.md#direct-core-mutual-information)
documents its immutable CPU input, scoring precision and bounds.

DataQualityAnalyzer retains its current f32 column-oriented methods and
constructor parameters; construction emits `DeprecationWarning`, while import
and attribute lookup do not. The future caller-opt-in Polars replacement is
tracked under #87 for v1.1/v1.2; there is no silent cleaning/deletion/mutation.
`OTSEncoder` is opt-in [ordered target statistics preprocessing](ordered-target-statistics.md).
It preserves the existing constructor and seeded `fit_transform`, `transform`,
`n_categories`, and `get_prior` entry points. `fit`, `reset` and `is_fitted`
expose its training and inference lifecycle. `fit_arrow_batches()` accepts
paired CPU Arrow category and target columns for inference-only fitting.
`transform_arrow_batch()` provides a Float32 Arrow column from a caller-sized
UInt32 category batch.
`export_fitted_state()` and
`from_fitted_state()` save and restore versioned inference aggregates. Its
float32 outputs can be passed to the ordinary numeric input boundary.

The supported CLI entry points are `gafime` and `python -m gafime`, with
`--version` and `--check --backend ... --device-id ... --precision ...`.

## Deliberate Non-API

Private names, internal adapter functions, native C ABI symbols, backend runtime
types, experimental RT/OptiX code, and future Candidate IR/decorator/JIT ideas
are not public Python API. Documentation helpers and skills consume the API
above; they do not authorize additional runtime surfaces.

## Input-validation coverage

Focused regression tests require `GafimeSelector(k=...)` to reject negative
values at construction and assignment. Streamer batch sizes and the bounded
`benchmark_streaming(..., n_batches=...)` diagnostic reject non-positive values
before reading input.

Removed scheduler classes are asserted absent from both the helper namespace
and installed native module; unknown names cannot cause fallback module loads.
Retained native helper tests cover DQA warning/category/location, missing and
non-finite values, and entropy/feature quality. OTS tests cover ordered
training, fit isolation, work admission, and numeric Core input.

Resident NumPy input ownership is covered by deterministic external-writer
regressions across all three profiles, for arrays and memmaps. Fingerprints,
native compilation, and target reuse consume the same private snapshot; a later
stable cache hit cannot reuse content changed after hashing. Layout/conversion
tests cover readonly isolation, selected dtype, signed zero/non-finites,
strides, endian conversion, and range rejection. Acquisition is not an atomic
cross-array transaction; see the
[execution lifecycle guide](eager-resident-compiled-execution.md).
