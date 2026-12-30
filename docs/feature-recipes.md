# Tabular feature recipes

The v1.1 recipe route scores explicit mathematical features through native
Core and saves the state needed to apply the same feature to new data.
Use `gafime.recipes` for this route. Ordinary `GafimeEngine.analyze`, the existing
continuous centered-product planner, compiled execution and Arrow result exports
keep their existing contracts.

```python
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe, score_recipes

recipe = FeatureRecipe(
    (FeatureTerm("a", "log"), FeatureTerm("b", "sqrt"), FeatureTerm("c", center=True)),
    ("multiply", "subtract"),
)
result, = score_recipes(
    [[1, 4, 1], [2, 9, 4], [3, 16, 2]],
    [1, 8, 4],
    ["a", "b", "c"],
    [recipe],
)
if result.fitted is not None:
    payload = result.fitted.to_json()
    fitted = FittedRecipe.from_json(payload)
    values = fitted.apply([[9, 2, 4]], ["b", "c", "a"])
```

`FeatureRecipe` holds one to five ordered `FeatureTerm` declarations. Each term
identifies an input by its exact name and can center it by subtracting its
training column mean before applying a unary transform. Combiners form a left
fold over those terms. The optional output transform applies once after the fold.
A recipe's identity is its ordered declaration, including operator parameters
and centering flags. Fitted identity also includes the saved means and
precision. Orders that might coincide algebraically remain separate.

## Capability inventory

| Capability | Recipe route |
| --- | --- |
| Historical unary operations | Identity, natural log, exp, square root, tanh, sigmoid, square, negate, absolute value, inverse and cube |
| Additional nonlinear operations | ReLU, leaky ReLU with slope from zero to one, tanh-approximation GELU, SiLU and Softplus |
| Historical combiners | Multiplication, addition, subtraction, division, maximum and minimum |
| Transformed interactions | A transform per input and one transform after an ordered fold |
| Candidate generation | Explicit recipes or bounded deterministic generation through arity five |
| Numerical profiles | Core `fp32`, `mixed`, and `fp64` |
| Scores | Existing Core Pearson, R², Spearman and adaptive mutual information |
| Ordinary discovery | Core fitting, Core projection by default or opt-in GPU projection, then ordinary continuous scoring, ranking, significance and target updates on the selected backend |
| Executable export | Version-one JSON with input names, operator parameters, fitted means and precision |
| Application | Owned Python float list or named Arrow batch for new input, plus typed bytes for an existing Core continuous artifact |

The historical v0.4.7 operator declarations and v0.4.1 recipe export inform
the inventory. The historical exporter saved integer operators and positional
column indices. Its replay used absolute-value log and square root, clipped
exponentials and epsilon-adjusted division. Version-one JSON uses named
columns, explicit parameters and the domains below. Historical JSON requires
a separately reviewed migration of its clipping and domain behavior.

## Domains, scoring and bounds

`score_recipes(..., precision="fp64")` defaults to FP64 for compatibility.
The profile selects storage, pointwise arithmetic and statistical reduction
using the [Core precision contract](precision-contract.md). FP32 and mixed
both round each pointwise operation in binary32, including centering,
combiner results, and transform parameters. FP32 computes training column
means and score reductions in binary32. Mixed computes those reductions in
binary64, then rounds fitted means to binary32 before pointwise execution.
FP64 uses binary64 throughout. The scalar values exposed to Python preserve
the native result width's value.

For row input, a plain, aligned C-contiguous NumPy array at native
storage precision (float32 for FP32 and mixed, float64 for FP64) can be
copied directly into Rust-owned storage while the GIL is enabled. Features
and targets qualify independently. Between native float32 and float64,
a mismatched source width uses up to 64 KiB of staging space for checked
conversion. Array subclasses, other dtypes and unsupported layouts retain
the iterable path. Keep both inputs stable until capture
finishes, including against native writers. Neither route borrows the
original array for later scoring or updates.

Domain checks run on the selected pointwise values. An input rounded to zero
can make its inverse or a division invalid. Finite inputs outside the chosen
storage range fail acquisition. Operation overflow rejects only the affected
candidate. Files saved with the selected precision replay in that same profile.

- Each selected input, centered value, transform and intermediate combiner
  result must be finite. Log requires a positive input. Square root accepts
  zero and positive inputs. Inverse and division require a nonzero argument
  or denominator. Overflow rejects that candidate at the first invalid row.
  Maximum and minimum keep the left value on ties. Exp uses the selected
  pointwise width. Sigmoid and Softplus use overflow-safe evaluations. `gelu_tanh`
  uses the tanh approximation with cubic coefficient 0.044715 and saturates
  outside ±10. Cube uses two multiplications at the selected pointwise width.
- Scoring requires a rectangular, nonempty numeric row iterable and a finite
  target of matching length. Column names are unique. `CandidateScore` results
  follow input candidate order. A domain or overflow rejection has an
  `invalid_row` and empty scores. Other candidates remain eligible. Existing
  Core metric semantics apply, including their handling of degenerate
  statistics. The adaptive MI bin ceiling accepts values from 2 to 96.
- `generate_recipes` defaults to unary terms and pairs. Set
  `interaction_arities=(2, 3, 4, 5)` to select higher arities. Term transforms,
  each combiner in the left fold and optional `output_transforms` are selected
  independently. The complete count is checked against `max_candidates` before
  creating recipes. The default is 1,024. An explicit value up to 100,000
  permits larger discovery families. Generation never samples or truncates
  the requested family. Generated interactions use distinct
  features in declaration order. Explicit recipes can reorder or repeat features.
  Generated leaky ReLU uses slope 0.01.
- Eager and compiled recipe scoring admit up to 1,024 recipes, ten million
  input values and ten million candidate-row evaluations. Both stop after
  fetching the first excess feature row, before converting it or reading the
  target. The native scorer uses one signal
  buffer at the selected pointwise width and reuses metric scratch. Input
  data is owned before releasing the
  Python interpreter lock. Scoring uses the existing column-oriented Core
  matrix. Application walks owned rows directly and returns a new list.
- Fitted means use the selected Core profile's column means for the training
  matrix. JSON stores finite values through round-trippable decimal text
  with the precision field. FP32 and mixed files require means exactly
  representable in binary32. Integer means must be exact in the selected
  lane before conversion, including binary64 means in FP64. Existing
  version-one FP64 files still load when their saved means meet this contract.
  Replay binds means to the recipe terms by name. It rejects absent or
  duplicate names and reports the first row violating the domain. New
  datasets may reorder columns and carry additional named columns.
  Recipe JSON and Arrow score-table export serve different interfaces.

Further stages can extend candidate generation, device coverage and
interoperable array output through these ownership and numerical boundaries.

## Discover mathematical features with the ordinary engine

`compile_discovery` fits explicit or generated recipes on native Core,
projects them once and sends the surviving signals to the ordinary continuous compiler.
This route restores operator-aware search for a bounded, target-independent
family. The existing `GafimeEngine.analyze` defaults stay unchanged.

```python
from gafime import ComputeBudget, EngineConfig
from gafime.recipes import compile_discovery, generate_recipes

names = ["a", "b"]
family = generate_recipes(
    names,
    transforms=("identity", "square", "sqrt"),
    combiners=("multiply", "subtract"),
)
config = EngineConfig(
    budget=ComputeBudget(max_comb_size=1),
    backend="core",
    precision="mixed",
    permutation_tests=0,
    num_repeats=1,
)
X = [[i, i % 7 + 1] for i in range(1, 65)]
y = [a**2 * b for a, b in X]
with compile_discovery(X, y, names, family, config=config) as search:
    report = search.artifact.analyze()
    best = report.interactions.top_k(1, "pearson")[0]
    column, = best.combo
    fitted = search.fitted[column]
    original_index = search.declaration_indices[column]
    assert fitted.recipe == family[original_index]

assert fitted.apply([[4, 3]], ["b", "a"]) == [36.0]
```

- Each recipe may contain up to five terms. The **scoring** plan uses one
  projected column per candidate. An omitted config uses the ordinary
  `EngineConfig` defaults with `max_comb_size=1`. A custom config must
  explicitly set that arity and allow the full declared candidate count in
  both the feature and per-arity budgets. Time-series and decision-path
  generation are excluded. Include identity recipes when the original
  features should compete with transformed features.
- The default projection uses the same selected-width training and domain
  checks as `score_recipes`.
  `search.rejected` holds the original declaration index and first invalid
  row for each rejected recipe. An entirely invalid family fails compilation.
  Successful columns remain in declaration order, with compact indices and
  names such as `recipe[3]` for original declaration 3. For interactions,
  stability and permutations, use `combo[0]` to index the fitted tuple.
  Preserve the binding tuple when persisting results. Native candidate IDs,
  Arrow tables and projected names alone do not encode a reusable expression.
  Save each selected `FittedRecipe.to_json()` for application to original inputs.
- With `projection="core"` (the default), Core evaluates the operators even
  when a GPU scores the results. This route requires no optional GPU recipe
  ABI. The ordinary backend uses its usual estimator, ranking, significance
  and execution policy. `search.projection_backend` identifies the operator
  evaluator. The report discloses projection in its warnings and scoring
  placement in its backend facts. Graph and export flags apply to the
  ordinary scoring artifact.
- MaxT uses the complete surviving family. Domain rejection depends only
  on the features. Stability resamples the already-fitted signals and
  target together. It measures conditional stability with training means
  fixed. Neither procedure corrects target-dependent recipe selection
  performed by the caller. Fit separately inside each training split.
  `search.artifact.update_target(y2)` reuses the same projection under
  ordinary target replacement rules. Keep the artifact on its creation
  thread. Use a context manager or call `search.artifact.close()`.
- The default accepts numeric rows and a finite training target. For
  paired acquisition use `compile_discovery(batches, "label", names, family,
  config=config, input_format="paired_arrow")`. Each batch provider exports
  a CPU Arrow C Stream with the same feature columns in the declared order
  followed by the named target. Keep inputs stable during acquisition.
  Rust owns the copied values and releases each provider before requesting
  the next. All rows are admitted before fitting begins.
- By default discovery allows at most 1,024 recipes, ten million source values and
  ten million declared candidate rows, counting rejected recipes too.
  A paired batch over either cumulative limit is rejected before conversion.
  Allow space for one output matrix at declared width in addition to the
  source (up to 40 MB in FP32 or mixed, 80 MB in FP64), a reusable signal
  when needed and at most one shared transform column. For Core scoring,
  an ordered identity of every finite column can reuse the owned input
  and its summaries. This still requires the full projection budget and
  does not borrow the caller's data. Otherwise Core appends accepted
  signals in resident column order and transfers the allocation and
  original target to the scoring matrix. Rejected declarations leave
  reserved capacity unused. Device scoring retains row-major projection
  and in-place compaction before upload. Ordinary metric scratch, significance
  storage and device admission still apply.
  Use `compile_recipes` for Core-only point scoring without retaining all
  projected signals.

### Larger discovery families

Pass `projection_bytes` to `compile_discovery` to replace the default
candidate-row limit with an explicit limit on the typed projection.
The complete declaration must fit before any rejected recipes are removed.
Allow `rows * declarations * 4` bytes for FP32 or mixed, and
`rows * declarations * 8` for FP64. The limit must be a positive integer
at most 512 MiB, matching the ordinary planner's host storage ceiling.
A smaller explicit budget also applies to small families. The ten-million
source-value limit remains in force.

For example, 46 features generate 46 unary and 1,035 pairwise declarations.
With eight mixed-precision rows the full projection needs 34,592 bytes.

```python
from gafime import ComputeBudget, EngineConfig
from gafime.recipes import compile_discovery, generate_recipes

wide_names = [f"x{i}" for i in range(46)]
wide_family = generate_recipes(wide_names, max_candidates=1081)
wide_config = EngineConfig(
    backend="core",
    precision="mixed",
    metric_names=("pearson",),
    budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=len(wide_family)),
    permutation_tests=0,
    num_repeats=1,
)
wide_X = [[(i * len(wide_names) + j) % 17 for j in range(len(wide_names))] for i in range(8)]
wide_y = [row[-2] * row[-1] for row in wide_X]
with compile_discovery(
    wide_X, wide_y, wide_names, wide_family, config=wide_config, projection_bytes=34_592
) as search:
    assert len(search.artifact.analyze().interactions) == 1081
```

The full declared width must fit `budget.max_combinations_per_k`, the
configured feature cap and 100,000 columns, the CUDA/HIP pointwise
descriptor width limit. Input iterators stop at the first excess row before
converting it or consuming the target. Paired Arrow acquisition checks
cumulative row counts before converting each batch. Native projection
rechecks the admitted shape and storage width before evaluation.

The byte limit covers the declared matrix only. Allow additional memory
for source data, declarations, fitting scratch, resident layouts, statistical
work and report storage. Device admission remains independent. The opt-in
GPU fitted replay helper still accepts only resident matrices with at most
ten million values, even if a larger projection can be scored. The separate
`score_recipes`, `compile_recipes` and `materialize_recipes` limits are
unchanged.

### Experimental GPU projection

Use `projection="backend"` with a source build of the Python extension
that enables `local-resident-recipe-experiment` and a matching native
payload with the fitted recipe application query. Select CUDA or ROCm
on Linux (FP32, mixed, FP64), or Metal on macOS (FP32). The backend must
be explicit. A missing query, unavailable device or unsupported profile
fails the request without switching to Core.

On an opt-in CUDA installation, reuse the two-column input, declarations
and config from [ordinary discovery](#discover-mathematical-features-with-the-ordinary-engine).

```python
from dataclasses import replace

gpu = replace(config, backend="cuda")
with compile_discovery(X, y, names, family, config=gpu, projection="backend") as search:
    assert search.projection_backend == "cuda"
    report = search.artifact.analyze()
    assert report.backend.selected_backend == "cuda"
```

After synchronous upload, Rust fits only the columns requested by centered
terms. It traverses the same owned row-major snapshot once, preserving input
order and each profile's accumulation and storage precision. A nonfinite mean
rejects the recipe at row zero. Families without centering need no host
feature pass after upload. Neither case constructs a second Core source matrix.

The device reads its own copy. When the host snapshot exactly fits the
declared result width and has no spare capacity, its allocation becomes
projection storage. Otherwise Rust releases it before reserving the
projection. Accepted positions are overwritten and compacted in order.
This local optimization still involves upload and signal readback.

The device evaluates the ordered transforms, combiners and final transform,
reporting the first invalid row per recipe. Ordinary domain and overflow
rules apply. Device math libraries can round differently from Core, which
can also affect downstream domain checks or ranks near ties. A saved recipe
preserves the operators, means and precision. Its `apply` method runs on Core
and does not promise bitwise reproduction of the device signal. Record the
projection backend alongside the fitted JSON when preserving evidence.

Compilation uploads the source matrix once for projection. Each synchronous
recipe call returns an accepted signal to host storage in binary32 (FP32 or
mixed) or binary64 (FP64). Rust compacts the accepted columns in declaration
order, releases the temporary source matrix and uploads the compact matrix
for ordinary scoring. The source matrix and single-signal device scratch
are admitted against the configured VRAM budget before allocation. This
includes optional target ranks even for a Pearson-only request. ROCm
attempts this allocation at 128 through 4,096 rows, with four bytes per
row in FP32 and eight in mixed or FP64. Scoring has a separate admission
check. The existing declaration and row limits
still apply. This route incurs per-recipe synchronization and transfer costs.
Repeated analysis, target replacement and supported CUDA/HIP graph replay
reuse the projected matrix. The graph covers scoring only.

To run the focused checks against an installed extension and configured
payload, substitute the appropriate backend below. The checks compare
scoring and significance with independent projected inputs, read back a
typed nonlinear signal, exercise Arrow batches and verify target updates.
Run the last command separately with the ordinary wheel installed to check
that it rejects device projection before consuming input.

```sh
GAFIME_TEST_INSTALLED_PACKAGE=1 GAFIME_TEST_RECIPE_DISCOVERY_BACKEND=cuda \
  GAFIME_TEST_RECIPE_DISCOVERY_PROJECTION=backend \
  python -m pytest -q tests/python/test_recipe_discovery.py

GAFIME_TEST_INSTALLED_PACKAGE=1 GAFIME_TEST_RECIPE_DISCOVERY_PROJECTION=standard-wheel \
  python -m pytest -q tests/python/test_recipe_discovery.py
```

### Pull selected CUDA signals into PyTorch or CuPy

`CompiledDiscovery.iter_cuda_features(indices)` is an experimental Linux
source-build route. It requires CUDA scoring, the `local-cuda-recipe-dlpack`
extension feature and a matching device export payload. Both Core and GPU
projection can feed the CUDA scoring matrix. The optional GPU projection
flag is independent of delivery. Ordinary wheels, non-CUDA scoring and
missing export queries fail explicitly without host fallback.

For a CUDA scoring configuration `gpu` and the inputs from the example above,
select compact columns from the ranked report. The returned indices refer to
the original declaration order, including gaps from rejected recipes.

```python
import torch

with compile_discovery(X, y, names, family, config=gpu) as search:
    top = search.artifact.analyze().interactions.top_k(3, "pearson")
    selected = [row.combo[0] for row in top]
    signals = search.iter_cuda_features(selected)
    index, producer = next(signals)
    signals.close()  # No work on the unrequested columns.

values = torch.from_dlpack(producer, copy=False)
```

Use `cupy.from_dlpack(producer, copy=False)` instead for CuPy. A producer
supports one DLPack 1.0 transfer. The consumer receives a mutable vector of
length `rows`, float32 for FP32 and mixed or float64 for FP64. The CUDA
identity kernel reads one stored column, preserving signed zero, and writes
one independent signal allocation. It does not re-evaluate the original
expression. The stream completes before the producer is returned. Consumer
import shares that allocation without a copy. Extraction itself still costs
one device pass, temporary kernel storage and synchronization per pull.

Supply a nonempty sequence or iterator of distinct, in-range Python integers.
The complete selection is checked before any device work. Creation and each
pull require the artifact's owner thread. Closing the artifact prevents further
pulls. Replacing the target leaves the fixed projection intact. Each returned
signal survives closure and consumer writes cannot mutate the scoring matrix.
Finish consumer stream work before releasing its allocation. Budget separately
for every signal retained. The device export query accepts resident scoring
matrices of at most ten million values. There is no gradient path back into
GAFIME.

Use the [typed CUDA build instructions](evidence/v1.1-cuda-recipe-dlpack-typed.md)
and run the [delivery check](../tests/gpu/experiments/check_cuda_discovery_dlpack.py)
with `torch` and `cupy` separately. Use `standard-wheel` with the ordinary
extension and `standard-payload` with the opt-in extension and an ordinary
CUDA payload to check rejection and continued analysis.

## Compile and reuse

`compile_recipes(X, y, names, recipes, precision="mixed")` captures the
feature and target arrays in owned Core storage, validates the recipe
declaration, and reserves scoring scratch. Call `analyze()` repeatedly to
score against this snapshot. Changing the original Python arrays has no
effect. Compilation reserves the resident layout and evaluator state.
Each analysis calculates its metrics and ordinarily builds candidate
signals in reusable scratch.

An uncentered identity recipe with no final transform can score its
resident column directly when the cached finiteness fact covers every row.
Resident construction records this fact alongside the minimum and maximum
finite values in the selected storage precision. An exact-capacity, owned
single column is already in resident order and can provide that storage.
The snapshot still owns the data independently of the Python caller. Direct scoring avoids a second copy of the column as a candidate
signal. If any value is nonfinite, ordinary
evaluation still determines and reports the first invalid row.
When every recipe can score its resident column directly, compilation
skips the signal scratch reservation. Groups containing other recipes
reserve one reusable signal at the selected pointwise width.

`replace_target(y)` captures a finite target of the same length and
precision. The feature columns, recipe declarations and fitted means stay
resident. If conversion or validation fails, the old target remains
available. Results already returned to Python keep their own fitted recipes
and scores.

Use the object as a context manager or call `close()` to release its
resident storage. Each handle admits one native operation at a time and
reports a busy error on competing operations. Independent Core handles can
score concurrently. Input conversion happens before native work is detached
from the Python interpreter. This route covers Core only.

To bound concurrent scoring across several compiled handles, create one
`RecipeAdmission(max_candidate_rows=...)` and pass it as `admission` when
compiling each handle. The declared cost is training row count multiplied by
recipe count. Compilation rejects a declaration larger than its group's
budget. Analysis reserves that declared cost while scoring natively and
releases it on return or unwind. The group reports a busy error when
concurrent use would exceed its limit. The optional policy counts actual
admitted candidate rows. It does not estimate memory, impose a process-wide
limit, queue work, or change target replacement.

## Observe resident Core scores as they finish

Use `batches(limit=16)` when a notebook or downstream consumer wants to
inspect the first results before deciding whether to compute the rest.

```python
from contextlib import closing
from gafime.recipes import compile_recipes, generate_recipes

family = generate_recipes(["x"], transforms=("identity", "log", "square"))
with compile_recipes([[1], [2], [4], [8]], [1, 4, 16, 64], ["x"], family) as model:
    with closing(model.batches(limit=2)) as stream:
        first = next(stream)
        print(first[0].scores)
        assert first + next(stream) == model.analyze()
```

Each pull returns a tuple of at most `limit` complete `CandidateScore` values
in declaration order. The allowed range is 1 to 1,024. Rejections keep
their original positions. Fitted definitions and scores remain valid after
close. Full consumption gives the same ordered result as `analyze()` on that
target. There is no provisional ranking, significance, or background queue.

Creating the generator fixes its target generation immediately. Each
`next()` checks it under the native handle lock before work. A successful
target replacement, even with identical values, invalidates future pulls.
A failed replacement leaves the generation intact. Closing the handle
invalidates pending work. A batch already computed belongs to its original
generation, even if another thread updates the target before Python receives
it. Use a single consumer per generator. A busy, stale, closed or failed
pull raises and ends the generator. Start a new generator to retry.

Each pull detaches native work and reserves at most the remaining prefix
times the row count under the same admission policy. Compilation still checks
the whole declaration. Nothing runs between pulls. A pause holds a reference
to the handle, with its resident data, but no lock or work permit. Closing
the generator between pulls cancels its suffix. A running pull completes
synchronously. See [latency, backpressure and replay](evidence/v1.1-python-recipe-pull.md).

## Replay on an existing Core artifact

`FittedRecipe.apply_to_compiled(artifact)` applies saved state to the matrix of
an existing continuous Core artifact from `GafimeEngine.compile`.
`FittedRecipe.pearson_on_compiled(artifact)` scores against its current target.
Use the artifact on its creation thread and request the same precision profile
as the recipe. The original name-to-column mapping stays fixed after compile.
Generated time-series and decision-path artifacts are outside this route.

Application returns owned, little-endian binary32 bytes for FP32 and mixed or
binary64 bytes for FP64. These bytes remain valid after target replacement or
close. Scoring rejects a nonfinite target, uses the profile's native score width
and detaches the numerical work from Python. Invalid recipe values report the
first affected row. The route admits up to ten million rows. A finite identity
recipe borrows the resident typed column for evaluation. Other recipes use one
typed signal buffer and the same native evaluator as new-input application.

## Materialize multiple fitted features

Pass ordered pairs of output names and fitted recipes to
`gafime.recipes.materialize_recipes`. A call acquires the new input once,
uses the saved parameters and means, and returns one independently owned
Arrow C Data struct. Supply nonempty, unique UTF-8 output names of at most
256 characters without NUL characters.
All fitted recipes in one call must have the same precision. The result
columns use Arrow Float32 for fp32 and mixed, and Float64 for fp64.
Input rows and output columns retain the supplied order.

```python
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe, materialize_recipes
import polars as pl

fitted = FittedRecipe(FeatureRecipe((FeatureTerm("value", "sqrt"),)), (None,))
result = materialize_recipes([[4.0], [9.0]], ["value"], [("sqrt_value", fitted)])
frame = pl.Series(result).struct.unnest()
assert frame["sqrt_value"].to_list() == [2.0, 3.0]
```

PyArrow can import the same result with
`pyarrow.RecordBatch.from_struct_array(pyarrow.array(result))`.
The result owns its buffers independently of the source and fitted recipe
objects. Each Arrow consumer retains the buffers it imports, including after
the original result goes out of scope.

Set `input_format="arrow"` to acquire one CPU Arrow C Stream provider without
iterating through Python rows. The provider's schema must have exactly the
declared feature names in that order. Select and order columns on the provider
first if needed. For example, a Polars frame can round-trip through the same
fitted recipe without PyArrow.

```python
source = pl.DataFrame({"value": [4.0, 9.0]})
result = materialize_recipes(
    source, ["value"], [("sqrt_value", fitted)], input_format="arrow"
)
assert pl.Series(result).struct.field("sqrt_value").to_list() == [2.0, 3.0]
```

The Arrow route accepts bool, signed and unsigned integers up to 64 bits,
Float32 and Float64. Nulls and out-of-range finite conversions are rejected.
The reader copies each logical batch from a finite stream into
precision-specific owned storage and releases the foreign references on
the calling thread. The recipe evaluator runs on that owned snapshot after
the entire input is admitted.
The default `input_format="rows"` retains Python and NumPy row ingestion.

The standard recipe limits bound a call to 1,024 recipes, 10 million input
values and 10 million output cells. Empty requests fail validation. A domain
or overflow error rejects the entire call at the earliest zero-based row.
When multiple recipes reject that row, the first one in the requested output
order identifies the error.

## Opt-in resident GPU replay

A source build with `local-resident-recipe-experiment` and the matching
opt-in native payload allows the two fitted replay methods on CUDA and
ROCm in FP32, mixed and FP64, and on Metal in FP32. Each operation queries
the library that owns the artifact's resident matrix. A missing query or
unsupported profile fails explicitly and leaves ordinary analysis available.
The experiment implements typed signal application and Pearson scoring.
Standard distributions keep the supported Core replay route.

[Native GPU replay evidence](evidence/v1.1-fitted-resident-gpu-recipes.md)
describes the earlier source-specific device tests. A separate
[typed CUDA DLPack experiment](evidence/v1.1-cuda-recipe-dlpack-typed.md)
transfers one independent CUDA allocation to CuPy or PyTorch through a
private source-build opt-in. FP32 and mixed produce float32 signals. FP64
produces float64 signals. The capsule is single-use and can outlive the
compiled artifact.
