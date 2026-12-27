# Dataload native acquisition, validation and execution

`gafime.dataload` is a Polars loader and an adapter to the existing native
analysis routes. It must preserve the complete `EngineConfig`, including the
integer planning seed and binding candidate caps. It does not define a separate
numeric policy or runtime API.

## Preserve source values before checked ingest

The loader selects columns without narrowing their dtype or forcing a rechunk.
Casting a Float64 column to Float32 in Polars can turn finite `1e39` or `1e100`
into infinity before the configured ingest path can reject it. That loses the
distinction between disallowed finite overflow and allowed source NaN/Inf.
The same rule applies to both features and the target.

Resolved feature and target names are literal names, including `*` and names
such as `^x$`. Name-list projection preserves their order and source chunks;
it must not interpret them as Polars expressions, wildcards or regex selectors.
The existing resolver rejects an empty feature selection before projection.

Numeric Polars frames now use private Arrow acquisition independently of the
execution configuration. Rust imports the Arrow C Stream incrementally, checks
schema, nulls, dimensions, counts and numeric range, and writes profile-typed
owned input. Float32/Float64, primitive integer and Boolean columns can be
converted there. For fp32 and mixed precision, acquisition checks finite
overflow before narrowing. No Python row/scalar collection or full-buffer
Python byte serialization is used on this numeric path.

For a single local CSV, Parquet or Arrow IPC file with default reader options,
the loader can use Polars `collect_batches` to scan one ordered projection of
primitive feature columns followed by the target. The CSV route requires
the full schema so that errors in other fields remain visible to the eager
reader when the caller selects a subset. Arrow IPC files support literal column
projection for `.ipc`, `.arrow` and `.feather`. The loader requests about 2 MiB
of maximum-width primitive values per CSV batch and 8 MiB for Parquet and IPC,
scaled by the number of columns. The smaller CSV request reduces live
parser and Arrow batch overlap. Polars may fragment batches independently.
Rust checks the ordered Arrow names and dtypes of
each provider, then appends features and target from each record batch into
their typed owned buffers. A target that already has the selected floating
width is appended from its logical Arrow slice in one copy, preserving
floating-point bits and source offsets. The loader constructs one
acquisition after end of stream.
The loader closes the provider before planning or executing against that
snapshot. Polars retains control of its parser and prefetch memory. The
owned buffers grow as rows arrive, since this route does not run a separate
row-count query.

The eager loader remains available for explicit reader options, other file
formats, unsupported schemas, and an unavailable paired native API. Numeric
features and targets can still arrive through separate streams from the same
eager frame. Their batch boundaries may differ, and Rust validates their
total row counts before execution.

The resulting input feeds the existing full-config continuous, time-series or
decision-path state construction. Defaults, significance, metric options,
candidate budgets and backend selection do not become Arrow-specific policy.
Explicit unsupported backend/precision requests still fail closed. Rust owns
validation and execution; schema routing in Python inspects metadata only.

Compatible scalar schemas outside this native primitive set, such as numeric
strings, use a bounded iterator consumed by Rust: Python compatibility conversion
holds one row at a time, not a list of the entire dataset. This is a slower
compatibility path, not a newly optimized numeric producer. Native resident
storage remains Float32 for `fp32`/`mixed` and Float64 for `fp64`, with no fp32
intermediate for fp64.

Integer columns retain the loader's existing scalar conversion order (integer
to f64, then selected storage). At extreme 64-bit integer rounding midpoints,
direct NumPy integer-to-f32 conversion can differ because it skips that
intermediate. This pre-existing cross-input distinction is not silently
redefined by transport hardening; its regression oracle is the scalar loader
semantics, not a claim of universal integer/NumPy bit equivalence.

The older low-level `analyze_continuous_arrow` convenience function remains a
strict, matching-float, single-batch CPU boundary. Its restrictions no longer
control acquisition in the installed public loader. Custom older boundary
modules retain their legacy compatibility path; they do not establish the
optimized current-wheel acceptance gate.

Input already narrowed by its producer cannot be reconstructed. An infinity
already stored in a Float32 file remains a source infinity; this fix prevents
the loader itself from creating that ambiguity.

## Seed identity

Native acquisition forwards the same integer seed as the direct configured path.
It preserves the existing entropy/reseeding policy: public `random_seed=None`
uses a fresh effective execution stream rather than a deterministic cache seed.
Rust's existing
`parse_python_integer_seed` retains all little-endian seed words for planning
and derives the established bounded significance seed. Seeds are not truncated
to u64. Default seed 7 and explicit 123 keep their established identities.

The low-level raw Arrow function retains its optional keyword seed; omitting it
keeps that convenience function's existing default seed. Non-default budgets
which that convenience function cannot express are preserved by the public
loader's full-config planner. Thresholds, count ranges, MI bins and family
conflicts pass through the ordinary Rust config validation, not a parallel
Python validation policy.

## Ownership, cache identity and copies

Arrow buffer import is not resident zero-copy. Imported owners remain alive
until native validation/conversion completes and are released on both success
and failure. Each stream capsule is consumed once. Hashes and execution refer
to the same selected, Rust-owned snapshot; mutable foreign buffers are not kept
as resident storage. Callers must still prevent mutation during acquisition;
this does not provide an atomic snapshot against concurrent external writers.

When Polars provides its frame height, Rust uses it for one checked capacity
reservation and still verifies every batch and the final row count. This avoids
chunk-dependent geometric spare capacity; unknown-length streams retain amortized
growth, not repeated exact-size reallocations. The loader releases its original
frame and both projected views after acquisition, before resident construction.
The prepared input contains no foreign frame or iterator. These releases do not
promise that the source allocator immediately returns freed pages to the OS.

Core normally transposes row-major acquisition into a separate column-major
allocation. Both buffers can coexist during construction. For one column
the layouts coincide. Core can then reuse an owned vector of the required
storage type if its capacity exactly equals the validated row count. Spare
capacity or multiple columns take the ordinary conversion path. Foreign
buffers still require an owned snapshot.

GPU upload, adaptive-family originals/expansion and host significance storage can
require further copies. File parsing and resident cache retention also affect
peak memory. These are justified stages to measure, not a one-copy claim.

Content digests use the established precision/count/value-byte identity. The
normal thread-local resident cache reuses features and updates changed targets
through the existing lifecycle operation. Unchanged narrow convenience-compatible
calls keep their former uncached/reporting behavior. No second loader cache,
new borrowed-memory API or GIL behavior is introduced.

## Compile paired Arrow batches

`GafimeEngine.compile_arrow_batches` compiles an ordered iterable of Arrow C
Stream providers into a caller-owned `NativeCompiledGafime` artifact. Each
provider must export the same ordered host-backed primitive feature columns
followed by the named target. Polars DataFrames, PyArrow Tables, and PyArrow
`RecordBatchReader` objects that implement `__arrow_c_stream__` can provide
these streams. Pass an iterable with one element to compile a single provider.

```python
import polars as pl
from gafime import EngineConfig, GafimeEngine

engine = GafimeEngine(EngineConfig(backend="core", precision="fp64"))
batches = [
    pl.DataFrame({"x": [1.0, 2.0], "target": [2.0, 4.0]}),
    pl.DataFrame({"x": [3.0, 4.0], "target": [6.0, 8.0]}),
]
artifact = engine.compile_arrow_batches(batches, feature_names=["x"], target="target")
try:
    report = artifact.analyze()
    artifact.update_target([3.0, 5.0, 7.0, 9.0])
    updated = artifact.analyze()
finally:
    artifact.close()
```

Pass batches from one dataset generation in their intended row order.
Keep source buffers stable during acquisition, including buffers shared through
NumPy or producer aliases. Rust owns the captured input, releases the consumed
Arrow stream and batch owners, and builds the normal native artifact after end
of stream. The caller owns the iterable and its cleanup if acquisition stops
early. Schema drift, nulls or disallowed finite narrowing overflow prevent
compilation. The resulting artifact uses ordinary compile flags, target updates
and thread-affine cleanup. Acquisition holds enough owned input for the
resident dataset before analysis.

## Report diagnostics

Public file analysis includes the same continuous candidate-cap warnings as
configured analysis, including unary/per-arity limits and an arity exceeding
the feature count. These warnings coexist with native aggregate interaction
overflow warnings; they do not change candidate IDs, order, metric bits, or
the no-significance decision boolean. Convenience-compatible calls retain their existing
Arrow-specific `Decision.message`, so complete report text equality is not
claimed. Full-config calls use the normal configured decision/report construction.

### NumPy input for resident-cache analysis

The continuous resident-cache path can copy aligned C-order NumPy arrays
directly into typed Rust-owned storage. It selects native-endian float32 for
the fp32 and mixed profiles and native-endian float64 for fp64, using the same
width for the feature matrix and target. Rust checks the shape, byte format
and contiguity of both buffer views before copying and releases them while
attached to Python. The acquisition copies values once into owned buffers;
the existing cache computes its canonical fingerprints from those same
buffers. Core layout conversion and GPU upload keep their ordinary copies.

A read-only NumPy view may share a mutable base array, so it takes the same
ownership copy. Caller-held storage must remain stable during the paired
snapshot. Ordinary array handling continues to support differing widths,
endianness, strided inputs, non-NumPy inputs and compatibility modules.
When Python's GIL is disabled, analysis uses that ordinary path.

## Ordered file batch acquisition

`GafimeStreamer.stream_frames(batch_size=..., include_target=True)` yields
Polars frames in file order with the requested features followed by the target.
Each batch has the requested number of rows except the final partial batch.
Reader dtypes are preserved for checked numeric ingestion. Literal selection keeps
features and target together in one projection. The legacy `stream` and
`stream_with_target` methods convert these batches to Python lists at the
streamer's selected precision.

Each nonempty column selection uses one ordered Polars `collect_batches` query
without a separate row count. If no features are selected and the target is
omitted, the streamer counts rows and yields one empty frame per source batch.
Oversized provider frames are sliced, and
fragments spanning a public batch are joined without a forced rechunk.
Closing the iterator releases the Polars receiver on a short traversal.
Polars controls parsing, buffering and
prefetch. The row limit bounds the yielded frame size. It cannot bound
Polars' total parser memory or give an atomic snapshot of a file being
rewritten. A consumer determines how to use the batches. A series of
independent analyses on those batches does not produce global statistics.

Frame handoff avoids Python row materialization. Further precision conversion,
native resident ownership or layout conversion can still copy data.
`dataload` uses the same ordered batch capability for compatible inputs and
performs full-config analysis from one owned acquisition. Both paths use the
[Polars 2 dependency](contract.md#runtime-interoperability-and-execution).
Further Polars ingestion work is tracked in [issue #87](https://github.com/onlyxItachi/GAFIME/issues/87).

## Focused evidence and remaining gates

`tests/python/test_v1_public_truthfulness.py` checks seed forwarding, per-call
entropy, and conservative schema admission without a native build.
`tests/python/test_v1_ingest_contracts.py` checks top-level dataload against
direct analysis with binding per-arity and feature caps, seeds 7/123/None and
integers wider than u64, finite `1e39`/`1e100` feature and target failures for
fp32/mixed, exact f32 limits and existing NaN/Inf behavior with both Float32 and
Float64 source schemas, strict raw Arrow dtype rejection, and fp64 preservation.
Both shortcut-compatible and incompatible configurations are covered.

`tests/python/test_v1_native_ingestion.py` additionally forces the numeric route
to reject any Python row materialization or byte transport, compares complete
candidate/metric/significance content with independent NumPy acquisition, and
checks profile-typed digests, chunks, bounded compatibility and cache invalidation.
The cost/acceptance plan is in [RC3 ingestion hardening](rc3-ingestion-hardening.md).
`tests/python/test_ordered_streamer.py` exercises ordered acquisition
on CSV, Parquet and Arrow IPC, including literal names, batch bounds, and
releasing the iterator on a short read or parser failure.

Run native cases with `GAFIME_TEST_INSTALLED_PACKAGE=1` from outside the checkout
against a freshly built installed wheel; missing native dependencies then fail
instead of skipping. Focused tests do not replace the installed-package feature
generation gate, precision gates, physical GPU validation, performance evidence,
or release qualification. GIL, thread-local cache, Rayon and shutdown behavior
are outside this change.

The `test_integrated_dataload_*` cases specifically require the combined ingest
and Rust config-validation fixes. They check uniform ValueError rejection for
invalid omitted fields and count ranges, finite non-negative thresholds without
an invented upper-one limit, and threshold representability in the result lane.
They are installed-package tests, not evidence for the ingest-only parent wheel.
