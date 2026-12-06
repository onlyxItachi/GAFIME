# Ordered target statistics

`gafime.subfunctions.OTSEncoder` is explicit native CPU preprocessing. It
returns ordinary numerical feature values, which can enter GAFIME through its
existing numeric input boundary. Core, CUDA, ROCm and Metal negotiate their
usual downstream capabilities and precision. They consume the output of the
same encoder. Analysis and compilation never apply the encoder implicitly.

Use one encoder per categorical column and fit separately for each independent
training split or cross-validation fold. The caller supplies an encoding from
category labels to stable unsigned 32-bit IDs and uses the same mapping at
inference. Nulls, strings and out-of-range IDs are rejected by the input
conversion. To represent missing categories, explicitly map them to a reserved
ID. Targets and the smoothing prior are finite float32 values. The smoothing
weight must be finite and strictly positive.

```python
from gafime.subfunctions import OTSEncoder

encoder = OTSEncoder(prior=0.5, prior_weight=1.0, seed=42)
training_encoded = encoder.fit_transform([0, 0, 1, 2], [1.0, 0.0, 1.0, 0.0])
validation_encoded = encoder.transform([1, 0, 3])
```

## Training and inference

- `fit_transform(categories, targets)` computes a seeded permutation of the
  training rows. For each row it uses only previous rows of the same category
  in that permutation. It emits one result per input row in input order and
  fits separate category totals for subsequent inference. With multiple
  permutations it averages the resulting training encodings in seed order.
- `fit(categories, targets)` learns the same inference totals and returns
  `None`. It performs no permutation work. Use it when training encodings
  are not needed.
- `fit_arrow_batches(batches, *, category, target)` learns inference totals
  from paired Arrow input and returns `None`. Training encodings still use
  `fit_transform`.
- `transform(categories)` accepts no targets. Each known category uses
  `(training_sum + prior * prior_weight) / (training_count + prior_weight)`.
  An unseen category, or an unfitted encoder, returns the configured prior.
- `transform_arrow_batch(batch, *, category)` encodes a caller-sized
  one-column Arrow batch as a Float32 Arrow column. It uses the same
  training totals and prior as `transform`.
- `is_fitted()`, `n_categories()` and `get_prior()` expose the lifecycle
  and configuration. A successful fit replaces the previous model, including
  an empty fit. `fit_transform` constructs the Python output before installing
  the new model. Validation or result allocation failure preserves the
  previous fit. `reset()` clears the learned statistics and retains the
  settings. Empty transform returns an empty list.

A training row's target never contributes to its own ordered category
statistics. Use a prior independent of that target when strict self-target
isolation is required. A mean estimated using that row can still pass
information through the prior. Do not use inference encodings of the fitting
rows in place of their ordered training encodings. Validation and inference
must use only the fit from the relevant training split. Random permutations
are intended for exchangeable rows. A temporal holdout requires a fit on
past training data and a later inference split.

## Precision, repeatability and buffers

The sequence methods accept owned snapshots of the supplied sequences and
return lists of float32-valued numbers. Category sums, smoothing and
permutation averaging use float64 intermediates. This prevents float32
intermediate overflow with finite inputs. Results may round differently
from the v1.0 encoder. `seed` and `n_permutations` determine the order,
and repeated runs with identical inputs and settings use the same reduction
order. As with v1.0, zero permutations is treated as one.

Training encoding uses work proportional to rows times permutations and
reuses its row and category scratch across permutations. The keyword-only
`max_ordered_updates` limits that work to 100 million row updates by default.
This admits 25 million rows with the default four permutations. Choose a
larger positive limit explicitly for larger workloads. If every ID appears
just once, the training output is the prior for every row and uses no
permutations. Fit-only and inference also skip permutation work. CPU
computation runs in Rust with Python detached after sequence extraction.
The encoder borrows its own state during a call. Coordinate calls that
mutate the same instance.

## Fit from paired Arrow batches

Pass an iterable of CPU Arrow C Stream providers. Each provider must expose
exactly two fields in order: the named `UInt32` category ID and the named
`Float32` target. Polars DataFrames and PyArrow Tables or RecordBatchReaders
can supply those fields. Select and cast explicitly before fitting.

```python
import polars as pl

batches = [pl.DataFrame({"id": [0, 0, 1], "label": [1.0, 0.0, 1.0]}).cast(
    {"id": pl.UInt32, "label": pl.Float32}
)]
encoder = OTSEncoder(prior=0.5)
encoder.fit_arrow_batches(batches, category="id", target="label")
assert encoder.transform([1, 0, 3]) == [0.75, 0.5, 0.5]
```

Each provider is consumed once. GAFIME reads its Arrow values while attached
to Python and retains only Rust-owned totals. It creates no row lists or
separate full input columns. The provider can allocate when casting or
exporting, and retained statistics grow with distinct category IDs. Keep
the input and any aliases stable while fitting. Provide deliberate batch
sizes for a bounded transport working set. Multiple batches and providers
are folded in arrival order, yielding the same inference bytes as sequence
`fit` on the same ordered float32 values. Nulls, non-finite targets and
schema differences fail the fit. The previous model stays usable after a
failed fit. Supply fresh providers for a retry because the failing call
can already have consumed part of its input.

## Encode an inference batch as an Arrow column

Use a Polars frame with one explicitly selected UInt32 ID column, or a
PyArrow Table or RecordBatchReader with the same schema. Pass one input
provider at a time. Rust consumes its record batches in order, checks
for null IDs and writes the encoded Float32 values directly into an
owned Arrow column. The returned Arrow C Data provider retains its
results independently from the encoder and input.

```python
inference = pl.DataFrame({"id": pl.Series([1, 0, 3], dtype=pl.UInt32)})
encoded = encoder.transform_arrow_batch(inference.select("id"), category="id")
column = pl.Series(encoded).rename("encoded")
assert column.to_list() == [0.75, 0.5, 0.5]
```

Use `pl.Series` or, if installed, `pyarrow.array` to import the column.
Name the imported column before adding it to a dataset with a named schema.
Supply one finite, caller-sized batch per call. The provider can contain
multiple Arrow record batches. GAFIME materializes the Float32 result for
the whole provider before returning. To process live input, bound each
batch in the caller. The returned Arrow buffers are independent of the
producer and remain valid after a refit. Keep source buffers stable
during the synchronous call.

## Save and reload fitted inference state

`export_fitted_state()` returns deterministic versioned bytes for a fitted
encoder. `OTSEncoder.from_fitted_state(state)` restores its prior, smoothing
weight and category training totals for inference, including an empty fit.
Keep the caller's category-ID mapping with the saved state.

```python
from pathlib import Path

state_path = Path("category-encoder.ots")
state_path.write_bytes(encoder.export_fitted_state())
restored = OTSEncoder.from_fitted_state(state_path.read_bytes())
assert restored.transform([1, 0, 3]) == validation_encoded
```

The artifact contains inference aggregates, with no training row order,
permutations or per-row encodings. Aggregates can reveal target values in
small categories. Keep the fit associated with its training split, and
use its ordered training outputs for training. A later `fit`,
`fit_arrow_batches` or `fit_transform` replaces the restored aggregates. Supply `seed`,
`n_permutations` and `max_ordered_updates` as keyword arguments when
loading if the restored encoder will use a different future training
configuration from the constructor defaults.

Version 1 uses a fixed `GAFOTS\x00\x01` tag followed by little-endian
float32 prior and weight and a uint64 record count. Records contain a
uint32 category ID, a positive uint64 observation count and a float64 sum,
ordered by increasing ID. Loading checks exact byte length, order,
representable counts and finite inference values before returning the model.

Further integration and hardware consumption evidence are tracked in
[issue #119](https://github.com/onlyxItachi/GAFIME/issues/119).
