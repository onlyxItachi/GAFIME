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
- `transform(categories)` accepts no targets. Each known category uses
  `(training_sum + prior * prior_weight) / (training_count + prior_weight)`.
  An unseen category, or an unfitted encoder, returns the configured prior.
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

The public methods accept owned snapshots of the supplied sequences and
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

Further integration and hardware consumption evidence are tracked in
[issue #119](https://github.com/onlyxItachi/GAFIME/issues/119).
