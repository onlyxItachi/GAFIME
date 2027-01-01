# Core unary scores from resident facts

A target mask can hide variation, but it cannot create a second value.
Use finite endpoints recorded at acquisition in the storage type. A
missing finite range proves that no pair survives. Equal endpoints prove
at most one distinct surviving X, even when the masks differ. This
inference would be unsound on a raw column used as a centered factor.
Its rounded mean can differ from the stored constant.

## Decision boundary

* Keep descriptor, precision and scratch checks. No finite X means an
  empty paired population for every metric. Otherwise use the
  [unary proof](../../precision-contract.md) only up to 2²⁹ rows and
  check **every** requested metric. Return through the ordinary typed
  empty-pair evaluator with the supplied bins and precision.
* Either MI estimator returns +0. For Spearman the signal ranks are
  constant. The rank reducer handles constant axes and its moments
  stay finite at this size. Mixed Pearson and R² widen a binary32
  constant exactly. Each partial sum takes at most 24 + 29 significant
  bits and division recovers the exact constant. The other axis has
  finite binary32 values after filtering, with all moments in range.
* Retain raw FP32 and FP64 Pearson and R² evaluation on a nonempty
  finite range. A constant X can coincide with a failed Y moment.
  Neither a near-constant nor a column that only becomes constant
  under the current target qualifies by this proof.
* Retain the usual MI lookup when a column has a constant finite value.
  For a complete pair this may still scan Y once and populate its range.
  Projection reuse observes that state. Do not publish sorted labels
  or ranks from the shortcut. A variable column pays the extra fact
  check. Eligibility adds no scan of X or cache allocation.
* The proof applies at the matrix-bound combination scorer, including
  observed calls, direct identity recipes and unaries in a temporal
  null plan. Each call uses the current matrix. Keep all candidates,
  diagnostics, ranking, resampling and feature delivery. Arbitrary
  slices, nonidentity training signals and the specialized continuous
  null scorer retain their own routines.

### Long populations

Let n be the number of paired rows. A constant X gives one midrank,
including ties between signed zeros. Core's binary64 reducer uses
the exact midrank mean through 300,079 rows, then checks constant
axes. FP32 also handles constant axes explicitly. In its remaining
scalar variance calculation each Y rank lies between 0 and 2²⁹.
Until n reaches 2²⁴, the partial sum of i ranks is at most i × 2²⁹
by monotonicity, since that envelope is exactly representable. The
sum cannot exceed 2⁵³ thereafter. At 2⁵³ even the largest addend is
half an upward ULP and rounds back to even. Thus the mean is at most
2²⁹, the squared deviations are at most 2⁵⁸ and their scalar sum is
bounded by 2⁸² by the same argument. No opposite-axis failure is hidden.

Mixed Pearson needs a separate bound. Every sum of up to 2²⁹ copies
of one binary32 constant is exact in binary64. A sum of i other-axis
values is bounded in magnitude by i × 2¹²⁸, also exactly representable
as an envelope. The squared deviations sum to at most 2²⁸⁷. Multiplying
the row limit indiscriminately would change existing results. For
X = Y = 16,777,215 and n = 536,870,945, all proper partial sums are
exact but the final sum rounds upward by one. The mean becomes X + 2⁻²⁹.
Every centered product is 2⁻⁵⁸ and the native finalizers yield 1 for
both Pearson and R². A Rust test checks the integer boundary, rounded
addition and finalizers without allocating that many rows. The selected
limit is conservative. Product and resampling bounds remain independent.

## Measured work

An instrumented Rust dev build made 156 calls per revision. There were
13 inputs × three precision profiles × one or two worker requests ×
full output or top five. Each call used 257 rows and eight descriptors.
The harness records the candidate and bypass masks before selection,
compares all retained score bits, ranks, IDs, flags and family codes and
checks sort and filter counts. The priming call in the warm case is
outside the counters.

| Operation | Prior | With proof |
| --- | ---: | ---: |
| Candidate visits | 1,248 | 1,248 |
| Empty-pair shortcuts | 0 | 848 |
| Full X / Y rank calls | 672 / 156 | 256 / 32 |
| Filtered X / Y rank calls | 384 / 288 | 48 / 36 |
| Adaptive sorts | 108 | 108 |
| Rows entering paired filters | 148,032 | 12,336 |

The crossed-mask case starts with four varying and four constant
columns. X₀ and X₁ share the one missing Y row, so these two filtered
target orders can share one sort. The others have further exclusions.
Filtered ranks go from 8 X and 7 Y to 4 X and 3 Y. In the masked
constant MI + Spearman case the prior path filters twice per candidate,
first for adaptive MI and then for standalone ranks. The fully varying
adaptive control keeps all nine sorts per call. These counts establish
neither generic hit rates nor latency.

## Native reproduction

The [driver](rank.py) pins the source and instrumented kernel hashes
for A `b00e924376f457bd95435fb90b88e2b644a8e8bf` and
B `7de1fb7998be47b293eb717a0f56fc46b7976037`. It imports the
[existing builder](../v1.1-observed-target-ranks/rank72.py) and inserts
the [counter panel](unary.rs) in fresh exports. Retain both commits and
their dependencies in the local Git and Cargo caches. Set `KIT` to this
directory, `REPO` to a checkout and `NEW` to a fresh external path.
The first command checks the retained native and installed archives
offline. The second compiles and runs the native comparison.

```sh
python3 -IBS "$KIT/verify.py"
python3 -IBS "$KIT/rank.py" --build "$REPO" "$NEW"
```

## Installed Core unary comparison

A here is the earlier implementation `bf74e52c6c3e7a858a4e00a9b0668ddef036266a`.
Only evidence, documentation and attributes changed between that build
and native A. B is the same implementation commit as above. Use Rust
1.100.1 and Maturin 1.16.0 with
`maturin build --release --locked --offline --interpreter "$PY"` in
individual clean checkouts. The four installed runs agree across 39 small
and six large ordinary cases plus 18 projection reports per run,
including restored targets. The installed probe runs without counter patches.

Run one isolated process per wheel and Rayon worker request from outside both
source trees. Use each installation's Linux x86-64 CPython 3.15.3 with NumPy 2.5.5,
Polars 2.2.0 and the same host. The original build receipts identify these
inputs.

| Source revision | Wheel SHA-256 |
| --- | --- |
| `bf74e52c6c3e7a858a4e00a9b0668ddef036266a` | `f4f74d849601b15fb03c90a99be20a8789c3a32edfbe45b1ee5a5bef87f50fb7` |
| `7de1fb7998be47b293eb717a0f56fc46b7976037` | `5ac4e11693eeae3590f0a76af6e4046bd147cf52e64aeea5672785350f238c6e` |

Set `PY` to the matching interpreter, `WHEEL` to
the absolute wheel path and `REV` and `DIGEST` from its build receipt.
Use a fresh output prefix per process. Repeat with `--workers 2`.

```sh
"$PY" -IB "$KIT/probe.py" --source "$REV" --workers 1 \
    --wheel "$WHEEL" --sha256 "$DIGEST" --helper "$HELPER" \
    > "$OUT.json" 2> "$OUT.log"
```

`HELPER` points to `docs/evidence/v1.1-observed-target-ranks/inst69.py` in
either revision, SHA-256
`e7e5ddd0444d61f3901a955e9a054304d71897aa412da36ac39ff34d85a07c74`.
Omit the flag when the evidence directories are next to one another.
The probe loads Core under the requested environment and restores the
worker setting immediately after the helper's import. It verifies installed
Python sources and the loaded extension against the wheel. Keep the build
receipts with stderr. The source label comes from the caller and the Rayon
setting records a request. Rebuilt wheel hashes can differ.

Require four successful exits and byte-identical stdout via `cmp`. JSON
contains profile-specific input, configuration, metric and report digests
and paired population sizes. Compare each profile with its counterpart.
No timing, branch counts, cache occupancy or release qualification follows
from this public comparison.

## What the checks cover

* Each long compiled control uses a single constant X column and
  a two-level Y, first complete and then missing one row. All score
  words must be positive zero. The FP32 and FP64 controls have
  2,097,153 rows and use MI and Spearman. The mixed case uses
  8,301,324 rows and adds Pearson and R². These are synthetic inputs.
  Only the mixed row count matches the historical weather experiment.
* The 128-row cases start with binary64 input. They mix complete and
  partial decimal constants, both signs of zero, zero or one finite value,
  a feature whose only change disappears under a target mask, and opposite
  perfectly ranked columns. One subnormal step survives in each storage
  width. The difference between `1 ± 2^-27` survives only in FP64. The
  adaptive case also replaces the target with entirely missing values.
* Paired deletion precedes independent integer midranks and typed
  normalization. A balanced diagonal gives corrected MI of
  `ln(2) − 1/256` in nats, divided by `ln(2)` for fixed bins. Its
  analytic tolerance is 2e-7 for FP32 and 1e-15 otherwise. The separate
  public MI call shares the estimator and must match exactly.
* For constant paired axes the checks require positive zero. In the
  four-row variance control, two complete constants retain both extreme
  finite target values. FP32 and FP64 Pearson and R² must give NaN.
  Mixed must give positive zero. A third column drops both extremes
  and a fourth drops every row. Explicit rankings exclude failed metrics.
* Two duplicate-Spearman cases replay 20 seeded Fisher–Yates permutations
  with full-family maxima, inclusive exceedances, `(hits + 1) / 21` in the
  result type and five paired bootstrap samples per selected row. One
  selects all ten rows, including constant-axis ties. The other selects
  one of four and retains the earlier helper's hidden competitor.
* Each ordinary case checks unretained and resident eager execution,
  compiled replay, a rejected short target, replacement and restoration,
  retained reports after close and unchanged input bytes. It compares
  ordered snapshots including duplicate lanes with public metrics,
  candidate IDs, source and overflow diagnostics, decisions and warnings.
  Reference reports check signed and default ranking and top two in both
  directions. Separate finite discovery cases replay ordered identities
  and a fitted centered square that turns a varying feature into a
  constant. They check projected values and warm reports across updates.
