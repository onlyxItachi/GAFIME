# GAFIME Precision Contract

GAFIME exposes one top-level precision profile. A profile binds the complete
numeric execution contract; it is not a storage hint and a backend name is not
a precision claim.

This specification defines the currently supported profile semantics. The
[ABI specification](abi-evolution.md) governs native layouts and negotiation.
Proposals for new routes or changes to supported behavior go through the
[governance change process](governance.md).

## Public Request

`precision` is keyword-only and defaults to `mixed`:

```python
EngineConfig(precision="mixed")
EngineConfig(precision="fp32")
EngineConfig(precision="fp64")
```

The public configuration, capability report, diagnostic report, compiled
artifact, and CLI expose `precision`. They do not expose storage and compute as
independently configurable choices. Historical `storage_dtype` and
`compute_policy` constructor/probe keywords are removed and raise `TypeError`,
including combinations previously mapped by the compatibility parser. Use the
single keyword-only `precision` selector; native capability/result dtype fields
remain observational metadata, not configuration knobs.

## Four Numeric Domains

The profile controls exactly four floating-point domains:

1. input ingest and resident storage;
2. pointwise transforms and materialized interaction arithmetic;
3. reductions and statistical arithmetic;
4. ranking scores and public metric or significance results.

Planner and protocol structure remains integer/control data. Candidate IDs,
feature indices, arity, counts, shape hints, schedules, seeds, permutation
schedules, rank positions, protocol IDs, and histogram counts must not be
converted to floating point.

| Profile | Ingest/storage | Pointwise/interactions | Reductions/statistics | Ranking/public results |
|---|---|---|---|---|
| `fp32` | fp32 | fp32 | fp32 | fp32 |
| `mixed` | fp32 | fp32 | fp64 | fp64 |
| `fp64` | fp64 | fp64 | fp64 | fp64 |

`fp32` is a genuine lane-wide fp32 route, including covariance, Spearman, MI,
bootstrap, permutation, decision-path statistics, ranking, and host result
processing. Its expected dynamic-range and rounding limits must be reported
honestly; an implementation must not silently widen a reduction or public
score.

`mixed` preserves fp32 storage and pointwise throughput while performing
statistical reductions, ranking, and public result arithmetic in fp64. Public
scores remain fp64; an implementation must not rank with a hidden fp64 value
and then downcast the visible score. MI histogram indices and counts remain
integer while probability, correction, logarithm, normalization, and final
score arithmetic are fp64. Spearman rank positions remain integer while
rank-derived covariance, normalization, ranking, and output are fp64.

Core mixed Pearson and R2 use the shared runtime-dispatched covariance ladder:
f32 values are loaded and widened at the reduction boundary, and every sum,
centered product, normalization step, ranking value, and public result remains
f64. Mixed Spearman uses integer-derived f64 ranks in the direct-width
covariance ladder or the order-preserving compact reduction below. SIMD
implementations may regroup independent f64 accumulator lanes. The approved absolute public-result
tolerance against the row-ordered scalar f64 oracle is `1e-12` for Pearson,
R2, and Spearman. Non-finite inputs use the scalar filtering fallback, and
zero-variance and non-finite result classifications remain exact. This bounded
regrouping tolerance does not permit an f32 reduction or public downcast.

`fp64` preserves fp64 from ingest through output with no intermediate fp32 quantization.
NumPy, Arrow, Polars, target replacement, resident storage,
caches, compiled execution, graph replay, significance, ranking, and output
tables all remain fp64.

Core fp64 Pearson, R², and typed Spearman use the direct-width f64 covariance ladder.
Compact rank storage preserves the corresponding typed column's score.
Independent f64 SIMD accumulator lanes may regroup additions relative to the
row-ordered scalar f64 oracle. For finite public results, the approved absolute
SIMD regrouping tolerance is `2e-12` for Pearson, R², and Spearman. This does
not permit fp32 staging, an fp32 reduction, result downcasting, fused
multiply-add arithmetic, or a changed operation order inside a typed ISA rung.
Empty-input, zero-variance, and non-finite classifications remain exact.

The Arrow result table is the canonical dtype-bearing public table boundary.
Native vector helpers for metrics and significance additionally return standard
library `array('f')` values for `fp32` and `array('d')` values for `mixed` and
`fp64`. Decision-path threshold vectors follow the pointwise domain instead:
they are `array('f')` for `fp32` and `mixed`, and `array('d')` for `fp64`;
decision-path gains follow the result domain. This preserves a dtype-bearing
boundary without adding NumPy as a mandatory runtime dependency. A Python scalar
has no binary32 type, so indexed scalar presentation carries the exact finalized
fp32 bit pattern in a Python `float`. Host-side fp32 significance comparisons
quantize their configured thresholds to the same fp32 lane before comparing;
presentation widening therefore adds no arithmetic precision, and
`result_dtype` remains `float32`.

## Backend Capability Matrix

| Backend | `fp32` | `mixed` | `fp64` |
|---|---:|---:|---:|
| Core | yes | yes | yes |
| CUDA | yes | yes | yes |
| ROCm | yes | yes | yes |
| Metal | yes | no | no |

Core, CUDA, and ROCm compile all three profiles into their existing
distributed artifacts. Plan construction selects a profile-specialized
function table or kernel set once; a hot loop must not branch on the profile
for each element.

Core executes independent candidates with Rayon worker-level parallelism. Each
worker owns reusable profile-typed scratch, while the candidate's arithmetic
uses the strongest semantics-preserving SIMD/native implementation available.
Collected typed rows are materialized and ranked deterministically afterward;
parallel scheduling never defines candidate identity or tie order.

The ABI 1.1 Core topology audit found that the pre-fix precision ranked and
unranked executors had replaced the legacy candidate-parallel
`into_par_iter`/worker-scratch model with serial candidate loops. The same
regression affected precision significance materialization, observed scoring,
permutation work, and bootstrap work. The repaired hierarchy uses Rayon across
candidate scoring, Rayon across outer permutations with serial inner-family
work, and Rayon across bootstrap candidates with repeats kept in deterministic
seed order inside each worker. This avoids nested-pool oversubscription and
leaves only bounded metadata, deterministic output writes, ranking, and
per-worker inner reductions serial.

Core Pearson/R² uses direct-width SIMD for fp32 and fp64, while mixed widens
its fp32 inputs at the declared f64 reduction boundary. Mixed and fp64
Spearman use the f64 ladder or its compact-column equivalent, and
fp32/mixed fixed-bin MI reuse the shared f32 SIMD bin mapper with integer
histogram counts. Comparison-based rank construction, adaptive MI control,
data-dependent histogram scatter, MI probability/logarithm finalization, and
constant-size result normalization remain scalar where vectorization would not
preserve the declared arithmetic or provide an independent data-parallel lane.
The direct metric harness measures those leaf implementations only; the Core
production benchmark enters through planner/protocol construction, a resident
precision matrix, `PrecisionComputeBackend`, candidate-level Rayon execution,
and typed ranked result handling.

### Core ordering, counting and resampling

For typed adaptive MI and Spearman, use the same finite row pairs on both
axes. The two statistics can share one ascending order per axis. Equal values
(including the two signs of zero) form one tie block. If it spans zero-based
positions `i..=j`, the doubled rank is `i + j`. Ordinary Spearman converts
this integer to the reduction type and halves it. The compact column
can instead use the exactly scaled covariance below. For quantiles, adaptive MI
uses integer division of `(i + j) × bins` by `2 × paired_rows` before compacting
unoccupied bins. When distinct values already fit, use their ordered labels.

For Core mixed and fp64 Spearman, two complete rank vectors on the same
paired population have mean `(n−1)/2` on both axes. A permutation preserves
that mean. After filtering missing pairs, use the new population size and
recompute ranks on it. Through 300,079 pairs Core may supply the mean
directly to its existing centered reduction. This applies only to midranks.
Ordinary Pearson, R² and the fp32 route keep their original reductions.

In doubled units every untied centered axis has squared norm
`n(n²−1)/3`. Averaging a tie block preserves the sum and can only decrease
that norm. Cauchy–Schwarz bounds the sum of absolute cross products by the
same quantity. Through the cutoff it fits in 2⁵³, so each product and
partial sum in quarter units is exact in binary64. The same holds for
the first pass in half units since `n(n−1)` also fits. The square root,
division and clamp still use the original finalizer.

Above this sufficient bound the typed route keeps its previous two passes
and ISA grouping. The [long tied-rank witness](evidence/v1.1-rank-choice/README.md)
documents an existing gap against the scalar tolerances above. Switching
to a row fold there changed a winner and an inclusive maxT decision.
That discrepancy remains open. The
[paired cutoff replay](evidence/v1.1-rank-cutoff/README.md) exercises both
sides of the boundary in one report. The [reduction measurements](evidence/v1.1-midrank-leaf/README.md)
and [installed analysis controls](evidence/v1.1-midrank-installed/README.md)
time different parts of the workflow.

Resident Core execution can retain one compatible target ordering per
matrix. The retained labels and optional ranks together use at most 16 MiB
of vector payload. Scratch and caller-owned data are additional. Reuse
requires a complete paired population. MI labels also require a matching
template. Standalone Spearman can use compatible cached ranks independently
of that template. A clone starts cold. Successful replacement drops the order
and range together. A rejected target leaves both intact. Permutations and
bootstrap samples derive their own paired populations.

An observed multi-candidate Core call with Spearman alone or alongside
other metrics without adaptive MI can share the ranks of its target
on the full finite target population. This includes both ranked and unranked continuous scoring
and bounded explicit recipe scoring. The first eligible score supplies
the order. Native recipe groups share it across direct identities and
successfully fitted signals. An invalid recipe cannot initialize it.
A compatible resident rank vector takes precedence. A labels-only
resident order remains intact.

The optional temporary ranks belong to one backend invocation, including
a single compiled replay or a single pull of a recipe batch. They
expire on return. A subsequent pull constructs its own short-lived view
of the current target. Per invocation the rank
payload is limited to 16 MiB, independent of any resident order, concurrent
calls and per-worker sorting scratch. At the limit this is 4,194,304 fp32
rows or 2,097,152 mixed or fp64 rows. Larger populations and single
candidates keep the previous calculation. The paired filter always ranks
the surviving signal locally. It may use the invocation's temporary
target ranks for two or more surviving pairs only when every finite
target row survives in order. This includes a nonfinite interaction
confined to rows with a nonfinite target. Losing even one finite target
requires local target ranks. Equal surviving counts alone cannot prove
[equal populations](evidence/v1.1-finite-target-orders/README.md).
Filtered pairs never use resident ranks. Explicit arbitrary-slice
scoring has no access to resident or temporary ranks.

In fixed and adaptively screened continuous Core maxT, each permutation
owns the order of its own shuffled target. The first complete candidate
needing it can publish ranks for Spearman, labels for adaptive MI, or both.
Only rows from the complete population in the original draw order qualify.
Any missing pair, including a nonfinite interaction, uses the local paired
calculation. Fixed-width MI keeps its estimator.

For the exact resident target, a draw can copy the required vectors from
an existing compatible order and replay the same swaps as the shuffled
values. A permutation preserves tie groups, typed midranks, the adaptive
partition and occupancy. Each value carries its original rank and label.
This requires all requested ranks and, for adaptive MI, an identical
template. A distinct target slice or incompatible cached state takes the
normal scoring path. In particular, a matrix order containing only MI
labels stays unchanged when a later request needs ranks. Each draw
discards its private order before returning its maxima. The observed
order is never mutated or shared as scratch.

Complete unary signals from the same resident matrix can also share an
order across draws. This requires the original column slice, a finite
column and target, matching precision and an unchanged row population.
The first eligible use builds the order. A moving missing row, copied
signal or higher-order interaction cannot populate its slot. Screening
and the full-family maximum still run afresh for every draw. These
column orders expire before bootstrap and never persist across requests.

For the same complete unary population, Spearman may reuse the known
finite status and fixed-width MI may reuse both resident ranges even
without a slot for ranks or labels. A shuffle preserves these facts.
It does not preserve the joint counts. MI rebuilds the histogram on
every draw using the original global bounds. Short complete inputs
can use one stripe directly over the paired slices instead of copying
them. A changed target uses its own facts. See the [installed unary
comparisons](evidence/v1.1-unary-facts/README.md).

For complete unary FP32 storage (including mixed), Core can accumulate
only the joint cells across stripes and recover both marginals once.
Each pair contributes one count to each axis. On the narrow route every
partial sum is bounded by the row count, so summing either axis gives
the exact same population as summing the joint table. Global bin mapping,
estimator arithmetic and inclusive significance comparisons stay unchanged.
The current optimization requires the AVX2 mapper, more than 16,384 rows
and at least eight samples per allocated cell on average at the selected
bin count. See the [dense unary measurements](evidence/v1.1-dense-unary-mi/README.md)
for scalar regressions and replacement costs.

Core budgets 16 MiB per request for retained feature and target orders
used in numerical scoring. A separate 64 KiB limit covers the optional
[adaptive screening schedule](eager-resident-compiled-execution.md).
The caller's existing unary feature pool and its spare capacity are
outside that schedule.

A target order costs one byte per row for an adaptive MI label if needed,
plus four bytes in `fp32` or eight in `mixed` and `fp64` for a requested
rank. Both original and shuffled target orders use these widths.
A target with fewer than two rows needs no order. Windows hold
at most 32 draws and finish in sequence.

When reuse is possible across at least two draws, the planner first
leaves room for one target order per configured Rayon worker, up to the
largest window. Its default layout fills the longest physical column
prefix that fits. The table has at most 4,096 slots in total. The planner
charges its header, each slot header and the full planned payload of
each slot, including incomplete or unused columns.

For typed continuous significance, Core validates the entire observed
plan before checking selected rows. In a materialized plan, a candidate
ID can establish membership only if the corresponding logical plan row
matches every feature in order. A miss, generated storage or a request
to index competing unaries triggers the bounded family walk. Arbitrary
IDs keep their original bootstrap seeds. This shortcut affects neither
the fixed maxT family nor the candidates screened in each adaptive draw.

If fewer unary candidates than physical columns compete and at most
4,096 such descriptors need inspection, Core may index the complete
columns in that family by sorted physical ID. Fixed searches use the
unary descriptors from the full null family. Repeated screening uses
all unary inputs to the screen, including features absent from the
observed shortlist. The index can cover only a prefix of these IDs.
Every feature still competes, and all reports retain physical identity.

The indexed plan pays for its vector header and entire reserved ID
capacity, including duplicate and filtered positions. It must improve
on the physical plan in order of priority by covering more eligible
columns, retaining the cold target source, using more full-width
columns or allowing more simultaneously live target orders. On a tie
only an adaptive screen can win, by covering strictly more useful
directed pair keys as defined below. A failed index reservation keeps
the physical plan. The [installed comparisons](evidence/v1.1-indexed-installed/README.md)
include both cache misses and cases where the index saves no sorts.

For `mixed` and `fp64` Spearman, a column may store each doubled
midrank as a four-byte unsigned integer. At least one full target order
at eight bytes per rank must fit, limiting such columns to 2,097,152
rows. Even twice the last zero-based position fits exactly.
Adaptive MI labels keep their original width and mapping. A retained
compact column can be read directly against the shuffled binary64
target ranks on a matching SIMD path. Subtract the full paired
population's `n−1` from each doubled column rank in signed integer
arithmetic and widen the result to binary64. This gives twice the
usual rank deviation. Divide the column moment by four and
the cross moment by two before the unchanged correlation finalizer.

Through 300,079 rows the exact quarter-unit bound permits any grouping.
Above that bound the products still fit, but additions can round. Through
2²¹ rows both means remain exact because the sum of doubled ranks is
`n(n−1) < 2⁴²`. A direct implementation must preserve the matching typed
reduction's two sets of lanes, optional final vector, horizontal sums and
scalar tail. Scaling by two or four commutes with these rounded additions.
All nonzero terms and partial sums have magnitudes between ¼ and 2⁶³, so
neither underflow nor overflow can change the result. A constant axis
still yields the ordinary zero score.

Where this grouping is unavailable outside the exact domain, Core expands
the column into temporary binary64 ranks in row order and calls the typed
reduction. No rank passes through binary32 in either profile. The
[matching-order experiment](evidence/v1.1-midrank-pairs/README.md) and
[permutation counterexamples](evidence/v1.1-opposed-rank/README.md)
explain why changing the order for a subset of candidates can move a
decision across the significance threshold. Agreement with each ISA's
existing reduction does not establish agreement between different ISAs.
The [installed spill comparisons](evidence/v1.1-compact-installed/README.md)
measure capacity boundaries and paired maxT controls. Only the PH/E
panel measures the ordered implementation against the typed policy.
In [installed threshold controls](evidence/v1.1-opposed-installed/README.md)
both wheels counted a hidden column's strict hit and exact tie, and
detected the positive control with zero hits.

When Spearman needs ranks without adaptive MI labels, the matrix may
have no observed order. If every column in the chosen layout fits and there is
room for another header and a full target order, a slot after the columns can
hold the original finite target's ranks. The first complete draw with
capacity sorts that target once. Each admitted draw copies the ranks
and applies the same Fisher–Yates swaps as its values, using the
same derived seed. This also applies alongside fixed-width MI.
The source expires with the column orders and never populates the
matrix cache. Reserving it may
reduce the number of live target orders above the worker reserve.

After these reservations the planner keeps the longest possible
leading run of column orders at full width. It compacts the remaining
columns only to retain more columns or enable target reuse.
If reserving the slot headers fails with the optional source included,
the planner replans with just the column headers. Later allocations for
rank and label vectors follow the ordinary allocator's failure behavior.
Without a column table the entire budget remains available for shuffled
targets.

The remaining bytes determine the live target order limit by integer
division. Worker count is a planning hint. If the full window no longer
fits, the first complete candidate needing an order tries to claim a
slot. A draw that cannot get one continues with local target ordering
throughout. Each holder drops its vectors before returning its slot,
including on early exit. Nested work cannot exceed the limit.

Fixed and adaptively screened maxT families that can generate pairs
may spend residual capacity on full-width orders for centered products.
All columns in the chosen table must fit at full width and the entire
draw window must be reserved. No pair can displace a column, an
original target order or a draw reservation. The same 16 MiB and
4,096-slot limits apply, including the extra count, the index when
present and each slot header.

A fixed family may contain pairs outside its unary pool. Only its
physical table admits pair slots. Adaptive screening draws both
operands from the screen's inputs. Its indexed table may also admit
pairs, restricted to the sorted distinct physical IDs of complete
screening columns. A missing value prevents full-pair publication.
Every candidate still competes, including those with no slot.

Keys follow lexicographic order, first feature varying slowest and
diagonal omitted. Reversing a pair changes the key. Only the longest
prefix that fits is eligible. Restricting the physical prefix to the
indexed IDs retains a prefix in that same order. To break a unary
planning tie, the last proposed indexed key must therefore be beyond
the physical cutoff. In this case a failed slot reservation keeps the
physical layout. Otherwise a failed extension retries just the column
table. The [screened-pair checks](evidence/v1.1-screened-pair-orders/README.md)
cover these planning boundaries and the costs of reuse.

Core forms the typed product in descriptor order. A nonfinite stored
center rules out a finite product on every row, even when another
factor is zero.
After validating all feature indices, a score-only call for arity two
or higher may then score the empty paired population in the requested
precision. Unaries, signal materialization and diagnostics retain
their own evaluation rules.

Core may also skip forming a centered product for scores when a stored
centered absolute maximum is exactly zero. That bound requires an entirely
finite column. It uses the same stored values, rounded mean and subtraction
as the product. A raw constant column alone does not suffice. A preceding
prefix can overflow, and other factors or the target can be nonfinite.
Every surviving paired row has the same zero-valued signal, up to sign.
This proves nothing about the number or identity of those rows.

For at most 2²¹ rows, either MI estimator and Spearman return positive zero
for that signal, including an empty population. Mixed Pearson and R² can
also use this shortcut because sums and squared deviations of finite
binary32 targets remain bounded in binary64. A request including raw FP32
or FP64 Pearson or R² retains ordinary evaluation since opposite-axis
variance can overflow before a zero-variance check. The shortcut never
publishes an order. It leaves physical Spearman pair slots alone.
Indexed screened pairs retain the shortcut on proven zeros, even when
a slot is available. Diagnostics, bootstrap materialization and feature
delivery keep their existing rules.

Core can score a matrix-bound unary as positive zero up to 2²⁹ rows
when the stored finite endpoints coincide and the request consists of
MI, Spearman or, in mixed precision only, Pearson and R². Either MI
estimator qualifies. Unaries use the uncentered input, so deleting any
subset of rows leaves at most one distinct finite value. Signed zeros
compare equal. In mixed Pearson and R² a sum of up to 2²⁹ copies of the
same finite binary32 number needs at most 53 significant bits. Every
partial sum is exact in binary64 and division recovers that number.
If there is no finite value at all, the paired population is empty for
every metric and row count. The usual MI lookup of complete unary ranges
still warms the resident target range when applicable. The shortcut
creates no target ordering. See the [unary proof and controls](evidence/v1.1-observed-unary-facts/README.md).

For observed Core adaptive MI, a successful native fit or a normal
upper bound on a centered interaction can establish that every signal
row is finite. The latter requires all rounded prefix bounds in descriptor
order at pointwise width to remain finite. Only with a complete current
target and matching resident lengths may the estimator borrow these
pairs directly. It still checks constancy and computes labels and ranks
from the same values in the same order. Arbitrary slices and inconclusive
products retain ordinary handling. See the [proof and paired-filter
measurements](evidence/v1.1-complete-adaptive-pairs/README.md).

Only a complete finite population from the same immutable matrix can
share ranks or adaptive MI labels. Once the directed pair's order is
available, a draw scoring only Spearman, adaptive MI or both may omit
rebuilding the raw product. It needs the matching labels or ranks and
an admitted order for this draw's target. Both reductions still use
the current target. Outside the proven score-only shortcuts, Pearson,
R² and fixed-width MI need the raw signal even in a combined request.
After a complete directed order is published, adaptive MI and Spearman
can borrow the rebuilt signal and its paired target without repeating
finite filtering. They keep their original constancy checks and reductions.
Neither finite operands alone nor an uninitialized slot proves a finite
centered product.
Missing pairs, other arities, arbitrary supplied signals and unreserved
keys keep their usual scoring rules. No result, statistic,
screening decision or target value is cached under a pair key. These
orders expire at the end of the permutation phase.
See the [full-table comparison](evidence/v1.1-pair-orders-installed/README.md)
and [capacity boundary measurements](evidence/v1.1-pair-orders-installed/PREFIX.md)
for the time and memory trade-offs.

This limit excludes resident matrix caches, shuffled values, transient
scoring scratch and independent requests. The [installed comparison
driver](../tests/release_measure/time_draw_axes.py) verifies permutation
counts using separate analyses with significance disabled. Its historical
`eligible` flag models whole-window capacity. The [slot measurements](evidence/v1.1-draw-limits/README.md)
also cover partial capacity and explain the scope of that flag.

Typed Core MI computes its correction and final score from counts and
marginals over all contributing pairs. If a count could exceed `u32::MAX`,
the adaptive path uses wide counts and the fixed-width path accumulates
disjoint bounded groups into a single 64-bit joint histogram. All groups
use the same global paired extrema. This also applies to the legacy Core
fixed-width estimator. The change does not enlarge public input limits or
the raw SIMD histogram interface.

Continuous significance with precomputed observations can evaluate the
complete permutation family without retaining every selected signal.
For bootstrap repeats, workers borrow an available unary column or produce
the current interaction in scratch. The general typed route draws paired
signal and target values into two reusable buffers holding `2 × rows`
values in the input storage type (fp32 for mixed). The scorer applies its
finite-pair mask after sampling. The typed sampler consumes one full
SplitMix64 word per draw and maps it to the exact unsigned remainder
modulo the row count. This includes the original stream's modulo bias.
Both values come from that same row, including on scratch reuse.
The [draw audit](evidence/v1.1-bootstrap-remainder/README.md) covers
the 64-bit reciprocal calculation and installed paired and rank paths.

On 64-bit Core, Spearman alone with at least three bootstrap repeats and
64 through 524,288 rows can instead use source tie groups. Group labels
preserve comparisons in the input storage type, including ties at signed
zero. A worker orders only jointly finite source rows. It may share a
target order within one invocation when all finite target rows participate.
Empty pairs or a constant paired axis give +0 on every repeat under the
bounded midrank rules. Other candidates count sampled multiplicities for
both axes in a single pass over the seeded indices. Every invalid pair
still consumes its random index. A draw with fewer than two survivors
gives +0. For each occupied group, twice the zero-based midrank equals
twice the preceding sample count plus the group count minus one.

The worker stages surviving group IDs in draw order in the low bits of
the two output rank buffers. The IDs remain integer data. Each slot has
a normal exponent tag, enough bits for every admitted ID and no numerical
use until the worker replaces it with its draw-specific midrank. The half
ranks are exact in both reduction types at this bound. Only these midranks
enter the existing typed correlation reducer. Reusing original midranks
would give incorrect weights when rows repeat.

Each live group scratch requests at most two u32 label maps, two u32
order/count vectors and two rank vectors (fp32 or binary64 for mixed and
fp64), each bounded by the row count. That is at most 12 MiB for fp32 or
16 MiB otherwise. Fresh rank buffers initially request at most twice
the paired source population, capped at the full draw length. They can
grow to the full length when sampling with replacement. A shared target
map adds at most 2 MiB once per call.

A complete paired source permits overwriting the two initialized rank
ranges on subsequent draws of the same length. Both ranges must already
span every source row. Draw multiplicity alone cannot prove this condition
for a masked source. On masked inputs the worker rebuilds the two survivor
lists in draw order. The [installed replay study](evidence/v1.1-bootstrap-replay/README.md)
compares both paths.

These payload bounds exclude allocation overhead, interactions, samples
and results. Neither route retains a separate sampled index vector.
Selection, candidate-based seeds, repeat order, observed scores and null
score definitions are unchanged.
The [sampled rank study](evidence/v1.1-bootstrap-groups/README.md)
reports sort counts, allocation trade-offs and installed comparisons.
The [ordering measurements](evidence/v1.1-core-order.md) and
[resampling measurements](evidence/v1.1-core-resampling.md) predate this
paired draw implementation.

### Metal precision

Metal contains only a genuine fp32 lane. Metal Shading Language does not offer
native shader FP64 execution, so explicit `backend="metal"` with `mixed` or
`fp64` fails before coercion, allocation, payload-discovery side effects, or
execution with an actionable capability error. `backend="auto"` may exclude
Metal and select Core for those profiles. CPU double work must never execute
while the reported explicit backend is Metal, and software-emulated double must
not be labelled Metal fp64.

## Ingest Ordering

The requested profile and backend/profile compatibility are validated before
conversion. `fp32` and `mixed` intentionally own fp32 input storage; `fp64`
preserves fp64 input without an fp32 intermediate. File ingest retains the
source Polars dtypes until checked configured ingest; it must not cast a finite
out-of-range source value to infinity before validation. Public file acquisition
validates and converts primitive Arrow columns in Rust before the normal
full-config planner. The legacy low-level Arrow convenience function remains
strict about matching float dtypes; its restrictions do not select the public
loader's execution policy. No fp64 route silently converts through fp32. See
[ingest validation](ingest-validation.md).

## ABI And Resident Identity

ABI 1.0 float entry points and layouts remain unchanged. The additive ABI 1.1
precision surface provides:

`GAFIME_DTYPE_F32 = 1` and `GAFIME_DTYPE_F64 = 2`; profile identifiers are
`GAFIME_PRECISION_FP32 = 1`, `GAFIME_PRECISION_MIXED = 2`, and
`GAFIME_PRECISION_FP64 = 3`. These values are additive ABI identities, not
permission to reinterpret an ABI 1.0 pointer.

- an authoritative caller-owned enumeration of complete numeric routes;
- one route descriptor that binds storage, pointwise, reduction, and
  result/ranking dtypes to a profile;
- generic matrix, launch, forecast, significance, diagnostics, and lifecycle
  operations consuming validated typed buffer views;
- one typed numeric result/significance representation whose dtype must equal
  the selected route's result dtype;
- dtype-correct execution and permutation memory-peak queries.

An ABI 1.0 `float*` is never reinterpreted as `double*`. A current payload must
export the canonical ABI 1.1 generic operation set, enumerate exactly the
complete routes it can physically execute, and reject a route/dtype mismatch
before allocation. Summary masks, when present, are non-authoritative. Current
CUDA and ROCm payloads enumerate fp32, mixed, and fp64; Metal enumerates fp32
only. All distributed payloads export the generic significance operations;
unsupported requests return an explicit status rather than being inferred from
a missing dtype-suffixed symbol. Rust resolves the requested public profile to
one enumerated route, validates all four domains, constructs typed views, and
dispatches once to the generic operation. Backend hot loops remain statically
specialized.

The [ABI specification](abi-evolution.md#typed-buffers-and-generic-operations)
owns the complete generic 1.1 operation table. Its [negotiation
rules](abi-evolution.md#version-and-structure-negotiation) define which future
records a consumer may skip and which malformed or unsupported requests it
must reject. The selected profile must agree with the complete validated route.

ABI 1.0 entry points are thin compatibility adapters into shared modern
internals and preserve the frozen float result layout. Legacy compatibility is
not a fourth public precision profile and does not own a duplicate complete
device engine.

The precision profile is part of compiled-artifact, resident-matrix,
descriptor, graph, target-stat, feature-stat, and public analyze-cache
identities. Target replacement invalidates only state for the matching profile;
state from one profile can never be reused by another. Structural planner
metadata retains its existing integer/control types.

## Metrics, Families, And Significance

The selected profile applies to Pearson, Spearman, mutual information, and R2
across continuous, time-series, and decision-path families; unary screening;
arities 1 through 5; eager, resident, compiled, and graph execution; target
replacement; cache-enabled and cache-disabled execution; bootstrap mean/std;
permutation p-values and maxT; ranking, ordering, ties, and public warnings.

Generated-family structural planning remains unchanged. Every numeric value
must belong to one of the four domains above; there is no undocumented fifth
precision policy. Different profiles are not required to return identical
numbers, but each must satisfy its declared arithmetic and stable candidate
identity/order contract.

### Pearson and R² spread on accelerators

Use the **paired finite rows** of the actual materialized interaction and
target, before covariance normalization. An empty population, one pair or
one constant axis gives positive zero for both metrics when the moments are
finite. Signed zeros compare equal. A one-ULP difference in storage is real
variation. The arithmetic can still round its variance to zero under the
selected profile. Do not apply a tolerance to decide constancy or compare
against a rounded mean. A full-column constancy test is sufficient for the
cached unary path only when both inputs are complete.

Keep arithmetic failures visible. A nonfinite second moment or covariance
continues to produce NaN even if the opposite input is constant. The
[correlation and ranking rules](contract.md) still apply.

### Spearman spread on accelerators

Decide whether each axis varies over its own candidate's **paired finite
rows**. A positive strict-less count anywhere is an exact witness of
variation. On a complete cached target population of size `m`, this is
equivalent to any doubled average rank differing from `m - 1`. Filtered
pairs require their own ranks. Signed zeros tie.

With finite raw moments, one constant axis yields positive zero even if
rounding the two large products in a raw variance leaves a nonzero
residual. Preserve nonfinite arithmetic failures in the correlation
finalizer. This rule changes neither the reduction type nor the formula
for two varying axes. See the [cancellation cases](evidence/v1.1-statistical-decisions.md).

### Permutation p-values

For `P > 0` permutations and `c` exceedances, compute `(c + 1) / (P + 1)`.
Widen both counts to unsigned 64-bit integers before adding one. Convert
each corrected count separately to the result type and divide in that
type (FP32 for `fp32`, FP64 for `mixed` and `fp64`). A zero permutation
request continues to skip permutation significance.

This order matters for long schedules. At `P = 33,554,432` and
`c = 16,777,217`, the FP32 result is one representable step above 0.5.
Converting the raw counts before adding one would give 0.5. At the maximum
unsigned 32-bit schedule length, the corrected denominator is exactly
`2^32` in all profiles. The correction leaves the shuffle, null family,
comparison rule, observed shortlist and its default row order unchanged.
Long schedules can change threshold decisions and explicitly p-value-ranked
views. With 1,677,721 hits in 33,554,437 draws, applying the correction
before FP32 conversion gives the nearest FP32 value to 0.05. Rounding
first gives the next larger FP32 value. At 53,687,093 hits in
1,073,741,824 draws the change goes in the opposite direction.

#### Core temporal null draws

After selection and generation for **this** permuted target, a validated
Core plan with materialized descriptors and no rank limit can collect
all metric extremes in one scoring pass. Screened unaries can contribute
their existing score table. Each remaining descriptor enters the same
typed scorer, including its selected MI template. Reduce absolute finite
Pearson and Spearman scores and the ordinary one-sided MI and R² scores.
Only the family maximum contributes to the comparison, so multiple
winners at the same extreme still count as a single hit per draw.
Full-family rank admission, observed ranking and bootstrap calculations
are unchanged. Other routes retain their existing draw execution.

A lag's missing prefix can make its whole-column center nonfinite.
The lag can still score as a unary. A centered product including that
lag then has no finite pairs. This differs from trimming all input
columns before computing the centers. See the
[temporal measurements and five-row examples](evidence/v1.1-temporal-maxima/README.md).

#### Implicit CUDA and ROCm draws

On the native precision routes each draw starts from the original host
target. Apply the same descending Fisher–Yates swaps to a private copy
of its storage bytes as to an identity index vector. After every step
the value at each row is the original value at that shuffled index.
This preserves duplicates, signed zero and floating-point payload bits.
A self-swap consumes the same random word as any other step. CUDA ABI
1.0 keeps its own seed derivation. Explicit offsets still gather from
the original target and may select a row more than once.

This saves one host index vector of eight bytes per row, previously
allocated per implicit CUDA draw or per ROCm permutation call. The
device workspace query and transfer boundary are unchanged. See the
[native maxT measurements](evidence/v1.1-target-shuffles/README.md)
for matched implicit draws, explicit-offset controls and their limits.

#### Explicit CUDA target offsets

The native ABI accepts a complete in-range gather per draw. A caller can
repeat a target row and omit another. This operation changes the null
sample and is generally **not a permutation test**. The caller owns the
choice and interpretation of an explicit schedule. Ordinary generated
shuffles use each row once.

For Pearson and R², the unscaled, all-finite CUDA unary fast path
reuses original-order target moments on a bijection, including after a
gather with repeated offsets. Recomputing those same moments in shuffled
order can change a floating-point tie. On the repeated draw itself the
scorer uses the gathered target's moments, finite status and per-chunk
covariance scaling. The general kernels for interactions, scaling or
pair filtering still compute moments on the actual paired values.

A scored draw uses the complete family for maxT even when only selected
observations receive p-values. An out-of-range target offset rejects a
nonempty scoring request without returning partial p-values. Empty
requests do not inspect individual offsets.

This corrects native ABI 1.0 and 1.1 CUDA results that could previously
count or miss a hit by using the original target variance after repeated
offsets. Recompute affected explicit schedules. The fix uses one host
bitmap and a temporary scale flag per chunk for explicit covariance
schedules, with payload size `8 × ceil(rows / 64) + chunk_count` bytes.
It adds no scorer-owned device buffer. Switching between gathers and
bijections can require a new graph instance and extra target transfers.
See the [measured schedules and exact replay](evidence/v1.1-explicit-gathers/README.md)
and [ABI regression](../tests/gpu/repeated_target_offsets.cpp).

### Fixed-width mutual information

Core with `mi_approximate=True` and GPU fixed-width MI first exclude pairs
with a nonfinite signal or target. For a nonconstant range, compute
`scale = bins / (maximum - minimum)` and then `(value - minimum) * scale`
in the profile's pointwise type. A retained pair still contributes one count
if this coordinate overflows. NaN and nonpositive coordinates map to bin
zero. Positive infinity and coordinates at least `bins - 1` map to the last
bin. Truncate other positive coordinates toward zero.

This corrects typed ROCm scoring for very small finite spans. Previously a
positive infinite coordinate went to bin zero, which could erase a signal.
For example, alternating the smallest positive normal value and twice that
value across 512 rows against alternating zero and one gives two joint
cells of 256 counts at eight bins. The corrected normalized score is
`1 - 1 / (1024 * ln(2))` (about 0.99859). Recompute affected ROCm scores
and dependent rankings or significance results when comparing revisions.
ABI 1.0 placement and Core's adaptive estimator are unchanged.

### Direct Core mutual information

`gafime.subfunctions.core_mutual_info(signal, target, *, rows, precision,
mi_bins=96, mi_approximate=False)` scores one already-materialized pair of
CPU signals with the same estimator used by GAFIME's unary Core analysis.
The caller supplies two immutable `bytes` snapshots with the same row order in
little-endian IEEE 754 format. Each `fp32` or `mixed` input has four bytes
per row. Each `fp64` input has eight. Supply the actual `rows` separately so
GAFIME can reject lengths inconsistent with the declared precision.

```python
import numpy as np
from gafime.subfunctions import core_mutual_info

signal = np.array([0, 1] * 32, dtype="<f4")
target = np.array([0, 1] * 32, dtype="<f4")
score = core_mutual_info(
    signal.tobytes(), target.tobytes(), rows=signal.size, precision="mixed"
)
```

Core filters nonfinite pairs and reuses its existing bin templates and
small-sample correction. The default adaptive estimator reports MI in nats.
`mi_approximate=True` selects the existing normalized fixed-width estimator.
`mi_bins` is a ceiling of at least two. Core selects a template with at
most 96 bins using the declared row count and the usual sample-density
rule. The adaptive route can further reduce bins after filtering. FP32
accumulation produces a binary32 score presented exactly as a Python `float`.
Mixed and FP64 produce binary64 scores.

The entry point accepts 1–1,048,576 pairs, keeping initial decoded data at
or below 16 MiB for FP64. The estimator also uses row-proportional scratch
and bounded histogram storage. The byte snapshots remain immutable during
detached Rust decode, and the estimator consumes owned values. This route
starts at the Core estimator. Use ordinary analysis for candidate planning,
resident matrices, device execution and report construction.

## Distribution And Frozen-Bundle Contract

Profiles do not create distributions or wheel families. The only standard
distributions remain `gafime`, `gafime-cuda`, and `gafime-rocm`. Their
dedicated-CPython/platform matrix and artifact totals are derived from
[`release-artifacts.json`](../.github/release-artifacts.json); the generated
human-readable view is
[`releases/release-artifact-matrix.md`](releases/release-artifact-matrix.md).
Every Core wheel carries Core `fp32`, `mixed`, and `fp64`. Each macOS arm64 Core
wheel additionally embeds Metal `fp32` only. Every CUDA and ROCm wheel carries
all three specializations in one payload binary.

The [release operations](releases/release-operations.md) govern payload
dependencies, publication order, and bundle identity. Frozen-bundle provenance
records the profile contract for every package file. Installed-wheel validation
verifies Core execution and payload ABI identity. Physical backend validation
verifies the exact capability mask and supported routes. The [distribution
policy](contract.md#distribution-and-platform-support) specifies the exclusion
of local RT/OptiX research from the current supported packages and official
release outputs.

## Interaction Materialization Diagnostics

Every current Core build diagnoses the surfaced result rows after scoring.
Current CUDA, ROCm, and Metal payloads expose the canonical
`gafime_gpu_interaction_diagnostics_v2` operation. The unsuffixed
`gafime_gpu_interaction_diagnostics` C ABI remains an optional legacy ABI 1.0
capability; an older ABI 1.0 payload without that symbol remains loadable and
reports diagnostics as unavailable.

The ABI consumes a `GafimeInteractionDiagnosticBatch` whose `combo_indices`
contains `row_count` rows of `max_arity` `uint32_t` values. Each row has one to
five feature indices followed only by `UINT32_MAX` padding. The payload writes
one `uint64_t` overflow-row count and one flags word per row.
`GAFIME_INTERACTION_DIAGNOSTIC_FLAG_SOURCE_NONFINITE` is the only current flag.
Reserved fields must be zero.

The diagnostic definition is deliberately narrower than "the score is
non-finite":

- `source_nonfinite` is true when a referenced raw feature, its stored mean, or
  the target contains a non-finite value;
- `interaction_overflow_rows` counts sample rows whose referenced feature
  sources and means are finite but whose centered subtraction or sequential
  left-to-right product in the selected pointwise dtype becomes non-finite;
- a non-finite target sets `source_nonfinite` but does not suppress a
  finite-feature interaction-overflow count;
- unary candidates have no interaction-product overflow and therefore report a
  zero count;
- the count covers surfaced candidates only. It does not rescan rejected
  candidates or change candidate IDs, metric values, ranking, graph state, or
  cache identity.

`InteractionResult` exposes `interaction_overflow_rows`,
`interaction_overflow_ratio`, `source_nonfinite`, and
`precision_diagnostics_available`. `BackendInfo` and
`backend_capabilities(...).precision_contract` disclose availability. A report
adds one aggregate warning when at least one surfaced candidate has a non-zero
finite-input overflow count. Source non-finite flags alone do not add another
warning because input validation and metric finiteness remain separate
contracts.

Native reports retain diagnostics in compact Rust storage. Python retrieves one
diagnostic on indexed access or an aligned batch during iteration; constructing
the report does not eagerly allocate a Python tuple for every surfaced
candidate. Aggregate warning construction reads native affected-candidate and
maximum-row counts. The legacy full-list property remains available for
same-version compatibility but is not the normal reporting path.

Repeated compiled execution reuses a diagnostic only when the surfaced
combination table has the same row count, arity, exact feature-index contents,
and precision profile. Replacing the target or planning seed rebuilds the
execution plan and invalidates that cache before another report is produced.

The ordinary path does not add a second matrix-row scan. Core gathers extrema
while transposing the input; GPU payloads gather finite/exponent metadata during
their existing upload conversion. A conservative prefix bound proves ordinary
selected products finite. Only surfaced combinations that cannot be proved safe
run an exact row scan, using the same centered subtraction, selected pointwise
dtype, and multiplication order as scoring. The scan is post-selection and
synchronous, so eager, resident-cache, compiled, and graph-replay execution all
expose the same diagnostic without adding work to captured graphs.

The local safe-path A/B, binary hashes, toolchains, and hardware boundaries are
recorded in `docs/evidence/interaction-overflow-diagnostics.md`.

These diagnostics report lost values; they do not recover them. Widened or
log-domain interaction evaluation would be a separate numerical mode with its
own capability, reference, significance, and result contracts.

## Admission Evidence

Release admission requires independent lane-specific oracles and adversarial
inputs, including fp64 values that collapse when converted to fp32. Evidence
must cover all four domains, all entry points and families, profile-key cache
separation, eager/resident/compiled and graph/plain parity, target replacement,
ranking visibility, non-finite and zero-variance handling, histogram boundaries,
vector tails, and supported physical backends.

Build evidence records build time, compressed wheel size, and uncompressed
native-binary size for each backend. Binary growth alone is not a reason to
omit a supported profile. TF32, tensor-core reformulation, software FP64,
non-materialized scoring, and RT/OptiX need evidence for the numerical profile
and capability they would claim. The existing profile evidence covers the
approved routes and algorithms described here.
