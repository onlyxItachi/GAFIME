# Eager, Resident, and Compiled Continuous Execution

Date: 2026-07-19

GAFIME has three continuous-analysis paths. They share one candidate-planning
and scoring contract, but they do not share Python lifetime or native residency.
Keeping those paths explicit prevents a disabled cache from paying for retained
state and prevents compiled replay from repeating validation or descriptor
uploads that belong at compile time.

## Path Ownership

| path | selection | retained state | intended use |
|---|---|---|---|
| one-shot eager | `GAFIME_V1_ANALYZE_CACHE_SIZE=0`, `keep_in_vram=False`, or a continuous call that bypasses the resident LRU | process-wide immutable payload DSO only | independent calls and small mutable Python inputs |
| resident eager LRU | continuous `GafimeEngine.analyze` with `keep_in_vram=True` and cache capacity above zero | up to the configured number of thread-local native artifacts, keyed by configuration including precision, feature names, shape, and selected-storage-dtype feature content | repeated calls on one thread where avoiding matrix upload is worth content hashing |
| explicit compiled | `gafime.compile(...)` or `GafimeEngine.compile(...)` | one caller-owned, thread-affine native matrix, compact plan, backend session, and optional graph/export state | repeated same-thread analysis, target replacement, graph replay, and deterministic lifetime control |

The shipped Python boundary converts validated input directly to contiguous
little-endian f32 bytes for `fp32`/`mixed` or f64 bytes for `fp64` and calls the
Rust one-shot typed-buffer entrypoint. It does
not construct or retain a Python compiled artifact. Older or custom native
boundaries without the buffer entrypoint retain the nested-row compatibility
fallback. CUDA, ROCm, and Metal payload libraries are process-cached because a
loaded immutable DSO is code, not user matrix or result state.

The resident eager cache is content-aware. It does not assume a mutable list or
NumPy array stayed unchanged merely because its Python object identity stayed
the same. That correctness rule requires a selected-storage-dtype content scan
on every lookup.
For small list inputs, one-shot eager can therefore be faster even though it
recreates native matrix state.

Resident NumPy staging acquires private immutable bytes before range validation
and content hashing. The feature and target fingerprints identify the same
selected-dtype bytes consumed by compilation or target replacement. Readonly
views of those bytes serve compatibility conversion; the caller's arrays and
their writeability are untouched. Later writes to caller storage, including a
NumPy memmap, cannot change the acquired snapshot or poison its cache identity.
A NumPy array already in the selected little-endian storage dtype cannot
overflow when repacked. The adapter skips conversion range scans for each
such input independently, including an explicit target replacement.
Other dtypes retain their range checks. Nonfinite inputs keep their usual
metric semantics. Matching-dtype resident input reuses its source snapshot
as native transport. Snapshot storage is transient and the resident LRU
does not retain it as another matrix.

This is not an atomic transaction with an external writer, nor an atomic paired
snapshot of `X` and `y`. Applications that require a coherent dataset must
synchronize writers during acquisition. A read-only view of caller memory would
not provide this isolation: another alias could still write to the same buffer.
Resident cache hits also acquire and hash a snapshot, adding temporary storage
proportional to input size and copy traffic. Explicit compiled replay avoids that per-call input
acquisition; its matrix is already owned by Rust.

Only the resident path computes those content digests. One-shot and explicit
compile still perform selected-storage-dtype validation and contiguous
conversion, but do not hash the input they will not look up. Changing
`GAFIME_V1_ANALYZE_CACHE_SIZE` to zero
closes and removes the calling thread's resident-cache artifacts before its next
analysis, so disabled mode does not leave hidden residency on that thread.

For `random_seed=None`, the generated compile seed is excluded from resident
cache identity while the artifact is reseeded before every analysis. Repeated
calls therefore reuse matrix and plan residency without accidentally becoming
deterministic. Each thread owns a separate LRU because the shipped PyO3 compiled
artifact is unsendable. A worker therefore compiles its own resident artifact,
never reuses or evicts another thread's artifact, and releases its cache when
the thread exits. A native panic or any other `BaseException` removes the active
entry before cleanup so the next call cannot reuse a potentially damaged
artifact. If native reseeding fails after closing its compiled state, the Python
wrapper mirrors that closed state before propagating the original exception;
neither layer may present the artifact as reusable.

Explicit compilation avoids that lookup tradeoff. The caller establishes the
artifact lifetime once, and `update_target()` is the only mutation operation.
`close()` immediately drops the backend matrix, compact plans, any host
significance state, cached report handles, and optional graph state. A previously
returned Python report remains readable because it owns its report view independently.
The artifact records its creation thread and rejects cross-thread analysis,
target updates, export access, and closure before calling the native boundary.

### Continuous GPU significance ownership

After synchronous matrix upload, the Rust binding for ordinary host-orchestrated
GPU maxT retains the acquired target in its original storage width (float32 for
`fp32` and `mixed`, float64 for `fp64`). The device backend scores the features. The host
shuffles a private copy per draw, then restores the unchanged observed target
before returning. Replacing the target updates the GPU first and moves the new
target into the host state. A failure after mutation retires the artifact.

With `num_repeats=1`, ROCm, Metal and adaptive CUDA permutations retain
one target vector for this purpose. Static CUDA uses the validated ABI 1.1
permutation route without an extra Rust replay target. Missing required
symbols cause [rejection before allocation](abi-evolution.md). With
`num_repeats > 1`, every continuous GPU route retains a full Core matrix for
bootstrap sampling, including runs that also request permutations. Core uses
its own resident matrix. Generated-family discovery inputs have separate
lifetimes. These counts describe the binding's significance state. CUDA and
ROCm payloads can also keep their own host targets, and ROCm can retain host
features and means. Device residency alone does not establish host memory use.

When the backend produces permutation results and the host computes stability,
both use the same selected rows of the observed table. The binding checks
candidate identity and order before moving the bootstrap statistics. Each
adaptive permutation still screens its own target. If separate unary and
higher-order tables would exceed the host storage budget, the ranked replay
uses the complete plan built for that draw. The 512 MiB limit applies to the
candidate storage for that plan, including both tables when split. Observed
and replay plans can overlap. Their combined storage, input matrices,
allocator overhead and device staging can raise process RSS above this limit.

For a GPU continuous run with a positive device budget, the binding
estimates the peak of the observed launches after backend selection and
before allocating the resident matrix. Automatic selection can load
payloads earlier to check device capabilities. Screening can leave
buffers resident while their replacements are allocated. A split run
charges the transition from unary to higher-order scoring. Supported graph
requests and the fallback for an oversized split charge the transition from unary
scoring to the combined family instead. Both plans can fit separately and
still exceed `vram_budget_mb` during replacement. In a split run, a complete
family retained for later draws must fit on its own. Retaining that plan
does not launch it during observed scoring. Later queries have their own
device checks.

If Rust unwinds during analysis, target replacement or reseeding, the
compiled artifact closes before control returns to Python. A subsequent
call must use a newly compiled artifact. Explicit errors still follow the
operation's rollback rules. For example, rejecting an invalid target length
before mutation leaves the artifact usable.

See the [host RSS comparison](evidence/v1.1-host-retention/README.md) and
[device query timings](evidence/v1.1-device-extrema/README.md) for the
measured effects and their controls.

## Host metric snapshots

`report.interactions.metric_snapshot()` returns `(values, shape)` from the full
native interaction sequence. `values` is a writable, contiguous, one-dimensional
CPU `memoryview`. `shape` is `(candidate_count, metric_count)`. Values follow
the interaction sequence's row order and `report.config.metric_names` column
order. The native-endian floating type is `f` (float32) for `fp32` and `d`
(float64) for `mixed` and `fp64`. The shape preserves the metric count even
when there are no candidate rows.

```python
import numpy as np

values, shape = report.interactions.metric_snapshot()
scores = np.asarray(values).reshape(shape)
```

Each call copies the active metric region once into Python-owned storage.
The NumPy view shares that snapshot without a second data copy. Writes affect
only the snapshot. Existing views remain valid after the report is dropped,
the compiled target is replaced, or the artifact is closed. Each call creates
independent storage. Consumers coordinate any concurrent access to a snapshot
they share. The buffer contains completed host results and performs no additional
device transfer. It works with the standard native report backing, including
results originally computed by a GPU. Ranked and subset sequence views raise
`ValueError`. Advanced wrappers backed by an older native report without the
snapshot method raise `TypeError` on this explicit request.

The snapshot contains scores. Candidate identities, feature definitions and
other result fields remain available on the report and in its existing Arrow
export where applicable. Device-resident tensor export, DLPack and native
execution primitives have separate ownership and validation requirements.
Focused coverage lives in `tests/python/test_native_metric_snapshot.py`.

## Python thread and signal limitation

The current PyO3 analysis, compilation, replay, target-update, and reseeding
calls hold the Python GIL during native execution. Core still uses Rayon across
candidates inside that call; this does not permit other Python threads to
progress through Python code concurrently. Python signal handling, including
Ctrl-C, can be delayed until native execution returns. There is no cooperative
cancellation or free-threaded-Python guarantee. GIL release is separately
tracked work, not part of stable hardening.

Native CUDA/HIP call coordination is independent of this Python limitation:
direct C ABI consumers can run without the GIL. See the
[native coordination boundary](gpu-execution-coordination.md).

## Compiled Replay Contract

A prepared plan is fully validated when the artifact is built. General
`execute_plan` callers still validate arbitrary plans on every call; compiled
replay uses a trusted internal execute method and does not repeat structural
validation.

Current payloads advertise both the legacy
`GAFIME_GPU_DEVICE_FLAG_IMMUTABLE_PROTOCOL` bit and the distinct
`GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION` capability. Rust requests
`GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL` transiently only for a prepared
execution against a generation-aware payload and writes a nonzero caller-owned
generation to launch-protocol `reserved[0]`. CUDA and ROCm key retained combo
and metric descriptors by that generation and their lengths. Metal also
retains shared chunk and launch-info buffers. All three backends honor the
[current validated partition](native-boundary-snapshots.md#chunk-derived-state-on-cuda-rocm-and-metal)
when interpreting the same arrays. A matrix upload or `update_target()`
ends that immutable epoch on every backend because target screening may
rebuild the higher-order candidate plan.

This flag is an internal optimization contract. It does not change the public
ABI layout, candidate equations, metric definitions, rank order, or result
table format. An older same-ABI payload may advertise the legacy immutable bit
while still caching by host pointer. If the distinct generation capability is
absent, the host strips the optional launch hint, zeroes `reserved[0]`, and the
payload continues to upload descriptors for every execution.

## Shared Mathematical Invariants

All three paths use the same Rust candidate planner:

- unary candidates are capped with the legacy CPython MT19937 shuffle;
- unary metric strength selects the stable top-feature shortlist. Use the
  strongest finite lane in the declared result precision, taking absolute
  Pearson or Spearman and raw MI or R². Features with no finite metric
  follow every finite strength, including zero. Keep those features in
  stable order when needed to fill the shortlist. Use this rule during
  observed screening, target replacement and each adaptive null draw.
  This ordering governs selection. A nonfinite raw metric is still visible
  in the unranked report;
- the same continued RNG stream shuffles that shortlist before arity 2..5
  planning. For a generated, capped pool without a reusable schedule,
  selection can borrow the generator once at its exact position after the
  unary shuffle. This includes every rejected draw. A supplied pool can
  reconstruct that position from the seed, original width and cap. Neither
  route carries live generator state across plans or draws. See the
  [seeded screening controls](evidence/v1.1-screening-continuation/README.md).
- each arity has its own `max_combinations_per_k` cap;
- finite ties retain their original screening order and the selected
  feature IDs participate in the same seeded shuffle as before;
- a repeated adaptive search may reuse a shuffle of rank positions within
  one call. Core uses the actual supplied unary pool length. Host-planned
  GPU draws can also share their target-independent unary order. The
  optional schedule retains at most 16,384 32-bit indices (64 KiB)
  per request, counting rank positions and any sampled unary IDs together.
  The Core caller owns a separate unary pool. Truncating its length
  after sampling can leave capacity for one index per candidate feature
  throughout significance evaluation. Generating a capped GPU host
  schedule also requires full-width temporary storage before boxing
  its retained prefix. Larger schedules use the same
  CPython draws directly, including rejection sampling for a capped unary
  shuffle. Every draw scores and ranks its own features. A variable-width
  expanded decision-path family gets its own schedule;
- a target update rescans unary candidates and rebuilds the screened plan;
- observed and null MI use the same estimator and backend-specific adaptive-bin
  ceiling;
- GPU adaptive maxT repeats same-backend unary screening for every permutation
  and reduces the complete higher-order family through bounded device ranking;
  each ascending or descending pass consumes only its selected metric.
  The engine checks device-ranking capability, isolates transient descriptors
  from the prepared cache and treats a valid zero-row result as negative
  infinity. A materialized Metal query can use the full original descriptor
  if transient overlap cannot fit within the device budget.
- temporary GPU targets are restored before reuse, and any update, execution, or
  restoration failure closes the compiled artifact;
- all Python integer seed words participate in planning, values through `u64`
  preserve the established v1 significance stream, and wider values are
  deterministically reduced for the bounded native significance ABI;
- `random_seed=None` reseeds every explicit-artifact analysis. Ordinary
  continuous plans reuse the resident matrix. Active decision-path and
  time-series discovery rebuild their expansion for the new seed and can
  upload a replacement matrix;
- representable NaN and infinity values reach the native math unchanged, while a
  finite value that overflows the selected pointwise dtype is rejected
  consistently on every path;
- maxT exceedance uses the exact `permuted >= observed` relation with no hidden
  epsilon.

A decision-path search screens the original eligible columns on **each**
target. Resolve the prefix from the caller's budget before restricting the
screening pass to unary candidates. That internal restriction cannot lift
a caller's default 1,024-column limit. The time-series source screen uses
the same prefix rule.

Compiled artifacts with active generated discovery retain the acquired
host features. A decision-path request with a zero eligible prefix keeps
only the ordinary plan. On target replacement, active discovery pairs the
retained features with the staged target and prepares the replacement
before committing that target. A synchronous
source screen can borrow both buffers. Core builds its own resident
columns and target. A GPU screen completes its upload before releasing
the borrow. Each GPU decision-path permutation owns its shuffled target
and borrows the original features until expansion. These internal borrows
do not extend the caller's buffer lifetime or promise zero-copy ingestion.
See the [allocation studies](evidence/v1.1-generated-source-ownership/README.md)
for the measured limits.

For decision-path maxT, keep the seeded candidate pool fixed and recompute
its strengths, ordering, splits, memberships and expanded family on every
null. Even a shortlist that includes every source can change order. CART
uses discovery order when split gains tie. Under equal unary strengths,
Core starts in feature-ID order and GPU screening preserves the sampled
order. Compare each backend with a direct replay on that backend.
Bootstrap stability still evaluates selected candidates. A Rust caller
supplying a fixed discovery subset retains that explicit fixed-subset
contract.

Generated-feature counts refer to the retained prefix. Reports after a
target update or reseed reflect the newly discovered features.
[Regression cases and qualification boundaries](evidence/v1.1-statistical-decisions.md)
include a null draw where the originally selected source cannot find the
winning split.

`significance_top_n` is independent of
`budget.top_features_for_higher_k`. The first bounds the reported/significance
selection; the second controls which unary features can enter higher-order
candidate generation. Changing one must not silently change the other.

Stability work is also bounded without changing its equations. Repeats of one
skip bootstrap construction. For repeated runs, each sampled feature column is
materialized once per repeat in the selected storage dtype and reused across
candidates while preserving the profile's reduction domain and multiplication
order: f32 for `fp32`, f64 for `mixed`/`fp64`. The cache is capped at 256 MiB
across concurrent repeats; larger shapes use the original scratch path, with
bitwise equivalence covered by a Rust test.

Published v0.4.7 and `v0.5.0-legacy` used candidate-wise permutation tests with
one shared Python RNG stream. Current v1 uses family-wise Westfall-Young maxT
with independently mixed permutation streams. This is an intentional
multiplicity correction, so cross-distribution stochastic p-values and final
significance decisions are not equality contracts. The legacy A/B harness
records those snapshots but value-gates only deterministic scores and report
identity across versions; one-shot, resident, and explicit-compiled stochastic
results within the current implementation remain strict parity checks.

## Legacy Regression Evidence

The bounded A/B gate used OpenML `cpu_act` (8,192 rows, 21 features), Python-list
input, Pearson plus R2, seed 7, arity 1..3, and a 12-feature higher-order
shortlist. This produces 307 candidates and 2,514,944 candidate-row evaluations.
Every comparison required the exact legacy candidate-identity SHA-256, maximum
metric drift at most `5e-6`, and end-to-end speedup at least `1.0x`.

| backend | cache-disabled vs v0.4.7 | compiled vs v0.4.7 | cache-disabled vs `v0.5.0-legacy` | compiled vs `v0.5.0-legacy` | max abs drift |
|---|---:|---:|---:|---:|---:|
| Core | `2.718x` | `6.278x` | `3.607x` | `8.785x` | `2.18e-6` |
| CUDA, RTX 4060 `sm_89` | `1.997x` | `5.856x` | `1.543x` | `4.964x` | `3.28e-7` |
| ROCm, `gfx1150` | `3.140x` | `7.142x` | `1.469x` | `3.347x` | `3.35e-7` |

The `v0.5.0-legacy` tag still declares package version `0.4.7`; its baseline is
identified by tag commit `88c1ef8`, not by package metadata alone. These are
short local regression checks captured before the final compatibility-only
corrections, not publication-quality throughput claims. Their durable value is
the exact candidate identity, bounded numeric drift, and failure-on-regression
thresholds in
`tests/release_measure/perf_08_v047_distribution_ab.py`.

On this screened list workload, the resident eager LRU remained faster than
both legacy baselines but was slower than one-shot eager because it must coerce
and hash mutable input on every lookup. Callers that know they will replay the
same data should use an explicit compiled artifact; GAFIME does not replace a
content check with unsafe object-identity caching.

## CUDA and Windows Language Policy

CUDA 13.5 supports Visual Studio 2026 / MSVC 195x as a Windows host toolchain,
but NVIDIA's Windows table lists CUDA dialects only through C++20 and the CUDA
C++23 language table marks Microsoft Visual Studio unsupported. The repository
therefore keeps CUDA at C++20, including the wheel staging script and OptiX PTX
build. ROCm and Metal remain C++23 where their toolchains support it.

Visual Studio 2026 and MSVC 14.52 improve host C++23 support, but that does not
override NVIDIA's CUDA-host combination matrix. Windows CUDA CI should move to
C++23 only after NVIDIA documents that combination as supported and the native
payload plus standalone ABI smoke pass on the actual toolchain.

References:

- [CUDA 13.5 Windows compiler support](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-installation-guide-microsoft-windows/)
- [CUDA C++ language support](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html)
- [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/)
- [Visual Studio 2026 release notes](https://learn.microsoft.com/en-us/visualstudio/releases/2026/release-notes)
