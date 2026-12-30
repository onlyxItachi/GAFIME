# GAFIME technical contract

This document records the currently supported behavior and the implementation
boundaries that support it. The engineering invariants and the process for
changing a documented contract, mechanism, or check are in the
[engineering governance](governance.md). The
[v1.0.0 tag](https://github.com/onlyxItachi/GAFIME/blob/v1.0.0/docs/contract.md)
preserves the contract for that published release. A later change in this
checkout has no effect on the tagged contract or its artifacts.

## Repository Layout

The current checkout keeps production source, validation and documentation in:

- `crates/`
- `src/`
- `python/gafime/`
- `tests/`
- `docs/`
- `.claude/skills/` for tracked maintainer/agent guidance and bounded helper
  scripts only

Build metadata, bootstrap files and CI identify the source and ownership of
every shipped path. Keep runtime logic, source inputs and fallbacks visible to
that build and review. Tracked helpers and ignored local agent state stay
outside the runtime and distribution inputs.

When reorganizing the tree, account for build and package discovery, update
affected source guards, and carry forward any compatibility fixtures and
historical evidence. The [skill routing rules](agent-skills.md) describe how
contributors and installed-release users find version-matched guidance.

## Kernel And Orchestration Layout

The current build assigns device code, host launch code, and Rust interconnect
to distinct roles by backend and compiler. Build files, package staging and
source checks must agree about which source each compiler consumes. An approved
transition may revise these roles and locations together.

Current layout inside the root native source tree:

```text
src/
  common/
    gafime_gpu_abi.hpp
    gafime_gpu_internal_abi.hpp

  cuda/
    cuda_api.hpp
    cuda_internal.hpp
    kernels.cuh
    precision_kernels.cuh
    precision_kernels.cu
    precision_launcher.cu
    rt_abi.hpp
    rt_kernels.cuh
    rt_kernels.cu
    rt_launcher.cuh
    rt_launcher.cu

  rocm/
    rocm_api.hpp
    kernels.hpp
    kernels.hip
    launcher.hip

  metal/
    metal_api.hpp
    shader.metal
    launcher.mm
```

CUDA `precision_kernels.cu` owns the shared, profile-specialized device
implementations declared by `precision_kernels.cuh`.
`precision_launcher.cu` owns canonical ABI 1.1 numeric-route dispatch plus thin
frozen ABI 1.0 adapters into those shared internals. ABI 1.0 does not retain a
separate complete device-kernel or launcher tree. `kernels.cuh` contains only
shared CUDA-internal launch policy and declarations; it is not an independent
engine owner. `src/common/gafime_gpu_abi.hpp` owns the standard Rust-facing C
ABI declarations; `src/common/gafime_gpu_internal_abi.hpp` owns private adapter
layouts; `cuda_api.hpp`, `rocm_api.hpp`, and `metal_api.hpp` are backend
export/compatibility wrappers.

The [local CUDA RT experiment](rt-gbdt-cuda.md) keeps its ABI declarations in
`rt_abi.hpp`, CUDA and OptiX device code in `rt_kernels.cu`, and host dispatch,
resources and SM fallback in `rt_launcher.cu`. Its matrix interconnect is the
RT-free opaque view declared in `cuda_internal.hpp`. The standard CUDA source
set excludes the RT-specific compilation units.

ROCm `kernels.hip` owns HIP `__global__` and `__device__` implementations. ROCm `launcher.hip` owns host launch, graph capture, and `hipLaunchKernelGGL` dispatch.

Metal `shader.metal` owns Metal device kernels. Metal `launcher.mm` owns Objective-C++ command encoder, pipeline state, and dispatch.

Current standard payload staging uses this root `src/` tree. CUDA compiles
`precision_kernels.cu` and `precision_launcher.cu`. ROCm compiles `kernels.hip`
and `launcher.hip`. The local OptiX CMake build can compile `rt_kernels.cu` and
`rt_launcher.cu` and generate embedded PTX from the former. Placeholder files
and undeclared source copies cannot stand in for implementation evidence.

## Distribution and platform support

The [artifact manifest](../.github/release-artifacts.json) defines the current
package identities, dedicated CPython wheel matrix and distribution contents.
It governs the system-runtime CUDA payload, the
[thin ROCm wheel and PyPI sdist split](rocm-wheel-policy.md), and the Metal
payload embedded only in macOS arm64 Core wheels. The
[release artifact matrix](releases/release-artifact-matrix.md) describes this
manifest and the [release operations](releases/release-operations.md) govern
build, qualification, freeze and publication.

CUDA RT/OptiX remains a local experiment under `GAFIME_CUDA_RT_BUILD_MODE`.
The current supported distribution excludes experimental RT source, generated
PTX, libraries and reports from wheels, sdists, workflow artifacts, caches,
frozen bundles and GitHub Releases. Local library selection through
`GAFIME_CUDA_V1_LIB` does not certify a package or a production capability.
Promotion of any experimental route requires an approved distribution change
and qualification of the packages that would ship it.

## Permitted Source Extensions

The current kernel and orchestration source set uses:

- `.rs`
- `.hpp`
- `.cuh`
- `.cu`
- `.hip`
- `.metal`
- `.mm`

This list describes the current compiled inputs. To extend it, document the
source role, compiler and build/package inputs, and verify that source and
runtime validation cover the resulting boundary. Build scripts, packaging
metadata, documentation, tests and distribution artifacts are outside the
kernel and orchestration source set.

## Compiler Ownership

The current toolchain ownership is:

- Rust `.rs` sources are owned by the Rust toolchain.
- CUDA `.cu` and `.cuh` sources are owned by NVCC.
- ROCm `.hip` and `.hpp` kernel/orchestration sources are owned by HIP/amdclang++.
- Metal `.metal` sources are owned by the Metal shading language compiler.
- Metal `.mm` sources are owned by the Objective-C++ compiler path.

An alternate toolchain needs evidence for its target, language mode, exported
ABI, numerical behavior and package identity. Changes to qualified compiler
choices follow the [governance change process](governance.md).

Ordinary optimization levels, inlining, unrolling and line information may
change generated code while preserving the numerical contract. Review any flag
for its actual effects on the selected profile, including combined flags and
toolchain defaults. Reassociation, global FMA contraction, finite-only math,
flush-to-zero and approximate intrinsics can change semantics. Examples include
`-ffast-math`, `-Ofast`, `-ffp-contract=fast`, `-ftz=true`, NVCC
`--use_fast_math` and MSVC `/fp:fast`. A change with different numerical
semantics requires the contract decision and evidence described below.

## Backend Ownership

Rust currently owns:

- Python boundary
- config and input validation
- orchestration
- scheduling
- `gafime.compile`
- feature planning
- CPU SIMD kernels
- backend selection
- safe public API
- memory ownership policy

CUDA owns:

- CUDA device kernels
- CUDA launcher functions
- CUDA graph capture/replay
- CUDA memory/runtime calls needed by CUDA execution

ROCm owns:

- HIP device kernels
- HIP launcher functions
- HIP graph capture/replay
- HIP graph/runtime calls needed by ROCm execution

Metal owns:

- Metal shader kernels
- Metal command encoder
- Metal pipeline state
- Metal dispatch logic

The current division keeps orchestration and Python-facing behavior in Rust.
Any proposed ownership transition must keep source and destination ownership,
validation, fallback decisions, synchronization and release of resources
explicit. The backend reported to a caller must match the actual route.

## Forbidden Cross-Boundary Calls

Under the current ownership map, Rust must not:

- call CUDA, HIP, or Metal runtime APIs directly except through approved C ABI launchers
- contain GPU kernel code
- contain backend-specific GPU launch syntax
- perform unsafe ownership transfer across backend boundaries

Rust starts validated GPU launch work through backend C ABI surfaces. GPU host runtime code belongs in backend launcher files. CPU vector ISA work is not GPU launch syntax and is governed by the Rust safety policy.

CUDA, HIP, and Metal launchers must not:

- implement feature planning
- implement scheduler policy
- mutate Rust-owned config semantics
- introduce fallback behavior
- expose backend-specific types through Rust-facing API headers

Backend graph work may optimize backend-side execution, data movement, replay, and command submission. It must not replace Rust-owned orchestration, scheduling, feature planning, Python API semantics, or top-level user protocol handling.

Device kernels must not:

- call host functions
- own memory allocation policy
- encode orchestration decisions
- depend on Python or Rust data structures directly

Review proposed changes to this division at the affected boundary, including
how calls, ownership and fallback are validated on the existing and proposed
paths. Changing locations alone does not establish equivalent behavior.

## Rust Safety

Rust code is safe by default.

Planning, scheduling, reporting, Python bindings and backend orchestration
remain on the safe side of the current boundary. Raw pointers, unsafe traits,
unchecked indexing and FFI require a narrow, independently reviewable
boundary with explicit lifetime and ownership guarantees.

Allowed `unsafe` exceptions:

- CPU SIMD kernels where target-feature lowering requires it
- LLVM/compiler intrinsics
- unavoidable ABI/FFI boundary calls
- tightly scoped backend interconnect shims

Every `unsafe` block must:

- be isolated behind a safe Rust API
- document the safety invariant
- have focused tests
- avoid fallback behavior
- avoid implicit ownership transfer

Review an alternative boundary through the governance change process. Its
proof must cover lifetime, alignment, aliasing, concurrency and error paths as
applicable, including both halves of a foreign call. Kernel tuning does not
authorize unchecked orchestration or ownership transfers.

## ABI Contract

The current native GPU boundary is a C ABI. Python sees supported product
behavior, and backend implementation structs remain private. The
[ABI specification](abi-evolution.md) defines the frozen 1.0 layout and
arithmetic, the complete generic 1.1 operation table, version/size negotiation,
typed buffers, and compatibility fixtures. Route selection requires a complete
validated route record. Support masks summarize the records and so cannot by
themselves establish a supported dtype combination.

The ABI specification also defines the [revision and migration
requirements](abi-evolution.md#proposing-an-abi-revision), including evidence
for affected native and Python consumers and fail-closed version negotiation.

Legacy ABI 1.0 CUDA payloads may expose the optional
`gafime_gpu_permutation_pvalues` ABI to compute permutation-test p-values for
already-surfaced compact result rows in a target-independent family. A current
legacy payload that uses this path under an active `vram_budget_mb` must also
expose the non-mutating `gafime_gpu_permutation_memory_peak` query. That query
accounts for the complete-family score buffers and the retained observed,
family-maximum, and exceedance buffers, including old-plus-new growth
transitions. Older ABI 1.0 payloads without the query remain loadable but must
use the budgeted host-orchestrated maxT path instead of bypassing admission.
Target-dependent adaptive families must repeat their exact device unary
screening and shortlist construction for every permutation. Rust may
orchestrate that bounded sequence through target replacement plus
`gafime_gpu_execute`, provided every family maximum is obtained with device
`top_k=1` ranking in both directions for signed metrics, only bounded rows cross
the ABI, and the original target is restored or the artifact fails closed.
`gafime_gpu_execute` still returns scores only; Rust owns exceedance counts and
p-value calculation and must never infer a null maximum from a
report-compacted subset.

### Local CUDA RT experiment

Local experimental CUDA may expose the optional `gafime_gpu_decision_path_membership` ABI for RT-core/GBDT acceleration. Rust remains the owner of decision-path discovery, feature planning, scheduling, and backend selection. The CUDA payload receives compact validated `GafimeDecisionPathTerm` descriptors and materializes hard-AND membership over the resident feature-major matrix with exact `<=`, `>`, and NaN-undetermined semantics. OptiX RT traversal is allowed only for finite <=3D box batches where exact semantics are preserved. Every 1D, 3D, unbounded, empty, narrow, or otherwise ineligible shape uses a conservative ordered-float-bucket custom AABB for traversal culling and rechecks the original fp32 values and open/closed predicates in the intersection program. A grouped 2D score plan may use fixed-function instanced triangles only when every box is finite and bounded and each axis span is at least `2^-12 * max(1, abs(lo), abs(hi))`; triangle bounds expand by eight binary32 ULPs and any-hit rechecks the same original predicates before accepting a hit. Geometry selection is internal, signature-keyed, and must not be controlled by an environment selector. Three-dimensional paths retain their third coordinate in the exact guard even though the custom acceleration lattice uses two coordinates. The payload must query `OPTIX_DEVICE_PROPERTY_RTCORE_VERSION` and fail closed when it reports no RT-core support; architecture names are not capability proofs. Duplicate intersection callbacks must not duplicate membership or direct statistics. Otherwise CUDA must use its exact SM comparator or return unsupported when RT is explicitly required. The symbol is CUDA-only during the spike; ROCm, Metal, and older CUDA payloads must report unsupported by omitting the symbol, not by falling back to another backend.

CUDA may expose the optional `gafime_gpu_decision_path_score` ABI for compact RT-core/GBDT scoring. It accepts the same Rust-owned path descriptors plus metric ids and returns compact `GafimeResultTable` rows. During the spike this score ABI supports only Pearson and R2 for finite-feature decision paths; unsupported metrics must return unsupported, not fabricated zeros. CUDA may split a mixed-axis score batch into internal <=3D RT groups and direct modes must preserve exact feature-pair groups before widening compatible lower-dimensional work, but it must preserve original path order and must not move discovery, scheduling, or fallback policy out of Rust. CUDA may use an internal duplicate-safe device bitset or direct duplicate-safe traversal statistics, but it must not copy full path-major membership to host on the scoring path. Direct traversal statistics are opt-in through `GAFIME_CUDA_DECISION_PATH_RT_SCORE=direct`; target-wide statistics and centered per-path sums use double precision, but floating atomic order remains tolerance-checked at the approved `1e-4` spike threshold and must not become the default without maintainer approval. First-hit direct traversal statistics are opt-in through `GAFIME_CUDA_DECISION_PATH_RT_SCORE=firsthit` and are allowed only when CUDA proves every RT group is finite, bounded, 2D, and non-overlapping. The non-overlap proof plus `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT` must make each ray contribute at most once, so neither the single-group planned path nor the multi-group instanced path may allocate or clear the path-row duplicate bitset; ordinary direct mode must retain its duplicate guard. Both paths must consume one shared compile-time-testable duplicate-guard policy. Otherwise CUDA must return unsupported instead of falling back or changing semantics.

The public compact score route is limited to the complete, untruncated unary base-plus-path family with Pearson and/or R2, finite RT-representable inputs, and no graph or significance request. Rust executes base unary rows through the normal CUDA plan, appends compact path rows in global candidate order, and retains fallback ownership. Every other public shape uses the established membership-expansion plus continuous-scoring path. An explicit require-RT policy must fail closed rather than select that fallback.

Rust exposes decision-path execution policy as `DecisionPathRtPolicy`. `AllowSmFallback` sends no RT-required flag and permits the CUDA payload to use its exact SM implementation when OptiX cannot execute the validated batch. `RequireRt` sends `GAFIME_DECISION_PATH_FLAG_REQUIRE_RT`; Rust must reject a missing decision-path symbol or a device that does not advertise `GAFIME_GPU_DEVICE_FLAG_OPTIX_RT` as unsupported before treating any fallback as successful. CUDA must also return unsupported rather than execute the SM path when the required flag reaches the payload.

OptiX program, custom-AABB GAS, and workspace state is owned per CUDA device. A device execution lock covers the complete RT membership or score operation, so same-device calls cannot race mutable OptiX state; different device ids never share a program, context, stream, GAS, or workspace. Every execution and teardown must establish the requested device with `cudaSetDevice` and restore the calling thread's previous device. SM decision-path row grids must use the queried `maxGridDimY` and tile with a 64-bit row offset instead of assuming the legacy 65,535-block `grid.y` limit.

CUDA payloads that own this RT cache expose the optional lifecycle symbol `gafime_gpu_decision_path_release_device_state(device_id)`. `gafime-gpu-sys` shares one cleanup owner per loaded payload and device and invokes the symbol only after the final owning matrix has been freed. This teardown synchronizes against in-flight RT execution and releases both custom-AABB geometry programs and their high-water device allocations. Direct C ABI owners must call the lifecycle symbol after freeing their final matrix for a device. Older payloads may omit the symbol and remain loadable; they simply do not provide explicit RT-cache teardown. The empty host registry container may remain process-lifetime to avoid calling OptiX after vendor-library shutdown; successful last-owner cleanup must erase its device state, and its remaining host bucket footprint is bounded by valid CUDA device ids.

An older CUDA payload that omits the lifecycle symbol may also predate native
same-device RT serialization. The current Rust host must serialize its
decision-path calls per payload and device so separate backend objects cannot
race that legacy mutable state. Current payloads with the lifecycle symbol keep
their native locking path and must not pay this compatibility mutex.

### Runtime interoperability and execution

Arrow C Data / Arrow C Stream provides tabular integration.
Polars is the external tabular layer for ingest and manipulation. GAFIME owns
compute memory after [checked ingest](ingest-validation.md) and exports compact
result tables over Arrow. The v1.1 package requires Python 3.11 or newer and
`polars>=2.2,<3` on every platform. The [wheel matrix](releases/release-artifact-matrix.md)
lists the supported CPython minors. A minimum version alone does not qualify
a newer interpreter for distribution.
[Issue #87](https://github.com/onlyxItachi/GAFIME/issues/87) tracks subsequent
ingestion work. Completed native reports also support a detached
[host metric snapshot](eager-resident-compiled-execution.md#host-metric-snapshots)
through the Python buffer protocol. A snapshot copies the active metric region
once and leaves the immutable native report independently owned. Further
interoperability paths require their own ownership and compatibility review.

Prepared continuous plans may set `GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL` only
while Rust owns the descriptor buffers and guarantees that their contents stay
immutable until the resident matrix is uploaded or its target is updated. A
backend may reuse its uploaded descriptor copies only inside that content epoch.
CUDA, ROCm, and Metal must invalidate the descriptor cache on both matrix upload
and target update; calls without the flag must upload descriptors for every
execution. `GAFIME_GPU_DEVICE_FLAG_IMMUTABLE_PROTOCOL` is a legacy ABI 1.0
capability and is not sufficient to negotiate content identity. Current
payloads must also advertise
`GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION`, key retained descriptors by
the nonzero generation in launch-protocol `reserved[0]`, and treat generation
zero as upload-every-call. Rust must strip the launch hint and zero the
generation for a same-ABI payload that lacks the generation capability, even if
that payload advertises the legacy immutable bit. These hints must not change
the ABI layout or any mathematical result.

`GafimeGpuDeviceInfo.flags` is the stable device-capability bitset for platform-aware backend behavior. It may report unified memory, integrated/discrete placement, managed-memory support, high-bandwidth memory, AMD RDNA/CDNA family, Apple-family Metal devices, and whether the loaded CUDA payload contains the OptiX RT implementation. `reserved[0]` stores the portable architecture class, and `reserved[1..7]` store backend-local read-only capacity hints such as SM/gfx detail, shared/threadgroup memory, register budget, bus/cache details, and max threads. Backend launchers may use these runtime facts to choose cache, graph, memory, or storage-mode behavior inside their backend boundary. Rust may inspect them through the ABI but must not call vendor runtime APIs directly or infer undocumented backend types.

ROCm managed storage requires both integrated placement and an advertised
managed/concurrent-managed capability. A failed managed allocation must return
an error; it must not fall back to a device-only pointer while retaining a
host-accessible copy mode.

The current Rust [automatic resolver](backend-selection.md) ranks usable GPU
device payloads above CPU, then CPU vector ISA above scalar CPU
(`AVX512 > AVX2 > SSE4.2/NEON > scalar`). Usability requires a loadable C ABI
payload, a successful `gafime_gpu_device_info` query for the requested device,
and support for the requested profile and dtype route. Auto selection excludes
Metal for `mixed` and `fp64` on the current capability matrix. Explicit
`cuda`, `rocm`/`hip`, and `metal` requests must fail closed when unsupported.
A proposed ordering change must account for observable backend selection,
default behavior and the actual capabilities reported to callers.

`GafimeEngine.analyze()` may keep a bounded v1 resident-analyze cache for continuous workloads when `ComputeBudget.keep_in_vram` is true. The cache key must be content-derived from the validated feature matrix in its selected storage dtype, the precision profile, feature names, backend/config payload, and native boundary identity; it must not depend only on Python object identity. A target-only change may reuse the resident feature matrix through the matching typed native `update_target` boundary. A feature-content or precision-profile change must compile/upload a new resident matrix. `GAFIME_V1_ANALYZE_CACHE_SIZE=0` and `keep_in_vram=False` must disable this public analyze cache. Cache eviction must close native artifacts and must not introduce backend fallback or numerical changes.

Metal uses the same additive `gafime_gpu_*` C ABI as CUDA and ROCm. The Metal shader implements a genuine lane-wide `fp32` route for continuous Pearson/R2, fixed-bin mutual information, and Spearman scoring; numerical parity against the fp32 reference is gated by Apple-hardware validation. Metal Shading Language has no native shader fp64, so explicit Metal `mixed` and `fp64` requests fail before coercion, payload discovery, allocation, or execution. Automatic selection may exclude Metal and choose Core, but an explicit Metal request must never silently run CPU double arithmetic or software-emulated fp64. Metal mutual information clamps bins to <= 48 so the joint histogram fits threadgroup memory. Graph capture/replay and backend-native permutation replay remain unsupported on Metal; Rust-orchestrated target replacement plus exact Metal screening/ranking is the approved bounded maxT path. Unsupported profiles, metrics, graph replay, missing Metal payloads, and unavailable Apple runtime support must return explicit errors through the boundary and must never silently route to CPU, Python, CUDA, or ROCm.

Metal host-side interaction centering must preserve the selected `fp32` lane,
including fp32 column-mean accumulation and non-finite propagation. The
offline Metal shader compiler must use `-fno-fast-math`; Apple enables unsafe
fast math by default, which can move exact fp32 histogram-boundary values into
the wrong integer bin and can relax non-finite semantics. The integer histogram
is built in parallel, while MI probability, correction, logarithm,
normalization, and final-score accumulation use deterministic row-major bin
order in fp32. The macOS gate must execute CPU-oracle parity for all four
continuous metrics on
high-dynamic and NaN/Inf inputs plus multi-block ascending/descending top-k.
`GAFIME_METAL_PARITY_TOLERANCE=0.00005` is the approved absolute fp32 release
tolerance for the direct ABI 1.0 compatibility and short ABI 1.1 genuine-fp32
gates. Apple-hardware run `30207767348` observed a worst-case
absolute delta of `4.045665264e-6` on the legacy surface. For ABI 1.1 fp32
inputs of up to 256 rows, Metal must compute the paired finite correlation
means in Core row order before retaining its parallel fp32 covariance pass;
this must not affect ABI 1.0 or serialize larger workloads. The broader
end-to-end fp32 cross-backend gate retains its separate `2e-4` absolute and
`2e-5` relative bounds for backend reduction-order differences. Increasing
either gate requires new Apple-hardware evidence and explicit maintainer
approval.

The [ABI concurrency rules](abi-evolution.md#concurrency-and-capture-interoperability)
and [execution coordination specification](gpu-execution-coordination.md)
describe the current CUDA/HIP payload-wide gate, caller lifetimes, and
capture/eager conflicts that a change to the coordination mechanism must cover.

## Numerical Policy

GAFIME targets bit parity with the approved reference implementation for every backend.

Integer, categorical, indexing, histogram, and all deterministic outputs require exact bit parity. Floating-point outputs are also expected to achieve bit parity whenever mathematically and architecturally possible.

If strict bit parity cannot be achieved because of unavoidable hardware or compiler differences, such as fused operations, ISA-specific instruction selection, or backend-defined floating-point behavior, the implementation must:

- explicitly document the reason
- justify why bit parity is impossible
- define the approved numerical tolerance
- prove equivalence through validation tests

Performance improvements are never accepted as a justification for undocumented numerical differences.

The algorithm, compiler, and cache choices described here support the current
routes. A replacement must preserve the declared results, error behavior and
resource guarantees, or qualify an explicitly versioned numerical change under
the [governance change process](governance.md).

Correlation finalization must distinguish a mathematically constant input from
failed arithmetic. An exact zero variance produces correlation and R2 values of
zero. A non-finite variance, covariance, denominator, or normalized correlation
produces NaN, and R2 must preserve that NaN. CUDA, ROCm, and Metal ranking must
exclude a non-finite primary score; no clamp or min/max operation may convert an
arithmetic failure into a plausible endpoint such as Pearson `-1` or R2 `1`.

Continuous GPU covariance has two explicit numerical paths. During matrix
upload, CUDA, ROCm, and Metal record conservative base-two magnitude bounds for
each feature and the target. Immutable protocol preparation combines those
bounds with arity and sample count once per descriptor chunk. Chunks whose
selected-profile reduction sums, variances, or correlation denominator can
exceed the conservative guarded exponent range use a three-pass scale-normalized
covariance kernel; ordinary chunks keep
the established two-pass or cached-statistics kernel. Pearson and R2 are
invariant to the positive normalization, so path selection changes numerical
conditioning rather than the metric definition. Target replacement invalidates
the cached selection. The robust path cannot recover an interaction product
that itself overflows before normalization; finite interaction materialization
remains part of the input-domain contract.

Core and current GPU payloads expose post-selection interaction-materialization
diagnostics without changing that numerical contract. For each surfaced
candidate, the runtime must distinguish a non-finite source or stored mean from
a finite-input centered subtraction or sequential product in the selected
pointwise dtype that becomes non-finite. The count and ratio are observational
only: candidate identity,
scores, ranking, significance inputs, graph state, and cache identity must not
change. The ordinary finite path must use metadata gathered during existing
matrix conversion plus a conservative prefix proof; only unproven surfaced
combinations may receive an exact row scan. The canonical ABI 1.1
`gafime_gpu_interaction_diagnostics_v2` operation is mandatory for a payload
advertising `gafime_gpu_numeric_routes_v2`. The unsuffixed
`gafime_gpu_interaction_diagnostics` symbol is an optional ABI 1.0 capability,
so older ABI 1.0 payloads remain loadable and report diagnostics unavailable.
One aggregate report warning is
emitted only when a surfaced overflow count is non-zero. Widened or log-domain
interaction evaluation is a separate future numerical mode, never an implicit
diagnostic side effect. The full schema and semantics are in
`docs/precision-contract.md`.

CPU fixed-bin mutual information is the CPU parity path for the GPU-compatible MI approximation. Its SIMD implementation must preserve exact fixed-bin histogram counts against the scalar/index reference, keep the same finite-sample correction and normalization, and stay gated by release-measure architecture checks plus focused Rust tests.

The [precision contract](precision-contract.md) defines the public
`EngineConfig.precision` selector, the four numeric domains, and the affected
execution, result, and cache semantics. The [ABI specification](abi-evolution.md)
defines route enumeration and typed operations. Current CUDA and ROCm
payloads select a specialized route table once during resident planning.

The removed `enable_discrete_functions` option is rejected even when false.
The canonical constructors retain the first ten `EngineConfig` and first six
`ComputeBudget` positional fields. All later fields remain keyword-only.
Historical positional layout reinterpretation is unsupported.

`EngineConfig.mi_bins` is an adaptive maximum, not a fixed histogram request.
Continuous MI planning selects the largest template in
`2,4,8,12,16,24,32,48,64,96` for which `8 * bins^2 <= n_samples`; Metal
applies the same rule with a 48-bin ceiling, and 2 is the minimum fallback when
no template satisfies the density rule. CUDA, ROCm, and the CPU fixed-bin
parity path must consume the same selected shape. Unsupported maxima resolve
downward to the nearest template and must never silently expand to 96. The
`12/24/48` intermediate shapes retain the v0.4.1 per-joint-cell sample guard
while reducing quantization jumps; their ranking-stability benefit is enforced
by the public-API release-measure contract. Permutation and bootstrap
significance passes must use the same selected shape and estimator as the
observed MI score. Materialized, target-independent CUDA families may use the
native compact permutation route. ABI 1.1 requires its full operation table
even when a given analysis does not use that route (see
[ABI evolution](abi-evolution.md)). Adaptive and generated CUDA families,
ROCm and Metal use Rust-orchestrated target replacement and exact same-backend
device ranking. This path must repeat all target-dependent screening for each
permutation, reduce the complete family with bounded device `top_k=1` queries,
and restore the observed target or fail the compiled artifact closed.
Each extremum consumes only its selected metric. A projection must never
reuse the full plan's immutable descriptor generation. For materialized
multi-metric CUDA and ROCm plans, the two ranking directions for Pearson
share one [projection generation](native-boundary-snapshots.md#chunk-derived-state-on-cuda-rocm-and-metal)
and the two for Spearman share a separate one. Each direction still performs
its own device ranking and checks the current launch peak when budgeted.
Streamed batches always submit fresh descriptors.
Materialized Metal can retain the full immutable query when transient
descriptor overlap cannot be admitted. Both routes enforce the original
budget, including the actual launch peak. The host must probe
`supports_device_ranking` before selecting this route, and a successful
zero-row ranking result contributes negative infinity rather than becoming a
device error. CPU bootstrap
stability for a GPU observation uses fixed equal-width MI and preserves the
observed backend's template ceiling.

## Feature Generation Verification

Validate changed public feature generation, expansion, planning and scoring
through the affected top-level Python routes. Include other families when the
change affects shared planning, numerical, or backend infrastructure used by
them. Map the affected scope to the existing release-measure coverage:

- continuous base features and interaction candidates against a NumPy reference
- `gafime.compile(...).analyze()` against eager `GafimeEngine.analyze(...)`
- all time-series generated columns (lag, delta, velocity, acceleration, rolling mean, rolling std, rolling sum) against a NumPy reference
- decision-path generated membership features against an independent scikit-learn tree reference
- `gafime.dataload(...)` Arrow/native ingest against direct top-level API analysis

Evidence for installed-product behavior must exercise the installed package
outside the checkout import path. Backend-local tests cover their specific
interfaces, and installed public checks cover the user-visible path. The
[release measurement suite](../tests/release_measure/README.md) retains the
release qualification matrix, including unaffected families at release time.
Required merge checks still apply to their configured PRs.

## Release Version Policy

The [version identity policy](releases/release-operations.md#version-identity)
binds the Cargo SemVer and Python PEP 440 identities to source, tag, and
frozen artifact metadata using the
[version validator](../.github/scripts/release_version.py).

## PR, Main, And Release Gates

The [contribution process](../CONTRIBUTING.md) governs PR admission and
current-head review. The [release branch policy](releases/release-branches.md)
and [release operations](releases/release-operations.md) govern protected
candidate refs, qualification, exact-source admission and immutable
publication. [Governance](governance.md) defines technical evidence for changes
to currently supported behavior and mechanisms.

## Regression Policy

Production Core currently runs independent candidate work across cores and
chooses the strongest available semantics-preserving SIMD/native path within
each candidate. Changes to the established execution topology must account for
product throughput and guard against silently serializing qualified workloads.
Single-core microbenchmarks characterize a leaf implementation. Core product
throughput requires evidence from the production executor.

[Governance](governance.md) ties the evidence and regression checks to the
affected paths, guarantees and claims. Tests may evolve with approved
mechanisms while preserving the behavior or failure mode that justified the
coverage.

## Performance Evidence And Boundary Costs

Match evidence to the claim and affected execution boundary under the
[governance evidence rules](governance.md). The
[measurement suite](../tests/release_measure/README.md#public-workflow-and-boundary-evidence)
defines the workload matrix and how to capture public workflows, latency, peak
RSS, allocations and copies. Preserve exact input, environment and artifact
identities, independent correctness/error parity, and measurement scope.

Separate kernel, resident, component and installed public end-to-end timing.
File workflows include reading and parsing. Capture default and realistic
configurations, and report cold/cache-miss and repeat/cache-hit phases
separately where affected. Use fresh processes for peak memory, declare the RSS
baseline and distinguish measured copies from source-derived byte counts. The
[ingest contract](ingest-validation.md) distinguishes Arrow import from owned
resident storage. The regression checks for whole-dataset Python row/scalar
materialization remain applicable to the optimized ingest paths they guard.

Label inseparable phases `combined` and inaccessible stages `not_observable`.
Use observed phase boundaries and preserve raw samples for matched comparisons.
The [RC3 ingestion record](rc3-ingestion-hardening.md) explains the origin and
recorded scope of these checks.

## Migration Rules

Use the [governance change process](governance.md) for proposals that revise
implementation boundaries or supported behavior. In a staged transition,
retain a qualified production route until its replacement meets the accepted
capability, correctness, safety and evidence criteria. Keep intermediate
boundaries testable. Remove a superseded path only after accounting for its
consumers, artifacts and regression coverage. Preserve historical evidence and
published versions throughout the transition.
