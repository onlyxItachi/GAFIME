# Native boundary snapshots and developer smoke selection

This design and implementation note describes bounded native-boundary
hardening. It does not change public ABI layouts, numeric profiles, candidate
planning, Python APIs, package topology, or the GIL contract. The source of
truth for ABI compatibility remains [ABI evolution](abi-evolution.md).

## Metal result finalization

Metal finalizes GPU-produced metrics into caller-owned host result spans.
The writer uses a private snapshot of the result pointers and strides and the
launch header, so writes cannot change the bounds used by later writes.
If an actual output-write span intersects the chunk or combination descriptors
that finalization will read, those descriptors are copied before scattering.
The ordinary disjoint Rust-owned path needs no additional descriptor copy.
Only the result flags reset and completed row count are committed back; the
result header is not wholesale copied over caller storage.

This does not promise meaningful simultaneous values for output arrays that
overlap each other, nor make inaccessible pointers valid. Callers still own
the synchronous buffer lifetimes. No new blanket non-overlap requirement is
imposed on the frozen C ABI. Arrow release callbacks and resident ownership are
unchanged. Host-only writer tests do not establish execution on Apple hardware.

## Chunk-derived state on CUDA, ROCm and Metal

The nonzero immutable descriptor generation identifies reusable combo/metric
device storage. The current validated chunk partition determines how to
interpret those arrays. Changing combo or metric contents at one generation
within a content epoch violates the caller contract. Matrix upload and target
update end that epoch and invalidate descriptors and derived state.

CUDA and ROCm compare each chunk's arity, descriptor offset and candidate
count before reusing host covariance modes. A changed chunk count or split
refreshes those modes without re-uploading the same device arrays. Graph
matching and capture see the refreshed modes and current chunk shapes.

Metal stores both shader addressing and covariance conditioning in a private
shared chunk buffer. On a storage hit it checks the same partition fields,
the global output row offset and the effective MI bins after applying the
48-bin limit. Execution refreshes changed entries before encoding. Previous
calls wait for command completion and the shaders only read this buffer.
Therefore a same-size refresh needs no additional device storage. Memory
preflight stays read-only. Changed descriptor sizes follow the ordinary
replacement and peak accounting path. Metal has no graph replay route.

## Resident upload and target replacement

The shared host magnitude scan records finiteness separately from the
largest finite absolute value. The exponent of the latter equals the maximum
of the finite nonzero exponents. An empty finite nonzero set retains the
zero sentinel. CUDA and HIP pack independent columns in groups of eight
without changing row order within a sum. Mixed CUDA stores the mean in
FP32, mixed HIP retains FP64, and HIP ABI 1.0 multiplies by the rounded
double reciprocal. Metal keeps its own layout and shares the magnitude rule.

HIP ABI 1.1 computes paired covariance from the resident data. Only the
legacy finite unary scorer needs separate target and feature moments.
Replacement refreshes that target without discarding unchanged feature
moments. A full upload invalidates both. On integrated HIP devices with
managed storage, the host can write the owned features and means directly.
Other HIP devices keep staged transfers. Neither route borrows caller data
after return. Writes invalidate the previous content before changing
resident values. A failed transfer leaves execution unavailable until a
successful full upload completes. See the [measured upload and score
cycles](evidence/v1.1-ordered-upload/README.md).

## Opt-in developer GPU gate

`v1_architecture_gate.py --include-gpu` requires explicit smoke executables
built from the trusted selected source. It accepts regular executable files
owned by the invoking user or root, with no group/other write permission, and
checks canonical parent ownership and permissions. A private directory below
root-owned sticky `/tmp` is allowed; an executable or traversed symlink
directly in a shared writable directory is not. Traversed symlinks, their
containing directories, and canonical targets are checked before execution.

The boundary is replacement by another local UID. The developer/root, compiler,
source selection and explicitly selected payloads remain trusted. Filesystem
ownership alone is not source provenance. The POSIX-only selection check fails
closed elsewhere; ordinary non-GPU and `--skip-cargo` behavior is unchanged.
All three CUDA, local RT-CUDA and ROCm smoke routes retain their original order
and required execution checks. This does not put RT into normal distributions.

## Focused evidence and remaining release work

- `tests/gpu/metal_result_metadata_test.mm` exercises the actual host writer,
  valid disjoint/padded/ranked results and alias controls, without device calls.
- `tests/gpu/cuda_descriptor_state_test.cu` is compiled by NVCC and exercises
  actual host cache/graph helpers without allocating or executing on a GPU.
  The Linux CUDA CTest build registers it; this is not Windows CUDA evidence.
- [Device partition tests](../tests/gpu/device_descriptor_partition.cpp)
  exercise repartitioning and target replacement on device 0 through both
  ABI generations. The CUDA and ROCm tests change chunk boundaries between
  graph launches. Different MI bin counts expose stale partitions
  even when Pearson scores agree. The graph flag confirms execution but
  cannot distinguish capture from reuse. Metal checks changes in the MI
  hint at fixed descriptor lengths, including the effective bin limit.
  The CTest targets are `gafime_cuda_covariance_partition`,
  `gafime_rocm_covariance_partition` and `gafime_metal_descriptor_partition`.
  CUDA reports a skip (exit 77) for a missing device or insufficient driver.
- [Installed score tests](../tests/python/test_short_covariance.py) check
  the [short covariance grids](gpu-continuous-target-stats-cache.md#generic-covariance-launches)
  through the public API. At 256 rows the wider CUDA cases leave one active
  lane in the last block at each of 8, 16 and 32 threads. Omitting its
  candidate changes the expected inclusive maxT counts and p-values. Set
  `GAFIME_REQUIRE_SHORT_COVARIANCE=1` and select the intended backend with
  `-k cuda` or `-k rocm` to require execution on that backend.
- `tests/python/test_gpu_gate_smoke_paths.py` checks every developer smoke
  selector without running any smoke, Cargo or GPU work. Ownership cases are
  emulated; they are not a cross-UID deployment test.

Host sanitizers and these focused checks supplement, not replace, the configured
CI, installed-payload numerical/ABI/lifecycle checks and exact-source security
qualification. Historical sealed scans remain tied to their original SHA;
these local source changes are not already qualified by those scans.
