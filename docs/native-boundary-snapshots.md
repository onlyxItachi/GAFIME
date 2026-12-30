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

For materialized multi-metric CUDA and ROCm plans, a signed maxT query
borrows the prepared combination words, chunks, shape hints and first
matching metric ID. Its private launch header selects that one ID, disables
graph capture and clears permutations. Each preparation has two lazy
generation slots, one for Pearson and one for Spearman. The full plan
keeps its own generation. Changing the ranking direction leaves the
combination and metric arrays unchanged, so the payload can reuse those
arrays while scoring and ranking again. A generation identifies content.
Only the payload knows whether the corresponding upload is still resident.

Memory preflight and execution receive the same descriptor view. The
full-width admission check still precedes projection. Single-metric plans
keep their original identity. Streamed batches, projected R² and MI queries
and transient Metal projections use generation zero. If the process runs
out of nonzero generations, subsequent requests for new identities also
use zero and clear the immutable flag. Older payloads without generation
support continue to receive uncached descriptors.

The [signed projection replay](evidence/v1.1-signed-projection-staging/README.md)
checks winner identity and requested copy counts. The
[combined replay](evidence/v1.1-signed-projection-staging/combined/README.md)
repeats the negative-winner case on the integrated host. Both include
offline checks. Neither measures transfer time or bus traffic.

CUDA and ROCm compare each chunk's arity, descriptor offset and candidate
count before reusing host covariance modes. A changed chunk count or split
refreshes those modes without re-uploading the same device arrays. Graph
matching and capture see the refreshed modes and current chunk shapes.

CUDA and HIP keep a private [capture key](../src/common/precision_graph.hpp)
for the ordered metric IDs, including repeated positions, the ABI adapter
and whether permutations are requested. Four IDs fit inline. A longer
validated list costs four host bytes per ID plus allocation overhead until
the capture is discarded. The chunk comparison checks the metric mask and
effective MI bin count alongside arity, family, covariance scaling and
descriptor range. Even if the device buffers keep their addresses, a
different launch layout requires a new capture. This comparison does
not extend the caller's descriptor epoch or permit changing an immutable
array in place.
See the [CUDA transition trace](evidence/v1.1-cuda-marker/README.md) for
an observed request where the old dispatch mismatch preserved both scores.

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

## Short grid failure recovery

A valid first submission does not guarantee that the next metric fits.
Check dimensions before narrowing, complete any eager work already submitted
and report the original error. Otherwise an immediate target or descriptor
update can race a reader. Graph construction has a different lifetime.
Discard a failed capture before instantiation and never publish a replay flag
or any result rows for it.

The opt-in [ROCm ABI probe](../tests/gpu/experiments/rocm_partial_grid.cpp)
uses 2²⁴ candidates and 128 samples. The packed FP32 covariance launch
fits. A 256-thread Spearman block for every candidate would require 2³²
work-items. Only run this test with the grid guard in place. It checks a
full covariance result before adding Spearman. The eager probe requires
a drained default stream, unchanged output and a successful replacement.

The graph probe checks the rejected capture, drains before reading the
poisoned outputs and verifies repeated launches after changing the target.
A query of the default stream cannot certify completion on a private
nonblocking stream. The [standalone stream control](../tests/gpu/experiments/rocm_graph_control.cpp)
distinguishes a discarded capture from deliberately pending writes.
On gfx1150 with HIP runtime 71726434, the default query reported
`hipErrorNotReady` once after a discarded capture in managed mode. The
private stream was ready and all 262,144 bytes retained their original
value. During a delayed private write the default query returned success
while both the private stream and its recorded event reported pending.
These observations establish why the graph probe treats that default
query as diagnostic. The exact timing of a query can vary across runs.
This test covers a host rejection during capture. It does not inject
failures into an already executing graph.

On the same Radeon 890M, the guarded payload at `983d6718` with the
`69e5de4b` probes returned device error −4 and zero rows on both
rejections. In eager mode the default stream was ready. Before the
drain fix, the guarded `d48ef637` control still had work pending.
For the graph test all 16,777,216 output rows remained untouched on
rejection. Each of two retries returned 33 rows with both correlations
equal to −1. After a second replacement both runs gave Pearson 0.125
and Spearman 0. All four retries set the graph flag. The flag makes no
distinction between capture and reuse.
