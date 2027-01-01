# Bounded CUDA Pearson packets

This kit changes two CUDA translation units in a disposable export of
`3fa430e4574f223c90c76cd2130e3f2a8de59937`. The control is an untouched
export. Use a fresh private directory per K and ordinary non-RT CUDA build
settings, with no other experiments enabled. There is no installation step
or new public symbol. Compare the actual exported symbols and pin the loaded
library in each driver process.

```bash
python3 -IBS "${KIT:?}/overlay/apply.py" "$export_root" 2
# Add --fused on a different fresh export to combine the two reductions.
```

Set `KIT` to the absolute parent of this directory. The root contains
`src/cuda` and `src/common`. K may be 1, 2 or 4.
The generator checks the pinned CUDA inputs and direct local dependencies,
including CMake and the export map. It also checks the sibling
`../bank/pearson98.cu` before extracting its kernel body unchanged.
Only build after exit zero and retain the emitted output digests.
Each file replacement is atomic. Discard the export if interrupted.
The input pins cover the listed sources only. Record the export commit,
kit hashes, build flags, toolchain, driver and library identity separately.

## Scope

Use the ordinary numeric ABI 1.1 (`_v2`) and an implicit shuffle schedule.
Both forecast and execution restrict packets to a validated, nonempty
selection, mixed or FP64, T256, eager execution, finite resident features
and target, one continuous family of unscaled unary chunks and Pearson
alone. All other valid requests follow the original loop. Examples include
graphs, explicit offsets, legacy and FP32, nonfinite inputs, scaled chunks
and over-budget packets. Early rejections and empty reports retain the
native return paths.

The production validator establishes contiguous descriptor offsets from
zero. This lets one grid cover all W descriptors in original order, even
for multiple chunks. An ABI client uploads row-major X. Native upload
prepares the column-major data. Signed top-k observation, caller-selected
observed values and the full-family absolute null maximum are separate.
The packet kernel sees no selection list. Native reduction, inclusive
comparison, counts and correction still consume reports in caller order.

A packet contains up to K fresh shuffles of the original host target.
The draw seed uses its global zero-based index. Transfer only active
targets and launch W blocks with one grid row. K=1 controls for separate
device scratch and the packet synchronization policy. All K reuse the same
original moments and the same finalizer, including nonfinite arithmetic
when a zero axis bypasses scaling. In the split variant native max and
count kernels follow every active score row on the same stream. Synchronize before overwriting
staging or releasing scratch, including after submission errors.
Allocation failure precedes target mutation. The two scoped device buffers
use the existing transient buffer destructor, which attempts cudaFree
without surfacing its status. All arms retain the existing target restore
and statistics refresh.

## Capacity

For n samples and storage width s (4 mixed, 8 FP64), two additional
device allocations coexist for the call. Their total is
`K * (n*s + 8*W)` bytes, capped at 16 MiB. Even a single partial packet
reserves the full K. The planner checks multiplication and addition,
flattened grid size and the kernel's 32-bit score index. The same planner
feeds one transient observation after the ordinary growth sequence in
the workspace query. An earlier growth peak can dominate a cold query.
Compare the warmed implicit and explicit forecasts at identical selection
count and plan after all permanent buffers have reached capacity.

The existing pinned host target buffer grows to hold K targets and is
retained by the matrix. Its growth can temporarily overlap the previous
allocation and invalidates a captured copy graph. Pinned host bytes are
outside the device query. The prototype adds no retained device buffer.
The caller still owns budget enforcement. If the packet forecast exceeds
a user budget, caller admission can reject an otherwise affordable
ordinary request. The experimental build makes no budget negotiation.

## Evidence

Set `GAFIME_PACKET99_TRACE=1` for correctness runs only. Capture stderr
separately from the driver's result stream. The two CSV formats are

```text
packet99_query,K,profile,n,W,D,R,packet_device_bytes,forecast_bytes
packet99,K,profile,n,W,D,R,completed_packets,last_active,packet_device_bytes,loop_status
```

D is requested draws and R is selected observations. Mixed is profile 2
and FP64 is 3. A successful admitted loop must report
`completed_packets = 1 + (D-1)/K` using integer division,
`last_active = 1 + (D-1)%K`, the exact extra bytes and status zero.
Completed packets advance only after a successful device synchronization.
The ordinary loop records zero completed packets, zero last active and
zero extra bytes. A valid R=0 query reports zero extra bytes. Empty
execution or preflight errors never reach the loop record. Check the
driver's final ABI status too, since loop records precede restoration
and p-value output. These host records establish the selected submission
path and completed synchronization. They do not replace result checks,
device traces or measurements.

## Optional fusion

The packet planner, forecast and Pearson score kernel are unchanged.
For an admitted eager implicit packet with R reported positions and W unary
descriptors satisfying `1 <= R <= W <= 256`, one T256 block processes the
bank after scoring on the same default stream. W above 256 retains split
postprocessing. Other protocols retain the stock fallback.

Each active draw uses native double `metric_extremeness` on all W scores and
the original strict maximum tree. All threads reach every barrier. The last
barrier publishes all maxima to the R report owners. Thread t compares the
caller's observed value at position t using the same helper and inclusive
`>=`. Repeated candidate IDs still have distinct counters. A nonfinite
threshold maps to negative infinity, so even an all-invalid draw counts.
Guard inactive draws on both loads and comparisons to exclude tail padding.

One block owns all updates. Serialized packets and unique thread ownership
allow one ordinary increment by the packet hit count for each hit position.
The zeroed counters never exceed the requested uint32 draw count D. This
depends on exclusive matrix use and stream ordering. Scratch is 2048*K bytes
of static shared memory. Existing device allocations, including the native
maximum buffer, and pinned host capacity remain unchanged.

Launch errors flow through the usual status conversion. Each packet still
calls `finish_eager_batch` even after submission errors. Failed packets are
never retried. Target restore, statistics refresh and output gating remain
intact. The host applies the ordinary corrected p-value only after success.

### Checking the fused route

With `GAFIME_PACKET99_TRACE=1` the two existing CSV formats are unchanged.
Each execution record gains a separate following line on stderr.

```text
packet101,K,profile,n,W,D,R,fused_selected,completed_fused_packets,loop_status
```

For successful fusion expect 1 and `ceil(D/K)` in the two fusion fields.
Both are zero for the packet-only and ordinary loops, distinguishable by
packet device bytes. Completion advances after synchronization. Pre-loop
exits have no execution record. Also check final ABI status and output bits
because restoration and host output follow the trace.

Compare against the same K with separate kernels and against stock.
Additional controls before promotion should exercise W=255 and repeated
IDs with different observations. For P packets the draw loop issues 2P kernels instead of P+2D.
Disable tracing for any measurement and include shuffle, transfer, allocation,
synchronization and restoration in end-to-end comparisons. Launch counts alone
do not establish a speedup.
