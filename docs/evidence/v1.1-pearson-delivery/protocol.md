# CUDA Pearson transport ablation

This is an optional standalone mode of the [grouped experiment](pearson_groups.md)
at 49b7b688a50254902ef63f3ed00e234a224fda93. It makes no changes to the
engine, ABI or regular build. The question is how delivery of the same
160 bytes affects one warm, synchronous request on each arithmetic arm.
The fixture has 1,024 rows, two support classes, seed 201, a resident
packed feature panel and 20 packed null targets. Timing repeats two
fixed requests, reporting only X0's threshold against the entire 8- or
32-column family. Repetition measures a fresh evaluation of the same bank.
A real caller could cache the answer or the per-draw maxima.

## Controls and ownership

Each route uses the same uninstrumented GP30A kernel for its arm, block
shape and one-writer-per-slot layout. All submissions and fences use the
default stream. The private nonblocking stream only records graphs.

| Route | Delivery before the same host reduction |
| --- | --- |
| pageable | Original blocking D2H to a stack result |
| pinned | Blocking D2H to a reusable page-locked result |
| async | Async D2H to that same pinned result, then stream synchronization |
| graph | Replay a captured kernel and async pinned copy, then the same fence |
| mapped | Write directly to mapped host memory through its device alias, then the same fence |

Mapping is requested before device selection in this standalone process.
A device without host mapping runs four routes and reports that fact.
Failure to allocate, obtain an alias, capture, launch, copy or synchronize
fails the worker. No CPU polling, concurrent access or mapped atomics.
Mapped output still involves device writes to host memory. Blocking and
asynchronous calls can differ in staging, submission and wait behavior.

There are 39 fixed graph executables, one for each case and arm. Each
binds its inputs, plan by value, device destination and pinned destination.
The worker owns the pinned result and, if supported, one additional mapped
result. The device alias borrows the mapped storage. The worker drains
before destroying graphs, the capture stream and host allocations. The
driver's device buffers outlive that cleanup. Each request reuses these
buffers only after the preceding completion. Capture, instantiation, first
execution and allocation are outside timing.

## Reproduction and checks

Use Python 3.11+, the unchanged GP30A helpers, a fresh private build directory
and a CUDA toolchain supporting the three-argument graph instantiation call.
Use the same host compiler and SM target across arms. Set `build` and `CXX`
before starting. From the repository root with these source files present,
run the following under the experiment's resource guard.

```sh
set -eu
p=tests/gpu/experiments
python3 -IB "$p/test_pearson_groups.py" -v
python3 -IB "$p/check_pearson_transport.py" --self-test
python3 -IB "$p/pearson_groups.py" --header > "$build/pearson_groups_fixture.cuh"
sha256sum "$build/pearson_groups_fixture.cuh"
nvcc --threads 1 -ccbin "$CXX" -std=c++17 -O3 -arch=sm_89 \
  --prec-div=true --prec-sqrt=true --ftz=false \
  -Xcompiler=-fno-fast-math,-ffp-contract=off -Xptxas=-v -I "$build" \
  "$p/cuda_pearson_groups.cu" -o "$build/groups"
for mode in verify bench; do
  "$build/groups" "$mode" > "$build/$mode.jsonl"
  python3 -IB "$p/pearson_groups.py" --check "$mode" "$build/$mode.jsonl"
done
"$build/groups" transport > "$build/check.jsonl"
python3 -IB "$p/check_pearson_transport.py" --mapped yes "$build/check.jsonl"
```

The LF header SHA-256 must be
`ce53775d032c3415af8f8f05c16c41729c2273db11756cd030d1e9b02e1d59a5`.
Select `--mapped no` only for a device known to lack the capability.
Keep stderr, exit status, raw stdout and source, compiler, device and
executable identities. Run separate memcheck and synccheck controls
on transport with a nonzero sanitizer error exit code. Check those
receipts as well. Exclude all preflights and instrumented runs from timing.

The first 39 rows verify the original audited and plain launches, including
signed words, support maxima, both rounded-product failure directions
and inactive tails. Draw 16 gives X5 one binary64 step below X0 despite
an ideal tie. The native X0 counts must be 0 and 6, versus ideal 1 and 7.
A capability header precedes 13 × 3 × routes additional checks at round
−1. Each measurement repeats the same checks of active slots and canaries,
host combination, cut values and both group masks. The checker regenerates
the fixture and verifies exact record order, masks, hit counts, corrected
p-value words and clock ranges. A complete worker has 1,135 rows with
mapping or 772 without. Offline replay cannot attest to execution.

## Proposed protocol

Use 12 fresh guarded workers in two sets of six. Record desktop GPU activity
and competing workloads before and after each. Keep failures and partial
outputs separately. Verify each worker as above. No outlier filtering or
pooling different capability sets. For each width in order 8 then 32, rotate
the alternating order of the arithmetic-by-route cells and its reverse.
Each cell occurs twice per position, yielding 30 observations with mapping
or 24 without. Buffer timed rows until both widths finish.

The primary host clock `request_ns` covers the original preparation and
intermediate clock, a single dispatch through delivery and completion,
the same 40-word validation and mask reduction, population count and
binary64 add-one correction. `plan_ns` is nested. Even graph recomputes
the plan for the comparison after timing. Its captured arguments remain
fixed. Report the paired remainder as a secondary dispatch-through-answer
interval. Poisoning device outputs, trace and host destination, pre-request
synchronization, expected-answer and plan comparisons, and printing are
outside the clock. No CUDA event trains occur in this mode.

Take a median within each worker, width, arm and route. Report per-worker
paired differences and ratios, their median, range and strict win counts.
Primary contrasts on Cut are pageable versus pinned, pinned versus async,
and async versus each of graph and mapped if present. Retain those contrasts
for Group and Cell, plus Group versus Cut and Cell versus Cut under each
route. Preserve reversals and tails. These clocks cannot isolate physical
transfer time, standalone kernel time or a changing-threshold graph. They
exclude packing, validation of eligibility, initial upload, permutation
generation, graph construction and installed request overhead.
