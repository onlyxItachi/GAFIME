# CUDA shuffled binary targets with reusable unary MI labels

This standalone SM89 source experiment examines a materialized, single-metric
CUDA permutation call in mixed precision. It measures the cost of regenerating
the full null family, including the host shuffle. It has no CMake registration,
installed route, cached production state or effect on significance policy.

## Exact comparison

The fixture owns one ABI 1.1 matrix and one immutable continuous unary chunk.
It requires finite float inputs, both classes of a binary target (signed zero
and +1), 96 bins, at most 262,147 rows, 48 features and 15 implicit draws.
Each draw permutes the target by the launcher's seed mixer and descending
Fisher–Yates swaps. At step n the value selected from the n-element prefix
is final at n−1. We can emit its bit or row address immediately and move the
last prefix item into the vacancy. Only the remaining prefix is read again.

For each unary column X, the binary32 placement and complete X marginal are
fixed for all bijective draws. Every target maps to bin 0 or 95. Counting the
minority side in each X bin gives the other count by exact subtraction from
that bin's marginal. Each count fits uint32, including the entire population.
Four warp-local packed pairs use at most 8,192 increments in either 16-bit
field per block. The compact reference sees the nominal 96 × 96 table
through an indexed view and uses a finalizer extracted byte-for-byte
from `src/cuda/precision_kernels.cu`. Two reduction strategies specialize
the arithmetic for exactly two occupied Y bins. Every arm uses global
counts, the binary64 correction and the same logarithm and normalization.

| Arm | Work inside each warm interval |
| --- | --- |
| abi, graph | Eager or replayed public permutation ABI, including ordinary allocations, order vector, target copy, synchronization, restoration and stats refresh |
| native | Direct float shuffles, one contiguous target upload and all ordinary MI launches in stream order |
| scalar | Once-per-call X ranges, byte shuffle, device ballot, 1,024-row two-column counts |
| stripe | Same input work with four warp-private packed pairs per bin and 8,192-row blocks |
| labels | Scalar with once-per-call byte X tags |
| margin | X tags and marginals computed once per call, byte shuffle and ballot, counting only minority rows |
| mask | Same minority kernel with directly emitted host mask words |
| gather | X tags and marginals computed once per call, descending minority row lists, indexed reads |
| resident | Gather with separately prepared immutable X tags and counts |
| skip | Mask, visiting just the possible contributions in the original lanes |
| fold | Mask, packing the same sixteen contribution streams into one warp |
| inv4, inv8 | Fold with interleaved host mask packing in groups of up to four or eight draws |
| emit | Gather with unconditional stores until the last minority address |
| emit_fold | Emit with the one-warp reduction |
| select4, select8 | The inverse groups with an explicit unsigned mask on the final subtraction |

Each interleaved group uses independent seeded streams, descending through
the same prefix lengths. For each length a single 64-bit inverse and the
high half of each 128-bit product give a quotient at most one too small.
One conditional subtraction yields the exact remainder. The Linux host
compiler must support unsigned 128-bit arithmetic. The audit compares each
sampled index against ordinary modulo even if equal labels could hide a bad
index. Groups of 8 (where selected), 4, 2 and 1 cover the actual draws.
Three draws exercise the same 2+1 path in both arms. The pageable byte pool
`prefix_pool` holds the original labels and up to eight mutable prefixes,
nine bytes per row across all arms, separate from pinned staging.

For each group size compare inv and select in the same executable against
fold. They differ only in expressing the remainder correction. In select,
subtracting a boolean comparison from unsigned zero gives a mask of zero
or all ones. Verify the generated host code before drawing conclusions
about branch selection. Compiler transformations may change either form.

Emit stores the current position in the next available slot before testing
the label. It increments the output cursor only on minority hits, stopping
when all minority positions are final. No later step can displace them.
Each draw has its own seed and no stream state escapes the call. Compare
gather against emit to assess the host change, then emit against emit_fold
for the reduction. Neither reuses the resident prepack.

### Preserving the reduction tree

With 256 threads the two possible cells for X bin `x` have linear addresses
`96*x` and `96*x+95`. They belong to lane 0 of warp `3*x mod 8` and lane
31 of warp `(3*x+2) mod 8`. Inverting these maps gives first X bins
`3*w mod 8` and `(3*w+2) mod 8` for warp `w`. Subsequent bins in that
lane are eight apart. The verifier enumerates all addresses and checks
each of the 256 ordered subsequences.

The skip arm preserves all eight warp reductions. In each native warp
the two contributions first meet at the last addition of the shuffle tree.
The fold arm assigns these streams to lanes `w` and `w+8`, adds the same
two partial sums in order, and reduces the eight roots as before.
Only side zero counts occupied X bins. Both Y bins are known to be
occupied. Neither an arbitrary reduction of 192 cells nor a change to
the estimator is covered by this argument. Device score comparisons
remain bit-exact, including the corrected zero and the maxT tie.

The compact controls adapt the two strongest histogram strategies in the
[SM89 ablation](../../../docs/evidence/v1.1-cuda-compact-mi-ablation.md) to
32-bit bounded counts, a shared range pass and repeated full null families.
The [in-tree compact kernels](cuda_compact_bmma_mi.cuh) used other launch
shapes and a 64-bit global histogram. Their old timings do not transfer.
The standalone ABI fixture also draws on the Pearson bank prototype at
`77f6f2e49d0e243be8fa6855c6091dd3e8de205b`.

All private arms include eligibility checks, target generation and transfer,
threshold upload, all scores, the native maximum over **all** candidates for
each draw, inclusive hit counts, readback and corrected p-values. They have
preallocated private buffers, avoid mutating the ordinary target and run on
the default stream under one owner. Compare them to `native` to control for
batching and removal of ABI work. An ABI ratio alone cannot isolate a
histogram improvement. Observations, initial upload, allocations for the
fixture, graph construction, verification copies and warmup are outside the
timer. The separate resident prepack includes range, tag and marginal kernels
and completion. Charge it before extrapolating to a single use. This is a
warm host-wall measurement, excluding Python, planner and installation.

The private experiment declines graph requests and explicit offsets, including
valid gathers with repeats. It does not handle other profiles, multiple
metrics, missing pairs, adaptive screening, arbitrary arities, target updates
or cache sharing. A real implementation would need ordinary fallback,
memory admission and execution coordination. The fixture checks generation
and descriptor residency, then fails closed on unsupported trials. It never
routes graph requests through an eager substitute.

## Falsification and receipts

A host implementation checks both integer cells for every X bin and every
null draw. It independently computes corrected MI using a count-ratio formula
with the existing double-result absolute limit of 2e−13. Only this secondary
calculation has a tolerance. GPU scores, maxima and p-values must agree
bit-for-bit with the ordinary eager prefix oracle. The graph oracle replays
every prefix. Custom arms check every target, X tags where retained, every
cell, maxima, hits and p-values. Before full audits both host and device
mask words start complemented and gathered addresses start deliberately
wrong but in range. Tests cover constant columns, reversed
descriptors, one-ULP boundaries, subnormal and overflowing spans, ragged
tails, signed zeros, both minority orientations and larger-than-16-bit counts.

In `tie`, only candidate zero is selected. Candidate one equals the first
shuffled target, so it ties the observed threshold despite candidate zero
falling short. The exact p-value is 1/2. An explicit all-zero offset schedule
instead gives 1/4 through the ordinary ABI. Late one-ULP replacement, stale
observations, stale X and incomplete X challenge the reuse guard. The
single-owner fixture also reestablishes residency after each replacement,
reorders an already observed family using a new descriptor generation, and
independently challenges each saved generation and the saved column order.
It retains one observation key and up to 48 host column indices per trial.

Each timed process owns two shapes. Group 0 varies draws at small width,
group 1 covers wider shapes and group 2 tests sparse Y and skewed X. The
[verifier](cuda_mi_draw_bank.py) fixes their full dimensions and seeds.
A warmup precedes eighteen rounds of a balanced Williams design. Every arm occurs
once per position and every ordered pair once as within-round neighbors.
Odd launches reverse both order and shape order. Each `ns` sample contains
round, arm index, total nanoseconds, admission and bank construction. The
last two fields are unavailable (zero) for public ABI controls. The printed
remainder includes submission, transfers, GPU, synchronization and p-value
calculation. Report paired ratios per process and retain adverse cells.

`abi_forecast` is the ordinary resident device memory query. `device` counts
extra live experiment device bytes by arm. `all_device` and `all_pinned`
sum the preallocated experiment pools, excluding the ordinary matrix,
reference, allocator overhead and runtime. Resident preparation also uses
one pair of float extrema parameters per column. These are allocation sizes,
not sampled peaks. The seven FNV-1a fingerprints cover row-major X, original
Y, descriptor IDs, float null targets, X tags, X counts and full compact
joint counts in that order. Store SHA-256 separately for the full receipts.

## Standalone reproduction

Use a clean checkout, a fresh output directory on tmpfs, CUDA 13.5 with
a compatible GCC, Python 3.11+ and an available SM89 device. Run the build,
gate and each timed process separately under local resource coordination.
Publish the exact Git revision, tree, compiler versions, binary and receipt
hashes with any measurements. Any failure invalidates that run.

```bash
set -euo pipefail
d=tests/gpu/experiments
out=$(mktemp -d /tmp/mi-draw.XXXXXXXX)
git rev-parse HEAD 'HEAD^{tree}'
nvcc --version
g++ --version
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
python3 -IB "$d/cuda_mi_draw_bank.py" emit "$out"
TMPDIR="$out" nvcc --threads 1 -ccbin /usr/bin/g++ -std=c++20 -O3 \
  -gencode=arch=compute_89,code=sm_89 -rdc=true --cudart shared \
  -DGAFIME_GPU_BUILDING_DLL -Xcompiler=-pthread -I src/cuda -I src/common \
  -I "$out" "$d/cuda_mi_draw_bank.cu" "$d/cuda_mi_draw_device.cu" -o "$out/bank"
export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER
"$out/bank" check > "$out/check.jsonl"
python3 -IB "$d/cuda_mi_draw_bank.py" verify "$out/check.jsonl"
for launch in 0 1; do
  for group in 0 1 2; do
    "$out/bank" bench "$group" "$launch" > "$out/bench-$group-$launch.jsonl"
  done
done
python3 -IB "$d/cuda_mi_draw_bank.py" verify "$out/check.jsonl" "$out"/bench-*.jsonl --launches 2
(cd "$out" && sha256sum bank cuda_mi_draw_finalize.inc *.jsonl)
```

The command `verify` does not run CUDA. It checks the two smallest shuffled
banks independently on CPU, reconstructs maxT from every saved binary64
score, validates workspace formulas and rejects missing, duplicated or
reordered trial samples. It cannot establish hardware provenance on its own.
