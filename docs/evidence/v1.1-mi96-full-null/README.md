# CUDA mixed MI96 with a complete permutation family

A single RTX 4060 Laptop GPU ran 64 fresh processes. The private bank
called `lean_swap` returned corrected p-values faster than both the eager
and graph-requested ABI controls in every matched worker. **The strongest
contrast was on five-way interactions with 131,083 rows.** Here the eager
median was 13.63 ms and the bank median was 5.30 ms. Generating the twelve
shuffled targets still took 3.78 ms inside that bank request. With 240
five-way candidates on 8,197 rows the contrast narrowed to 4.38 and 3.72 ms.
That smaller panel deliberately forces a 96-bin configuration.

[All absolute times, paired ratios and extreme intervals](TIMINGS.md) ·
[How to run the study](../../../tests/gpu/experiments/cuda_mi_prefix.md) ·
[Earlier ready-bank comparison](../v1.1-mi96-tags/README.md)

## What changed

The ABI calls replace and restore the resident target. The private control
allocates storage up front and regenerates every null on the host for every
request. It uploads the entire bank once, leaves the original target untouched
and reduces over the **complete competitor set** for each draw. Cell scores,
the maximum per draw, inclusive exceedance counts and corrected p-values
must agree. The timing ends at the p-value, before the private copies used to
check the score and maximum words. No upstream ingestion, observation,
allocation of the bank, Python report construction or cold setup is timed.

| Question | Matched contrast | Observation |
| --- | --- | --- |
| Does the bank always justify preparing labels? | `grid_swap` vs `lean_swap` | With eight unary features and three draws, the label route won only 1/8. With 48 and 15, it won 8/8. |
| Is unused marginal preparation a dominant cost? | `recount` vs `lean` | On the tall five-way case, 3/8 wins with a 0.994 paired ratio. |
| Does swapping values help after preparing labels? | `lean` vs `lean_swap` | On the tall case, 8/8 wins. At 8,197 rows and 240 candidates, the paired ratio was 1.002. |

Across panels the median paired eager-to-bank ratios ranged from **1.176
to 2.507**. The changes include dispatch, staging, transfer count, result
handling, validation and synchronization. They trade extra pinned host
and device storage for less repeated work. See the distinct forecast,
allocation and label columns in the tables. They cannot be added to
estimate peak process memory. This is a warm research comparison. No
graph replay status is available for the ABI significance request. The
results establish neither a kernel-only effect nor a supported backend
or end-to-end product speedup.

## Decision controls

The 13 cases include 474 observations and 3,229 null scores. The largest
absolute difference against the independent host histogram reference
was 3.113 × 10⁻¹⁶ or less. Private scores and corrected decisions were
checked against the ABI **by representation**, independently of that
reference tolerance. Instrumented paired histogram fingerprints and
active counts check the instrumented path where correction gives zero.
In `five_dense` and `five_wide` all 288 observed scores and 1,344 null
scores combined were zero. Every p-value was one. These panels measure
cost but cannot distinguish many incorrect rankings. Histogram checks
in a separate run do not certify every intermediate of every timed arm.
The tall panel and planted controls exercise nonzero five-way scores.

The 20-draw unary and five-way witnesses return **1/21** with one
competitor. Adding a hidden competitor that ties the observed score on
the first draw changes the answer to **2/21**, crossing 0.05 while still
returning only the first feature. The five-way example uses 82,944 rows
and activates all 96 bins on both axes. The timed panels use only 3–15
draws and cannot establish significance at that threshold. The 8,192-row
controls and 8,197-row timed case use the ABI to force 96 bins where
the ordinary plan would select 32. An explicit repeated index sequence
is tested on the public route and rejected by the private schedule.

## Evidence and limits

The [source](https://github.com/onlyxItachi/GAFIME/commit/e0a11b09e734c4e360b31c0bcb60ba694f5737f9)
and [provenance index](provenance.json) identify the driver and separately
built public library. Its `src`, `include` and root CMake inputs matched
the driver revision. Compute Sanitizer memcheck reported no errors or
leaked bytes and reproduced the check stream. The earlier standalone
tag study also reproduced its 19-line check stream after header extraction.

The driver and library digests were checked before and after each
eight-worker block. Eight blocks per panel used alternating orders. The
[predeclared design](protocol.md) retains all slow intervals. Workers
share a laptop, desktop activity, clocks and thermal history. A rise in
system swap usage preceded the final block. Swap usage was stable across
that block and the resource guard admitted it under the same criteria.
No concurrent compute client was observed at the boundaries. Exterior
GPU readings cannot establish energy, occupancy or isolation.

From here, `sha256sum --check --strict SHA256SUMS` followed by
`python3 -IB replay.py` verifies the compact packet and recomputes the
tables. Pass `--source /path/to/measured/checkout` for the listed sources.
An offline replay checks recorded results. It cannot re-execute the device.
