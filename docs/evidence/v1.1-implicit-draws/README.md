# Direct shuffling for implicit permutation significance

**Physical development evidence · 29 December 2026.** On the matched
65,537-row mixed-precision Pearson workload, shuffling the target values
directly improved resident significance latency by a factor of **1.120×**
on an RTX 4060 Laptop GPU and **1.083×** on a Radeon 890M. The broader
observation-plus-significance workload remained inconclusive on both
devices.

[All measured cells and tails](RESULTS.md) · [Replay and source](REPRODUCE.md) ·
[Follow-up protocol](sw29b/PROTOCOL.md) · [Artifact ledger](manifest.json)

## What changed

For each implicit draw, A applies Fisher–Yates swaps to a vector of
64-bit source row indices and gathers the resident target. B copies the
target into the existing host scratch and applies the **same swaps** to
its stored values. After each swap, scratch at position *i* still
contains the original word at the index that A would hold there. This
preserves the draw-specific seed, index stream, target bit patterns and
multiplicity. It moves no calculation into a different precision and
changes no reduction, metric, ranking rule or comparison.

The source change removes one row-sized index vector, 8 × *n* bytes of
elements. For 131,077 rows that is 1,048,616 bytes. The CUDA baseline
creates this vector per implicit draw. The HIP baseline creates it once
per significance call, including calls with explicit offsets. This is
an allocation-size calculation. We did not measure an equivalent drop
in process RSS, device memory or traffic. Physical addresses, allocator
reuse, page residency and cache placement were uncontrolled. The CUDA
target scratch remains pinned.

## What held up on repeat

A and B below denote the matched native payloads per backend. Times
are microseconds for one complete synchronous ABI request on an already
resident matrix. The final row on each device includes a fresh ordinary
observation immediately before significance. Paired ratios are
aggregated separately from arm times.

| Device | Mixed workload | A | B | A/B | Follow-up decision |
|---|---|---:|---:|---:|---|
| RTX 4060 Laptop | 3 Pearson unaries, 7 draws | 2,287.0 | 2,043.6 | 1.120 | Consistent gain |
| RTX 4060 Laptop | Late minority, MI96, graph requested | 1,792.9 | 1,619.1 | 1.105 | Consistent gain |
| RTX 4060 Laptop | 36 candidates, 3 metrics, significance only | 3,681.4 | 3,559.5 | 1.027 | Consistent gain |
| RTX 4060 Laptop | Same family, observation and significance, graph requested | 4,610.6 | 4,507.1 | 1.024 | Inconclusive |
| Radeon 890M | 3 Pearson unaries, 7 draws | 3,650.5 | 3,385.7 | 1.083 | Consistent gain |
| Radeon 890M | Late minority, MI96 | 2,473.4 | 2,289.0 | 1.084 | Consistent gain |
| Radeon 890M | 36 candidates, 3 metrics, significance only | 6,503.9 | 6,565.1 | 1.014 | Inconclusive |
| Radeon 890M | Same family, observation and significance | 8,380.9 | 8,173.9 | 1.021 | Inconclusive |

The first CUDA complete graph comparison was adverse at **0.929×**.
Two-call blocks were sensitive to isolated stalls. Its identical-payload
controls gave 1.315× and 0.994×. The [second study](sw29b/PROTOCOL.md)
fixed nine calls per block and recorded its decision rule before
collection. All four repeat launch ratios were above one
(1.022–1.041×), yet the smallest did not exceed the A/A variation.
There is no robust conclusion of a gain or a loss on this route.
The complete CUDA eager result was also inconclusive.

Seven of thirteen selected repeat cells cleared the median screen,
including both long Pearson shapes. Neither explicit-offset control
cleared it. These cells were chosen after the first study and include
positive controls. The count is descriptive. The two studies retain
separate results.

## Tails, controls and limits

- No repeat cell triggered the recorded adverse-tail rule. In the CUDA
  complete graph case the A and B p95 times still reached 9.03 and
  9.00 ms. In the first HIP study the longest single call reached
  166.56 ms in B and 147.09 ms in A. All samples remain in the tables
  or [raw receipts](REPRODUCE.md).
- Caller-thread CPU time tracked the median wall direction on the
  repeat gains. It includes driver work and polling. This study cannot
  separate host shuffling, transfer, kernel and synchronization costs.
  It excludes cold load, ingestion, matrix construction, preparation
  and Python reporting.
- The two worker processes had isolated payloads and submitted timed
  calls sequentially. A shared workstation lock covered each phase.
  CUDA launch-boundary utilization samples reached 73% in the first
  study and 88% in the second before a phase, with zero reported
  foreground compute processes. Some windows immediately followed a
  previous run. Display activity, power, clocks and residual work
  remain possible confounders. The readings do not identify a cause.
- The graph label denotes a CUDA graph request. The gate confirmed an
  ordinary observation replay via the result flag. The significance ABI
  has no independent replay indicator. HIP scored each null target
  eagerly. No Metal device, legacy ABI 1.0 or installed Python path
  was measured here.

## Correctness boundary

The physical gate checked 42 CUDA and 21 HIP cases spanning fp32, mixed
and fp64. Within each backend the two payloads agreed bit for bit on
recorded scores, full-family null maxima and corrected p-values. Every
timed call checked its returned p-value words. Independent host index
schedules, fresh native observations and explicit gathers tested the
implicit path. This validates the changed shuffle and statistical
decisions while retaining the existing backend arithmetic as the score
oracle.

A deliberately unreported candidate tied the selected score on
draw one. The inclusive three-draw result was exactly 0.5. Repeatedly
gathering one source row instead produced exactly 0.25. The selected
zero score returned 1 in both cases. A zero-draw request and an invalid
final offset were rejected, followed by a check of resident scores.

Across the 21 matched eager cells, 22 of 393 observed score words and
19 of 137 implicit-schedule null maxima differed between devices.
The 390 ordinary and 357 alternate-gather p-value slots all agreed
on these inputs. Some slots repeat the same stimulus. This small set
does not establish cross-device bitwise determinism. No experimental
reduction or relaxed permutation tie rule was involved.
