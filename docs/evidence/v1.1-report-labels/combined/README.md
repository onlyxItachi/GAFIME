# Combined report-label study on installed Core wheels

**The clearest benefit was returning a warm report on a wide table with a tight
candidate cap.** With 32 observations, 65,536 physical columns, 32 eligible
columns and five draws, median public-call wall time fell from 3,271.19 to
1,263.61 µs. B was faster in all eight matched pairs. The paired ratio was
2.591×. It was 1.813× without draws. Cold setup often took longer, and
materializing all rows by batch gave mixed results.

[Every measured endpoint on both clocks](RESULTS.md) ·
[Offline replay and fresh Linux procedure](REPRODUCE.md)

## What the comparison means

The historical `labels30a` run took place on 29 December 2026, from
23:21:48 to 23:24:29 UTC. The identifiers below refer to the exact local Git
objects used at measurement time. Availability from a particular remote is
a separate question. This compares two integrated revisions. The earlier
four-arm label study used other revisions and its last arm predates some
safeguards present here.

| Roles | Revision | Commit | Tree |
| --- | --- | --- | --- |
| A, X, Y | SG6 | `b7e49ad848b361d10d5f4d5b2d315a3835e50b61` | `5e56b1eb9cdd5c8a442ffd0c34dd0b151bc06497` |
| B | LB33 | `f416bc6fe5eec20d9e5d73c58d9fac02305d51c1` | `a794579a17b2afabdc58b25947d5baed703e1ea6` |

The run compared default-feature, installed Linux wheels. The recorded native
extension was byte-identical. The live controller found two differing package
members under `gafime/`, `reporting/report.py` and `v1_adapter.py`, with
25 common files. Both versions of each changed module are included. B freezes
column references before converting names, shares one normalized immutable
tuple among lazy readers and significance code, and stores a suffix boundary
in place of a per-column family tuple. It still builds a public list. Returning
a new report still involves work proportional to physical width. These data
measure the combined changes and cannot assign separate effects to each edit.

Eight A/B pairs ran in order AB BA BA AB BA AB AB BA. Four independent X/Y
pairs ran XY YX YX XY with the **same A wheel** on both sides. Each triplet of
phases placed an X/Y control between two A/B comparisons. Each phase ran four
adjacent pairs, rotating lane order. Both members of a pair used the same
case and measurement orders in separate processes. All 96 workers and
5,088 wall and process CPU interval pairs are retained. No trimming or control
subtraction was applied.

The plan specified no statistical primary endpoint. We lead with the
user-facing call. For each clock, take the median within each worker,
divide the two worker medians within each matched pair, then take the
median ratio. A/B above one favors B. X/Y above one favors Y. Arm times
are separate medians across workers. Counts use strict comparisons before
rounding. The four X/Y observations per cell describe variability and do
not define a threshold for significance.

## Warm reporting

All four cases used mixed Core Pearson with 32 eligible features and 60
interaction rows, comprising 32 unary and 28 pair rows. `uncap0` and `uncap5`
used 32 physical columns. `limit0` and `limit5` used 65,536 with the candidate
budget limited to the first 32. The suffix gives the number of permutation
draws. The five-draw case tested four candidates. The effective features,
target and scores matched across widths. Physical input size, names and
budget settings changed together.

| Wide boundary | Draws | A / B wall µs | Paired wall | Paired CPU | B wall wins | X/Y wall range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Public | 0 | 2,143.03 / 1,206.66 | 1.813 | 1.814 | 8/8 | 0.823–1.032 |
| Public | 5 | 3,271.19 / 1,263.61 | 2.591 | 2.591 | 8/8 | 0.971–1.065 |
| Held | 0 | 2,051.93 / 1,121.65 | 1.867 | 1.867 | 8/8 | 0.985–1.022 |
| Held | 5 | 3,198.65 / 1,192.01 | 2.687 | 2.687 | 8/8 | 0.966–1.201 |
| Adapter | 0 | 1,986.63 / 1,101.37 | 1.835 | 1.836 | 8/8 | 0.971–1.023 |
| Adapter | 5 | 3,092.23 / 1,112.91 | 2.808 | 2.804 | 8/8 | 0.963–1.019 |

Each worker measured six rotated repetitions after warmup. `public` times
`analyze()` when replacing the previous report drops its last reference.
`held` retains that report until the clock stops. `release` separately times
dropping that reference. `adapter` wraps a retained compact report. These
results support a construction benefit even while the previous report
remains live. The lowest paired public wall ratios were 1.637 and 2.427.
A-first and B-first medians were 1.837 and 1.768 without draws, 2.591 and
2.580 with five. The narrow public ratios were only 1.028 and 1.017.

`top4` constructs a lazy absolute top-four view. `subset4` reranks an existing
eight-row view by signed Pearson ascending and returns four. At wide five
draws, their paired wall ratios were 382.194 and 350.283, respectively.
Timing ended before traversal and verification. Those ratios describe only
view creation. `native` times the compact PyO3 analyze call. Despite identical
extension bytes the wide five-draw native ratio was 1.334, with X/Y at
0.888. Clock overhead, reference lifetimes and allocator behavior matter,
especially for short calls. Separate medians cannot be added to decompose
the public call.

## Full reads and lifecycle counterevidence

The iteration workers consumed a retained report six times each by indexed
access (`direct`) and `list(view)` (`batch`, internal batch size 1,024), with
no permutations. Both construct the full output list. Verification and
explicit disposal followed timing.

- For `large`, 512 columns and 15,968 interaction rows through arity five,
  indexed reads favored B in 7/8 wall comparisons at 1.085×. **Batch reads
  split 4/8**, with 39.108 versus 40.030 ms and a 0.998× paired ratio.
  The two order medians were 0.977 and 1.031. The worst B/A slowdown
  corresponded to a 0.946 A/B ratio on both clocks.
- For `tiny`, 32 columns and 60 interaction rows, both methods favored B in
  8/8 pairs at 1.086× and 1.027×. Control ranges were wide at
  0.440–1.385 and 0.406–1.415.

The `uncap5` and `limit5` lifecycle workers used default names and five draws.
They timed one cold compile including numeric ingestion and handle creation,
the first analysis, three warm analyses, target update, changed analysis,
restoration of the target, restored analysis and close. Imports, synthetic
fixture construction, process startup and file parsing are outside compile.
The following are wall results.

- At 65,536 columns the first, warm, changed and restored analyses favored
  B in all pairs at 2.400×, 2.592×, 2.680× and 2.962×. **Cold compile was
  slower in 6/8 pairs**, 13.949 versus 16.105 ms and 0.940× on both clocks.
  The wall range was 0.736–1.282 against X/Y at 0.789–1.551. The study
  cannot isolate a compile regression.
- An exploratory sum of each worker's actual wide compile and first intervals
  gave 1.054×, 5/8 favorable, with X/Y at 0.819–1.447. These calls have
  untimed work between them. A general time-to-first-result benefit remains
  unestablished.
- At 32 columns first analysis took 211.74 versus 224.81 µs (0.955×, 2/8).
  Warm analysis was 0.994× (3/8). Restoring the target took 32.65 versus
  34.33 µs (0.942×, 1/8) with both order medians below one. The subsequent
  restored analysis was 0.987× (2/8).
- Median reporting peak RSS fell from 122,286 to 119,502 KiB. Wide lifecycle
  peak through close rose from 115,336 to 115,642 KiB. The latter excludes
  the subsequent oracle. Process peaks include verification. High-water
  marks do not identify transient snapshot allocation.

## Correctness and limits

The original workers checked full interaction identities, exact score bytes,
ranking and tested metadata, report lifetime and label mutation controls.
They checked changed-target and restored results against full-draw receipts.
The permutation schedule and maxT decision checks used independent Python
logic with **installed Core scoring**. Recorded results agreed by lane across
workers. The tiny reads also matched the plain narrow report on input,
target and score bytes. Replay checks saved identities and comparisons. It
does not regenerate scores, reopen installations or rerun correctness tests.

The host reported an AMD Ryzen AI 9 HX 370, Linux `7.0.0-56-generic`,
CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. Workers ran serially, pinned
to logical CPU 2 with single-thread numeric pools. Evidence is limited to
these seeded ordinary interaction workloads, revisions and installed
environment. It gives no general qualification for generated families,
custom conversion behavior, other metrics, accelerators, other platforms,
file ingestion, statistical significance or a release.
