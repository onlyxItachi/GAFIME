# Continuous planning with screened feature orders

With ten screened features and one million columns, increasing maximum
arity from ten to one million leaves the same 245 candidates. The original
Rust planner took 586,645.5 ns for that request versus 1,061.33 ns at
arity ten in run ABD. After bounding the walk and revising validation,
the million-arity request took 1,475 ns. The ordinary
65,536-column constructor also benefited from avoiding two validation
trees, falling from 4,217,915 to 34,010 ns in a separate matched comparison.

These are capped **planning** workloads on one Linux CPU. Neither probe
allocates the sample matrix, computes scores or measures installed analysis.
The largest ratios quantify deliberately adverse requests.

## Source and scope

| Arm | Exact source | Change |
| --- | --- | --- |
| A | `d4de0bc96e0bcbe8283440bb1bd2bcc7d1fe1823` | Baseline |
| B | `03f03ca5308f859e008fb1413ff15960eefedcb5` | Saturate after division and end empty arity walks |
| C | `013d54fa361f4367ae8ab38e278f890a158c8e28` | Validate identical slices once, recognize increasing orders and bound duplicate scratch |
| D | `bfbb8db20c59cb4dbe63bc3d024b59c3e0f8a1cf` | Replace sparse tree insertion with a fallibly reserved sorted copy |

Five runs measured two suites. ABC and ABD use distinct feature-order
slices. BC, CD and BD use ordinary construction and shared slices. The
letters specify the exact sources in local arm order. For example, the
A and B keys of the raw CD receipt mean C and D in this document.
[Replay](replay.py) applies these mappings. Ratios never combine runs.

The formatting commit before B left the measured crates unchanged.
Tree IDs, 17-file Git source inventories by
digest, compiler arguments and binary digests are in the receipts.
The probe links the public `gafime-orchestrator` and `gafime-types`
interfaces built from regular Git blobs. Across repeated builds of the same
commit and probe the linked executable digests matched. Intermediate Rust
library digests varied. The receipts retain them individually and make no
claim of reproducible intermediate archive bytes.

### Counts and ordering

Each build queried `binomial_saturating_u128` and `saturating_u64_offset`
directly on 11,364 input pairs. The Python oracle computes an unbounded
binomial before capping at the requested integer width. A mismatched the
128-bit result 987 times, including C(126, 61), whose quotient fits despite
an overflowing intermediate product. B, C and D matched every result.
All four matched the final 64-bit caps.

This distinction follows from symmetry. Let r = min(k, n − k) for k ≤ n.
At iteration i the multiplier n − r + i is at least 2i. Even the old
premature saturation produces floor((2¹²⁸ − 1) / i) above the 64-bit limit
because i ≤ r ≤ 2⁶³ − 1. Later iterations either grow the value or again
exceed that limit. This defect in the exposed helper did not imply smaller
64-bit planning caps. B splits the quotient and remainder before multiplying
when necessary. The remainder and numerator each fit in 64 bits.

The distinct-slice suite checked 50 plan requests per build, including 27 expected
rejections. It checked every arity 1–132, distinct unary and higher orders,
skipped unary work, absent higher pools, and the ranked storage transition
at 524,288 versus 524,289 two-feature candidates. The latter remains
materialized without ranking. The probe checks chunk offsets, validates
plans and traverses 257-word batches. Python compares every ordered
little-endian arity and feature ID with combinations of the supplied
orders. Generated storage must remain unmaterialized through traversal.

The shared-order suite checked 674 requests per build, including 123 expected
rejections. The ordinary ascending constructor and a reversed shared order
cover every width 1–256. Other cases cross bitmap word and density boundaries,
include invalid unused orders and test duplicate versus range precedence.
Within an order, range errors come first. Unary validation precedes higher
order validation. The checks precede timing and include the exact rejection
messages. These counts are requests, including repeated controls.

## Timing design

On 2026-12-29 UTC the host was an AMD Ryzen AI 9 HX 370 running x86-64
Linux 7.0.0-56-generic. The driver used CPython 3.14.3, Rust 1.100.1,
LLVM 23.1.5, optimization level 3, one codegen unit and fat LTO on the
executable. The measured workers used logical CPU 2. Each call clones the
request, constructs and drops the plan. The ordinary constructor creates
its feature order inside the interval. Explicit orders are ready before
timing. Process launch, input parsing, correctness traversal, preparation
of real data, backend execution and reporting are excluded.

For each shape and arm, six fresh workers each performed three warmup calls
and nine timed blocks with 1–256 calls each. For arms X, Y, Z the orders
were XYZ, YZX, ZXY, ZYX, YXZ, XZY. For two arms the orders were XY, YX,
YX, XY, XY, YX. Shape order reversed on alternate rounds. All 1,656 workers
and 14,904 timed blocks are retained. Durations are medians of six worker
medians in **ns per call**. Ratios are medians of the six within-round
ratios. Parentheses count rounds favoring the denominator. These descriptive
ratios can differ from dividing the displayed medians.

Measurements ran in serialized, low-priority phases on a shared workstation.
Across worker lifetimes there were 2,161 involuntary context switches.
The largest recorded high-water mark was 4,020 KiB, including startup
and parsing. It cannot isolate allocator traffic. The study did not
establish a fixed CPU frequency or idle sibling thread. Interpret small
differences and single-call blocks with particular caution.

### Distinct feature-order slices

All timed requests use the CPU backend, mixed precision, 64 nominal samples,
one Pearson metric and at most 32 candidates per arity. The four
shortlist shapes use width 1,000,000, ten IDs and top eight. `short` and
`sparse` request arities up to ten and width respectively. The remaining
two shortlist shapes also request up to width. `higher_only`
suppresses unary candidates and `unary_only` has no higher pool. The
dense rows use a permuted full unary order with no top-k, arity up to five
and at most 12 higher features, except `dense_16384`, which uses the full
reversed higher order and arity two.

| Run | Shape | A ns | B ns | Last ns | A/B | A/last | B/last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ABC | short | 1103.76 | 1199.79 | 1099.70 | 0.918 (1/6) | 1.003 (3/6) | 1.088 (6/6) |
| ABC | sparse | 588748.00 | 1510.00 | 1360.00 | 389.915 (6/6) | 433.136 (6/6) | 1.111 (6/6) |
| ABC | unary_only | 586118.00 | 180.00 | 200.00 | 3254.131 (6/6) | 2928.992 (6/6) | 0.897 (0/6) |
| ABC | dense_12 | 607.81 | 645.40 | 533.52 | 0.952 (0/6) | 1.148 (6/6) | 1.211 (6/6) |
| ABD | short | 1061.33 | 1196.66 | 1005.31 | 0.893 (0/6) | 1.056 (6/6) | 1.191 (6/6) |
| ABD | sparse | 586645.50 | 1680.00 | 1475.00 | 349.328 (6/6) | 398.017 (6/6) | 1.114 (4/6) |
| ABD | higher_only | 586060.00 | 1530.00 | 1420.00 | 383.578 (6/6) | 412.300 (6/6) | 1.094 (6/6) |
| ABD | unary_only | 585150.00 | 175.00 | 160.00 | 3341.542 (6/6) | 3657.188 (6/6) | 1.129 (6/6) |
| ABD | dense_12 | 583.98 | 626.09 | 527.96 | 0.946 (1/6) | 1.113 (6/6) | 1.202 (6/6) |
| ABD | dense_1024 | 11753.00 | 11355.50 | 1383.75 | 1.013 (4/6) | 8.497 (6/6) | 8.217 (6/6) |
| ABD | dense_65536 | 3547185.00 | 3547069.50 | 45664.50 | 1.003 (4/6) | 77.093 (6/6) | 77.868 (6/6) |
| ABD | dense_16384 | 1539202.00 | 1513647.00 | 22714.00 | 1.016 (6/6) | 67.710 (6/6) | 66.658 (6/6) |

B lost on short and dense-12 by paired median in both runs.
C recovered those medians but lost every unary-only round to B.
D beat A in all 48 matched rounds. The 175 and 180 ns unary-only B
medians each come from single-call blocks, so the small absolute
differences carry little evidence of a general improvement.

### Ordinary construction and shared slices

These controls use the same 32-candidate cap with ranking disabled.
Ordinary and reversed orders request up to arity three. The rest request
arity two. In `shared_pivot_m_n`, m is the number of retained features and
n is the matrix width. Sparse controls use width 2³² − 1 and evenly
spread IDs. Swapping the last two forces the unsorted path. Replay
prints every row including the small controls.

| Run | Shape | Earlier ns | Later ns | Earlier/later |
| --- | --- | ---: | ---: | ---: |
| BC | default_65536 | 4249855.00 | 34034.00 | 123.997 (6/6) |
| BC | shared_pivot_8192_262144 | 507561.00 | 8805.00 | 57.591 (6/6) |
| BC | shared_pivot_8192_262145 | 508861.00 | 261335.00 | 1.958 (6/6) |
| CD | default_128 | 291.72 | 307.81 | 0.969 (0/6) |
| CD | shared_reverse_1024 | 1316.25 | 1437.50 | 0.941 (1/6) |
| CD | shared_pivot_128_4096 | 331.56 | 335.00 | 0.996 (2/6) |
| CD | shared_pivot_128_4097 | 1299.36 | 512.64 | 2.531 (6/6) |
| CD | shared_pivot_8192_262144 | 8729.50 | 8740.00 | 0.998 (1/6) |
| CD | shared_pivot_8192_262145 | 258401.50 | 40509.00 | 6.378 (6/6) |
| CD | shared_sparse_late_8192 | 244346.00 | 44564.00 | 5.488 (6/6) |
| BD | default_1 | 111.50 | 96.95 | 1.139 (6/6) |
| BD | default_128 | 2202.64 | 291.08 | 7.564 (6/6) |
| BD | shared_reverse_1024 | 17528.62 | 1331.25 | 13.105 (6/6) |
| BD | default_65536 | 4217915.00 | 34010.00 | 124.312 (6/6) |
| BD | shared_pivot_2_65 | 121.84 | 117.40 | 1.051 (4/6) |
| BD | shared_pivot_8192_262144 | 517435.50 | 8750.00 | 58.975 (6/6) |
| BD | shared_pivot_8192_262145 | 507726.00 | 40949.50 | 12.321 (6/6) |
| BD | shared_sparse_sorted_8192 | 467211.50 | 4284.50 | 108.787 (6/6) |
| BD | shared_sparse_late_8192 | 466636.00 | 44415.00 | 10.499 (6/6) |

In BC the later arm won all 38 paired medians and 226 of 228 rounds.
At m = 8,192 a bitmap for 262,144 columns fits in m 32-bit words.
One more column selects a sparse check. C still saved a second validation
of the same slice, yet its time rose from 8,805 to 261,335 ns at that
boundary. This led to D. For an unsorted order D asks for at most m words
of temporary vector capacity. It sorts a copy when a bitmap would exceed
the limit, preserving the caller's candidate order. Failed reservation
returns an unsupported result. This experiment did not inject allocation
failures or measure exact allocator overhead.

CD reduced the sparse cost significantly at 262,145 columns, with a
remaining gap against 262,144. D won 25 of 38 paired medians and 129 of
228 rounds over C. It lost all six rounds at ordinary width 128 and five
at reversed width 1,024. Those rows do not exercise the sorted-copy
fallback. The same D executable measured 307.81 and 291.08 ns at ordinary
width 128 in separate runs. The evidence cannot attribute those differences
to a particular instruction. The direct BD comparison favored D in all
38 paired medians and 224 of 228 rounds. This establishes neither a
universally optimal threshold nor a workflow speedup.

## Reproduction

From the repository root with Python 3.11 or newer, the default replay
requires only the standard library. It checks [the archive](raw.json.xz),
the raw receipt bytes, build identities, direct count output digests,
ordered descriptors, worker order and timing bounds. The optional Git
check requires all four historical commits locally.

```sh
study=docs/evidence/v1.1-planner-counts
python3 -IB "$study/replay.py"
python3 -IB "$study/replay.py" --verify-git .
python3 -IB tests/release_measure/test_planner_counts.py
```

The archive retains the five original single-line JSON receipts, exact
Python drivers and Rust probes, and selected guard fields. Compact input
descriptions were regenerated from the drivers and verified against
every recorded input hash. The original queue wrappers are represented by
their hashes only. The replay executes no archived code. It can rederive
the expected bytes and timing summaries, but cannot prove elapsed time or
re-execute a historical binary. No compiled binaries are included.

For a **new experiment**, use a quiet Linux host with the historical Git
objects, Rust 1.100.1 already installed, Python 3.11+, taskset and logical
CPU 2 available. Provide an executable temporary filesystem with at least
2 GiB free and sufficient free memory. Honor host resource guards. Review
the extracted sources first. The commands below create new results in a
fresh scratch directory. Each arm builds serially with rustc.

```sh
out=$(mktemp -d)/probe
python3 -IB "$study/replay.py" --verify-git . --extract "$out"
nice -n 12 sh "$out/ABD/run.sh" "$PWD"
nice -n 12 sh "$out/BD/run.sh" "$PWD"
```

Use ABC, BC or CD in the same way for intermediate comparisons.
Each run directory contains the original `recorded.json` and a new `fresh.json`
after execution. The replacement launchers have different hashes. Compare
source and case fingerprints before timing summaries. Keep fresh results
separate from these historical receipts.
