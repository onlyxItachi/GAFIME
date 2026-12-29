# Continuous planning and descriptor delivery

A short feature shortlist and a capped identity order stress different
parts of the planner. This study isolates the cost of constructing the
ordinary default feature order, validating supplied orders and producing
the actual descriptors consumed by backends. It also measures the public
Rust preparation calls corresponding to the screened Python path.

For the screened 1,024-feature pair case, building and delivering both
plans fell from 2.067 ms to 0.518 ms in AFG. At width 96 through arity
three, the same comparison went from 0.462 ms to 0.247 ms after an
earlier regression. The evidence favors G for this mix of planning
workloads. Its trade-offs include a larger executable and slower
delivery than F for generated pairs at a 257-word batch limit.

**No sample matrix or score kernel runs.** These are host planner costs.
They cannot establish an end-to-end analysis improvement.

## Historical source identities

| Arm | Commit | Change |
| --- | --- | --- |
| A | `8ea2d14044b5d856689fab39f7491d74ce5c0a52` | Starting point after the [count and order study](../v1.1-planner-counts/README.md) |
| B | `1f11572ea8158514bef4d835fc93b6ff3718b293` | Borrow orders during construction and take ownership when retaining generated descriptors |
| C | `0a3dff10a308b07af56b781b5f2c2c127ef0ee92` | Represent the ordinary ascending order by width |
| D | `70e08a4258311b52f6cd235f447c63899455af60` | Emit contiguous runs of lexicographic pairs |
| E | `4e9ed3c22e6ab8aba28ca33cca1769754c3cc1a8` | Bound arity metadata and check possible descriptor overflow before reserving capacity |
| F | `507a09803dc51ed526c1160b4ab584abad90d7f0` | Share materialized vectors without copying the descriptor buffer |
| G | `e21913b196f74dd05404414e47569d1942c5cbd8` | Reuse lexicographic prefixes for arities two through eight |

Each three-letter run gives its arms in **X, Y, Z** order. Comparisons
use only rounds from the same run. ACD and AFG share the staged probe.
ABC, BCD, ADE and EFG use the ordinary probe.

The raw receipts bind each build to its Git tree, the list of 17 Rust
sources by digest, compiler commands and artifact hashes. The repeated
arms within each probe linked to the same timed executable bytes.
The intermediate Rust library archives may differ. Each receipt binds
the exact Python driver, shared offline builder, Rust worker and launcher
by SHA-256. [Replay](replay.py) checks the archived sources against these
digests except for the original private launchers. The recorded build
used regular blobs of `gafime-types` and `gafime-orchestrator` directly
from the pinned trees and linked their public Rust APIs.

## Measurement design

On 2026-12-29 UTC, the workstation used an AMD Ryzen AI 9 HX 370 on
x86-64 Linux 7.0.0-56-generic. The driver used CPython 3.14.3 and
Rust 1.100.1 with LLVM 23.1.5, optimization level 3, one codegen unit
and fat LTO on the executable. All requests specify 64 nominal samples,
mixed precision, Core and Pearson.

Each case and phase ran six rounds in XYZ, YZX, ZXY, ZYX, YXZ and
XZY order. Alternate rounds reversed the list of cases and phases.
A fresh process pinned to logical CPU 2 performed three warmups followed
by nine blocks of 1–256 calls. Each reported **ns per call** is the
median of six worker medians normalized by calls per block. A ratio is
the median of the six within-round ratios. Parentheses count rounds in
which the denominator took less time. These ratios can differ from
dividing displayed medians.

The shared workstation serialized these low-priority phases. The
receipts retain all 6,516 workers and 58,644 blocks. Workers recorded
9,577 involuntary context switches over their lifetimes. The largest recorded
high-water mark was 14,512 KiB including startup and setup. No fixed
frequency or idle sibling thread was established. Sub-microsecond
differences and single-call blocks warrant particular caution.

### Ordinary and explicit feature orders

ABC covers 27 shapes. BCD and ADE add three untimed partial-pair and
boundary cases. Each of these runs has 52 timed cells and five expected
rejections. Each shape specifies route, width, maximum
arity, cap per arity, top-k, include-unary flag and word budget per batch.
The default constructor builds its order inside the timed call. Explicit
slices are ready beforehand. Controls use one ascending slice, two
equal but separate slices, or a reversed unary order and a higher
order rotated left by seven. Invalid slices test duplicate detection
even on unused inputs and range errors preceding duplicate errors.

The independent Python oracle checks ordered combinations and every
little-endian batch header and feature ID. The Rust probe overwrites
and drops the inputs, checks chunk and logical row offsets, verifies
first and last row lookups in each batch, rejects undersized budgets,
checks exact materialization and traverses a detached source after
dropping the plan. Ranked storage crosses from eager to generated
above 1,048,576 descriptor words. Two-feature controls at 524,288
and 524,289 rows isolate this transition without unary rows. The
unranked plan stays eager within its storage budget.

Only the separate ABC arm C accounting executable compiled a
`u32::MAX`-width check. It verified 18 eager words with the cap
set to three and the first four seven-word batches of a generated
unary request at `u64::MAX` cap. It never enumerated that full width.

* `build` clones the request, builds and drops the plan. `reject`
  consumes an expected error instead.
* `validate` times validation of a prebuilt plan. `detached` traverses
  a prevalidated source, with inputs and plan dropped before timing.
* `public` calls `descriptor_batches` on a prebuilt plan, including
  validation, source construction and traversal. Traversal hands every
  slice to `black_box` and drops the batches.
* `combined` builds and performs public traversal. `cold_materialize`
  builds and calls `combo_indices` for the first time. Both drop the plan.

For `wide`, one million columns produce only 32 candidates per arity
through arity three. That makes it an intentionally adverse control for
any up-front allocation proportional to width. `lazy_unary` visits
1,048,577 IDs. `pairs_explicit` covers all unary and pair descriptors
at width 512. `lazy_pair` uses width 1,025 with a top-eight request
and 8,191-word batches. `lazy_many` uses 48 features, at most 50,000
rows per arity through seven and 4,097-word batches. `all_6` visits
all nonempty combinations at width six.

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ABC | wide | build | 1351167.00 | 460796.00 | 235.00 | 2.938 (6/6) | 5770.617 (6/6) | 1972.551 (6/6) |
| ABC | lazy_unary | combined | 3599081.50 | 3989702.00 | 41770.00 | 0.922 (0/6) | 86.325 (6/6) | 96.025 (6/6) |
| ABC | pairs_explicit | build | 347320.00 | 343600.50 | 443236.00 | 0.999 (3/6) | 0.777 (1/6) | 0.778 (0/6) |
| ABC | lazy_pair | public | 863461.00 | 964731.50 | 869081.00 | 0.895 (0/6) | 0.994 (1/6) | 1.112 (6/6) |
| ABC | lazy_many | combined | 634966.00 | 644351.00 | 673296.00 | 0.987 (0/6) | 0.942 (0/6) | 0.956 (0/6) |

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BCD | all_6 | build | 316.76 | 370.35 | 359.41 | 0.850 (0/6) | 0.881 (0/6) | 1.034 (6/6) |
| BCD | pairs_explicit | build | 342171.00 | 431366.00 | 212685.00 | 0.793 (0/6) | 1.637 (6/6) | 2.040 (6/6) |
| BCD | pairs_explicit | combined | 402876.00 | 501026.00 | 271406.00 | 0.811 (0/6) | 1.490 (6/6) | 1.839 (6/6) |
| BCD | lazy_pair | public | 962347.50 | 871367.00 | 64415.00 | 1.107 (6/6) | 14.934 (6/6) | 13.460 (6/6) |
| BCD | lazy_pair_explicit | public | 961772.00 | 857482.00 | 58495.00 | 1.122 (6/6) | 16.451 (6/6) | 14.706 (6/6) |
| BCD | lazy_many | combined | 635971.50 | 668181.50 | 689116.50 | 0.946 (0/6) | 0.920 (0/6) | 0.973 (1/6) |
| BCD | lazy_many_explicit | combined | 630352.00 | 604276.00 | 621176.00 | 1.067 (5/6) | 1.035 (6/6) | 0.961 (2/6) |

C removes the default range allocation, but explicit pair construction
regressed against B in every round of both ABC and BCD. D exploits
the consecutive suffix in lexicographic pairs. For a fixed left index
the next run extends at most to the end of the right order. If the batch
fills first, the next batch resumes inside that same suffix. Looking up
both positions in the supplied order preserves permutations. D reversed
the explicit pair loss in every BCD round, and generated pairs also
showed large delivery gains. The narrow
exhaustive control and the default higher-arity workload both retained
losses against B. D won 41 of 52 paired medians against B and 28 against C.
These counts weight each timed cell equally, regardless of duration.

### Resource preflight

E preflights the arities that can produce descriptors and reserves
capacity for their metadata. It checks an upper bound on descriptor
words, computing a capped sum if necessary to preserve overflow
precedence. This study measures ordinary overhead and rejection on
bounded fixtures. It does not allocate millions of metadata entries
or inject allocation failures.

`regular` uses 1,024 default features and up to 32 candidates per arity
through five. `explicit` provides the same ascending order as an input
slice. `unranked_reject` requests as many as 20 million pairs from
65,536 features and must hit the unranked storage guard.

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ADE | all_6 | build | 328.32 | 358.83 | 300.39 | 0.914 (0/6) | 1.098 (6/6) | 1.192 (6/6) |
| ADE | all_6 | detached | 486.72 | 506.72 | 511.41 | 0.962 (0/6) | 0.951 (0/6) | 0.989 (2/6) |
| ADE | regular | build | 1006.72 | 485.31 | 439.14 | 2.067 (6/6) | 2.301 (6/6) | 1.109 (6/6) |
| ADE | regular | combined | 1314.69 | 745.31 | 704.67 | 1.766 (6/6) | 1.860 (6/6) | 1.059 (6/6) |
| ADE | explicit | build | 963.59 | 908.36 | 857.41 | 1.063 (6/6) | 1.120 (5/6) | 1.051 (5/6) |
| ADE | wide | build | 1397349.00 | 195.00 | 190.00 | 7198.205 (6/6) | 7045.995 (6/6) | 1.000 (2/6) |
| ADE | pairs_explicit | build | 344889.50 | 221225.00 | 214745.00 | 1.592 (6/6) | 1.614 (6/6) | 1.023 (5/6) |
| ADE | lazy_pair | combined | 861254.00 | 64485.00 | 64374.50 | 13.353 (6/6) | 13.415 (6/6) | 1.002 (3/6) |
| ADE | lazy_many | combined | 640714.50 | 701830.00 | 700070.00 | 0.916 (1/6) | 0.917 (1/6) | 1.001 (3/6) |
| ADE | unranked_reject | reject | 70345.00 | 50.00 | 60.00 | 1403.100 (6/6) | 1169.250 (6/6) | 0.833 (0/6) |

E won 48 of 52 paired medians against A and 33 against D. The change
reduced metadata allocation on the regular case and made the narrow
exhaustive build cheaper than A. Detached delivery on the same narrow
case still lost all six rounds against A. The unranked rejection took
10 ns longer at the median than D. The generated higher-arity case
continued to regress against A despite cheaper construction.

### Allocation observations

A separate single-threaded executable wraps Rust's `System` allocator,
counts successful requests with relaxed atomics and checks two identical
calls after warmup. Allocation and deallocation counts must balance.
Allocated bytes plus new reallocation sizes must equal released bytes
plus old reallocation sizes. Each cell shows **requests/gross bytes**,
including reallocations at the full new size. Parsing, setup and output
are excluded. Gross bytes measure neither peak live storage nor bytes
copied. The timing binaries contain no counter instrumentation.

| Run | Case | Phase | Counter | X | Y | Z |
| --- | --- | --- | --- | ---: | ---: | ---: |
| ABC | wide | build | alloc | 12/8002168 | 11/4002152 | 8/2136 |
| ABC | regular | build | alloc | 16/13704 | 15/9592 | 11/5472 |
| ABC | lazy_unary | build | alloc | 7/8389180 | 7/8389180 | 5/544 |
| ABC | lazy_unary | combined | alloc | 138/12583592 | 138/12583592 | 135/4194924 |
| ABC | lazy_pair | validate | alloc | 0/0 | 0/0 | 0/0 |
| ABC | lazy_pair_explicit | validate | alloc | 2/264 | 2/264 | 2/264 |

| Run | Case | Phase | Counter | X | Y | Z |
| --- | --- | --- | --- | ---: | ---: | ---: |
| ADE | wide | build | alloc | 12/8002168 | 8/2136 | 8/2016 |
| ADE | regular | build | alloc | 16/13704 | 11/5472 | 9/4632 |
| ADE | regular | combined | alloc | 22/15920 | 17/7688 | 15/6848 |
| ADE | lazy_pair | build | alloc | 7/8768 | 5/548 | 5/308 |
| ADE | lazy_many | build | alloc | 9/1928 | 7/1528 | 5/928 |
| ADE | lazy_unary | build | alloc | 7/8389180 | 5/544 | 5/184 |
| ADE | lazy_unary | combined | alloc | 138/12583592 | 135/4194924 | 135/4194564 |

### Two-stage screened preparation

ACD exercises `prepare_continuous_execution_for_feature_orders` with
the empty-slice routing of the ordinary non-graph Python bridge. One
call receives unary IDs and no higher IDs. The next receives no unary
IDs and the screened higher order, with unary work disabled. Both use
the Rust API directly, without Python FFI, graphs, ranking or permutations.
These are explicit feature slices. The identity-order shortcut cannot
be assumed to apply to this path.

The test uses `ScreeningOrder` with seed 201, width-limited and
cap-limited unary inputs and synthetic binary64 strengths
`(73 × feature_id + 17) mod 97`. Ties are intentional. The oracle
uses CPython's seeded shuffle, stable descending selection from ascending
IDs, the next shuffle and ordered combinations. The Rust worker compares
both preparations with a recomputed selection, checks result capacities
and offsets, overwrites the input IDs, drops the request and visits
every batch. All these stages use materialized descriptors.

The first five phases exclude order construction. `unary`, `higher`
and `split` prepare the first, second or both stages. `public` traverses
both prebuilt plans with 4,097-word batches. `combined` prepares and
traverses both. `synthetic` includes order creation, mock score generation,
sorting, screening and both preparations, excluding descriptor traversal.
The raw case tuple is width, maximum arity, per-arity cap and screened
pool length. The 11 shapes yield 66 timed cells.

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACD | tiny | synthetic | 3485.70 | 3435.45 | 3431.47 | 1.016 (6/6) | 1.017 (6/6) | 1.002 (5/6) |
| ACD | capped | combined | 2701.88 | 2811.88 | 2653.12 | 0.968 (1/6) | 1.028 (5/6) | 1.056 (5/6) |
| ACD | narrow_pairs | combined | 1834.03 | 1931.25 | 929.06 | 0.948 (0/6) | 1.974 (6/6) | 2.077 (6/6) |
| ACD | pairs128 | combined | 19490.00 | 22550.00 | 9062.50 | 0.864 (0/6) | 2.150 (5/6) | 2.485 (6/6) |
| ACD | pairs512 | synthetic | 427589.00 | 472903.50 | 284879.00 | 0.901 (0/6) | 1.520 (6/6) | 1.735 (6/6) |
| ACD | pairs1024 | public | 244174.00 | 244884.00 | 245164.00 | 0.998 (2/6) | 0.995 (1/6) | 0.998 (3/6) |
| ACD | pairs1024 | combined | 2057403.00 | 2380072.50 | 1470605.50 | 0.866 (1/6) | 1.363 (5/6) | 1.508 (6/6) |
| ACD | pairs1024 | synthetic | 1794474.50 | 2138688.50 | 1179336.50 | 0.845 (0/6) | 1.547 (6/6) | 1.807 (6/6) |
| ACD | triples | higher | 669728.00 | 769127.50 | 770268.00 | 0.876 (0/6) | 0.871 (0/6) | 0.977 (2/6) |
| ACD | triples | split | 664722.50 | 758832.00 | 770932.50 | 0.872 (1/6) | 0.866 (1/6) | 0.985 (0/6) |
| ACD | triples | public | 102829.50 | 102879.50 | 102794.50 | 1.001 (4/6) | 1.001 (4/6) | 0.999 (2/6) |
| ACD | triples | combined | 459943.00 | 872317.50 | 895087.50 | 0.522 (0/6) | 0.501 (0/6) | 0.974 (1/6) |
| ACD | triples | synthetic | 679298.00 | 769147.00 | 780037.50 | 0.883 (0/6) | 0.868 (0/6) | 0.992 (3/6) |
| ACD | wide | split | 100154.50 | 48250.00 | 48249.50 | 2.082 (6/6) | 2.077 (6/6) | 0.997 (1/6) |
| ACD | wide | synthetic | 651903.00 | 601758.50 | 607183.50 | 1.084 (4/6) | 1.075 (5/6) | 0.996 (2/6) |

D improved 53 of 66 paired medians over A. For width 1,024 with every
pair selected, the synthetic phase favored D in six rounds while prebuilt
delivery showed little difference. At width 65,536 with only 12 screened
features retained, the larger split-only gain shrank when including the
selection work.

The `triples` case admits all 4,560 pairs and 142,880 triples at width
96. Higher preparation, combined traversal and synthetic selection with
preparation all lost to A in six of six rounds. Traversal of prebuilt
plans barely changed. The separate phase timings are **not additive**.
In particular A's combined time was below its higher-stage time alone.
These observations warrant isolating higher-order emission and allocation
effects before drawing an instruction-level conclusion.

### Shared vectors and fixed-arity suffixes

The follow-up runs use the same Rust probes. EFG repeats the ordinary
cases and AFG repeats the screened ones. Both add all combinations through
arity four at width 32 and through five at width 28. EFG also adds width
96 through arity three and two generated width-48 cases through arity
eight with a cap of 55,000 per arity. The latter deliver 1,704,192 words
in 4,097-word batches using default and rotated higher orders. EFG has
62 timed cells and AFG has 78. New shapes do not change the earlier
inputs, phases or repetition counts.

F retains an owned vector behind shared ownership. G resolves each fixed
prefix once and produces a contiguous run of final IDs. Partial runs end
at the cap or batch limit. The existing next-combination cursor advances
after each run if there are more rows. Higher arities above eight retain
the general cursor. Controls include explicit high arities through 12.
The extra fixed-size instantiations trade code space for less work per
descriptor.

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EFG | all_6 | build | 298.52 | 301.84 | 242.77 | 0.996 (2/6) | 1.230 (6/6) | 1.243 (6/6) |
| EFG | regular | combined | 712.34 | 677.34 | 467.81 | 1.065 (6/6) | 1.521 (6/6) | 1.441 (5/6) |
| EFG | pairs_explicit | build | 205895.00 | 15280.00 | 17265.00 | 13.474 (6/6) | 11.974 (6/6) | 0.889 (1/6) |
| EFG | eager_cut | build | 961985.00 | 64615.00 | 60155.00 | 15.055 (6/6) | 16.068 (6/6) | 1.075 (6/6) |
| EFG | lazy_pair | public | 63300.00 | 66535.00 | 63590.00 | 0.951 (0/6) | 0.996 (0/6) | 1.046 (5/6) |
| EFG | lazy_pair | cold_materialize | 930355.00 | 64595.00 | 60695.00 | 14.087 (6/6) | 15.328 (6/6) | 1.073 (6/6) |
| EFG | lazy_pair_tiny_batch | combined | 93705.00 | 82070.00 | 100865.00 | 1.143 (6/6) | 0.930 (0/6) | 0.815 (0/6) |
| EFG | lazy_pair_explicit | detached | 54875.00 | 62060.00 | 62675.00 | 0.884 (0/6) | 0.875 (0/6) | 0.990 (0/6) |
| EFG | lazy_many | combined | 693580.50 | 681600.00 | 141185.00 | 1.016 (4/6) | 4.909 (6/6) | 4.814 (6/6) |
| EFG | lazy_many_explicit | combined | 603615.00 | 635830.00 | 161980.00 | 0.955 (0/6) | 3.735 (6/6) | 3.894 (6/6) |
| EFG | triples | build | 657360.00 | 317100.00 | 53490.00 | 2.124 (6/6) | 12.266 (6/6) | 5.824 (6/6) |
| EFG | quartets | build | 221965.00 | 109750.00 | 28375.00 | 2.027 (6/6) | 7.815 (6/6) | 3.856 (6/6) |
| EFG | quintets | build | 441620.00 | 403015.00 | 91010.00 | 1.092 (6/6) | 4.840 (6/6) | 4.410 (6/6) |
| EFG | lazy_eight | combined | 1014375.00 | 1031160.00 | 209470.00 | 0.977 (2/6) | 4.861 (6/6) | 4.824 (6/6) |
| EFG | lazy_eight_explicit | combined | 833690.00 | 927170.50 | 239500.00 | 0.902 (0/6) | 3.458 (6/6) | 3.642 (6/6) |

G improved 42 of 62 paired medians against E and 44 against F. At
width 48 both default and permuted generated descriptors benefited
through arities seven and eight. A cost remains with small pair batches.
The 257-word `lazy_pair_tiny_batch` case requires over 4,000 allocations.
Combined delivery lost all six rounds against both E and F. With normal
8,191-word batches, explicit pair delivery from a detached source was
also slower than E, with most of that difference already present in F.
The counts alone cannot establish the cause. Even the timing of an
unchanged path can move when the linked code layout changes.

| Run | Case | Phase | Counter | X | Y | Z |
| --- | --- | --- | --- | ---: | ---: | ---: |
| EFG | unary_1 | build | alloc | 7/212 | 7/228 | 7/228 |
| EFG | wide | build | alloc | 8/2016 | 8/1272 | 8/1272 |
| EFG | regular | build | alloc | 9/4632 | 9/2736 | 9/2736 |
| EFG | pairs_explicit | build | alloc | 10/2097636 | 10/1049084 | 10/1049084 |
| EFG | eager_cut | build | alloc | 8/8388964 | 8/4194684 | 8/4194684 |
| EFG | triples | build | alloc | 10/3503352 | 10/1751952 | 10/1751952 |
| EFG | quartets | build | alloc | 10/1278564 | 10/639612 | 10/639612 |
| EFG | quintets | build | alloc | 9/4672088 | 9/2336464 | 9/2336464 |
| EFG | lazy_pair | cold_materialize | alloc | 8/8405360 | 8/4202880 | 8/4202880 |
| EFG | lazy_eight | combined | alloc | 429/6818380 | 429/6818380 | 429/6818380 |

On this host the 26 cells that materialize descriptors show a precise
change in requested bytes. For w logical words, the old inline
reference-counted allocation requested `16 + 8 × ceil(4w / 8)` bytes. F retains the vector and requests
40 bytes for its shared header. The change avoids a second descriptor-sized
allocation but costs 16 extra bytes when w = 1. The measured
number of requests stayed the same. F and G matched on request count
and gross bytes in all 62 cells. These sizes describe the observed
allocator requests on this target and toolchain rather than a portable
Rust layout contract.

| Run | Case | Phase | X ns | Y ns | Z ns | X/Y | X/Z | Y/Z |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AFG | tiny | public | 128.20 | 133.83 | 130.94 | 0.959 (0/6) | 0.978 (0/6) | 1.016 (6/6) |
| AFG | tiny | combined | 442.34 | 390.23 | 374.69 | 1.134 (6/6) | 1.142 (5/6) | 1.042 (4/6) |
| AFG | capped | combined | 2716.88 | 2555.62 | 1767.50 | 1.067 (5/6) | 1.533 (6/6) | 1.453 (6/6) |
| AFG | full | combined | 11892.50 | 9972.50 | 6368.75 | 1.192 (6/6) | 1.865 (6/6) | 1.564 (6/6) |
| AFG | narrow_pairs | combined | 1822.19 | 925.00 | 920.31 | 1.962 (6/6) | 1.971 (6/6) | 1.008 (5/6) |
| AFG | pairs128 | combined | 19590.00 | 8425.00 | 8392.50 | 2.329 (6/6) | 2.332 (6/6) | 1.003 (5/6) |
| AFG | pairs512 | combined | 478846.00 | 129200.00 | 129065.00 | 3.704 (6/6) | 3.703 (6/6) | 0.998 (2/6) |
| AFG | pairs1024 | public | 247095.00 | 246795.00 | 249680.00 | 0.998 (2/6) | 0.989 (0/6) | 0.990 (0/6) |
| AFG | pairs1024 | combined | 2066855.00 | 518430.50 | 518245.00 | 3.966 (6/6) | 4.005 (6/6) | 1.002 (4/6) |
| AFG | pairs1024 | synthetic | 2188575.00 | 284525.00 | 282395.00 | 6.897 (6/6) | 7.617 (6/6) | 1.008 (5/6) |
| AFG | clipped_pairs | combined | 54300.00 | 18105.00 | 18585.00 | 3.002 (6/6) | 2.980 (6/6) | 0.994 (1/6) |
| AFG | triples | higher | 757410.00 | 372680.00 | 139065.50 | 1.894 (6/6) | 5.053 (6/6) | 2.675 (6/6) |
| AFG | triples | public | 103275.00 | 105605.00 | 103570.00 | 0.994 (2/6) | 1.001 (4/6) | 1.005 (4/6) |
| AFG | triples | combined | 461705.00 | 493750.00 | 247020.50 | 0.930 (0/6) | 1.873 (6/6) | 1.968 (6/6) |
| AFG | triples | synthetic | 760705.50 | 437060.00 | 144005.00 | 1.625 (6/6) | 5.235 (6/6) | 3.044 (6/6) |
| AFG | quartets | combined | 164075.00 | 164395.00 | 96175.00 | 0.992 (2/6) | 1.704 (6/6) | 1.712 (6/6) |
| AFG | quintets | combined | 589890.00 | 604630.00 | 373200.50 | 0.984 (1/6) | 1.579 (6/6) | 1.623 (6/6) |
| AFG | wide | split | 100485.00 | 45535.00 | 44285.00 | 2.215 (6/6) | 2.274 (6/6) | 1.028 (6/6) |
| AFG | wide | synthetic | 702230.00 | 605245.50 | 617670.00 | 1.096 (5/6) | 1.090 (6/6) | 0.991 (2/6) |

In the screened probe G improved 71 of 78 paired medians over A and
54 over F. All 13 combined medians improved over A. The triple regression
seen in ACD reversed in this direct AFG comparison. The change was in
preparation. Traversal of prebuilt plans showed no similar gain, and
both the tiny and 1,024-column pair prebuilt cases lost all six rounds
against A. The widths, caps and measurement boundaries matter. These
runs provide no estimate of a typical dataset's analysis time.

#### Linked probe size

GNU `size -A -d` records individual sections. File sizes below include
the entire optimized host probe, Rust libraries and link overhead. In
both probes G added 12,736 bytes of `.text` over F. The full files grew
by 14,752 and 14,768 bytes respectively. The sections include benchmark
code. No disassembly, vector instruction counts or hardware counters
were captured in this study. Timing and size alone cannot establish
instruction-level causes. These standalone rustc builds establish no
production wheel, SDK or device binary size or release qualification.

| Probe | Source | File bytes | .text bytes |
| --- | --- | ---: | ---: |
| `EFG` | E | 2160208 | 322198 |
| `EFG` | F | 2161376 | 322358 |
| `EFG` | G | 2176128 | 335094 |
| `AFG` | A | 2146608 | 318278 |
| `AFG` | F | 2153664 | 323686 |
| `AFG` | G | 2168432 | 336422 |

## Replay and reproduction

From the repository root with Python 3.11 or newer, replay requires only
the standard library. It verifies [archive](raw.json.xz) and receipt
hashes, build metadata, expected streams, allocation balance, schedule,
worker bounds and summaries. Optional Git verification requires all seven
historical commits locally. Replay executes no archived code and cannot
independently prove wall-clock time.

```sh
study=docs/evidence/v1.1-planner-delivery
python3 -IB "$study/replay.py"
python3 -IB "$study/replay.py" --verify-git .
python3 -IB tests/release_measure/test_planner_delivery.py
```

The archive contains the original six JSON receipts, Rust probes, Python
drivers and selected resource guard fields. Original private launchers
are represented by their digests only. No binaries are included.

For **fresh measurements**, extract into a new private directory and review
the sources before execution. Use a quiet Linux host with these commits,
Rust 1.100.1 installed, Python 3.11+, taskset, GNU size, logical CPU 2 available,
executable tmpfs at `/tmp` with at least 2 GiB free and sufficient memory.
Honor shared-host resource guards. Run one study at a time.

```sh
out=$(mktemp -d)/probe
python3 -IB "$study/replay.py" --verify-git . --extract "$out"
nice -n 12 sh "$out/ABC/run.sh" "$PWD"
nice -n 12 sh "$out/followup/BCD/run.sh" "$PWD"
nice -n 12 sh "$out/followup/ACD/run.sh" "$PWD"
nice -n 12 sh "$out/followup/ADE/run.sh" "$PWD"
nice -n 12 sh "$out/followup/EFG/run.sh" "$PWD"
nice -n 12 sh "$out/followup/AFG/run.sh" "$PWD"
```

Each replacement wrapper writes a new `fresh.json` alongside the original
`recorded.json`. Compare source and case identities first. Expect different
launcher digests and retain the new measurements separately.
