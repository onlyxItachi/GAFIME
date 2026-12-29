# CUDA MI96 scheduling on resident inputs

These two SM89 trials compare ten versions of the ordinary mixed-precision
mutual information kernel. Each trial has its own native and Skip controls.
The measurement starts with features, targets, means and descriptors on the
GPU. It ends when the event after a short batch of calls completes. This
isolates the cost of scoring a resident chunk. The measurements exclude
planning, input preparation, permutation generation and result transfers.

**Evidence boundary.** The recorded device was an NVIDIA GeForce RTX 4060
Laptop GPU, SM89, 24 SMs, driver 620.70.10, CUDA runtime 13.5 and NVCC
13.5.37. The host used G++ 15.2.0. Both trials ran on 29 December 2026 UTC.
The results support comparisons on this device and these deterministic
fixtures. They provide no release qualification, inference about other
devices, or end-to-end speedup. No production dispatch changes were made.

## Findings

**Skip led 24 of 32 shapes in the first trial.** Joint reconstruction
plus Skip had a slightly higher median relative to native, yet it beat
Skip directly in only 21 of 128 paired launch medians. Its median
Skip-to-candidate ratio was 0.9836. Y counting plus Skip won 10 of
128 such pairs. Neither count rewrite improved on Skip across this panel.

**Spread led 20 shapes in the second trial.** Fold3 had the highest
median ratio relative to native. In a direct comparison, Spread beat
Fold3 on 95 of 128 pairs with a median ratio of 1.0078. Fold3's advantage
was concentrated in the two fixtures with a midpoint. Against Fold, its
event ratios were 2.2896 on the three-class fixture and 1.8476 with one
rare midpoint. Each represents one shape. The balanced and many-class
medians for this same comparison were both within 0.1% of parity.

The table ranks native-relative event ratios by their median over 128 shape–launch pairs in each trial. Wall uses the same pairs. The two counts show how often the arm led all six by event ratio or lost to native in all four launches. The worst case uses the smallest shape median. Native has a ratio of one.

| Trial | Arm | Event | Wall | Led / 32 | Lost 4/4 | Worst event ratio | Shape |
|---|---|---:|---:|---:|---:|---:|---|
| d29e1 | joint_skip | 1.0446 | 1.0512 | 4 | 6 | 0.9656 | 131083×48×1 aligned |
| d29e1 | skip | 1.0385 | 1.0406 | 24 | 3 | 0.9881 | 1048583×8×1 balanced |
| d29e1 | y_skip | 1.0099 | 1.0141 | 0 | 8 | 0.9169 | 131083×240×2 many |
| d29e1 | native | 1.0000 | 1.0000 | 4 | 0 | 1.0000 | – |
| d29e1 | joint | 0.9834 | 0.9834 | 0 | 16 | 0.9542 | 131083×240×2 sparse |
| d29e1 | y | 0.9749 | 0.9754 | 0 | 20 | 0.9091 | 131083×240×2 sparse |
| d29f1 | fold3 | 1.1767 | 1.1872 | 4 | 1 | 0.9880 | 1048583×48×1 balanced |
| d29f1 | skip3 | 1.1019 | 1.0588 | 2 | 0 | 0.9799 | 1048583×8×1 sparse |
| d29f1 | spread | 1.0688 | 1.0653 | 20 | 3 | 0.9458 | 131083×48×1 rare |
| d29f1 | skip | 1.0541 | 1.0642 | 0 | 0 | 0.9752 | 1048583×48×1 balanced |
| d29f1 | fold | 1.0522 | 1.0573 | 5 | 1 | 0.9671 | 1048583×48×1 balanced |
| d29f1 | native | 1.0000 | 1.0000 | 1 | 0 | 1.0000 | – |

For `d29e1`, the leading arm set changed on 1/32 shapes when switching to wall time and on 7/32 shapes when omitting at least one possible single launch from the event calculation. For `d29f1`, the leading arm set changed on 2/32 shapes when switching to wall time and on 11/32 shapes when omitting at least one possible single launch from the event calculation.

These direct comparisons use their own within-cycle quotients. The many-class fixtures exercise fallback. A single midpoint can put individual candidates on different paths when their nonfinite X rows differ.

| Trial | Baseline | Candidate | Fixture | Shapes | Event median | Wall median |
|---|---|---|---|---:|---:|---:|
| d29e1 | skip | y_skip | balanced | 9 | 0.9741 | 0.9741 |
| d29e1 | skip | y_skip | many | 7 | 0.9673 | 0.9678 |
| d29e1 | skip | y_skip | interior | 1 | 0.9682 | 0.9682 |
| d29e1 | skip | y_skip | rare | 1 | 0.9775 | 0.9776 |
| d29e1 | skip | joint_skip | balanced | 9 | 0.9819 | 0.9813 |
| d29e1 | skip | joint_skip | many | 7 | 0.9865 | 0.9866 |
| d29e1 | skip | joint_skip | interior | 1 | 0.9877 | 0.9876 |
| d29e1 | skip | joint_skip | rare | 1 | 0.9895 | 0.9896 |
| d29f1 | skip | fold | balanced | 9 | 1.2274 | 1.2277 |
| d29f1 | skip | fold | many | 7 | 1.0000 | 0.9996 |
| d29f1 | skip | fold | interior | 1 | 1.0000 | 0.9999 |
| d29f1 | skip | fold | rare | 1 | 0.9897 | 0.9900 |
| d29f1 | skip | skip3 | balanced | 9 | 0.9990 | 0.9993 |
| d29f1 | skip | skip3 | many | 7 | 1.0006 | 1.0006 |
| d29f1 | skip | skip3 | interior | 1 | 1.6397 | 1.6381 |
| d29f1 | skip | skip3 | rare | 1 | 1.2898 | 1.2553 |
| d29f1 | fold | fold3 | balanced | 9 | 0.9992 | 0.9999 |
| d29f1 | fold | fold3 | many | 7 | 1.0004 | 1.0011 |
| d29f1 | fold | fold3 | interior | 1 | 2.2896 | 2.2853 |
| d29f1 | fold | fold3 | rare | 1 | 1.8476 | 1.8389 |
| d29f1 | fold | spread | balanced | 9 | 1.0571 | 1.0613 |
| d29f1 | fold | spread | many | 7 | 1.0005 | 1.0004 |
| d29f1 | fold | spread | interior | 1 | 0.9984 | 0.9983 |
| d29f1 | fold | spread | rare | 1 | 0.9878 | 0.9812 |

[All paired comparisons and all 32 shapes](RESULTS.md) include event and
synchronized wall time, within-trial comparisons of every arm pair, adverse
results, a 2% sensitivity check and resource records. Higher ratios favor
the named candidate. The median over shape–launch pairs gives every shape
equal weight. A real workload can weight these shapes quite differently.
The samples share a machine and deterministic inputs. The sensitivity
checks describe stability without assigning statistical significance.

## What ran

The immutable parent was SW1 at commit
`2d0980bd50dbde79e4856b442b68fc79566ec832`, tree
`879ccf8f404a4c42d27dfa84d3e2103ed9fcef21`. The experiment changes only
`src/cuda/precision_kernels.cu`, Git blob
`a4334f6483c55175e699cb73ef7c07ddaab5dc96`. Its original SHA-256 is
`8a69b3374a39fbfcc18172ad7a7ffc3ec5308a5dce0f9be28e0c354fe5f3d0dd`.
Each arm starts from the identical native bytes. The two generators pin
the final translation units. There is one copy of each generator and
one timing driver. The second driver changes only the label declaration
on line 29. The actual arm order in every recorded process was
`native skip y y_skip joint joint_skip` for `d29e1` and
`native skip fold skip3 fold3 spread` for `d29f1`. Replay reconstructs
both clients, checks them against their own seals and checks arm order
in all 34 process headers.

The two original generators are byte-pinned inputs stored as
[`dense29/generate.py.txt`](dense29/generate.py.txt) and
[`fold29/generate.py.txt`](fold29/generate.py.txt). Replay checks each
digest and runs the verified Python sources at their original relative
paths in a temporary directory. Formatting either input would break the
record of which generator produced the measured source.
The timing libraries for `native` and `skip` are shared across trials.
The measurements of those controls are separate.

| Trial | Arm | Count and finalization schedule |
|---|---|---|
| Both | `native` | SW1 atomics for X, Y and joint. Scan all 9,216 cells with 256 threads. |
| Both | `skip` | Native counts. When both endpoints exhaust Y, visit 192 possible cells in the original lanes. |
| `d29e1` | `y` | Reduce per-thread Y endpoint counters by warp, with up to 16 endpoint atomics per block. Keep interior Y, X and joint atomics. Scan all cells. |
| `d29e1` | `y_skip` | Y counting plus the two-column Skip traversal. |
| `d29e1` | `joint` | Joint atomics alone. Add a barrier, then derive both marginals in two passes over the joint histogram. Scan all cells. |
| `d29e1` | `joint_skip` | Joint reconstruction plus the two-column Skip traversal. |
| `d29f1` | `fold` | Repack the same 16 endpoint streams into lanes 0–15 of warp zero. |
| `d29f1` | `skip3` | Allow bin 48 too. Preserve native lanes and visit 288 possible cells, even when 48 is empty. |
| `d29f1` | `fold3` | Allow bin 48 and repack 24 ordered streams into warp zero. |
| `d29f1` | `spread` | Compute endpoint operands across 24 lanes per warp, then shuffle both operands into the original serial multiply-add streams. |

The second trial keeps native counts throughout. All variants require
static 96 bins, float storage with double accumulation and result,
a 256-thread one-dimensional block and at most `UINT32_MAX` input rows.
The SW1 launcher uses dynamic arity for this static bin count. The native
128-thread path and other precisions and bin counts keep their original
algorithm. The experimental changes add no public API, persistent buffer
or shared array. They can change code generation on paths that take the
original algorithm. Each arm retains 37,940 static shared bytes for this
function. The device reported 102,400 shared bytes per SM, enough for
at most two such blocks before other constraints. Occupancy and dynamic
instruction counts were not measured.

The ordinary planner at this revision selects 96 bins only with sufficient
ceiling and at least 73,728 samples. See
`crates/gafime-orchestrator/src/plan/combos.rs` lines 168–203 and 699–714.
The driver invokes the payload's kernel table directly. Small controls
can force MI96 below the adaptive threshold. The driver bypasses host
constant-target shortcuts and the public descriptor and graph caches.

## Why the schedules preserve the operations

SW1 lines 850–990 form extrema, counts and bins for rows where both the
interaction and target are finite. They return positive zero for too few
pairs or an axis with no span. Bins use storage arithmetic, including the
native zero-bin treatment of NaN scaled coordinates. The sparse gate runs
after the histogram barrier. Both Y endpoints must be populated. Their
widened sum must equal the candidate's valid count, also including
`hist_y[48]` for the three-column gate. Exact nonnegative integer mass
proves that every omitted column is empty. The middle bin is optional.
Each partial sum that contributes to a retained count combines disjoint
subsets of the valid rows and fits in 32 unsigned bits. Results in lanes
outside the surviving half of a shuffle step never feed the retained root.
One warp per X residue sums three cells per lane in each of 12 iterations.
For Y, each of 96 threads sums one column. A final barrier publishes the
reconstructed marginals.

Testing target labels globally would miss cases where a nonfinite
interaction drops a rare class, or overflow of a float span maps two
finite extremes into bin zero. A third raw value can also share an endpoint
bin. An interior value in bin 47 or 49 requires the dense path even for Skip3 and
Fold3. The model includes these cases, signed zero and the smallest float
subnormal. Each timing fixture is generated by [client.cpp](client.cpp)
with seed 201. The `interior` fixture has three evenly repeated classes,
`rare` adds one midpoint and drops it for odd feature indices,
`many` uses a fine random grid and `hot` concentrates X at zero.

For linear cell `q = 96*x + y`, native lane `q mod 32` and native warp
`floor(q/32) mod 8` determine the owner. With columns 0, 48 and 95 the
lanes are 0, 16 and 31. Their first X in warp `w` is respectively
`3*w`, `3*w+5` and `3*w+2` modulo eight, since three is its own inverse
modulo eight. The next X advances by eight. Every stream has 12 possible
terms in increasing X order.

The native shuffle offsets 16, 8, 4, 2 and 1 combine nonempty streams as
`(Y0 + Y48) + Y95` within each warp. Eight roots then combine at offsets
4, 2 and 1. Fold3 places Y0 in lanes 0–7, Y95 in 8–15 and Y48 in 16–23.
The first two offsets now construct the same eight roots before the last
three offsets. Fold omits the Y48 band. All lanes still enter the original
reductions and barriers. Spread uses two half-warps per warp. Only 12
sources per half can read a cell. All lanes participate in each full-mask
shuffle. Lanes 0 and 31 keep the resulting streams. A positive joint
count implies both marginals are positive. Empty cells supply zero
operands. No speculative out-of-range shared read is needed.

The live terms have strictly positive, finite operands for the log
ratio. With the row cap, positive probabilities are at least
`1/(2^32−1)`. Structural zero additions leave nonzero finite results
unchanged. The unchanged correction, comparison and normalization on
SW1 lines 1049–1097 produce positive zero for a clamped score. The model
retains the ordered multiply-add operands and the exact addition tree
after pruning structural zeros. Its equality extends to sparse subsets
by pruning the same cells on both sides. It assumes identical elementary
operations, rounding and contraction choices. Compiler decisions and
device log implementation remain physical verification questions.

[The bounded model](schedule.py) checks all potential cells and 49,152
small-support predicates. It includes two counterexamples to tempting
shortcuts. The counts below use `(X bin, Y bin, count)`. Raw X can equal
its bin except that the upper endpoint is 96. Raw Y is 0, 0.5 or 1.

* Swapping the Y48 and Y95 streams in Fold3 changes the normalized score
  from `0x1.a140d985bc2dcp-1` to `0x1.a140d985bc2ddp-1` for
  `(0,0,49460) (2,95,21904) (5,48,7101) (95,95,9993)`.
* Shuffling a pre-rounded product instead of preserving both operands
  changes a fused sum's score from `0x1.b84697c92cf3ap-1` to
  `0x1.b84697c92cf39p-1` for `(0,0,8681) (8,0,76675) (95,95,33742)`.

Each change can flip an inclusive comparison at a tie. These synthetic
binary64 examples use 100-digit decimal logs rounded to binary64 and
one rounding of exact rational multiply-adds for the fused reference.
They show sensitivity to a source rewrite. They do not record a GPU
mismatch or prove equality for every compiler.

## Correctness and timing protocol

Each 108-case gate compares output bytes from all six arms in eager and
captured execution with that trial's native eager reference. It checks
duplicate metrics, poisoned unrelated slots, guards at both ends, finite
scores, sign bits and unchanged inputs. The descriptor offset is three.
The tested arities are 1, 2 and 5. The controls cover ragged row counts,
the adaptive boundary, a 128-thread launch on the same device, FP32 and
FP64, dynamic 31 bins, other static bins, repeated descriptors, extremes,
overflow, nonfinite masks and collapsed axes. Each gate sampled 448
mixed outputs against a host count and long-double log-ratio oracle.
299 samples had endpoint-only Y with both endpoints represented. The
maximum absolute error was `2.4608678809989737e-16` against a `2e-13`
bound. The host error tolerance applies only to that independent check.
The GPU comparisons required equal bytes.

Five balanced cases additionally reused a captured graph while changing
the target from endpoints to a distribution with a midpoint and back.
The scores had to change on the update. Bin 48 stays admissible to
Skip3 and Fold3, so this update leaves their sparse gate open. Independent
many-class inputs cover fallback. A captured update to an off-center
interior bin, failed-update recovery, permutation prefix maxima and
selection decisions remain outside these controls. The receipts contain
gate summaries and reference hashes. Raw output arrays were compared
by the live driver and were not retained for offline re-comparison.

Per trial, four groups of eight shapes were measured in four separate
process launches per group. Group order was `0132`, `1203`, `2310`,
`3021`. Odd launches reversed case order. Each shape ran three warmup
calls per arm after an untimed parity check. Each of six cycles started
from the order `015243`, reversed on odd launches, with the cycle and
launch indices added modulo six. Every arm occupies every position once
and every ordered pair occurs once at adjacent positions within cycles.
The first or last position of adjacent cycles is outside that balance.

Each interval contains three calls for at least 500,000 rows or width at
least 192, otherwise eight. This gives 4,608 intervals and 23,904 timed
calls per trial. CUDA events surround the launches on one nonblocking
stream. A host steady clock spans start-event submission through stop-event
synchronization. The output is poisoned before each interval and checked
for byte equality afterward. Individual calls overwrite the same buffer,
so the interval check sees its final contents. Before and after device
telemetry is retained per process. Clocks and background load can vary.
Case hashes and gate rows agree across the two trials. The analyses keep
their timings separate.

## Offline replay

Use Python 3.11 or newer with the standard library, including LZMA.
Run from this directory or invoke the scripts by their paths from any
working directory. No hardware, network, repository or build is needed
for the default checks.

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables
python3 -IB replay.py --csv
python3 -IB replay.py --list
python3 -IB replay.py --record d29f1/time-1-3.json
python3 -IB replay.py --client d29f1
python3 -IB replay.py --source fold3
python3 -IB replay.py --git REPO
```

The optional Git check requires the original SW1 object in a local
repository. The default replay regenerates the ten translation units,
checks driver and build links, validates the 216 gate rows and 9,216
timed intervals, then reproduces the tables. [Negative controls](checks.py)
reject drift in source, disassembly identity, trial, case, order, gates,
fixture hashes and durations. A synthetic reversal checks that paired
ratios survive a difference in the direction of two pooled medians.

The capsule `evidence.json.xz` has SHA-256 `1f6eebbe612dec76ef175a17dd41364607ef7d22eebd2efb0aa5e07f99add683`. It contains
a JSON mapping from record names to text, with one copy of SW1's native
translation unit, exact build records, seals, gate and timing receipts,
and compact inspection and guard summaries. Use `--record` to return
the original text bytes of a named record. The guard summaries retain
the original log digests, success codes, UTC windows and logged receipt
lines. The preliminary unlinked timing handle and a rejected Fold arm
failed before their respective successful builds. Their log hashes are
in `rejections.json`. Neither failure produced a measurement.

To reconstruct the experiment in a separate build, use the pinned tree,
replace only the named translation unit with `--source ARM` output and
follow `dense-ARM/build.json`. The recorded commands use symbolic path
roots. Configure from `src/cuda`, build the `gafime_cuda_v1` target, then
link [handle.cpp](handle.cpp) with the same kernel, launcher and CUDA
device-link objects. The private accessor only exposes the kernel table.
The build compared the full function-specific `cuobjdump -sass -fun`
output for the timing handle and payload library. The packet assembly
rechecked both files and their matching disassembly digests. Offline
replay checks the retained digests and metadata. It cannot re-disassemble
the original libraries because this packet ships no binaries.

For a new physical run use the corresponding `--client` output and
`TRIAL/seal.json` flags with headers from SW1. The original runner set
eager CUDA module loading, disabled the CUDA cache and used CPUs 2 and 3.
Pass `check 0 0` or `time GROUP LAUNCH` followed by the six access
library paths in the exact table order for that trial, using distinct
files for the six arms. The mixed static 96 symbol is recorded in
`inspection.json`. Recheck resource and disassembly equality on the
new build. The operational wrappers are represented by their hashes
and normalized build commands. Local paths, logs, payloads, hardware
access and credentials are unnecessary for replay.
