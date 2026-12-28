# Where to spend the Core permutation order budget

At 233,009 rows, two workers and six complete features, a budget for
four target orders left space for only four feature orders. Reserving
two target orders instead let all six features keep their own ranks
and adaptive MI labels. The median warm compiled call fell from
**242.191 to 97.617 ms**. One more row cost the trial a column and
the corresponding time rose to **174.555 ms**. The nominal memory
limit was unchanged.

These installed Linux results measure the Core engines below. They
are local observations on one AMD Ryzen AI 9 HX 370 on 2026-12-28.
They do not qualify a general speedup or a peak process memory limit.

## What changed

Each trial had its own paired baseline F with [complete unary facts](../v1.1-unary-facts/README.md).
All trials use up to 16 MiB for shared order storage and live per-draw
orders. Matrix data, ordinary scoring scratch and report storage are
separate. Features outside the table still participate.

| Arm | Installed source | Change relative to F | Cases | Warm wins / pairs |
|---|---|---|---:|---:|
| F | `2151f4b72d6983fba4a859506f81f0c68d1e105f` | Reserve two shuffled orders per worker | — | — |
| S | `87052645d23cdcd70a7ece39eaaf1dd7751f7950` | Keep original target ranks if all columns and one extra slot fit | 9 | 28/36 |
| O | `1f8aa05def4a94f056ab080645d56ccf0d9994fe` | Reserve one shuffled order per worker | 7 | 25/28 |
| C | `127ceb7311c300a4faa3247a91cdea060276c7d2` | Explore compact doubled column ranks with temporary decoding | 14 | 49/56 |
| H | `79300e24be4ff08fb37abde64e778651c9b4a367` | Explore the exact mean of bounded complete ranks | 11 | 23/44 |
| P | `902d7aae39db61e7bac5b13df8a4f98618dc6206` | Combine O and S | 15 | 53/60 |

P is the policy under test here. Follow-up Core changes to that
measured source in this change set are tests. C and H remain separate
experiments. C reached 96.564 ms against its paired 271.482 ms on
233,010 mixed joint rows. H was close to even across these public
calls and regressed from 1.984 to 2.588 ms at 4,096 mixed rank rows.
Neither result establishes a default representation.

## The combined policy

The table gives the median across four process medians of three warm
`handle.analyze()` calls, in milliseconds. Each cell had two Rayon
workers unless marked. The ratio is the median of the four within-pair
F/P ratios. A win means strictly shorter elapsed time. Cells differ in
workload and the counts are descriptive.

| Profile and workload | Rows | F ms | P ms | Paired F/P | P wins |
|---|---:|---:|---:|---:|---:|
| FP32 rank + fixed MI | 190,644 | 134.034 | 86.540 | 1.559 | 4/4 |
| FP64 rank | 190,644 | 139.140 | 78.447 | 1.727 | 4/4 |
| Mixed rank | 190,643 | 122.269 | 85.516 | 1.400 | 4/4 |
| Mixed rank | 190,644 | 126.583 | 76.660 | 1.595 | 4/4 |
| Mixed rank | 233,008 | 220.267 | 96.301 | 2.267 | 4/4 |
| Mixed rank | 233,009 | 217.119 | 156.811 | 1.390 | 4/4 |
| Mixed rank | 233,010 | 221.844 | 162.684 | 1.359 | 3/4 |
| Mixed rank | 233,011 | 215.472 | 161.438 | 1.354 | 4/4 |
| Mixed rank + adaptive MI | 233,009 | 242.191 | 97.617 | 2.510 | 4/4 |
| Mixed rank + adaptive MI | 233,010 | 234.756 | 174.555 | 1.328 | 4/4 |
| Mixed rank + adaptive MI | 233,011 | 259.588 | 165.281 | 1.522 | 4/4 |
| Mixed partial rank + adaptive MI, one worker | 350,115 | 1,684.333 | 1,699.021 | 0.994 | 2/4 |
| Mixed rank, one draw | 128 | 0.062 | 0.065 | 0.961 | 2/4 |
| Mixed rank, ties, three draws | 4,097 | 0.609 | 0.599 | 1.017 | 2/4 |
| Mixed rank, planted screen, 33 draws | 65,537 | 246.962 | 219.853 | 1.079 | 4/4 |

The rank-only source slot disappears at 233,009 rows in this build.
Adaptive MI has a different byte cost and uses the observed order when
compatible. In the mixed adaptive control at 186,407 rows, O predicted
the same capacity as F and lost three rounds, 75.580 to 86.899 ms.
The capacity model assumes successful allocation and the measured
layout (24-byte table, 80-byte slot). It predicts space. It does not record
hits. Missing rows can prevent reuse even with space available.

P won 51/60 eager, 50/60 first compiled and 56/60 reversed-target
analysis pairs. The partial case lost all four eager pairs, 1,707.093
to 1,812.782 ms. The tied case also showed an eager cost, 1.523 to
1.602 ms. The largest case medians for process peak RSS were 159,704
KiB for F and 161,922 KiB for P in this panel. These include Python,
the off-clock checks and all other allocations in that process.

## Boundaries and replay

* Each worker used one case in a new isolated CPython 3.15.3 process,
  NumPy 2.5.5, CPUs 2 and 3, one or two Rayon threads and a cache of
  one. The recorded drivers require OpenBLAS and Polars limits of one.
  The campaigns shared the workstation and serialized heavy phases
  under a lock. There was no frequency lock or exclusive host.
* Each case ran four pairs in trial/F, F/trial, F/trial, trial/F order.
  Three pair gaps exceeded one second. They were S mixed rank 350,115
  rows with two workers (270.72 and 343.91 s) and O mixed joint
  350,115 rows with one (301.21 s). All P gaps were under 0.52 s.
  The first S launcher restarted after a missing build directory
  prevented the worker from starting. A maintainer pause interrupted
  round four of P mixed joint at 233,009 rows. We discarded the
  unfinished pair and reran both arms after reboot. The last 14 pairs
  ran in that second session. No pair spans the restart.
* The [fixture](../../../tests/release_measure/time_draw_axes.py)
  uses six inputs, 25 draws and one repeat unless indicated. The
  partial case removes different rows from two columns. The ties and
  planted cases include screening and six pairs. The planted case
  uses two repeats and a second permutation window. Feature inputs use
  seed 201. The planted case uses configuration seed 7. Its anchor
  passed with zero exceedances and p = 1/34 in both arms.
* The worker times eager analysis, compilation, first analysis, three
  warm analyses after one extra warm-up, target update and reanalysis
  separately. It checks results outside those clocks. It compares
  eager and compiled results, reversed targets against eager evaluation
  and restoration of the original target. It independently replays
  shuffled families with the existing [statistical checks](../../../tests/release_measure/draw_quota.py).
  This checks decisions against the engine on the same draws. It does
  not establish real-arithmetic exactness.
* Run `python3 -IB docs/evidence/v1.1-draw-layout/replay.py` from
  the repository with NumPy 2.5.5 to verify the archived receipts,
  regenerate the input hashes and print all timing cells. Each timing
  array gives the F median, trial median, median paired ratio and
  trial win count. The field names carry the units. The output also
  includes per-pair gaps and the capacity model where applicable.
  `orders.json.xz` holds 328 workers and `combined.json.xz` another
  120. Each includes plans, drivers, build and launch receipts,
  timings and results. Local root paths have been replaced with
  placeholders. The verifier never executes archived scripts.
* [replay.py](replay.py) binds each source, tree, wheel and extension.
  `variants.json.xz` stores the exact source deltas of S, O, C and P
  against `aeff77bdfe0d945d08d4d9e23b3aa9fe9136c268` and H against
  `77275a5326a348de278c83b1e0dff85daae31735`. To check a tree without
  touching your checkout, use an unused temporary index and compare
  the result below with the P tree in `BUILDS`. The same procedure
  applies to each variant with its listed base.

```sh
(
  set -eu
  d=$(mktemp -d)
  export GIT_INDEX_FILE="$d/index"
  git read-tree aeff77bdfe0d945d08d4d9e23b3aa9fe9136c268
  python3 -IB docs/evidence/v1.1-draw-layout/replay.py --patch P > "$d/change.patch"
  git apply --cached "$d/change.patch"
  git write-tree
)
```
