# Why did four active buffers cost more?

On a Ryzen AI 9 HX 370 the larger active set added **0.15–0.16 L2 data
request misses per swap** at 131,083 rows. The median change at 8,197 rows
was zero. The result held across two CPU placements, two compilers and
both initial copy orders. It supports a locality explanation for the
[ordinary clock study](../v1.1-mi-shuffle-lanes/README.md).

This experiment keeps the arithmetic loop two lanes wide in both arms.
Each call performs four independent shuffles. Both variants run the
same number of chunks and the same per-draw swaps. The two-buffer arm
finishes the first pair before starting the next. The four-buffer arm
alternates pairs after each chunk. Both initialize the same four buffers
before the staged measurement. Neither the copies nor the seed setup are
in the staged windows. The separate producer controls include both.

## Paired hardware observations

Each entry is the median of eight worker differences, four active minus
two active, divided by `4 × (N − 1)`. These are user-mode counts for a
host loop. The short and tall panels use 8,197 and 131,083 rows.

| Linux CPU | Compiler | Chunk | L2 miss / swap short | Tall | Cycles / swap short | Tall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | GCC 15.2 | 512 | 0 | 0.1528 | 0.056 | 0.832 |
| 2 | Clang 22.1.6 | 512 | 0 | 0.1574 | 0.069 | 0.898 |
| 6 | GCC 15.2 | 512 | 0 | 0.1601 | 0.052 | 0.848 |
| 6 | Clang 22.1.6 | 512 | 0 | 0.1548 | 0.069 | 0.889 |
| 2 | GCC 15.2 | 2,048 | 0 | 0.1518 | 0.015 | 0.834 |

All five L2 strata passed the sensitivity check below in all eight
launches for both misses and cycles. The median instruction change in
each column was zero. The largest absolute worker difference in retired
instructions per swap over these panels was 1/65,568. At 2,049 rows
and chunk 2,048 both arms have the same tasks in the same order. All
eight differences in median instructions and L2 misses were zero.
Cycle differences ranged from −120 to +219.5 per four shuffles.

## What can the events distinguish?

The [event map](../../../tests/gpu/experiments/host_mi_shuffle_perf.md)
is specific to AMD family 1Ah model 24h. We queried the host perf
catalog again after capture. Treat these as event counts, with no
conversion into DRAM bandwidth, stalled cycles or isolated latency.

On CPU 2 with GCC at chunk 512, the change in total demand fills was
actually **larger on the short panel** (+0.1983 versus +0.0649 per swap).
Local L2 fills accounted for the short increase. Subtracting local L2
fills from total demand fills within each window gives a different
picture. The change in this proxy for fills from elsewhere was zero
on short inputs and +0.1534 on tall ones, clearing the check in 8/8
launches. No events from separate runs were subtracted from one another.

The median tall L1 data TLB change was +0.0508 misses per swap. The
median change in L2 TLB misses requesting a page walk was zero.
The measured cycle difference also appeared in the separate reference
cycle group. The placement, prefetch behavior and clock frequency can
all matter. These measurements cannot assign the entire delay to L2.

The executed-divide event exceeded the simple loop count in the pilots.
Its tall-minus-short change did not consistently clear the check. Keep
architectural divides from the linked code separate from the PMU count
of executed operations. See the [protocol](raw/protocol.md).

## Sensitivity and exclusions

The active-set question was specified before the main run. This extra
sensitivity check is exploratory. We saw part of the first launch before
writing it. Take medians of eight windows per arm and the difference
within each launch. The reference is the largest of the empty-window
range and either arm's absolute difference between first- and second-half
medians. Divide each by the panel's swap count. Require the tall change
to exceed its own reference and the tall-minus-short change to exceed
both references added together. Each launch must clear both. This
checks consistency under an observed disturbance scale. It supplies
no confidence interval or causal proof.

We retained all 103 attempts. Seven exceeded the sibling activity
limit. One of the 96 admitted workers overlapped 12 global page-ins.
The admitted series had no swap-out. The reader checks 61,440 arm
windows and 7,680 empty windows. No tested subset count exceeded its
corresponding total. Use the ordinary run for timings. Instrumentation
and system calls can perturb the cache even with kernel events excluded.

## Reproduce

Read [REPLAY.md](REPLAY.md) for the six underlying tables, validation
and limits of the retained records. From this directory the following
also reconstructs [contrast.csv](contrast.csv) with Python 3.11+.
The last column gives the two-condition margin for each launch. The
minimum margin is positive only when all launches clear both checks.

```bash
set -o pipefail
python3 -IB contrast.py | cmp - contrast.csv
```

No production dispatch decision or device speedup follows from this
host-only experiment.
