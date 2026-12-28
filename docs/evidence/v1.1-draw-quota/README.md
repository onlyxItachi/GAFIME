# A worker-based reserve for Core permutation orders

Reserving space for two target orders per Rayon worker left more
column slots in **11 of 19 workloads**. In those 11, the earlier
target-first build took **1.115–5.149×** as long for a median warm
compiled analysis. The newer build used more peak memory in all seven
of these workloads measured in isolation.

Both builds shared a 16 MiB order budget between shuffled targets and
reusable feature columns. This historical Linux CPU experiment covers
two installed builds. It does not qualify another revision or change
a supported limit.

| Arm | Source | Planning rule |
|---|---|---|
| X | `ec23252c4e2c38845075dd9abfd6692d15dbe162` | [Reserve the entire target window first](../v1.1-draw-columns/README.md) |
| R | `736450288cf07c6c9ebb2ae879ae515f0447adc2` | Prefer room for two target orders per configured Rayon worker before sharing space with columns |

## Clock results

The unit is one public compiled analysis. Each process supplies the median
of its three warm samples. X and R show the separate medians across four
processes per arm in milliseconds. X/R divides those medians. Paired
takes the median over the four within-round ratios. Values above one
favor R. Wins count strict R wins in warm analysis. Eager, first compiled
analysis and analysis immediately after replacing the target give ratios
of arm medians. The summary includes the update call separately.

Each capacity triple gives target slots, the reserved column prefix and
the number of complete columns in that prefix. These are calculated
bounds assuming allocation succeeds. The installed driver records no
column hits or lease successes. Label order is precision, shape and
metric schedule, omitting the signal prefix.

| Group | Case | X slots | R slots | X warm ms | R warm ms | X/R | Paired | Wins | Eager | First | After |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| signals | mixed fixed default | 25/6/6 | 25/6/6 | 0.9713 | 0.9627 | 1.009 | 1.007 | 2/4 | 0.851 | 0.642 | 1.287 |
| signals | mixed screen default | 25/6/6 | 25/6/6 | 2.7599 | 2.7716 | 0.996 | 1.012 | 3/4 | 1.065 | 0.905 | 1.018 |
| signals | mixed default default | 25/6/6 | 25/6/6 | 5.3907 | 5.2388 | 1.029 | 1.027 | 4/4 | 1.375 | 1.304 | 1.131 |
| signals | mixed masked default | 25/6/3 | 25/6/3 | 4.4495 | 2.7700 | 1.606 | 1.612 | 3/4 | 1.054 | 0.990 | 1.529 |
| typen | fp32 fixed joint | 25/6/6 | 25/6/6 | 33.7596 | 32.1600 | 1.050 | 1.074 | 3/4 | 0.982 | 0.803 | 1.112 |
| typen | mixed fixed joint | 24/0/0 | 18/6/6 | 153.6777 | 36.9083 | 4.164 | 4.139 | 4/4 | 3.789 | 3.822 | 4.253 |
| typen | fp64 fixed joint | 24/0/0 | 18/6/6 | 157.4957 | 39.9481 | 3.943 | 3.974 | 4/4 | 3.716 | 3.986 | 3.769 |
| edge | mixed fixed default | 24/0/0 | 18/6/6 | 158.1969 | 39.0376 | 4.052 | 4.026 | 4/4 | 4.087 | 4.164 | 4.026 |
| last | mixed fixed default | 25/0/0 | 18/6/6 | 153.8460 | 37.3900 | 4.115 | 4.111 | 4/4 | 3.873 | 3.630 | 4.051 |
| eager | mixed default default | 25/6/6 | 25/6/6 | 113.6022 | 114.7621 | 0.990 | 0.974 | 1/4 | 1.070 | 1.069 | 0.945 |
| masked | mixed masked default | 25/3/2 | 22/6/3 | 192.5264 | 172.6635 | 1.115 | 1.109 | 4/4 | 1.111 | 1.162 | 1.160 |
| levels | mixed fixed rank | 25/3/3 | 22/6/6 | 99.3269 | 49.4369 | 2.009 | 2.007 | 4/4 | 2.019 | 2.077 | 1.999 |
| levels | mixed fixed mi | 25/6/6 | 25/6/6 | 32.4069 | 32.1002 | 1.010 | 1.009 | 2/4 | 0.953 | 0.984 | 0.879 |
| levels | mixed fixed fixed-joint | 25/3/3 | 22/6/6 | 117.3882 | 66.2843 | 1.771 | 1.810 | 4/4 | 1.949 | 1.964 | 1.656 |
| levels | mixed fixed fixed-mi | 0/0/0 | 0/0/0 | 13.3612 | 13.6229 | 0.981 | 0.985 | 1/4 | 0.947 | 0.939 | 1.025 |
| high | mixed fixed default | 14/0/0 | 8/6/6 | 311.6666 | 67.8182 | 4.596 | 4.599 | 4/4 | 3.710 | 4.453 | 4.364 |
| one | mixed fixed default | 14/0/0 | 8/6/6 | 569.6920 | 110.6444 | 5.149 | 5.055 | 4/4 | 4.695 | 4.849 | 4.745 |
| wide | mixed screen default | 24/0/0 | 18/6/6 | 310.0258 | 187.5161 | 1.653 | 1.658 | 4/4 | 1.617 | 1.635 | 1.621 |
| three | mixed fixed default | 25/3/3 | 22/6/6 | 83.0074 | 31.9537 | 2.598 | 2.617 | 4/4 | 2.387 | 2.569 | 2.580 |

* **More column slots.** R won all 44 warm comparisons across the four
  rounds of these 11 workloads. They share 36 pairs of processes.
  Every ratio of warm medians remained above one after omitting any
  one round. First compiled and after-replacement analyses each gave
  44/44 wins. Eager analysis gave 43/44. R lost one eager round in
  **masked**. Compilation and the update call alone were mixed. In
  **typen** FP64, the median update rose from 271 to 752 µs.
* **Equal capacities.** R led in five of eight warm medians and 19/32
  comparisons. Warm medians favored X in screened **signals**, **eager**
  and fixed-width MI alone. In masked **signals**, X/R reached 1.606
  despite identical capacity. In **signals** the four separate resident
  analyses favored R by median, with 9/16 within-round wins.
  These results show why wall times alone cannot identify cache hits.
* **Variation.** For **high** the fourth warm pair gave X/R of 8.944.
  X took 608.3 ms in that round compared with 299.9 ms in the previous
  one. The ratio of medians with round four omitted is 4.435. All
  four rounds remain in the table.

## Process memory

Each entry is a median across four workers in KiB. Changes are R minus X.
The driver sampled the cumulative high-water mark before and after the
oracle, which performs extra analyses. GNU time sampled through process
exit. Its peak exceeded the driver's last sample in five workers.
Grouped cases share an address space and have no per-case RSS comparison.

| Group | Change before oracle | X after | R after | Change after | Change at exit |
|---|---:|---:|---:|---:|---:|
| edge | +6,102 | 92,872 | 98,974 | +6,102 | +6,102 |
| last | +5,354 | 94,872 | 100,226 | +5,354 | +5,354 |
| eager | -76 | 79,350 | 79,260 | -90 | -46 |
| masked | +1,058 | 93,982 | 95,162 | +1,180 | +1,180 |
| high | +6,728 | 110,924 | 117,652 | +6,728 | +6,728 |
| one | +5,374 | 104,566 | 109,940 | +5,374 | +5,374 |
| wide | +4,732 | 94,332 | 98,846 | +4,514 | +4,514 |
| three | +874 | 94,940 | 95,744 | +804 | +804 |

Among the seven single-case groups with more column slots, R's median
post-oracle peak rose by 804–6,728 KiB. The increase appeared in 27
of 28 individual pairs. In **three** round three, R used 676 KiB less.
The 16 MiB allocation rule limits retained orders. RSS includes other
workspaces, allocation history and the Python process.

## What qualifies for reuse

At R, `crates/gafime-cpu/src/kernels/precision/draw.rs` defines
`DrawOrderBudget::sharing_plan`. One order costs the row count times
four bytes for FP32 Spearman ranks or eight for mixed and FP64 ranks,
plus one byte if adaptive mutual information (MI) labels are requested.
Fixed-width MI uses no order bytes. Neither Pearson nor R² adds any.

All measured requests have 25 permutations in one window. For an order
of D bytes, X first tries to keep room for all 25. R reserves
`min(25, 2 × Rayon threads)`. In each arm subtract the reserved bytes
and the 24-byte table owner from 16,777,216. Divide the nonnegative
balance by D + 80, round down and cap the prefix at the input width
and 4,096. The [64-bit Rust 1.100.1 probe](../v1.1-draw-columns/layout.txt)
measured the unchanged table and slot types. These charges do not
bound all temporary storage or the process high-water mark.

If the table fits, R uses the space remaining after the actual prefix
charge for as many target orders as fit, up to 25. If no table fits,
allocation fails, or a finite resident target cannot be identified,
the original target budget remains in force. Zero order bytes disable
both. A target limit below 25 uses atomic leases. The reserve is a
planning preference. Nested tasks can keep more orders alive than
there are workers. A draw without a lease can order its target locally.
The historical `eligible` field tests whether all target orders alone
fit with a positive width and a complete target. It does not predict
the column prefix or actual lease use.

The two plans select different capacities on 11 of the 19 workload
rows. On the other eight, a difference in wall time cannot be attributed
to gaining more column slots. **high** and **one** differ in requested
worker count, yet both leave room for six columns and eight target orders
in R. Even at the largest positive D of 1,179,711 bytes, four reserved
orders plus six columns need only 11,797,614 bytes including headers.
The input width therefore caps R's prefix on every positive-width row.
These runs do not locate the point where a two-orders-per-worker
reserve starts to shorten that prefix. They cannot choose the best
reserve factor or establish behavior across multiple windows.

Only the original complete unary column of the matching Core matrix,
profile and length can populate its indexed slot, and the paired
population must remain complete. Columns are prepared lazily. A
constant can bypass ordering. A missing feature still occupies an index
in the prefix. It cannot shift another feature into its place.
Interactions, generated signals and bootstrap lack this reuse path.
Standalone Spearman needs target ranks to use the cached column.
Adaptive MI can consult a compatible column independently of target
availability. The table belongs to one maxT invocation and is released
before bootstrap. The counters in the recordings concern metric and
candidate table caches.

## Workloads and checks

Each group used six input columns, fixture seed 201 and the
[installed driver](../../../tests/release_measure/time_draw_axes.py) at
`5ed7b95ca41174b0245eacfb81ebe62f91e42131`. **signals** (1,025 rows)
and **eager** (16,387) include three bootstrap repeats. **signals**
also has separate resident-engine calls with input acquisition, hashing,
mutation and restoration. All other workers use one repeat with stability
disabled. **masked** and **three** have 65,537 rows, **last** 74,565,
**edge** and **wide** 74,566, and **high** and **one** 131,079.

These groups use a planted negative signal, permutation seed 7 and
ordered Pearson, Spearman, adaptive MI and R². A fixed family scores
six unaries. Screened cases add six pairs after selecting four input
features afresh for each target. The default shape uses all 15 pairs.
Masked inputs have missing values at strides 17, 31 and 43 in columns
1, 3 and 5. The first three indices in **masked** contain two complete
columns. The full prefix contains three.

**typen** and **levels** use 74,566 rows, six unaries and permutation
seed 201. **joint** requests Spearman and adaptive MI. **rank** and
**mi** use each metric alone. **fixed-joint** retains Spearman and
switches MI to fixed-width bins. **fixed-mi** uses just fixed-width MI.
In that last control all six observed scores, all reversed scores and
all 25 original null maxima have the typed +0 vector digests. Each
count is 25/25 and both public report hashes agree. This control
cannot demonstrate target freshness.

The 152 case records cover 19 group and workload combinations and
18 distinct numerical cases. The **high** and **one** groups share a
numerical case. Input, typed score table, ordered report, warning and
oracle fingerprints match across builds and rounds for each case.
Reversed-target results were compared with fresh uncached analysis and
the original target restored. A separate handle scored independently
shuffled original targets using the same installed scorer. The driver
checked inclusive maxima, typed add-one probabilities, signal decisions
and paired bootstrap summaries. Across workers this covers 3,800
shuffled analyses, 4,560 p-value checks and 6,912 bootstrap sample values.
The [earlier study](../v1.1-draw-columns/README.md#numerical-agreement)
describes those checks. Fingerprints preserve agreement without
independently deriving the scoring kernel's outputs.

## Launch record and replay

The original 112-line plan used one generator seeded with 1682792,
shuffling 14 groups in place before each of four rounds. Three groups
exceed the pinned driver's argument limits.
**thresh** and **unfav** request 186,301 and 350,115 rows respectively
against a limit of 131,079. **batches** requests 60 draws against an
allowed list ending at 33. The first attempted **thresh** command
followed 16 successes and failed at argument validation. Its wrapper
and failure metadata are kept separately in the [receipt](receipt.json).
All 24 planned positions for these groups are excluded. There is no
timing comparison from that failure. Only one excluded launch was attempted.
The other 23 excluded positions have no process observations.
The 72-worker continuation completed the 88 valid positions in order.
No other driver's results enter these tables.

Group order within a round follows the filtered plan, including forward
case order in odd rounds and reverse case order in even rounds. Arm order
is RX, XR, XR, RX. Cases within a worker share a process. **one** sets
`RAYON_NUM_THREADS=1`, the other groups set it to 2. Both keep affinity
to CPUs 2 and 3. The requested pool size does not measure simultaneous
work or pin the one-thread case to a single core.

The 88 successful jobs ran on December 28, 2026 from 03:07:41 to
04:03:56 UTC. Of 44 pairs, 39 had less than one second between the
first command ending and the second starting. The remaining gaps
were 299.4 s and 76.9 s in **levels** rounds one and three, 468.5 s in
**last** round two and 361.4 s and 543.0 s in **one** rounds three
and four. Other work could run between workers. Arm order is coupled
to round number. These pairs do not establish independent draws from
a stationary timing distribution.

The CPU supervisor used the shared workstation lock, nice level 12,
0.067 GiB disk and 3.94 GiB memory estimates and a 156-second timeout.
Initial one-minute load ranged from 1.55 to 2.83. Minimum sampled
available memory was 9.857 GiB. The environment used CPython 3.15.3,
NumPy 2.5.5, Polars 2.2.0, maturin 1.16.0 and rustc 1.100.1 on x86-64.
The [workers](workers.csv) include guard snapshots, UTC boundaries,
process identity, GNU time, exit code and JSONL digest.
[Samples](samples.csv) retain measured wall spans in ns. Work begins
with eager analysis, compilation and first analysis of the compiled
handle, followed by one discarded warm-up and three recorded calls.
Result checks and oracle calls are outside individual timed spans.
GNU time includes startup and checking. RSS in KiB is cumulative and
only compared in single-case workers.

The standard-library [replay](replay.py) reuses the prior X receipt,
layout, common fields, [numerical proofs](../v1.1-draw-columns/README.md),
result checks and log formatting. [Additional cases](cases.jsonl) hold
nine new invariant records. Nine others match the earlier column study.
All clocks are new, including 456 warm compiled samples and 96 warm
resident samples. The successful workers recover 328,381 JSONL bytes,
2,598 GNU time bytes and 81,667 original log bytes. Their 226 guard
records include 50 periodic snapshots. Run from this checkout with
Python 3.11 or later. The final command requires pytest.

```bash
d=docs/evidence/v1.1-draw-quota
python3 -I -B "$d/replay.py"
python3 -I -B "$d/replay.py" --schedule
python3 -I -B "$d/replay.py" --summary
python3 -I -B "$d/replay.py" --budget > quota-budget.jsonl
python3 -I -B "$d/replay.py" --restore new-directory
python3 -I -B "$d/replay.py" --check-raw new-directory
python3 -m pytest -q tests/release_measure/test_draw_quota.py
```

`--budget` recovers the successful jobs' chronological supervisor
records. The rejected attempt's two guard records are checked separately
against their own digest. Recovery reconstructs JSONL and GNU time
bytes plus the wrapper logs, replacing the runner directory with literal
`$CHECKOUT`. To restore original logs locally add
`--original-checkout PREFIX` with the historical directory. The raw
comparison checks original or portable bytes and rejects extra worker
records in the recovered directory. For fresh trials follow
the [isolated wheel and clock procedure](../v1.1-draw-columns/README.md#audit-and-reproduction)
using X and R above and the same driver revision. Use the new
`--schedule` to select worker, Rayon count and flags. Keep affinity
at 2,3 and use new output names. The schedules do not establish a
causal cost per retained column or a release-wide speedup.
