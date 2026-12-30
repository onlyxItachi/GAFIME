# Four host shuffles · How many buffers should stay active?

At 131,083 rows, advancing two buffers together and finishing them before
starting the next two consistently took less time than advancing all four.
The two variants called the **same linked two-lane loop** the same number
of times, with the same swaps in each draw. Only the order of the chunks
changed. This helps explain why interleaving more draws did not always help
in the [mixed MI96 bank study](../v1.1-mi96-draw-lanes/README.md).

## Separating two kinds of parallelism

A lane is a stream sharing a divisor with other streams in one loop
iteration. An active buffer is a draw being advanced before the scheduler
returns to the first draw. With four draws we can vary these separately.
We use the original descending Fisher–Yates order and deterministic
per-draw states. Each worker checks all final words and guards
against the index-and-gather reference. Staged runs also check terminal
states. The separate audit checks the selectors' states and intermediate
indices. Signed zeros, subnormals and nonfinite payloads are intentional.

For a fixed width of two, `l2_a2` finishes draws 0 and 1 before 2 and 3.
`l2_a4` alternates those pairs every 512 steps. All four initial copies
and seeds are prepared **outside** this staged clock. Each time covers four
draws on one pinned CPU, with no GPU, score or host-to-device copy. The
[procedure](../../../tests/gpu/experiments/host_mi_shuffle_lanes.md)
details the remaining controls.

## Elapsed time on one Ryzen AI 9 HX 370

The two times in each cell are µs for two and four active buffers, in that
order. Take each arm's median over eight trials per process, then the
median of eight independent processes. Ratios pair arms within a process
first. The final column divides the tall by the short ratio within each
worker before taking its median. A value below one favors the smaller
active set more strongly at the taller shape.

| Linux CPU | Compiler | 8,197 rows µs | Ratio | 131,083 rows µs | Ratio | Tall / short |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | GCC 15.2 | 41.84 / 42.135 | 0.9930 | 737.58 / 823.52 | 0.8950 | 0.9028 |
| 2 | Clang 22.1.6 | 40.05 / 40.47 | 0.9895 | 719.49 / 811.32 | 0.8871 | 0.8976 |
| 6 | GCC 15.2 | 65.50 / 66.06 | 0.9912 | 1,153.88 / 1,288.85 | 0.8966 | 0.9047 |
| 6 | Clang 22.1.6 | 62.31 / 63.06 | 0.9887 | 1,125.47 / 1,262.49 | 0.8914 | 0.9018 |

All 32 tall / short ratios were below one, with both initial copy
directions. The single-chunk 2,049-row control at chunk size 2,048 has
identical task lists. Its four median wall ratios ranged from 0.99956 to
1.00073. The 512-step series on CPU 2 with GCC shows a gradual separation.
The ratio goes from 0.994 at 32,771 rows to 0.964 at 65,536 and 0.916 at
98,317. Neighboring powers of two and odd sizes give similar tall ratios.

The question changes if we hold four buffers active and compare loop
widths. The four-lane loop won every matched tall worker, but
`l2_a4 / l4_a4` only reached 1.0074–1.0106 across the four strata.
That gain did not pay for activating all four buffers. At 8,197 rows the
width contrast reached 1.0641–1.0905.

## Transfer check with the original producer

The selector clocks include initial copies and seeding. The table gives
`select2 / select4` for these clocks only. Below one favors two lanes.

| CPU | Compiler | 8,197 rows | 131,083 rows |
| ---: | --- | ---: | ---: |
| 2 | GCC | 1.0686 | 0.9258 |
| 2 | Clang | 0.8596 | 0.7593 |
| 6 | GCC | 1.0684 | 0.9309 |
| 6 | Clang | 0.8604 | 0.7622 |

Both GCC strata favor four lanes on the small case. Clang favors two on
both shapes. A single machine-wide row threshold would miss the compiler
interaction. Keep the selector results distinct from the staged contrasts.
The [hardware-event study](../v1.1-mi-shuffle-counters/README.md) examines
the staged ordering effect with a separate instrumented executable.

## Reproduction and limits

See [offline replay](REPLAY.md) for the raw worker records, linked machine
code, admission decisions, checksums and all five derived tables. In
`pairs.csv`, select `clock=wall`, `tile=512` and the named arm pair.
Convert `a_ns` and `b_ns` to µs. Read the tall / short result from
`shifts.csv`. Keep the two CPUs separate. Each reports 1 MiB L2, with
different shared-cache and frequency contexts. Frequencies were not locked.

Of 72 attempts, seven exceeded the sibling-activity limit and one had a
major page fault. The remaining 64 workers supplied 40,960 paired wall
and thread observations. One admitted worker overlapped seven global
swap-ins. No admitted worker overlapped a swap-out. See the protocol
amendment for the conditioning change. This is a controlled comparison
on a shared workstation. It establishes no default change or device
performance claim.
