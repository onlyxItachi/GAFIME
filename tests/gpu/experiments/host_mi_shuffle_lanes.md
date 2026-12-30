# L34 · Why does four-way target shuffling lose ground on taller banks?

[TG32](cuda_mi_prefix_shuffle.md) changes the width of the inner loop
and the number of active draw buffers together. This host-only control
separates those choices. No engine, payload, pinned allocation or GPU is run.

Each staged arm copies the same four input vectors, seeds the same
streams and builds its task list **before** timing. Each task advances
one group by at most K descending Fisher–Yates steps. L is the number
of simultaneous streams sharing one reciprocal. A is the number of
active draws visited at each chunk before advancing to the next chunk.

| Arm | Draws grouped at a given prefix | After one chunk |
| --- | --- | --- |
| l1_a1 | 0 | Finish 0 before starting 1, then 2, then 3 |
| l1_a2 | 0 then 1 | Alternate chunks until both finish, then repeat for 2 and 3 |
| l1_a4 | 0 then 1 then 2 then 3 | Advance all four |
| l2_a2 | (0,1) | Finish both before starting (2,3) |
| l2_a4 | (0,1) then (2,3) | Advance all four |
| l4_a4 | (0,1,2,3) | Advance all four |

The same-width cases execute one linked segment function with the same
multiset of tasks, instruction source, address sequences per draw and
call count. Only task order changes. Each draw retains its own state.
There is no permutation schedule table beyond the small chunk list.
Every lane uses TG32's exact unsigned quotient correction and word exchange,
including self swaps. The gate checks every index and intermediate state
in separate audit specializations. All measured calls check final states
for staged arms, source preservation, guards and every output byte against
a full index/gather oracle. Special input words include signed zeros,
subnormals, infinities and several NaN representations.

## Planned comparisons

Primary at K=512, four draws. Compare paired worker medians separately
at each N and on each CPU and compiler.

- **l2_a2 / l2_a4** changes only group order. Compare 8,197 to 131,083
  rows. Divide the tall ratio by the short ratio within each
  worker before summarizing. A drop indicates a relative shift. A
  four-buffer slowdown at 131,083 rows requires a tall ratio below one.
  Use l1_a1 / l1_a2 and l1_a2 / l1_a4 as independent scalar controls.
- **l2_a4 / l4_a4** holds active draws at four. This contrast includes
  arithmetic sharing, instruction selection, call count, task-list size
  and the finer ordering within a chunk. Together the two main ratios
  multiply to l2_a2 / l4_a4 within a worker. Aggregate after pairing.
- **select2 / select4** uses TG32's original interleaved producers.
  These two clocks include the copies and on-demand seeding. Compare them
  only to each other. A divergent crossover cautions against transferring
  conclusions to TG32.

At N=2,049 and K=2,048 there is exactly one chunk. The gate requires
identical task lists at fixed lane width for these two-lane and scalar
controls. Use the paired differences there to estimate timing noise.
Treat forward and reverse copy launches separately as a recency check.

The first active prefix spans at most 4 × A × N bytes of target values.
At N=65,536 this is 512 KiB for A=2 or 1 MiB for A=4. The touched subset
evolves as prefixes shrink. Check the actual core's L1/L2 and shared L3
topology separately. Power-of-two and adjacent non-power-of-two sizes
probe alignment effects. All timed banks start four bytes past a page
boundary. Try K=2,048 separately for sensitivity to switching frequency.
If only exact powers of two lose, consider address conflicts. If l2_a2
and l2_a4 tie while l4_a4 slows, investigate generated code and spills.
A timing contrast alone cannot distinguish cache capacity, TLB behavior,
prefetch, outstanding misses, pre-copy recency or resource contention.

## Bounded Linux procedure

Use the same TG32 experiment headers as the chosen revision. Set `p` to
their directory, `out` to private scratch and `cpu` to an available logical
CPU. CUDA headers are required by the common fixture types. No SDK
libraries or CUDA execution are needed.

```sh
cxx=g++
"$cxx" -std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off \
    -Wall -Wextra -Werror -isystem "$CUDA_HOME/include" -I "$p" \
    "$p/host_mi_shuffle_lanes.cpp" -o "$out/lanes"
objdump -Cd -Mintel "$out/lanes" > "$out/linked.txt"
nice -n 12 taskset -c "$cpu" "$out/lanes" check
nice -n 12 taskset -c "$cpu" "$out/lanes" bench 0 512 > "$out/worker-0-512.jsonl"
```

Require the gate before timing. It also covers aligned starts, every draw
count through 20 near chunk boundaries, odd tails and the original 12-
and 15-draw shapes. Repeat with Clang and an untimed ASan/UBSan build
where available. Check the optimized linked non-audit segments for one
loop per width, divide and select lowering, spills and stores
between clock calls. Compiler barriers need not emit instructions. Record source, binary, toolchain, affinity, cache topology
and clock policy. Keep one pinned thread and respect the workstation
lock. Launch one fresh worker at a time and release the lock between
bounded slices. Start with a single worker under a 110-second supervisor.
Do not pool incomplete, contended or retried launches.

Use launches 0–7 per stratum. Odd launches reverse staging copy order.
Bit 1 reverses panel order and bit 2 shifts it by five places. The first
JSON line gives launch, logical CPU, K and arm names. Ten panels follow.
Each warms all arms then records 64 triples [zero-based arm, raw wall ns,
thread CPU ns]. An eight-row Williams square shifts the sequence
0,1,7,2,6,3,5,4 by launch plus row modulo eight. Hashes are FNV over
logical 32-bit input and gathered result words. No individual sample is
discarded. Preserve absolute medians, paired differences and ratios,
ranges, signed wins and wall/CPU gaps. Treat the CPU clock as a diagnostic
since it surrounds both wall reads. No dispatch rule follows from this
control alone.
