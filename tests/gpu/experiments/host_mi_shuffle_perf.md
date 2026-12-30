# L34 · Paired Linux counter diagnostics

Use this optional companion to [L34](host_mi_shuffle_lanes.md) to distinguish
loop work from changes in data reuse. The uninstrumented build remains the
only timing study. Use a separate executable, private output paths, a single
pinned CPU, the same shared workstation guard and one worker at a time.

```sh
p=tests/gpu/experiments
"$cxx" -std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off \
    -Wall -Wextra -Werror -isystem "$CUDA_HOME/include" -I "$p" \
    -DGAFIME_L34_PMU "$p/host_mi_shuffle_lanes.cpp" -o "$out/count"
objdump -Cd -Mintel "$out/count" > "$out/count.isa"
nice -n 12 taskset -c "$cpu" "$out/count" check
nice -n 12 taskset -c "$cpu" "$out/count" count 0 512 portable > "$out/portable-0.jsonl"
```

Run the gate first. It requires no perf access. Compare the linked non-audit
segments and selector loops with the timer's ISA. Record source and binary
digests, compiler, flags, kernel, CPU identification, affinity, SMT activity,
frequency policy and the local `perf list --details` mappings. Run each group
separately. Preserve the L34 panel and arm order, launches 0–7, K, copy
direction and compiler/CPU strata. Keep individual worker files distinct.
Interleave groups across launches if possible. No global counter or clock
settings need changing.

Every group includes user cycles and retired instructions. `portable` stops
there. `freq` adds generic reference cycles where implemented. `branch`
adds generic branch instructions and misses. The remaining groups use raw
core events restricted to AuthenticAMD family 1Ah model 24h. The numbers
below are event and unit mask in hexadecimal, from the study host's PMU
catalog. Recheck the mappings before interpreting another installation.

| Group | First additional counter | Second additional counter |
| --- | --- | --- |
| div | Executed divides d4/00 | Divider busy cycles d3/00 |
| l2 | Data-cache requests to L2 64/f8 | Data-cache request misses in L2 64/08 |
| tlb | L1 data TLB misses 45/ff | Of those, L2 TLB misses requesting a walk 45/f0 |
| fill | Demand data-cache fills 43/ff | Demand fills from local L2 43/01 |

The counters describe events. They cannot by themselves identify stalled
cycles or causal speedups. Division counts include execution effects.
L2 request status excludes L2 prefetch and may include traffic beyond demand
loads. Multiple loads can share a fill. TLB misses requesting walks do not
measure walk duration. Check for implausibly silent or inconsistent optional
events before making claims. A successful open alone does not validate them.

## Record boundaries

One pinned task owns a disabled event group with a pinned leader. Each sample
enables the group once and disables it once around the unchanged arm body.
Staging, schedule validation, postchecks and reading the group are outside.
Selectors still include the copy. Kernel and hypervisor work is excluded.
Raw wall and thread CPU clocks enclose the control calls and serve only to
find interruptions. Syscalls may perturb the caches even when excluded.
All event and scheduling fields are deltas of cumulative group reads.
There is no scaling, subtraction of overhead or reset between arms.

The JSONL header identifies `L34-pmu-1`, group, ordered event triples
`[name,type,config]` in Linux decimal encoding and ordinary L34 schedule
metadata. Each of the ten panels keeps the word hashes and 64 samples.

- Each sample is `[arm,wall_ns,cpu_ns,enabled_ns,running_ns,cycles,instructions,...]`.
- `empty` has eight arrays using the same fields with the arm omitted.
  Four empty windows precede panel warmup and four follow the last arm.
  Retain the first window and all outliers. Report overhead relative to the
  shortest real arm. Also check the same-task A/A at N=2049 and K=2048.
  These are within-process controls.

Require success, complete ordered records, matching IDs and positive equal
enabled/running deltas. Unsupported or denied events, scheduling failures,
incomplete reads, CPU changes and failed correctness checks invalidate that
worker. Retain its error separately. A fresh portable run cannot qualify
an unavailable raw event. Never splice partial workers or infer zero events
from an unavailable group.

Normalize counts by 4(N−1) swaps. Derive paired contrasts as in L34 within
each worker. Compare absolute count differences near zero. At fixed L and K,
changing A reorders the same tasks. Staged width L predicts 4(N−1)/L loop
divides when the ISA has one per iteration. Use this as a control. Check
whether extra cycles track L2 misses, fills or TLB pressure at similar
instruction counts. Compare cycles to reference cycles only in the same
interval to flag DVFS shifts. Preserve reversals and mismatches. Adjacent
panel sizes also change alignment or tails and cannot isolate set conflicts.
