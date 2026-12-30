# L36 · Does the four-lane helper explain the Clang crossover?

This Linux x86-64 host control tests one explanation for the
[L34](host_mi_shuffle_lanes.md) short-panel result. In the earlier linked
Clang binary, the [TG32](cuda_mi_prefix_shuffle.hpp) four-lane group called
the nested [each_draw](cuda_mi_draw_remainder.hpp) helper once per descending
bound. Its closure exposed the states, pointers and bound through memory.
The corresponding GCC loop and both staged four-lane loops kept the work
inline. The hypothesis is that removing this helper and the accompanying
memory operations improves the inclusive four-draw time on Clang at 8,197
rows. The 131,083-row panel checks sensitivity to a larger working set.
No tile, device, PMU, application or production dispatch is involved.

| Label | Work per timed sample |
| --- | --- |
| select4 | One original four-lane group |
| control4 | The same original function pointer and width as select4 |
| direct4 | One four-lane group with four direct calls to the lane lambda |
| select2 | Two original two-lane groups, starting at draws 0 and 2 |

Each group includes copying and seeding. For each descending bound,
direct4 passes the same four compile-time indices 0 through 3 in the same
order as the original fold expression. Each lane advances its own state
once, uses the same exact reciprocal correction and exchanges bytes in a
disjoint draw. The audited specialization checks every step against the
absolute SplitMix position and ordinary unsigned remainder. Every timed
call including priming must preserve the source, both guards and all four
outputs against an independent index shuffle and gather. The Python oracle
separately uses integer words and absolute positions to reproduce both
panels' input and output hashes.

## Build and inspect before any timing

Use the files from one source tree, the same host toolchains and flags as
L34, and a fresh private output directory. Set `cpu` to one allowed CPU.
The CUDA headers supply common types. Neither payload nor SDK libraries
are linked. Run sequentially under the workstation's normal resource guard.

```bash
set -euo pipefail
p=tests/gpu/experiments
f=$p/host_mi_shuffle_direct.cpp
reader=$p/host_mi_shuffle_direct.py
flags=(-std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
       -isystem "$CUDA_HOME/include" -I "$p" -I src/cuda -I src/common)
python3 -IB "$reader" --oracle
for cc in gcc clang; do
    cxx=g++
    if [[ $cc == clang ]]; then cxx=clang++-22; fi
    "$cxx" --version
    "$cxx" "${flags[@]}" -O3 -DNDEBUG -MMD -MF "$out/$cc.d" "$f" -o "$out/$cc"
    taskset -c "$cpu" "$out/$cc" check
    objdump -Cd -Mintel "$out/$cc" > "$out/$cc.isa"
    sha256sum "$out/$cc" "$out/$cc.isa"
done
clang++-22 "${flags[@]}" -O1 -g0 -fsanitize=address,undefined \
    -fno-omit-frame-pointer -fno-sanitize-recover=all "$f" -o "$out/asan"
ASAN_OPTIONS=detect_leaks=1 taskset -c "$cpu" "$out/asan" check
```

Keep the entire linked disassembly, source revision and tree, all non-system
header hashes from the dependency files, compiler and executable identities,
build commands, gate output and operating environment. Compare each optimized
binary to itself. Do not assume L34 addresses or optimizer decisions survived.

1. Find `timed`, its callers and the producer table. Confirm both clock
   boundaries enclose the common dispatch and group work. Verify the two
   original four-lane labels use one body. Locate the non-audit specializations
   `group<4u, true, false>`, `direct4<false>`, `group<2u, true, false>`
   and any clones, tail jumps or callees.
2. Separate setup and copies from the repeated descending loop. Follow every
   call inside the back edge. Report addresses, unroll factor, instruction
   counts, explicit memory operands and the state, closure and spill traffic
   per bound. Count implicit call and stack effects separately. Verify one
   divide, four high products and four word exchanges per four-lane step,
   accounting for unrolling and equivalent lowering. The two-lane groups
   jointly need two divides per bound. Static counts do not give cycle costs.
3. For the Clang mechanism test require the original per-bound helper, its
   absence in direct4, reduced metadata traffic and equivalent arithmetic.
   If either body was folded, outlined differently or failed its expected
   change, report the observed code and treat that mechanism test as
   inconclusive. Record whether GCC retains two inline loops or coalesces
   them. It serves as a separate compiler control.

## Balanced workers

Select two CPUs in advance, e.g. 2 and 6 on the study host. Use eight fresh
pinned processes per CPU and compiler, one at a time. Number strata in CPU
order with GCC then Clang for each. For launch j from 0 through 7, visit
strata (0, 1, 3, 2) shifted by j modulo four. Use the same warm-up policy
for every worker. One example worker under an external supervisor follows.

```bash
cc=clang
j=0
taskset -c "$cpu" "$out/$cc" check
raw="$attempt/$cpu-$cc-$j.jsonl"
taskset -c "$cpu" "$out/$cc" bench "$j" > "$raw"
python3 -IB "$reader" --worker "$raw"
```

Use a separate attempt directory for retries. Keep all raw bytes, checksums,
launch and executable identities, CPU and sibling occupancy, governor,
frequencies, faults, context switches and resource receipts. Freeze admission
criteria before timing. Reject an entire failed or contended worker by those
criteria before inspecting times. Keep one accepted worker per cell and
launch. File names and headers alone cannot establish process independence,
actual toolchain, affinity history or exterior admission.

Each worker emits a JSON header and two panels. The tall panel runs first
when bits 0 and 2 of j differ. Each panel has four empty windows before
and four after the samples. An empty window uses the same clocks and one
no-op group. Each sample is [arm index, raw wall ns, thread CPU ns]. The
thread clock encloses both wall reads. All arms reuse the same one-float
page skew. Poisoning, result checks and logging stay outside the clocks.

For row r from 0 through 15, shift (0, 0, 1, 3, 2) by j + r + floor(r/4)
modulo four. Keep the first call as a recorded primer and measure the
remaining four. In each four-row square every arm occurs once per position.
The three successive differences 1, 2, 3 cover every ordered distinct
predecessor once, and the primer supplies every same-arm predecessor once.
Thus each arm contributes 16 measured times and four primers per panel.

## Analysis fixed in advance

Put only the 32 admitted JSONL files in `admitted`. The offline reader
requires Python 3.11 or later. It validates all records before emitting CSV.

```bash
python3 -IB "$reader" --directory "$admitted" --cpus 2 6 > "$out/results.csv"
```

For each CPU, compiler, panel and clock separately take each arm's median
over its 16 measured windows in each worker. Pair these medians within
each worker. The CSV gives medians of the two absolute times, A minus B
in ns, A/B, ranges, all eight ratios and the difference signs in launch
order. Positive favors B. Retain all wall minus thread gaps via the raw
records. The range in the table covers only the 64 measured windows in
each panel, excluding primers and empty windows. Calibration reports the largest pre and
post median empty windows across workers, without subtracting them.

The primary contrast is select4/direct4 at 8,197 rows under Clang. Require
confirmation from control4/direct4. The diagnostic `clear_gain` requires
all eight ratios to exceed the largest symmetric A/A ratio across workers
and the smallest paired time saving to exceed both calibration medians'
reported maxima. Require both contrasts on both CPUs and clocks alongside
the linked-code gate for a consistent gain. This is a conservative
descriptive rule without a population inference. A failed gate or mixed
signs prevent a positive finding. Gains within A/A noise after a verified
code change weigh against the hypothesis.

Separately check for a crossover by comparing select2 with each original
label and with direct4. Reversing the ordering requires select2 to beat
both originals and direct4 to beat select2. For each original use
`reverse_gain` on select2/original. The largest ratio must be strictly
below the reciprocal of the A/A limit, and even the smallest saving
for select2 must exceed both calibration maxima. Require `clear_gain` on
select2/direct4. Use both clocks and both CPUs at 8,197 rows under Clang.
Equality fails in either direction. Flags use exact ratios before
conversion to floating point for display. An improvement can fall short
of this. Report GCC and the tall panel even if adverse. Comparable GCC
gains without a helper change weaken an explanation specific to Clang.
Inlining can also change scheduling and register allocation. The evidence
concerns the whole code change and cannot isolate call latency, a cache
level or an optimization in the shipping backends.
