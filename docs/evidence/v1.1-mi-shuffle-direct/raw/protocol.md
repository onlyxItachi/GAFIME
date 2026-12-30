# Four-lane host shuffle control on one shared Ryzen, L36A

Source 1813f2178c34d13ce2e5c539657162b5a61eb021 tree d1f7d1085db9275e328ef3ae4244c6f734b306cc.
Frozen after linkage and before any timed worker. Primary question,
identical two-label controls, reciprocal crossover rule and arithmetic
contract follow tests/gpu/experiments/host_mi_shuffle_direct.md in
this tree. Report every comparator and stratum, including negatives.

Build manifest 1a44da8a3a942bc0a67df8afd1dd97de7374a645d0a5ea9922f1fa5acd31d7fb.
Both optimized gates, independent Python integer oracle and Clang ASan +
UBSan must pass. Reject a known altered worker before analysis.
Clang in the pinned original calls 94c0 from 9494 at every descending
bound. Original and direct each perform 1 div, 4 mul, 12 imul and 4
cmov. The direct loop has no helper call and fewer explicit memory
operands (24 vs 64, excluding implicit stack operations and lea).
GCC also has those arithmetic counts, no call and 18 operands for
both forms. The baseline helper remains present on Clang as intended.

One pinned process per stratum for launches 0 through 7. CPUs 2 and 6,
strata 0..3 in CPU-major order with GCC then Clang. At launch j rotate
(0,1,3,2) by adding j modulo four to each. Cap group length at four.
Put the first worker in a separate lease. Perform exactly the same
separate pinned functional process before each attempt to warm executable
pages. Use one active worker, performance governor, no frequency lock.
Each lease holds the exclusive shared resource lock for at most 110 seconds.

Gate on 15% of SSD (minimum 40 GiB) plus 0.55 GiB for this RAM-only
trial. No large writes. Require no GPU compute client, 7 GiB or more
available RAM, PSI memory avg10 <=0.20 and at least 4.78 GiB free
tmpfs. Require sampled main and SMT sibling <=15% busy, stable pswpout,
and unchanged policy over a 450 ms quiet check before each trial.
Retry a deferred worker without changing its place in the roster.

Exclude a whole worker before inspecting any of its measured clock
values for exit, major fault, swapout, policy mismatch, SMT sibling
above 15% busy or user+system CPU occupancy below 92%. Keep each
attempt with reason and relaunch only that same cell in a fresh process.
Stop the study on correctness, hash, schema, launcher or clock-budget
failure. Window sums (including all primers and empties) must fit
monotonic lifetime plus 1 us and process CPU plus 1 ms respectively.
Hold after three exclusions for a cell. Preserve all observations.
No retries selected by speed. Monitor system swap-ins and cache peers
as context. No claim of isolated production timings.
