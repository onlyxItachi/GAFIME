# Direct target byte shuffles on the integrated draw and restore path

Hardware and numerical scope match the earlier SW29A direct typed ABI study.
Re-pair the admitted-equivalent target tree 3473dcd369140dbe737c840048c3b95a3ac57c4f with
af9d2f24a828fd7686ca8487cacfa78f67b99793. HIP uses both exact payloads. CUDA uses the
e10da829c3a5b246286ac478e70c65730e72709c build on A only after a source equality check on
the ABI, native CUDA, headers and CMake against the integrated A.
No claim about performance of a different compiled library.

Use the unchanged probe and case/visit plan. Seed 201 unless the case selects
a boundary. Compare identical implicit draws in the direct ABI, including
per-draw scoring and correction within the timed call. The explicit schedule controls
and singleton, nonfinite, tie, skew, mixed-family and graph controls have
distinct roles. Profiles stay separate. Use the same
warmups, compiler, release options, pinned CPUs 2 and 3, no other active
compute client, and both the calling thread and synchronous wall clocks.
Do not use gate invocation as a timing. Check /proc/vmstat across each phase.
Reject any timing phase with swap-out, nonzero exit, incomplete state, drift,
failed controls or extraneous data. Preserve failed attempts, no use of a
replacement based on observed latency. Release the common exclusive
workstation lock between phases. No disk-intensive work. Allow an additional
0.75 GiB over 15% after the 10 MiB reservation, RAM >= 7.5 GiB free,
tmpfs >4.78 GiB free at start and PSI avg10 <=0.20. Require consecutive quiet
checks and both GPUs <=17% before the timing lock and again after it.

First run gate on both devices, then run 4 AB and 2 AA process-pairs with
alternating device order in ab0 aa0 ab1 ab2 aa1 ab3. Retain raw observations.
Primary boundary is the narrow implicit mixed case per device, graph off.
Print the median of balanced block ratios and worker medians, absolute values,
A/A controls and adverse tails for every width and precision. Examine graph
on separately. A speed claim needs direction across independent workers
and separation from AA, not a single ratio. Use fresh matched repeats on
ambiguous, adverse and positive control cases if needed. Preserve the full
first round regardless. No claim about public Python end-to-end throughput.
