# PM34 hardware-count contrast
Exact source 84df92806cc81010165c57ceee1a79dccafaf747. Independent reader
77a8e4e9d58963ef014ed0fa8d6a641746e9c3a002de931df12bf61c7b90b0f6.
Separate from the uninstrumented elapsed-time series. All ordinary L34 clock data
remain unchanged. All 14 functional availability probes and two rejection
controls are excluded. Preserve pilots, rejected attempts and accepted samples.
Installed perf database identifies AMD Family 1Ah Model 24h. CPU2 and CPU6 are
separate; each L2 reports 1 MiB. No raw PMU survey outside this device.
Require an independently positive regional signal before interpreting events.
Distinguish architectural instructions from the executed-divide event. The
functional div pilots on both CPUs exceeded the simple static count. Report that
observation; investigate separately with controlled serial/branch baselines.
No event rescaling, imputation or correction from empty controls.

Primary mechanistic question. Does the incremental cost of the larger active
set in the L34 paired contrast track increased non-prefetch L2 data misses
(0x0864) per swap when the segment function and arithmetic work are fixed?
Compare l2_a2 and l2_a4 for 131083 and 8197, pairing each worker first, with
other sizes retained. Counters for data accesses, cycles and instructions
within the same group bound interpretation. Raw differences and delta per swap
are preferable to ratios on a small denominator. A change in retired work
must be disclosed. L2 misses are neither demand-load counts nor DRAM bytes.
Record frequency sensitivity separately, and compare demand fill and DTLB
event changes. No causal attribution to a single architectural level from
counters alone. No use of instrumented wall time as production timing.
No inferred release or architecture-wide performance claim.

For K=512 use l2 and div on both compilers and cores. For gcc on CPU2 also
use fill, tlb and freq. Add l2 on CPU2 GCC K=2048 for a same-task control
at N=2049 and check chunk sensitivity on this stratum.
Twelve total strata with eight fresh workers each. Map stratum IDs in order
to l2_2_gcc, div_6_clang, l2_6_gcc, div_2_clang, fill_2_gcc, l2_6_clang,
div_2_gcc, tlb_2_gcc, l2_2_clang, div_6_gcc, freq_2_gcc, l2_2_gcc_K2048.
Within launch j, start at (5*j) mod 12, step by one modulo 12 or backwards
for odd j. Preserve all 64 counts per panel and all eight empty controls;
same warm/postflight checks and fresh initialization as L34. Keep the routine
clock gates in ops/l34a.md and ops/l34amend.md for power and SMT stability
and corresponding metadata. Retain control-call costs within these windows.
No pooling across independent event groups or source clocks. Record attempted
replacements and abandon a stratum if it cannot be collected reliably.
