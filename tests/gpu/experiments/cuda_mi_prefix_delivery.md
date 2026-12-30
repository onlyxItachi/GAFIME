# TG33 · Returning MI96 maxima across changing requests

A small result helped in the packed binary Pearson experiment. Can that
effect survive a changing target, a changing threshold and the full cost
of building and scoring real-valued null banks? This warm, private mixed
MI96 study keeps [TG31](cuda_mi_prefix.md)'s scalar `lean_swap` producer,
one bank upload, paired histogram kernels and complete candidate family.
Only the correction and result return vary.

| Arm | After each full-family maximum | Host result |
| --- | --- | --- |
| `device` | Compare on device, accumulate into device counters | One synchronous copy of selected counts |
| `copy` | Write one device double per draw | One pinned asynchronous D2H of D doubles, then wait and count |
| `mapped` | Write one mapped double per draw | Same stream wait and host count |

The primary transport contrast is **copy / mapped** on `five_hidden`.
Each path launches the same D maximum kernels on the default stream.
D ≤ 20 means at most 160 bytes, with one writer per word. Direct stores
may cost more than one bulk copy. Compare **device / copy** and
**device / mapped** separately. Both contrasts also change threshold
upload, count reset, D atomic comparison launches, return size and
location of the O(D × selected) comparisons.

The device arm retains TG31's threshold upload and count return. Every
arm uses a complete-family maximum and inclusive ≥ for every tested
threshold. All observations and null scores must be finite and nonnegative.
In this bounded MI domain the ABI extremeness function is the identity.
Every arm uses the ABI double-precision plus-one correction. There is no
significance tolerance. The DSO remains the score and decision oracle.

## Controls

Each process owns private device storage and a pinned bank, reused for
both observed targets A and B. Two separate DSO owners supply independent
controls. X, fitted means, combinations, selected IDs and seed 201 stay
fixed. The test reports fixed IDs even when their ranking changes.
The caller provides no offsets. This experiment exposes no gather,
generic protocol, resident mutation API or graph capture of its own.

- **five_hidden** uses 82,944 rows, two five-way products, 20 draws and
  only ID 0 reported. A is the TG31 signal. The omitted competitor ties
  its observed score on the first null. B uses
  `2 * ((i // 96) % 96) - 95` against the unchanged product
  `2 * (i % 96) - 95`. Each joint cell contains nine rows because the
  96² period repeats nine times. The observed corrected MI is zero.
  A must give 2/21 and B 21/21. Using the other target's threshold must
  change the hit count in **both** directions.
- **five_alone** removes the hidden competitor in the untimed gate.
  A must now give 1/21, crossing 0.05. B still gives 21/21.
- **hidden** repeats the threshold challenge on 8,192 rows, three unary
  features and 20 draws. B changes its binary label every two rows,
  yielding four equal joint counts against alternating X0.
- **five_tall** retains 131,083 rows, eight selected products and 12 draws.
  **five_wide** retains 8,197 rows, 240 selected products and four draws.
  B rotates the original target left by one row before shuffling. All A
  scores in the wide control must be zero, so correct p-values there
  alone say little about data movement. Neither control can cross 0.05.
  These controls need no change in threshold or p-value.

The small unary and wide cases force 96 bins where ordinary planning
would choose 32. No adaptive re-screening or label reuse across requests
is measured. Whether mapped memory helps public significance is open.

## Proposed gate

Follow the [TG31 Linux build and digest procedure](cuda_mi_prefix.md)
on the revision containing these files. Use `cuda_mi_prefix_delivery.cu`
as the NVCC source instead of `cuda_mi_prefix_study.cu`. Keep the existing
emitter checks, compiler settings and DSO verification. No shuffle macro
is needed. Use a trusted physical SM89 device at ordinal 0. Mapping support,
allocation and alias acquisition must all succeed. A missing capability
blocks the comparison. Only the selected device can write the mapped
slots during a request. The host waits before reading, recycling or
releasing them. Device counters never reside in mapped memory.

1. Run `check_study check` and the same gate under Compute Sanitizer
   memcheck with leak checks, as in TG31. Require identical stdout,
   clean exits, no errors or leaks, and seven complete JSON lines. The
   first two identify the device and payload. The panels follow in order
   five_alone, five_hidden, hidden, five_tall, five_wide.
2. Require both DSO paths to reproduce **every prefix** and restore
   observations. In separate poisoned requests verify private cumulative
   hits at every prefix, including intermediate device counter readbacks.
   The private bank always scores the full D. The DSO also runs the
   truncated requests. Verify the uploaded bank, device-arm thresholds,
   signed score and maximum words, host slot guards, counts and p-values.
3. The unpoisoned device schedule exercises A→B→A, B→A→B and
   A,A,B,A,B,B,A. A separate instrumented launch audits the last loaded
   labels against host paired counts, active bins and joint fingerprints.
   The independent histogram oracle permits at most 2 × 10⁻¹³ absolute
   error. A fingerprint is a diagnostic. All decision comparisons with
   the DSO use the actual returned values and exact words.
4. As optional sensitivity tests in isolated copies, suppress the mapped
   write to one slot or supply A thresholds for B. Each must reject the
   poisoned or stale answer. Restore the original binary for measurements.
   Reproduce the earlier TG31 and TG32 check streams following the shared
   experiment header change.

## Proposed timing protocol

Use eight blocks numbered 0–7. For each block run one fresh process per
panel using `check_study bench 0 five_hidden` with the appropriate number
and panel. Visit five_hidden, hidden, five_tall, five_wide rotated left by
floor(block/2), reversing the rotated order for odd blocks. Keep complete
worker receipts, binary and source identities, power and clock conditions
and contention records. Reject incomplete blocks for paired summaries.
Keep failed attempts separately.

Each worker warms both targets on all three arms. It then visits all six
permutations of the three arms. Each visit runs A then B on even launches,
B then A on odd launches. Target changes on every measured request. The
three JSON lines identify device, payload and worker. The 36 sample tuples
contain arm, state (0 for A, 1 for B), request ns and nested shuffle ns.
Score, threshold, maximum and p arrays use binary64 words as unsigned
integers. FNV values describe byte sequences on the measured host.

The primary interval includes scalar bank generation, all necessary
uploads, scoring, correction, synchronization, return and p-value writes.
The shuffle interval includes copying observed words and applying swaps.
A secondary remainder subtracts the nested shuffle per sample. It still
includes GPU work and overhead. Exclude DSO setup, observation, allocation,
poisoning and validation copies. Report pinned allocation bytes separately
from private device bytes and each DSO forecast. These are distinct scopes,
not a physical peak-memory measurement.

Take the median of six requests per worker, arm and state. Preserve both
states and all controls. Report absolute times, matched differences and
paired ratios across workers, with signs and ranges. Examine opposing
target orders separately. Treat small or order-dependent differences as
inconclusive. The study does not qualify a production path.
