# CUDA mixed-precision MI across repeated targets

**Keep draw batching and per-axis bin labels under investigation. Recount the
marginals in the next comparison.** On one RTX 4060 Laptop GPU, the tagged
implementation with marginal reuse beat the batched raw grid in 31 of 32
resident host comparisons. Against the same tags with paired recounting it
won only 7 of 32. All eight resident case medians favored recounting, several
by less than 0.1%. This isolated study changes no supported execution path.

[Complete timings](TIMINGS.md) · [Absolute times](absolute.csv) ·
[Matched ratios](ratios.csv) · [Original protocol](protocol.md) ·
[Run and worker index](provenance.json)

## What changed

The experiment scores the same candidates against a bank of materialized
targets. Target zero is the observation. Each subsequent target in the
timed cases is a seed-201 shuffle. The fixed 96 × 96 joint histogram,
finite-pair population, correction, normalization and score reduction order
remain common to all four arms. Storage is FP32, accumulation and scores
are FP64. Each scoring block owns one candidate and one target.

| Arm | Work charged on every call |
| --- | --- |
| native | Submit the native mixed MI96 kernel once per target on one stream |
| grid | Submit one 2D grid of the derived raw body over candidates and targets |
| recount | Prepare byte bin labels, extrema witnesses and per-axis histograms, then count both marginals and the joint histogram over valid pairs |
| reuse | Pay the same preparation cost, then read a marginal only if every row on the opposite axis is valid. Always count the joint histogram |

Labels can be used when both axes are complete or when actual endpoint
rows on **each** axis survive the opposite mask. Otherwise the kernel
recomputes the paired ranges and bins. An axis with too few finite values
or no variation gives zero. On `pair_masked`, 373 of 432 pairs retained
the witnesses and 59 required the raw fallback. Neither axis was complete,
so this cell tests labels and fallback without any eligible marginal reuse.

## Results

Every ratio divides the **first arm's time by the second arm's time**.
A value above 1 favors the second arm. Each count covers eight cases ×
four launches within one boundary. The ranges below span the eight
case medians, with all adverse launches retained in the linked tables.

| Host contrast | Resident above 1 | Resident range | With transfers above 1 | With transfers range |
| --- | ---: | ---: | ---: | ---: |
| **grid / reuse** (primary) | 31/32 | 1.0311–2.0774 | 32/32 | 1.0289–1.3673 |
| native / grid | 29/32 | 1.0287–4.0752 | 26/32 | 0.9820–2.6930 |
| grid / recount | 31/32 | 1.0312–2.1237 | 30/32 | 1.0281–1.3690 |
| recount / reuse | 7/32 | 0.9781–0.9999 | 13/32 | 0.9911–1.0096 |
| native / reuse | 32/32 | 1.1167–6.4258 | 31/32 | 1.0964–3.4883 |

- **Small grids.** On `five_tall` (131,083 rows, eight arity-five candidates,
  13 targets) resident native, grid and recount measured 8,120.19, 1,969.61
  and 1,210.61 µs per bank. Exposing more blocks to 24 SMs is a plausible
  mechanism. Native and grid also differ in indexing, arguments and
  generated code. Their timed kernels use 47 and 44 registers per thread
  respectively, with 37,940 bytes of static shared memory each.
- **Labels.** With 32,771 rows, 48 candidates, nine targets and matching
  first two indices, resident grid/recount rose from 1.2527 on pairs to
  1.4308 on five-way products. Avoiding repeated centering and products
  could help. The product distribution changes too. All corrected scores
  in `five_dense` and `five_wide` were zero, limiting evidence of statistical
  discrimination from those cases.
- **Marginals.** On `pair_skew` the resident grid, recount and reuse times
  were 654.15, 307.94 and 314.85 µs. All four matched recount/reuse
  ratios were below one. Across both boundaries only 11 of 64 total-event
  ratios favored reuse. One `pair_dense` transfer ratio reached 1.7275,
  but just two of four there exceeded one. The conditional path adds
  complexity without a consistent observed benefit. Both arms build the
  marginal histograms, so neither measures the potential savings from
  removing those preparation atomics.
- **Adverse launches.** On `five_wide` (240 candidates, five targets) the
  resident primary contrast dipped to 0.9979. Transfer native/grid had a
  median of 0.9820 and native/reuse reached a low of 0.9880. Transfer
  grid/recount fell as low as 0.7357 on `pair_dense`.

## Timing and measurement limits

Each launch runs eight fresh processes, one per case. The four launches
use forward, reverse, half-rotated forward and half-rotated reverse order.
Each process obtains a native reference, warms up with eight calls and
runs eight sweeps per boundary, using four counterbalanced arm orders
twice. Boundary order flips halfway through. There are **2,048 timed
calls**, with four intervals per call in microseconds.

- Resident host timing includes event recording, preparation, score
  submission and event synchronization. Transfer host timing also charges
  input upload (features, means, candidate indices and **all** targets)
  and all score downloads. CUDA events exclude those copies and may include
  submission gaps. Untagged arms record empty preparation markers.
- Neither boundary times generation, shuffle, fitting, context and
  allocation, poisoning, checks, family decisions or the public workflow.
  The tagged paths require `(rows + 396) × (candidates + targets)` extra
  device bytes for labels and axis records, at most 2,761,059 here.
  The harness preallocates and poisons those buffers for every arm, even
  when unused. This is a workspace requirement derived from buffer lengths.
  It excludes shared inputs, outputs and audit storage. No peak-memory
  difference between separate processes was measured.
- Take each arm's median over eight calls in one launch and boundary,
  then divide the matched medians. Report the median, range and strict
  count above one over four launch ratios. Ratios use unrounded values.
  Dividing published arm medians can reverse direction. On `five_tall`,
  recount and reuse were 1,210.61 and 1,195.10 µs but the matched median
  was **0.9900**. An early reader took medians of individual sweep ratios.
  The supplied reader follows the protocol. A synthetic control distinguishes
  0.8 (planned) from 1.25 (old) on identical sweeps.
- Workstation gates checked utilization and competing compute. Phase-edge
  records reported no compute processes. The individual quiet probes were
  unrecorded predicates. The launcher's empty-output test alone could also
  mask a failed process query. Samples around processes ranged from
  1,125 to 2,640 MHz and 5% to 100% GPU utilization. These include effects
  of the study and cannot certify continuous isolation. Clock state,
  thermals and desktop traffic may be shared. The four launches are
  descriptive and do not establish statistical significance.

## What the checks establish

The [untimed gate](check.jsonl) covers 18 fixtures, 3,308 native score
words and 493 inclusive exceedance counts. The executable compared every
arm bit for bit with native, including every timed call. Its separate
host oracle used an absolute tolerance of 2 × 10⁻¹³. The largest recorded
error was 1.943 × 10⁻¹⁶. Audit builds compared paired counts, active bins,
routes and joint-count fingerprints. These include repeated gathers, ties,
nonfinite rows and ordered product overflow. A hit uses the maximum over
the supplied candidate list for a draw **greater than or equal to** the
observed score. Decisions were checked outside timing.

The first memcheck wrapper returned 1 because the sanitizer banner and
summaries shared stdout with the JSONL. The second run separated the log,
reported zero errors and zero leaked bytes, and matched the gate byte for
byte. The index retains both outcomes. The offline replay checks the
recorded words, fingerprints, inclusive counts, analytical controls and
sample schedule. Per-arm words and individual histogram cells were not
emitted. Rechecking those comparisons requires the executable. The study
does not qualify product p-values, dispatch policy or release behavior.

## Reproduce the tables offline

Use Python 3.11+ with standard-library LZMA support from this directory.
No CUDA runtime is needed. To retain the worker files, give a **new**
output directory with `--export`.

```sh
python3 -IB replay.py
python3 -IB replay.py --export restored-workers
```

[SHA256SUMS](SHA256SUMS) covers the packet. [workers.jsonl.xz](workers.jsonl.xz)
is one XZ stream of the 32 original two-line stdout files in launch order.
The index lists offsets in uncompressed bytes, lengths, SHA-256 values
and surrounding telemetry. [replay.py](replay.py) checks that index,
reconstructs all workers, runs the [reader](cuda_mi_tag_verify.py) and
[table writer](cuda_mi_tag_tables.py), compares the output bytes and runs
[synthetic controls](cuda_mi_tag_red.py). No trimming or remeasurement occurs.

Measured [source](https://github.com/onlyxItachi/GAFIME/tree/50ee40acd7410d71f59e7c2e56fc9c4dbc099042/tests/gpu/experiments)
`50ee40acd7410d71f59e7c2e56fc9c4dbc099042`, tree
`a16f1d67894d94f3ba4911a649cbf21e910790f8`, used NVCC 13.5.37, GCC 15.2.0,
driver 620.70.10, `sm_89` and 256 threads per block.
[Source hashes](sources.sha256), [original build manifest](build.sha256)
and [compiler resource report](resources.txt) record the historical build.
The manifest refers to the build workspace. The executable, compiler log,
disassembly and original local logs are omitted. The index preserves
their digests, compiler arguments with portable path placeholders, and
the launch records relevant to this measurement. These fingerprints
identify retained data without independently authenticating hardware runs.

To repeat the experiment separately on the measured source, run
`python3 -IB tests/gpu/experiments/cuda_mi_tag_emit.py OUT` from the
repository root with a fresh writable directory `OUT`. Use the recorded
`tools.argv_normalized` from the index with the matching host compiler,
toolkit and that directory. Run `OUT/tag check`, then memcheck with
separate diagnostics and compare stdout before collecting new timing
data. Each indexed worker is `OUT/tag bench LAUNCH CASE` under the
[protocol](protocol.md). Keep fresh runs separate from this packet.

## Next falsifier

For tagged recount, the resident preparation share was 57.82% on
`pair_skew` and 31.26% on `five_tall` (median of per-launch preparation
event median divided by total event median). Those shares also include
essential extrema and labeling work. Compare bounded draw tiles with
and without histogram preparation against actual eager and graph
significance, charging host shuffles, pinned transfers, full-family
maxima, returned p-values, target restoration and workspace. Enforce
identical decisions and fallback for incomplete or changed ranges.
MI-only explicit offsets can repeat indices even when the covariance
duplicate tracker is inactive. Only a certified bijection permits
assuming the target population is preserved.
