# GP30S1 · Grouped binary Pearson on CUDA

**Experimental, fixed family.** On the measured RTX 4060 Laptop GPU,
grouping by support reduced time per launch in a train of 32 launches.
Replacing one division per group with a precomputed integer cut saved
another 288–289 ns per launch in those trains. The primary single-request
results were much closer, with reversals. These data support testing
grouping in a larger resident workload. They do not justify changing
GAFIME's scoring or significance dispatch.

## Work and decision contract

The [experiment](../../../tests/gpu/experiments/pearson_groups.md) uses
1,024 binary rows, 128 or 448 feature ones, 256 target ones, seed 201
and 20 implicit CUDA ABI 1.1 permutations. Widths 8 and 32 each use one
observed threshold from X0. Every member competes in every draw. The
two support masks are ORed before counting draws. All arms reuse the
same packed inputs, precomputed denominators, grid and result layout.

- **Cell** computes each signed, clamped FP64 Pearson score and reduces
  its magnitude by maximum.
- **Group** reduces the integer covariance magnitudes within a support
  class and divides once per class and draw.
- **Cut** probes the inclusive integer threshold on the host, then
  compares each group's integer maximum against that threshold on device.

The [binary inverse-cut argument](../v1.1-pearson-inverse-cut.md) explains
the rounding boundary. The two X0 cuts are 12,288 and 18,433. At draw 16
X5 ties X0 in exact squared arithmetic (3/448), but its rounded score is
one FP64 step lower. All three arms recover 0/20 and 6/20 exceedances,
giving corrected p-values 1/21 and 7/21. Exact squared comparisons would
give 1/20 and 7/20 hits. A rounded product alone also gives errors in
both directions on the supplied controls. The target is the existing
rounded decision. Only Cell recovers signed scores.

## Measurements

The [prespecified protocol](protocol.md) covers two phases of six fresh
processes. Each verified the audit and uninstrumented kernels on all
13 cases before measuring. Within a worker each width ran the six
permutations of arm order. Width 8 always preceded 32. Compare arms
within each width. The [full tables](TIMINGS.md) include each paired
contrast, range, strict wins, ties and median signed difference. No
worker or timing was excluded.

| Boundary in ns | Width | Cell | Group | Cut | Cell/group | Group/cut | Cell/cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single request | 8 | 14722.50 | 14567.50 | 14515.00 | 1.0065 | 1.0048 | 1.0133 |
| Single request | 32 | 14785.00 | 14612.50 | 14440.00 | 0.9993 | 1.0091 | 1.0231 |
| Preparation within request | 8 | 30.00 | 25.00 | 40.00 | 1.1458 | 0.7386 | 0.7500 |
| Preparation within request | 32 | 25.00 | 22.50 | 37.50 | 1.1250 | 0.6190 | 0.6905 |
| CUDA event train / 32 | 8 | 3696.00 | 2368.00 | 2079.00 | 1.5558 | 1.1364 | 1.7768 |
| CUDA event train / 32 | 32 | 7608.25 | 3472.00 | 3167.50 | 2.1976 | 1.0893 | 2.3963 |

Times are medians of worker medians. Ratios are medians of within-worker
ratios, which can differ even in direction from dividing the times shown.
A ratio above one favors the right-hand arm.

- **Primary.** One request includes host plan preparation, a dispatch,
  blocking output copy, checking active and tail slots, OR, count and
  p-value correction. Group beat Cell in 9/12 workers at width 8 and
  6/12 at width 32. At 32 the paired median favored Cell by 10 ns.
  Cut beat Group in 7/12 (one tie) and 10/12 respectively. Every primary
  contrast reversed in at least one worker.
- **Costs.** Cut preparation beat neither alternative in any worker.
  These short intervals include clock overhead and show coarse steps.
  Worker 4 had an unusual width-8 Cell/Cut ratio of 2.048. Its width-32
  round 4 included 633,660 ns for Cell and 639,960 ns for Cut.
- **Secondary.** All 12 workers at each width favored Group over Cell
  and Cut over Group in CUDA events. The event span covers 32 launches
  with a single plan, separate outputs and possible host feeding gaps.
  Result download and validation come afterward. Subtracting event time
  from request time would mix different workloads.
- **Limits.** Inputs were already packed and resident. The study excludes
  eligibility, packing, scheduling, initial upload, allocation and engine
  integration. No evidence here establishes a general FP64 shortcut, an
  application speedup, statistical independence or portability.

## Recorded execution

Source `f523ded92ee85c48cfeae52654865d6fb39f2914`, tree
`e71c79eaa04ec9c16ba42cba39e4f3840722a20a`. On 2026-12-30 UTC the
workers ran at 00:15:58–00:16:01 and 00:17:10–00:17:13 on an NVIDIA
GeForce RTX 4060 Laptop GPU, SM 8.9, driver 620.70.10. The phase guard
required GPU utilization at most 25% at phase entry. Each worker had
an empty compute-process list at the two sampling points. The
[exterior readings](workers.csv) span 5.18–17.18 W, 45.21–47.82 °C and
3–32% utilization. Worker 5 read 32% before and 28% after. These
snapshots do not establish exclusivity, in-kernel telemetry or energy.

NVCC 13.5.37 and GCC 15.2.0 produced the executable recorded in
[build.sha256](build.sha256). The manifest records original build inputs
and outputs including files omitted from this packet. Its digest is
`a7ec72bdb9f6301bb030b61975ad519497a09f298b14243de8f8d10513ca42b2`.
The timed executable digest is
`7132735f40ad73364b142c0e7f66017fc1c535b05146659a0d6a7ab7660c214a`.
The local timing wrapper digest recorded in both phases was
`bce0e6b671c074859f5b66b8da70a46003ed542c807b83a7d8812223a373cefd`.
Use the experiment's header-generation steps with the measured flags
below from a directory containing the generated header. Set `src` to
the pinned source root and `CXX` to the host compiler.

```sh
nvcc --threads 1 -ccbin "$CXX" -std=c++17 -O3 -arch=sm_89 \
  --prec-div=true --prec-sqrt=true --ftz=false \
  -Xcompiler=-fno-fast-math,-ffp-contract=off -Xptxas=-v -I . \
  "$src/tests/gpu/experiments/cuda_pearson_groups.cu" -o groups
```

[Compiler output](compiler.txt), `resources.txt.xz` and `instructions.txt.xz`
record the sm_89 build. Uninstrumented Cell, Group and Cut respectively
used 26/25/22 registers, 128/64/64 shared bytes, 48-byte stack frames
and zero reported spill loads or stores. Static disassembly contains
15/10/10 `SHFL.DOWN` sites. Cut has no `DFMA`, `DMUL` or `MUFU` in its
body. Static counts do not measure retired instructions or occupancy.

Standalone verification and Compute Sanitizer 2026.2.1.0 memcheck with
leak checking and synccheck produced identical 39-line output. Both
sanitizer runs reported zero errors and memcheck reported zero leaked
bytes. The verification digest was
`85d22b9454b6f21d9645b165c2d834fe65f0b84055f05078e5db3fd7accd1158`.

## Offline replay

`workers.jsonl.xz` holds the 12 unmodified outputs concatenated in
worker order. Each contains 39 verification records and 36 timed
records, giving 432 timings. `workers.csv` records each original
SHA-256 and both exterior samples. The [replay](replay.py) checks
source and build metadata, regenerates the fixture, verifies individual
outputs and reuses the pinned benchmark checker. With Python 3.11+
and the measured experiment files present in the checkout, run from
this directory.

```sh
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py | diff -u TIMINGS.md -
```

If the experiment sources have since changed, use `--sources` pointing
to `tests/gpu/experiments` at the recorded commit. Source text is checked
with LF endings. Raw worker bytes are checked exactly. The independent
review reconstructed the 20 shuffles, 640 signed words, 39 verification
records and 1,210 support/threshold pairs from the fixed fixture. Review
did not run a second device campaign. Offline checks cannot attest to
hardware, reconstruct discarded per-launch traces, or independently
rebuild the original executable from its digest.
