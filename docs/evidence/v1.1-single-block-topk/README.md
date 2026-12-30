# Single-block top-k on CUDA and HIP

The [selector policy](../../cuda-template-kernel-hardening.md#top-k-policy)
already assigns every row to one of the grid's blocks. With one block the
selected IDs are final. Returning them directly cuts **448 selector launches
to 224** per measured signed resampling workload. Score launches and observed
device synchronization counts stay unchanged. This is a count of work removed.
Elapsed time, throughput and physical memory savings are unmeasured.

The scan still writes partial scores. Its single-block ID writes go to
the output instead of index scratch. Both scratch reservations, the cutoff
order, launch checks and completion paths stay in effect. Multiple blocks
continue to merge. The single-block case also occurs when requesting every
row of a large table. This change does nothing to reduce the scan cost
of emitting all those ranks.

## Scope and identities

These Linux x86-64 measurements compare native libraries from
`36b3a894fba253b07b73f3b70d9f7cddb0075670` (reference)
and `7b556406f06b8905f00d3582d712fdaa54910050` (direct).
The [standalone receipts](checks.csv) give commit, tree, source archive,
probe executable and raw result hashes. The installed acquisition packet
contains the two sets of shared-library build manifests. All installed cells
used one default CPython 3.15 wheel built from the direct revision, SHA-256
`0ebd46725f63f3682412a17f289df5a941d25e1e733ef80c701d8c581bb785fa`.

| Physical device | Target | Local compiler | Reference → direct selector calls | Score calls in each arm | Completed device syncs in each arm |
| --- | --- | --- | ---: | ---: | ---: |
| NVIDIA GeForce RTX 4060 Laptop GPU | sm_89 | CUDA 13.5.37 | 448 → 224 | 448 | 448 |
| AMD Radeon 890M | gfx1150 | ROCm 10.2, AMD Clang 24 | 448 → 224 | 448 | 784 |

Each row gives the counts **for each** of fp32, mixed and fp64 separately.
These are development builds. Support on other targets and package
qualification require their own evidence.

## Installed signed maxima

Four input columns on 32 rows, two targets and seven draws at seed 7.
The discovery budget allows four combinations per arity and uses the
three leading features to form pairs. Each report has seven candidates
and one top candidate for significance. Decision-path and time-series each run first,
repeat, target replacement and restore. Internal signed selection uses k=1. Two metrics (Pearson and Spearman), both signs, seven draws,
four analyses and two families account for 224 marked executions per arm.

Only host runtime calls within those signed ranked executions are counted.
The observer records call order and successful synchronization returns.
Kernel identities are process-local. The paired check removes exactly the
second selector entry per reference execution, labels by first occurrence,
and compares the remaining schedule, ABI events and visible reports. Plain
and traced reports agreed. The control for compiled graphs separately
verified eight replay observations per arm and rejected a short update
before the repeated analysis in each family. A replay flag concerns the
compiled artifact. It does not establish that a particular selector ran
inside graph capture.

### Replay without a GPU

From this directory with CPython 3.11 or newer, run

```sh
digest=7449929ea88a86eb516d6f3c477bf1364842d2e13206a419120524b3f94c9f00
python3 -IBS readsel68.py panel68.json.xz --sha256 "$digest" --table
python3 -IBS readsel68.py panel68.json.xz --sha256 "$digest" --trace o68rfp64a1 > ref-trace.json
python3 -IBS readsel68.py panel68.json.xz --sha256 "$digest" --source panel68/probe.py > probe.py
```

Omit the last option for machine-readable comparisons. The [reader](readsel68.py)
validates the packet, workload, rational oracle checks, rank IDs, per-draw
tables and cross-arm schedule before extraction. The packet retains all
twelve original traces, reports, acquisition source and build identities.
Machine-specific library paths in reports and receipts are replaced with
aliases. Omitted paths, logs, binaries and machine-local environments cannot
be reconstructed from their hashes. Launch offsets belong to those particular
binaries. Use new identities and rederive offsets for a fresh instrumented
acquisition. Peak queries in these traces are admission forecasts.

## Standalone arbitrary score tables

[select68.cpp](select68.cpp) feeds score words directly to the production
CUDA profile dispatch or the HIP launcher template. It checks 58 calls per
profile (38 single and 20 multi-block), 174 per arm per device. Cases include
both directions, tied rows, signed zero, subnormals, invalid scores, all
invalid, strided full selection and a grid beyond the 4096-block cap. An
independent stable integer-key sort filters nonfinite words, treats both
zeros as equal for comparison, preserves input order on ties and pads with
`UINT32_MAX`. The driver checks ranks, score bits, scratch writes, input
immutability, guard words and tails across reuse. All four selected-ID
streams matched byte for byte after removing the identifying first line.

To reconstruct a particular original stdout, emit the corresponding
`rank_header` field from [checks.csv](checks.csv) followed by LF and the
uncompressed bytes of `ranks.txt.gz`. Compare SHA-256 with the row.
[Reference](reference.txt) and [direct](direct.txt) diagnostics are identical
across devices within each arm.

### Rebuild on a matching device

Use clean source checkouts for the two commits above. Set `c` to the CUDA
13.5 toolkit root or `h` to the ROCm 10.2 root, with the corresponding
runtime on the loader path. The [build script](select68-build.sh) records
source digests, compiler versions, commands and executable hashes. The
original private environment supplied those two variables through
`ops/env.sh`. No environment script is required here.

```sh
# Choose cuda or rocm. Set the paths for the matching local toolchain.
export c=/path/to/cuda h=/path/to/rocm
backend=cuda
bash select68-build.sh "$backend" /path/to/reference build-ref
bash select68-build.sh "$backend" /path/to/direct build-direct
build-ref/select68 all reference > reference.out
build-direct/select68 all direct > direct.out
cmp reference.out direct.out
sha256sum reference.out direct.out
```

Separately, the Rust GPU tests exercised typed extrema and the two top-k
tests on each loaded library. The wide fixture reuses a 513-row table and
changes the number of requested ranks. The HIP supplemental timing target
links its grid decision to the selected product header. The current and
historical builds were checked on 24 host-side grid cases each, including
`UINT32_MAX`. For 513 rows and 513 ranks, the **historical supplemental**
helper reports three blocks, the **current supplemental** one. Both product
ABIs choose one. Neither timing executable was used for a speed comparison.
