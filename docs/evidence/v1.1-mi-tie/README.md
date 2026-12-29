# A hidden mutual-information tie changes the 5% maxT decision

A one-ULP shortfall changed the public result from **2/21, no signal**
to **1/21, signal** in eight of 24 Core cases on the main-push wheels.
The hidden competitor contributed the only mathematical hit. The
measured CUDA and ROCm installations counted it in all twelve cases
each. **Every public decision agreed with the replay of its own reported
scores**, including the eight differences from exact mathematics.

Three local Core wheels reproduced the main-push Core profiles exactly,
including every replay score. This example predates the joint-count and
adaptive-term changes. It measures a deliberately constructed finite
sample on specific installations. It gives no estimate of prevalence,
performance, release qualification or a general guarantee about any
backend's treatment of ties.

## What changed the decision

Each case requests only mutual information, two unary features, one
significance row, seed 7 and one repeat. Both interactions are visible.
Only feature A, index 0, gets a p-value. Feature B, index 1, is hidden
from that shortlist and remains in the full maxT family.

Each entry is B's score on explicit draw zero minus A's observed cutoff
in units of the last place of the result type. All four label shifts
have identical mathematical strength. A negative entry misses the tie.
Every other entry counts the hit, including zero.

| Backend and reduction | Estimator | Shift 0 | Shift 4 | Shift 8 | Shift 9 |
| --- | --- | ---: | ---: | ---: | ---: |
| Core FP32 | Adaptive and fixed | 0 | 0 | −1 | −1 |
| Core mixed and FP64 | Adaptive and fixed | 0 | −1 | 0 | +1 |
| CUDA FP32, mixed and FP64 | Fixed | 0 | 0 | 0 | 0 |
| ROCm FP32, mixed and FP64 | Fixed | 0 | 0 | 0 | 0 |

For example, Core mixed adaptive MI at shift 4 gave A
`0x1.d9e783e1b65b7p+0` and B on draw zero
`0x1.d9e783e1b65b6p+0`. At shift 9 the latter became
`0x1.d9e783e1b65b8p+0`. All other null maxima stayed below A.
The two GPUs agreed on inclusion even though their observed FP32
fixed scores differed, `0x1.55d98ap-1` for CUDA and `0x1.55d988p-1`
for ROCm. The two GPU fixtures use different shuffles for B.

For each shift we measured separate one-draw and twenty-draw public
requests. The first gave 1/2 for a miss and 1 for a hit. Neither
passes 0.05. The full request gave the same hit count, so the
plus-one p-value became 1/21 or 2/21. Independent compiled analyses
disabled permutations, recorded the original scores, replaced the
target for each modeled draw, then restored the original. Replay
compares the maximum over **both** scores with A using inclusive
equality and no tolerance. Each p-value and threshold uses the result
precision. No internal draw score or kernel dispatch was observed.

## Exact construction

Use a 16 × 16 zero matrix M. In row i place counts `65, 1, 1, 3, 58`
at columns `(i+d) mod 16` for d from 0 through 4. Add one count to
M[0,0]. Expand (A,Y) in row-major order, repeating (i,j) M[i,j]
times. This gives N = 2,049. The 16-bin template fits since
8 × 16² = 2,048. Each axis has exactly 16 distinct integer labels
from zero through fifteen. Core adaptive labels preserve that order.
Fixed-width placement multiplies by 16/15 and clamps at 15, mapping
every label to itself. Counts 1 and 65 also collide in J3's 64-slot
banks.

Let p be the draw-zero Fisher–Yates order. Set
`B[k] = (A[p[k]] − shift) mod 16`. On draw zero the shuffled target
is Y[p], which rotates M's rows by the chosen shift for B. The
selection and score controls use the Rust schedule for Core and ROCm
and the CUDA ABI 1.1 fixed-family schedule for CUDA. These are source
models. The offline test also holds the constructed features fixed
and swaps the modeled schedules. That removes every exact hit.

Every observed and shuffled table has the same marginal multiset on
each axis, fifteen 128s and one 129. With D = (128¹²⁸)¹⁵ × 129¹²⁹,
the raw mutual information satisfies

```text
exp(N × MI) = Nᴺ × ∏ kᵏ / D²
```

The product runs over occupied joint counts k. Compare those products
with integers. The bias correction is always 225/(2N), and fixed MI
also divides by ln(16). The observed A ratio exceeds 2²²⁵.
Since ln(2) > 1/2, the corrected cutoff is positive, so the zero clamp
cannot turn a smaller strength into a tie. In each modeled family the
integer check gives exactly one hit among forty candidate/draw pairs.
It is B on draw zero, with equality. The mathematical prediction is
therefore 2/21 in every case.

## Check offline

From the repository root, use Python 3.11+ and the standard library.

```sh
python3 -IB docs/evidence/v1.1-mi-tie/replay.py
python3 -IB tests/release_measure/test_mi_tie.py
python3 -IB docs/evidence/v1.1-mi-tie/replay.py --workers
```

[Replay](replay.py) verifies the [archive](workers.json.xz) SHA-256
`0a3ed2e4170b77381aa5fb3c4ad6db1906b545685d1be1baebd9cec822cad783`
before decompression. It rebuilds both wheel selection receipts,
all six original worker stdout digests, the two order hashes and
all typed feature and target hashes. The archive contains the
complete JSON workers, including every score word and public result.
`--workers` emits those verified records. The measured probe is preserved
byte for byte with LF checkouts. Its SHA-256 is
`25cc9f29457a43ee3853469d90bd9126a42f0d17b7e3a3d87cac8e25959bbbb3`.
Keep a separate source identity for any future revisions of the probe.
In total there are 120 cases,
240 public requests, 2,400 explicit draw analyses, 120 compiled
observations and 120 restorations. Across the four Core wheels the
same eight differences recur four times.

The integer proof is independent of logarithm evaluation. Separately,
the installed worker computes a scalar row-order reference with the
host's logf or log, rounding after each operation in the result lane.
A later pass with that same library recovered 54 distinct argument
and result pairs per width. The replay reconstructs every original
scalar series digest with those words. For each logarithm it first
proves an enclosure within one ULP of the stored result using rational
arithmetic. Reduce by inversion and powers of two to 1 ≤ x ≤ 2.
For z = (x−1)/(x+1) sum 2zʲ/j over odd j from 1 through 49.
The omitted tail is at most 2z⁵¹/(51 × (1−z²)). Offline checks use
no system logarithm, installed package or device.

Core matched every scalar word on this host. A separate gross error
check for GPU scores used absolute differences below 5 × 10⁻⁵ for
FP32 and 10⁻¹² for binary64. Those diagnostic limits never enter a
decision. At the measured source, Core adds terms in cell order
(`crates/gafime-cpu/src/kernels/precision.rs`, lines 1520 and 1596).
CUDA reduces lane contributions using probability ratios
(`src/cuda/precision_kernels.cu`, lines 1037–1097). ROCm uses a
count ratio and block reduction (`src/rocm/kernels.hip`, lines
1587–1667). Different arithmetic can preserve different ties.
The measurements do not isolate a particular operation as the cause
or establish a requirement to order by exact strength.

## Wheel and device identities

The [main-push workflow](https://github.com/onlyxItachi/GAFIME/actions/runs/52395064098)
built the CPython 3.15 Linux x86-64 wheels at source
`643df649080eee62635798d4a78779ce35b0520c`, tree
`345d2fa4f4c4688616d6884bc308f4b400e2cc16`. All used the
development version 1.0.0 and `cp315-cp315` Python ABI tag. These
were individual build artifacts before final bundle qualification.

| Package | Workflow artifact | ID | Wheel SHA-256 prefix |
| --- | --- | ---: | --- |
| Core | `cibw-wheels-linux-x86_64` | 18091857933 | `158e66478e0fd74d` |
| CUDA | `cibw-cuda-linux-wheels` | 18093747340 | `eff2ddeda9f9bbd5` |
| ROCm | `cibw-rocm-linux-wheels` | 18096675200 | `fb07843d65bed61c` |

The typed GPU source declares precision ABI 1.1 alongside the legacy
1.0 adapter in `src/common/gafime_gpu_abi.hpp`, lines 27–35.
The CUDA mixers differ in `src/cuda/precision_launcher.cu`, lines
1564–1579. Core's seed is defined in
`crates/gafime-cpu/src/significance.rs`, line 2914, and the
host-orchestrated GPU seed in `crates/gafime-py/src/continuous.rs`,
line 1575. The worker records capability and placement reports.
It does not independently trace negotiated ABI calls, the CUDA
native-versus-ranked branch or individual GPU instructions.

The three main-push workers ran on 2026-12-29 from 00:10:30 to
00:13:06 UTC. Probes identified a GeForce RTX 4060 Laptop GPU and
Radeon 890M Graphics. The local Core comparison ran from 00:14:32
to 00:14:34 UTC using these separate installed wheels.

| Arm | Source | Wheel SHA-256 prefix | Core MI implementation |
| --- | --- | --- | --- |
| E | `43d8dd1a3607aeadd1e7c8f9024afd67e90d3340` | `9b5904bd9c7d3b8f` | Original counting and sum |
| J2 | `33bca97818923b6eeef213357bcf24612301e52c` | `9d57fd60b77d255e` | Fixed joint counting |
| J3 | `0e8e9d4beac2d8f0e9939c612f4c517a2da3e17b` | `615a63d527fd271c` | J2 plus adaptive term reuse |

All six processes used CPython 3.15.3, NumPy 2.5.5, Polars 2.2.0,
logical CPUs 2 and 3, and one Rayon thread. Local receipts record
rustc 1.100.1, LLVM 23.1.5 and maturin 1.16.0. The archive includes
the full source, tree, wheel and executable identities, main-push
artifact digests, local build receipt digests and selected guard
fields. Capture rechecked installed Python and binary bytes against
each wheel and matched original worker hashes to launcher logs.
Original wheels, ZIPs, private logs and machine paths stay external.
Replay cannot reauthenticate the remote workflow or installation.

## Repeat on another installation

Use the [standalone probe](../../../tests/gpu/experiments/check_hidden_mi.py)
with trusted matching wheel archives, a build record's full source
label, and an isolated little-endian Linux environment with glibc.
Run each backend in its own process outside the checkout with library
and boundary overrides unset. Set `p` to the probe's absolute path and
`py` to the installation's Python. Use fresh output paths.

```sh
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -IB "$p" core --source "$sha" --wheel "$core_wheel" > core.json
"$py" -IB "$p" cuda --source "$sha" --wheel "$core_wheel" --payload-wheel "$cuda_wheel" > cuda.json
"$py" -IB "$p" rocm --source "$sha" --wheel "$core_wheel" --payload-wheel "$rocm_wheel" > rocm.json
"$py" -IB "$p" replay --source "$sha" core.json cuda.json rocm.json
```

The standalone `replay` checks fresh outputs with the matching runner,
architecture and host math library. The portable checker above applies
to the archived evidence. Worker exit 2 signals disagreement between
public results and explicit replays, exit 3 a failed score control
with public agreement. A mathematical tie lost consistently in both
can coexist with exit 0, as it did on Core here.
