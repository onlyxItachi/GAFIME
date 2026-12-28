# Explicit offsets can change both sides of a maxT decision

The native significance API accepts an in-range row index for every
target element. Repeated indices can change the sample moments. The
original CUDA covariance cache assumed a bijection. An explicit gather
could therefore miss a hit or add one. Ordinary generated permutations
are bijections. Sampling with replacement is a different null model.

## A four-row witness

Take two unit-sign columns X = (−1, −1, 1, 1), Z = (−1, 1, −1, 1)
and Y = (−3, −1, 1, 3). The observed squared correlations are 4/5
and 1/5. Each column sums to zero, so for any gathered target V,

```text
r² = (X · V)² / (4 Σ V² − (Σ V)²)
```

Use zero for a constant target. The old fast path retained the original
denominator of 80. For one draw the reported p is 1 on a hit and 1/2
otherwise. This fixture gives the same inclusive decisions for |r| and
r². The maximum covers both columns.

| Offsets | Max r² with fresh moments | With old moments | Correct p for X | Old p |
|---|---:|---:|---:|---:|
| 1,1,2,2 | 1 | 1/5 | 1 | 1/2 |
| 0,2,3,3 | 2/3 | 4/5 | 1/2 | 1 |

## Measured schedules on device 0

2026-12-28 UTC. Native shared libraries built in Release mode with CMake
4.5.1 and Ninja. The same C++ source at
`1e371638c31f2a85a51b19ba69e6a3bfe97b1e6b` was compiled with GCC 15.2,
C++20 and `-O2`. It checks fresh uploads and the restored observed
scores before reporting schedule mismatches. Each cell covers seven
schedules, including a rejection with untouched output and recovery.
The CUDA executable was identical for both libraries.

| Library source | Device | Requests | Mismatched schedules |
|---|---|---|---:|
| [aabd1482](before.txt) | RTX 4060 Laptop, sm_89, CUDA 13.5.37 | ABI 1.0 and 1.1, eager and graph | 32/56 |
| [e87407df](after.txt) | same | same | 0/56 |
| [922bff9c](control.txt) | Radeon 890M, gfx1150, ROCm 10.2 | ABI 1.1, eager and graph requested | 0/42 |

ABI 1.1 covers FP32, mixed and FP64. The graph flag requests a route.
[HIP executes the null draws eagerly](../v1.1-hip-permutations/README.md).
These counts describe deterministic cases, including several profiles of
the same example. They are neither error rates on typical data nor
measurements of the public Python engine.

## Replay

Run `python3 -IB docs/evidence/v1.1-explicit-gathers/replay.py` from
the source root. A separate rational calculation reconstructs all 154
schedule rows under the correct and stale denominator rules, checks the
rejections and compares the complete text and SHA-256 of each transcript.
This replays the decisions offline. It does not execute a GPU.

For the original physical comparison, build each backend at the source
below with tests enabled and its architecture specified. CUDA used
`-DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off`,
HIP used `-DCMAKE_HIP_ARCHITECTURES=gfx1150`. In a scratch tree with
`src/common` and `tests/gpu/repeated_target_offsets.cpp` from the probe
commit, set `BACKEND` to `CUDA` or `ROCM` and `LIB` to the absolute library
path. Use just that library's directory ahead of other search paths.
The negative control intentionally exits 1.

```sh
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -Isrc/common \
  "-DGAFIME_OFFSET_BACKEND=GAFIME_BACKEND_${BACKEND}" \
  tests/gpu/repeated_target_offsets.cpp "$LIB" -o check
LD_LIBRARY_PATH="$(dirname "$LIB"):${LD_LIBRARY_PATH:-}" ./check
```

The first three lines give the library commits and local SHA-256 digests
in table order. The last three identify the probe source and executables.

```text
aabd148232b8aee71cdeff552d047a0d118a291b  a310087c9ad05128288d8e3f90558cd1a5f6210e405f95897500543502177dd8
e87407df840c6b2b4551021010a9ae8ae7a5077c  0e71713e8576c99a0ad615e4282adae05e3bb96d0500e6ea2aa3908fe536007a
922bff9c8ee3fc5fdd1384331367cf0bee96c56b  24e5e8b02dcf50e68d1e79d3bb8689101cabb68addc0f2deaa49deb8bc8c4c6b
probe  36d299eabde96161b2bd53ace92633689b41fc9dc05423d15d5dbebba0c8d180
CUDA   1f43dcd0c766df7b234b03339384d0268845d6c8e26014c8ea0098d7d609ed93
ROCm   e38f0488d2fce1035c7f91b6dbc244d3c567a5985f58ea47373973f194651cfe
```

The [current regression](../../../tests/gpu/repeated_target_offsets.cpp)
extends that probe with nonfinite inputs, scaling transitions, a
reduction-order witness, a hidden winner and an additional failure path.
Its output is intentionally distinct from the recorded seven schedules.
