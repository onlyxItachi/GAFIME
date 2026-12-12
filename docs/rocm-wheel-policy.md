# ROCm Distribution Policy

This page describes v1.1 development. The published
[v1.0.0 policy](https://github.com/onlyxItachi/GAFIME/blob/v1.0.0/docs/rocm-wheel-policy.md)
continues to describe its ROCm 7.2.3 artifacts.

| Distribution | Platform | Runtime ownership | PyPI |
|---|---|---|---|
| `gafime-rocm` | Linux x86_64 | compatible system ROCm 10.2.0 | sdist only |

There is no bundled-runtime ROCm distribution. GAFIME wheels and sdists carry
only GAFIME source or binaries; they do not vendor HIP, HSA, COMGR, or other
ROCm userspace components.

## System Policy

The machine-readable policy is
`.github/scripts/rocm_10_2_0_system_policy.json`. The release build uses pinned
ROCm 10.2.0 inputs for the contracted 13-target GFX set. Every generated wheel
must:

- contain only the GAFIME ROCm native payload and package metadata;
- contain no wheel-private ROCm library directory or repair SBOM;
- contain no RPATH or RUNPATH;
- depend directly on exactly one ROCm runtime SONAME,
  `libamdhip64.so.7`;
- retain the truthful `linux_x86_64` platform tag;
- remain below the checked compressed, uncompressed, and native-payload size
  ceilings;
- report `wheel_policy="system"` and `userspace_bundled=false`.
- report precision ABI 1.1 with `fp32`, `mixed`, and `fp64`; all three
  specializations are compiled into the same payload binary.

The direct-dependency allow-list also admits the host OS threading library
`libpthread.so.0` for POSIX mutex linkage on the glibc 2.28 build baseline.
This dependency is optional because newer glibc can provide threading through
`libc.so.6` without a separate `DT_NEEDED` entry. It does not authorize bundling
threading libraries or additional ROCm userspace. Undeclared SONAMEs remain
rejected, and the no-vendoring and RPATH/RUNPATH checks are unchanged.

The CI builder uses AMD's versioned ROCm 10.2.0-2 RPMs under
`/opt/rocm/core-10.2`. Its own userspace resolves through `lib`. The
[SDK validation record](evidence/v1.1-gpu-sdk-transition.md) distinguishes
build targets from device execution and reports measured wheel sizes.
Retain the 33 MB native, 34 MB uncompressed wheel and 6 MB compressed wheel
limits alongside the independent ELF and dependency checks.

The host owns the kernel driver and one coherent ROCm userspace. GAFIME does
not install, update, or select between host ROCm generations.

## Publication

Raw `linux_x86_64` wheels are not accepted by PyPI, and
`libamdhip64.so.7` is not a manylinux-allowed external dependency. GAFIME does
not repair or falsely retag these wheels.

For each declared CPython version:

- the frozen GitHub Release includes the matching
  `cpXY-cpXY-linux_x86_64` wheel;
- PyPI receives the matching `gafime-rocm` source distribution;
- a public-install gate builds that sdist against the pinned system ROCm
  environment before the GitHub Release is created.

Every payload requires the exact matching `gafime` Core version. Core has no
ROCm dependency or extra.

## Build And Validation

Stage the source payload:

```bash
python .github/scripts/stage_gpu_payload.py rocm payload-src/gafime-rocm \
  --rocm-wheel-policy system
```

Build it with an installed ROCm development toolchain:

```bash
GAFIME_ROCM_ARCHS=linux-release \
  python -m build --wheel payload-src/gafime-rocm
```

The packaged `build_policy.json` describes release requirements. For a
source install, `hipcc` comes from PATH and automatic detection or
`GAFIME_ROCM_ARCHS` selects targets. The policy cannot attest to that
compiler, builder image or target set. Keep the build log and verify the
native `GAFIME_ROCM_BUILD_INFO:arch=` marker for actual targets. CI
compares it against the complete policy and checks all code objects. The
installed verification step additionally queries HIP runtime version
71726434 through the loaded payload because `libamdhip64.so.7` also
appears on the previous SDK.

Inspect an installed payload:

```bash
gafime --check --backend rocm
gafime --check --backend rocm --precision fp64
```

The release archive gate checks:

- exact policy equality with the checked-in system manifest;
- per-CPython filename and internal wheel tags;
- absence of ROCm userspace and private search paths;
- direct ELF dependencies and the required runtime SONAME;
- artifact size ceilings;
- clean installed discovery and ABI exports;
- exact three-profile capability masks and physical execution evidence;
- public source installation against pinned ROCm 10.2.0.

`rocm-wheel-policy-report.json` is uploaded as build evidence outside the
frozen release bundle. Its schema-v2 `wheels` list covers every
manifest-declared CPython artifact while sharing one checked policy identity.
It is not a performance claim or a legal opinion.

## Compatibility Boundary

Supported hardware, operating system, kernel driver, and permissions remain
AMD prerequisites. AMD's
[ROCm compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)
and
[installation guide](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html)
remain authoritative.

This policy does not claim that arbitrary ROCm generations are
interchangeable, and it does not support multiple HIP/HSA runtime generations
in one process.
