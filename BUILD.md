# GAFIME Build and Distribution Guide

## Wheel Architecture and Payloads

GAFIME v1 separates the stable Python/Rust API from vendor GPU runtime payloads.
This is required because Python wheel tags distinguish Python ABI, OS, and CPU
architecture, but not local GPU vendor. CUDA and ROCm Linux wheels are both
x86_64 platform artifacts from pip's point of view, so GAFIME makes vendor GPU
payloads explicit instead of relying on hardware-dependent wheel selection.

Distribution target for v1:

- `gafime`: thin `python/gafime` package plus the PyO3/Rust boundary.
- `gafime-cuda`: NVIDIA CUDA native payload built from `src/cuda`.
- `gafime-rocm`: AMD ROCm/HIP native payload built from `src/rocm`.
- macOS arm64 `gafime`: the base wheel also carries
  `gafime/_metal/libgafime_metal_v1.dylib` and its paired
  `gafime/_metal/gafime_metal_v1.metallib`.

Install Stable Core and the selected payload as separate projects.
Payload metadata enforces exact Core alignment.

```bash
python -m pip install gafime gafime-cuda
python -m pip install gafime gafime-rocm
```

Use `--pre` to permit beta or release-candidate versions:

```bash
python -m pip install --pre gafime gafime-cuda
python -m pip install --pre gafime gafime-rocm
```

Core has no payload extras or payload dependencies. CUDA and ROCm payloads
require the exact matching Core version. CUDA is available only on Linux
x86_64 and Windows AMD64 and dynamically requires the system CUDA 13 runtime;
the wheel carries no CUDA runtime library. ROCm is available only on Linux
x86_64 and dynamically requires the system ROCm runtime; Windows ROCm is not a
release target. Apple Silicon Metal is built from `src/metal` and bundled in the
macOS arm64 Core wheel, not a fourth vendor package.

Consult [release status](docs/releases/STATUS.md) for published versions and
qualified artifacts. Build the checked-out source as described below when
qualifying repository changes.

Core and payload distributions build dedicated CPython wheels for each
supported minor version. Python's Stable ABI and `abi3` are not used.
Windows ARM64 uses an ARM64 Python 3.11 workflow host while cibuildwheel
provisions every target interpreter from the official
`pythonarm64` NuGet packages.

### Payloads Included

- **Windows / Linux (`x86_64`)**:
  - Rust/PyO3 `gafime.gafime_py`: Python boundary, orchestration, CPU kernels, and C ABI loaders
  - NVIDIA CUDA payloads are distributed through `gafime-cuda`
  - AMD ROCm/HIP payloads are distributed through `gafime-rocm`
- **Windows / Linux (`arm64` / `aarch64`)**:
  - Rust/PyO3 `gafime.gafime_py`
  - NVIDIA CUDA payloads are intentionally excluded from ARM wheels.
- **macOS (`arm64`)**:
  - Rust/PyO3 `gafime.gafime_py`
  - Apple Metal payload from `src/metal`

See [docs/backend-selection.md](docs/backend-selection.md) for resolver and
payload package policy.

## Building the Wheel Locally

To emulate the CI pipeline locally, ensure you have:

1. CPython 3.11 through 3.15, matching the [wheel matrix](docs/releases/release-artifact-matrix.md)
2. Rust 1.89+ (the MSRV; official release builds use exact Rust 1.100.1)
3. Maturin 1.16.0, matching the root PEP 517 build requirement
4. CUDA Toolkit 13.5 when building the CUDA payload locally
5. ROCm 10.2.0 HIP toolchain when building the ROCm payload locally

```bash
python -m pip install "maturin==1.16.0"
maturin build --release --locked
```

Core uses PyO3 0.30.1 with one extension per CPython ABI. Maturin sets
[`PYO3_BUILD_EXTENSION_MODULE`](https://pyo3.rs/v0.30.1/building-and-distribution)
during extension builds. Leave this variable unset for Rust tests that link
the interpreter. Upstream interpreter support does not change the wheel
matrix until GAFIME qualifies that interpreter separately.

For editable local development:

```bash
maturin develop
```

For local CUDA payload development builds:

```bash
uv pip install -e .
python .github/scripts/stage_gpu_payload.py cuda payload-src/gafime-cuda
uv pip install -e payload-src/gafime-cuda --no-build-isolation
```

For local ROCm/HIP payload development builds:

```bash
uv pip install -e .
python .github/scripts/stage_gpu_payload.py rocm payload-src/gafime-rocm \
  --rocm-wheel-policy system
GAFIME_ROCM_ARCHS=<rocm-offload-target> uv pip install -e payload-src/gafime-rocm --no-build-isolation
```

ROCm/HIP payload build controls:

- `GAFIME_ROCM_WHEEL_POLICY=system`: the only distribution policy. The payload
  requires a compatible host ROCm userspace and never bundles it.
- `GAFIME_ROCM_ARCHS=<rocm-offload-target>[,<rocm-offload-target>...]`:
  explicit HIP offload targets.
- Missing `hipcc` fails the `gafime-rocm` payload build.
- Runtime selection remains explicit: `backend="rocm"` or `backend="hip"` loads
  only the approved ROCm/HIP C ABI payload and must not fall back silently.

Release ROCm wheels are compiled inside the `manylinux_2_28` EL8 baseline with
AMD's signed ROCm 10.2.0 RPMs. They retain the truthful raw
`linux_x86_64` tag, contain no ROCm userspace, and are attached to the GitHub
Release. PyPI receives the buildable ROCm sdist. Do not repair or retag the
wheel as manylinux. The exact system-runtime, ELF, and size contract is defined
in `docs/rocm-wheel-policy.md`.

For local macOS arm64 base-wheel staging:

```bash
python .github/scripts/stage_metal_payload.py
maturin build --release
```

The helper builds `src/metal` through CMake and stages the dylib/metallib under
`python/gafime/_metal` for that wheel build. They are generated release inputs,
not tracked binaries. Staging defaults `MACOSX_DEPLOYMENT_TARGET` to `11.0`,
matching the arm64 wheel tag; set the environment variable explicitly only when
building a deliberately newer macOS target.

Native macOS CI provisions the exact Rust 1.100.1 toolchain through the executable
at `$HOME/.cargo/bin/rustup`, which its later build steps use. A separate
system/Homebrew `rustup` on `PATH` does not prove that this home-owned executable
exists; a missing home installation must be bootstrapped before validation.

For Linux x86-64 native SDK fixture builds, see the
[host compiler checks and reproduction commands](docs/evidence/v1.1-native-build-tools.md).
The CUDA source workflow installs CMake 4.5.1 and Ninja 1.13.2 from
[hashed build-tool wheels](.github/scripts/linux-sdk-build-tools.txt).
This applies to the CMake tests. The CUDA and ROCm package builders
invoke their vendor compilers directly.

## Developer Docker Images

Docker files in this repository are source-build development environments, not
distribution images.

```bash
docker compose run --build gafime-cuda-dev
docker compose run --build gafime-core-smoke
```

`gafime-cuda-dev` uses the CUDA 13.5 development image, installs the base
package from source, stages the local CUDA payload with
`.github/scripts/stage_gpu_payload.py`, and installs that payload without
fetching a published wheel. Set `INSTALL_CUDA_PAYLOAD=0` at build time if you
only want the base package inside the CUDA toolchain image.

CUDA payload translation units use C++20. The template-specialized kernels do
not require C++23, and C++20 keeps the CUDA 13.5 payload build compatible with
both supported Linux host compilers and Visual Studio 2026 on Windows.

Host-only C++ ABI validation fixtures use C++23, including sanitizer runs.
The external C ABI consumers remain C11 to verify that the public header does
not require C++ for integration.

`gafime-core-smoke` skips CUDA and ROCm, builds the base package, and runs a
small Rust/PyO3 CPU smoke test.

## CUDA Architecture Strategy (SASS vs PTX)

The distributed `gafime_cuda` backend uses `-cudart shared`. Linux payloads
dynamically require `libcudart.so.13`. On Windows, CUDA 13.5 links NVIDIA's
shared-runtime hybrid loader, which resolves the driver-provided
`nvcudart_hybrid64.dll`. The wheels exclude all CUDA runtime libraries, so users
must provide a compatible system CUDA 13 runtime. The full CUDA Toolkit is
needed only to build the payload from source.

We use a "Fat Bin" approach containing pre-compiled binaries (SASS) for all modern architectures, plus a dynamic forward-fallback (PTX):

- **`sm_75`** (Turing: RTX 20-series, T4)
- **`sm_80`** (Ampere: A100, A30)
- **`sm_86`** (Ampere: RTX 30-series, A40)
- **`sm_89`** (Ada Lovelace: RTX 40-series, L40)
- **`sm_90`** (Hopper: H100, H200)
- **`sm_100`** (Blackwell datacenter)
- **`sm_120`** (Blackwell consumer)
- **`compute_120`** (PTX fallback for forward-compatible Blackwell-class drivers)

The listed SASS targets avoid runtime device-code compilation on those exact
architectures. `compute_120` remains the PTX fallback for compatible newer
drivers and devices.

The distributed CUDA package stages and compiles `precision_kernels.cu` and
`precision_launcher.cu` plus their non-RT headers, including
`precision_kernels.cuh` and the shared launch-policy declarations in
`kernels.cuh`. Frozen ABI 1.0 entry points are thin adapters into the same
profile-specialized internals; the distribution does not compile a second
legacy engine. It defines
`GAFIME_CUDA_DISTRIBUTION_NO_RT=1`; RT/OptiX sources cannot enter its wheel or
sdist. Local repository CMake builds may explicitly select
`GAFIME_CUDA_RT_BUILD_MODE=on` or `both` with a configured OptiX include
directory. Those experimental outputs are never release artifacts. The staged
NVCC build uses relocatable device code because template specializations are
defined in the kernel translation unit and launched from the separate launcher
translation unit, matching CMake's separable-compilation contract.

## CPU SIMD Safety Strategy

Rust owns CPU execution in `crates/gafime-cpu`. Baseline planning,
orchestration, report construction, and backend selection stay in safe Rust.
ISA-specific kernels live behind the safe dispatch API in
`crates/gafime-cpu/src/dispatch.rs`.

Wheel builds must not use global `-march=native`, global AVX flags, or global
SVE/NEON flags. Runtime dispatch selects the best supported kernel and otherwise
uses a profile-specialized scalar implementation. Unsafe Rust is allowed only
for tightly scoped SIMD lowering, compiler intrinsics, or unavoidable ABI shims,
and must remain behind a safe API.

## v1 Local Development Notes

Native Rust planning, CPU kernels, GPU C ABI launchers, and public top-level
Python API behavior should be tested locally before release builds:

```bash
cargo test --workspace
PYTHONPATH="$PWD/python" python -m pytest tests/python -q
PYTHONPATH="$PWD/python" python tests/release_measure/contract_00_policy_files.py
PYTHONPATH="$PWD/python:$PWD/tests/release_measure" python tests/release_measure/contract_01_top_level_numpy_parity.py
PYTHONPATH="$PWD/python:$PWD/tests/release_measure" python tests/release_measure/contract_02_feature_generation_reference.py
python tests/release_measure/v1_architecture_gate.py
```

When CUDA and ROCm payloads are available, rebuild them and their ABI smokes
from the selected trusted source in user/root-owned build directories that
other users cannot modify. GPU smoke executable paths must be explicit; the
gate does not discover executables in shared temporary storage. For a local
CUDA `both` test build and ROCm test build, run:

```bash
export GAFIME_CUDA_ABI_SMOKE="$PWD/build/cuda-template-hardening-both/gafime_cuda_v1_abi_smoke_no_rt"
export GAFIME_CUDA_RT_ABI_SMOKE="$PWD/build/cuda-template-hardening-both/gafime_cuda_v1_abi_smoke_rt"
export GAFIME_ROCM_ABI_SMOKE="$PWD/build/rocm-template-hardening-default/gafime_rocm_v1_abi_smoke"
python tests/release_measure/v1_architecture_gate.py --include-gpu
PYTHONPATH="$PWD/python:$PWD/tests/release_measure" python tests/release_measure/backend_02_cross_backend_parity.py
PYTHONPATH="$PWD/python:$PWD/tests/release_measure" python tests/release_measure/backend_03_e2e_smoke_per_backend.py
```

The gate validates POSIX ownership, executable permissions and canonical
parent-directory safety for all three smoke executables. It fails closed on
platforms without those checks. This is filesystem selection safety, not proof
of compiler/source provenance; the operator must still build the selected
smokes from the intended source. See [native boundary snapshots](docs/native-boundary-snapshots.md).

Release validation focuses on continuous interactions, native decision paths,
time-series candidates, compile artifacts, backend graph launch paths, and
native compact report/export behavior through the top-level API.

Do not start final wheel builds, version bumps, tags, or publication without
maintainer approval.

### v1 CI Wheel Build Notes

These are the v1.1 development build inputs. For published v1.0.0 artifacts
use the [corresponding build guide](https://github.com/onlyxItachi/GAFIME/blob/v1.0.0/BUILD.md).

The GitHub wheel workflow targets CUDA Toolkit 13.5.0 on Linux and Windows
x86_64. Native CI also runs the CUDA 13.3 lifecycle fixtures for compatibility.
The Linux CUDA and ROCm builders use one digest-pinned AlmaLinux 8.10
`manylinux_2_28` image. The [bootstrap](.github/scripts/provision_gpu_rpms.sh)
checks every [NVIDIA](.github/scripts/cuda_13_5_rpms.sha256) or
[AMD](.github/scripts/rocm_10_2_0_rpms.sha256) RPM against the checkout's
SHA-256 manifest and vendor key before installing local packages. The
image's OS repositories resolve host dependencies. Run this helper only
inside the disposable CI container.

Windows x64 uses VS 2026 with MSVC 14.52. Before building the workflow
verifies the NVIDIA 13.5.0 redistribution manifest, each selected component
archive, all three compiler and inspection tool versions and the host
compiler seen by NVCC. The toolkit is local to the job. Independent Linux
CUDA checks also pin NVIDIA's `cuda_cudart` 13.5.37 archive. GPU userspace
libraries remain external to the distribution. See the
[SDK validation record](docs/evidence/v1.1-gpu-sdk-transition.md) for scope.

ARM distribution wheels are built by separate jobs:

- `ubuntu-24.04-arm` -> `manylinux_2_28_aarch64`
- `windows-11-arm` -> `win_arm64`

Those jobs build only the Core distribution: Rust orchestration plus the Rust
CPU scalar/NEON path. Installed-wheel and archive-composition gates verify that
no CUDA or ROCm payload is present in an ARM wheel.

`.github/workflows/build_wheels.yml` runs on pull requests, pushes to `main` and
protected `release/v*` candidate branches, and manual dispatch. It builds,
validates, and freezes one immutable release bundle but never publishes. The
candidate lifecycle and eligible frozen-build identity are defined in
[`docs/releases/release-branches.md`](docs/releases/release-branches.md).
`.github/workflows/publish_release.yml` is manual-only and binds an exact
successful build run to an exact tag commit. It publishes Core first, then CUDA
and ROCm, verifies public exact-version installs, and only then creates the
GitHub Release.

### Strict Validation in CI

`tests/release_measure/artifact_01_release_composition.py` enforces archive
identity, dependency direction, dedicated CPython tags, backend separation, and
the frozen publication graph. Core platform dependencies may be repaired by the
normal wheel toolchain; CUDA and ROCm vendor runtimes are never bundled.

Core and payload builds are separate jobs rather than environment-selected
variants of one wheel. The payload archive gates fail if a declared x86_64 GPU
wheel lacks its native payload, while Core and ARM archive gates reject vendor
payload files. Installed-wheel smokes verify the Rust/PyO3 CPU runtime path.

Payload artifact gates install the exact base and payload wheels outside the
checkout, compare distribution versions, exercise automatic discovery, inspect
the required C ABI exports without invoking CUDA/ROCm hardware execution, and
reject mixed vendor contents. The macOS arm64 gate additionally executes the
public `backend="metal"` API against the bundled payload on Apple hardware.
