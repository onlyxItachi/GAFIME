# Full-family MI96 with a private bank of null targets

This standalone experiment measures a warm maxT request on a fixed resident
family. [Results and limitations](../../../docs/evidence/v1.1-mi96-full-null/README.md)
include both primary and adverse controls. No production dispatch, general
permutation protocol or unbounded family is exposed.

## Reproduce on Linux

Use the recorded revision `e0a11b09e734c4e360b31c0bcb60ba694f5737f9`,
a new writable build directory, one supported CUDA 13.5 device at ordinal
zero (SM 8.9), and a trusted local CMake build. The driver checks the
descriptor, graph capability and symbol owner. The caller must verify
the actual library bytes before and after each process. The digest
argument identifies the measurement and only undergoes syntax checks in
the driver. Use a private, stable directory without competing writers.

From the repository root, with an absolute `build` path and the CUDA
toolkit on the executable and runtime library paths, run

```bash
set -euo pipefail
p=tests/gpu/experiments
cmake -S src/cuda -B "$build/lib" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off
cmake --build "$build/lib" --target gafime_cuda_v1 -j1
so="$build/lib/libgafime_cuda_v1.so"
sha=$(sha256sum "$so" | cut -c1-64)
python3 -IB "$p/cuda_mi_tag_emit.py" "$build"
nvcc --threads 1 -ccbin /usr/bin/g++ -std=c++20 -O3 \
    -gencode=arch=compute_89,code=sm_89 -rdc=true --cudart shared \
    -DGAFIME_GPU_BUILDING_DLL -Xcompiler=-pthread,-fno-fast-math,-ffp-contract=off \
    -Xptxas=-v -I src/cuda -I src/common -I "$build" \
    "$p/cuda_mi_prefix_study.cu" -ldl -o "$build/tag"
verify_so() { echo "$sha  $so" | sha256sum --check --strict - >&2; }
check_study() {
    verify_so
    "$build/tag" "$so" "$sha" "$@"
    verify_so
}
check_study check > "$build/check.jsonl"
verify_so
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 38 \
    --log-file "$build/memcheck.log" "$build/tag" "$so" "$sha" check > "$build/memcheck.jsonl"
verify_so
cmp "$build/check.jsonl" "$build/memcheck.jsonl"
```

Require 13 complete cases after the two metadata lines, no skipped
checks and no sanitizer errors or leaks. The reference used a release
library built at `47491853` with the same runtime inputs. Record fresh
binary identities for a new build. The emitter verifies the parent
histogram source and extracts its established reduction. Keep its
byte checks intact. The reference run checked driver and library bytes
at both ends of each eight-process block. For new runs the wrapper above
also checks the library around each invocation.

## Timed panels

Use `check_study bench 0 short` for block zero of the short panel.
Each invocation is one process. Record its three JSON lines in a new
file. Keep stdout separate from telemetry. Use the order below for block
zero, reverse that order for block one, shift the original left by two
for block two and reverse that shifted order for block three. Continue
through block seven, shifting each pair by two more places.

```text
short balanced five_tall pair_skew pair_dense five_dense five_wide pair_masked
```

Each process warms all arms, then takes eight rounds in balanced
positions. Each timed worker checks every returned corrected word and
the private draw scores against its reference. The private methods also
check all host bank bytes, with D2H verification of the bank during
the separate gate. The public controls compare every prefix during
that gate. Observed thresholds, input validation, resource allocation
and audit copies outside the call are excluded. Public internal checks
and target restoration remain inside the ABI interval. The private
shuffle clock is nested. Zero in the raw ABI shuffle field means
unavailable.

- `eager` and `graph` use the public library. Requesting capture does
  not attest to replay.
- `native` supplies the established per-draw score kernel with the
  uploaded bank. `grid` maps draw and candidate to separate axes.
- `recount` prepares labels and marginal counts, then constructs the
  paired counts again. `lean` omits unused marginal writes. Both compute
  one global histogram per candidate and target.
- `grid_swap` and `lean_swap` change how the host target bank is built.
  A byte-preserving shuffle replaces the index allocation and gather.

The private implementation admits only the fixed seed and implicit
schedule used by these fixtures. Full-bank workspace grows with the
number of rows, candidates and draws. The implementation cannot be
selected for an arbitrary resident request. A supported route would need
explicit memory admission, tiled alternatives, lifetime, graph and
recovery rules, plus independent profile and hardware qualification.
