# HIP Spearman graph dispatch regression

Use Linux with a visible ROCm device 0, the matching runtime on the library
path, and an unstripped local payload. The test links the public C ABI and
uses the checkout's [ABI 1.1 adapter](../../../src/common/precision_abi_smoke_adapter.hpp)
for mixed scores. No HIP headers or CMake test registration are needed.
Run separately for each payload. Set `lib` to its absolute DSO path.

```bash
set -euo pipefail
src=tests/gpu/experiments/rocm_replay_dispatch
out=$(mktemp -d)
export LC_ALL=C DEBUGINFOD_URLS=
export LD_LIBRARY_PATH="$(dirname "$lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -z "${LD_PRELOAD:-}"
c++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -Isrc/common \
    "$src.cpp" "$lib" -o "$out/check"
ldd "$out/check" | grep -F "$lib "
sha256sum "$lib" "$out/check" "$src.cpp" "$src.py" > "$out/inputs"
"$out/check" > "$out/direct"
python3 -IB "$src.py" emit "$lib" > "$out/dispatch.gdb"
gdb -nx -batch -x "$out/dispatch.gdb" --args "$out/check" > "$out/log" 2>&1
sha256sum -c "$out/inputs"
python3 -IB "$src.py" check "$out/log" "$out/direct"
```

The default check expects draw-local eager ranks at
`922bff9c8ee3fc5fdd1384331367cf0bee96c56b`. Append
`--historical-aabd1482` for `aabd148232b8aee71cdeff552d047a0d118a291b`
or `--guarded-66a87b9b` for `66a87b9bca89317a62e850b7c36544ec7cadda96`.
Record source revisions, build flags and runtime versions.
Compare the three direct transcripts
byte-for-byte on the same device. Avoid publishing local paths from GDB
or the loader. This is a correctness and dispatch probe without timing.

The 512 rows are 32 copies of the Cartesian product of two four-level
axes A and B. The original target is −A, the replacement B. Each matching
axis has unit absolute Pearson and average-tie Spearman, with R² one.
An independent axis has zero scores. For a perfect association at two
or four equiprobable bins the corrected normalized MI is
`1 − (bins − 1)² / (2 × 512 × log(bins))`. The independent MI clips to
zero. The host log cross-check allows 2e-6 for legacy FP32 or 2e-13 for
mixed. All eager, captured and replayed score comparisons are bitwise.

- ABI 1.0 pre-grows storage with two Pearson candidates, captures a cold
  single-candidate Spearman call and warms ranks on two eager candidates.
  The next eager single must use direct ranking. The same graph must
  launch again without another capture. The historical eager single
  submits the cached scorer.
- Both handles exercise six metric slots, change only the fifth with a
  fresh generation, change the MI resolution at the same generation,
  shrink to four slots, replace the target and restore it. Each triplet
  requires eager scoring, a new capture and an immediate replay.
- Mixed ABI 1.1 tests eager and graph-requested maxT. The three explicit
  bijections produce a target independent of both axes, −A, then −B.
  Inclusive ties give 0.75 for A and 1 for B in every slot. A bad second
  draw must leave all p-values untouched. The original scores must
  return after each successful or rejected schedule. The guarded path
  uses direct ranks and eager launches on every draw. The historical
  path rebuilds ranks every draw and also recaptures when graphs are requested.
  The default policy rebuilds ranks every draw and always submits eagerly.

The decoder matches host rank-builder, scorer and MI stubs, graph
instantiation and launch calls in order. A replay emits no new kernel
submission stub. Markers describe host submissions. Completion and
result checks come from the synchronous API calls and the matching
standalone transcript. Missing symbols or unexpected submissions fail.
