# Bounded CUDA Pearson packets

**Experimental, outside every normal target.** The
[measurements](../../../../docs/evidence/v1.1-cuda-pearson-packets/README.md)
compare the ordinary library against separate and fused postprocessing
on one sm_89 device. Reproduction uses three complementary checks.

* The [bank](bank/README.md) includes the ordinary kernel translation
  unit and compares raw null score bits against each K and a host model.
* A [private source overlay](overlay/README.md) adds a K-wide stream of
  target shuffles to the real launcher. The split variant keeps the
  native postprocessing launches. The fused variant combines them for
  up to 256 descriptors. Both use the ordinary exports.
* The [ABI driver](driver/README.md) loads one library at a time. It
  verifies final p-values, residency and resource forecasts. Its
  distribution checks place caller observations directly at each
  model maximum and its next higher representable value.

## Offline verification

Run the following from this directory with CPython 3.13+ and
`math.fma`. The second command regenerates the long bank inputs on CPU.
Omit `--replay-bank` for a short replay that checks all logged decisions
but regenerates score words for the small set only.

```sh
python3 -IBS audit.py
python3 -IBS bank/verify.py --replay-bank
```

## Build and run one configuration

Use a clean Linux system with a visible SM 8.9 GPU, CUDA 13.5.37, GCC
15.2, CMake 4.3.2 and Ninja 1.13.2 to reproduce the measured
configuration. Check usable RAM, VRAM, disk space and other GPU work
before allocating. Respect the workstation guard. Use a private scratch
directory outside any Git worktree. No installation is required.

Set absolute paths `KIT` to this directory, `REPO` to a repository with
the pinned commit, `CUDA_HOME` to the toolkit and `OUT` to existing,
private, empty external storage. The shared libraries require `libcudart.so.13`.
For a private toolkit, make its runtime visible to the dynamic loader
in this shell before launching the client. Use the following Bash commands for
each `ARM` in `stock split1 split2 split4 fused1 fused2 fused4`. Build
one at a time. Each gets a fresh export and a separate process per mode.
Use the [bank instructions](bank/README.md) for its independent executable.

```bash
set -euo pipefail
umask 077
ulimit -c 0
: "${KIT:?}" "${REPO:?}" "${CUDA_HOME:?}" "${OUT:?}"
case "${ARM:?}" in
  stock) k=0 ;;
  split[124]|fused[124]) k=${ARM: -1} ;;
  *) exit 2 ;;
esac
rev=3fa430e4574f223c90c76cd2130e3f2a8de59937
test "$(git --no-replace-objects -C "$REPO" rev-parse "$rev^{tree}")" = 668c5863a3796c2139d8a59b420e73f27fe542e7
d="$OUT/$ARM"
mkdir -m 700 "$d"
git --no-replace-objects -C "$REPO" archive "$rev" -- src/common src/cuda | tar xf - -C "$d"
cd "$d"
export TMPDIR="$d" CUDA_CACHE_DISABLE=1 LC_ALL=C
python3 -IBS "$KIT/audit.py" --base "$d" > base-check
if [[ $k != 0 ]]; then
  flags=()
  if [[ $ARM == fused* ]]; then flags+=(--fused); fi
  python3 -IBS "$KIT/overlay/apply.py" "$d" "$k" "${flags[@]}" > rendered.json
fi
g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I src/common \
  "$KIT/driver/probe.cpp" -ldl -o probe100
cmake -S src/cuda -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc" -DGAFIME_CUDA_ARCHITECTURES=89-real \
  -DGAFIME_CUDA_RT_BUILD_MODE=off "-DCMAKE_CUDA_FLAGS=--threads 1 --split-compile 1"
cmake --build build -j1 --verbose > compile.log
so="$d/build/libgafime_cuda_v1.so"
nm -D --defined-only --format=posix "$so" | cut -d' ' -f1,2 | sort > exports
"$CUDA_HOME/bin/cuobjdump" --dump-resource-usage "$so" > resources
sha256sum probe100 "$so" src/cuda/precision_{launcher,kernels}.cu > identities
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv > device
for mode in all census cap; do
  GAFIME_PACKET99_TRACE=1 ./probe100 "$so" "$mode" "$k" \
    > "$mode.csv" 2> "$mode.trace"
done
```

After all arms finish, compare exports, loaded bytes, selected paths,
resource use and device identity. Check the complete logs for this exact
device header and build behavior with

```bash
python3 -IBS "$KIT/audit.py" --logs "$OUT"
```

This requires byte equality including the recorded device name and CUDA
API versions. Rebuilding in a different path can change binary hashes.
Record the fresh identities separately. Verify a different environment
directly before drawing conclusions.

For the instrumented checks, disable tracing. Use `compute-sanitizer
--tool TOOL --error-exitcode 77 --log-file LOG` before the normal command,
with new log and output paths each time. Require zero exit, clean tool
summary and unchanged stdout. For the bank use `memcheck` on `check`.
For the ABI driver use `memcheck` on split4 and fused4 in `all` mode,
then `synccheck` and `racecheck` on fused4 in that mode.
