# Packed ROCm MI96 reproduction

The [evidence and proof](../../../../docs/evidence/v1.1-rocm-packed-mi96/README.md) list the recorded inputs and limits. Use an unmodified checkout with these fixtures as `kitroot`. Use separate clean source trees at the linked commits for the comparison. All shell fragments use Bash. Supply absolute paths, a private SSD scratch directory, an idle gfx1150 wave32 device at ordinal zero, and an installed ROCm 10.2 compiler and runtime. Retain the original clock-free scope. Keep local payloads outside deployment paths.

## Build and compare

Set `before` to the original dense source and `root` to the measured HIP source. Set `ROCM_PATH` to the toolchain prefix, with HIP libraries and headers on their usual search paths. The original builds used CMake 4.5.1 and Ninja 1.13.2. Create fresh output directories. Run once with `mode=64` (mask 1) and once with `mode=64-96` (mask 3).

```bash
set -euo pipefail
umask 077
test "$(git -C "$root" rev-parse HEAD)" = c6cb44caa636fb6f709c600e3670ff800742e8cf
test "$(git -C "$before" rev-parse HEAD)" = 7e300f87be9aff0effc20e9c3efc00ac6284de55
kit="$kitroot/tests/gpu/experiments/rocm_mi96"
export PATH="$ROCM_PATH/lib/llvm/bin:$PATH"
compiler="$ROCM_PATH/lib/llvm/bin/clang++"
D=$(mktemp -d -p "$scratch")
for arm in before stock packed; do
    src=$root
    opt=()
    if [[ $arm == before ]]; then src=$before; fi
    if [[ $arm == packed ]]; then opt=(-DGAFIME_ROCM_LOCAL_PACKED_MI=ON); fi
    cmake -S "$src/src/rocm" -B "$D/$arm" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_COMPILER="$compiler" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DCMAKE_HIP_COMPILER_ROCM_LIB="$ROCM_PATH/lib" \
      -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH --hip-path=$ROCM_PATH" \
      -DCMAKE_HIP_ARCHITECTURES=gfx1150 -DGAFIME_HIP_WAVE_MI_MODE="$mode" "${opt[@]}"
    cmake --build "$D/$arm" -j 1 --target gafime_rocm_v1
done
stock="$D/stock/libgafime_rocm_v1.so"
packed="$D/packed/libgafime_rocm_packed_mi96.so"
python3 -IBS "$kit/linked.py" "$kitroot/tests/release_measure/gpu_static_kernel_report.py" \
  "$D/before/libgafime_rocm_v1.so" "$stock" "$packed" > "$D/linked.json"
```

Check both `changed` mappings, the three inventories and the target metadata in this output. Each entry compares symbol bytes and resource attributes. The script reports changes even if no kernel disappeared. It inspects copies. Whole-object hashes can vary with the compiler, linker or path.

## Check the counter and decision boundaries

```bash
hip=("$compiler" --rocm-path="$ROCM_PATH" --hip-path="$ROCM_PATH" --offload-arch=gfx1150
     -std=c++23 -O3 -DNDEBUG)
libs=(--hip-link -L"$ROCM_PATH/lib" -lamdhip64)
"${hip[@]}" -I"$root/tests/gpu/experiments" "$kit/counts.hip" "${libs[@]}" -o "$D/counts"
"$D/counts" >"$D/counts.csv"
obj="$D/packed/CMakeFiles/gafime_rocm_v1.dir/kernels.hip.o"
"${hip[@]}" -ffp-contract=off -DGAFIME_ROCM_LOCAL_PACKED_MI=1 \
  -I"$root/src/rocm" -I"$root/src/common" "$kit/decisions.hip" "$obj" \
  "${libs[@]}" -o "$D/decisions"
"$D/decisions" >"$D/metrics.csv"
```

The count fixture only needs one invocation. All updates are unit events. The order of simultaneous inserts can affect the event count in the race control. It must preserve all counts. The direct comparison links the actual opt-in object including its ordinary dense entry points. Only the driver is compiled with contraction disabled. Product code retains the CMake options. The analytical negative control assumes correctly rounded binary64 `ln(2)` on the host.

## Compare installed public results

Use `maturin build --release --locked --offline --interpreter "$python"` at the recorded wheel commit with an independent target directory and clean inputs. Install the resulting development wheel with the dependencies recorded in the evidence, set `env` to that environment, and run outside the checkout. Unset library overrides, module injection and GPU visibility remapping. The extension and HIP library paths are checked against the actual Linux mappings.

```bash
for arm in stock packed; do
    (cd "$D" && GAFIME_ROCM_V1_LIB="${!arm}" GAFIME_TEST_INSTALLED_PACKAGE=1 \
      "$env/bin/python" -IB "$kit/installed.py" 0 24 >"$arm.json")
done
python3 -IBS - "$D/stock.json" "$D/packed.json" <<'PY'
from pathlib import Path
import json, sys
a, b = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
if a.pop("lib") == b.pop("lib") or a != b or len(a["cases"]) != 24:
    raise SystemExit("Check payloads or score difference")
PY
```

## Verify dispatch

Use unstripped builds and Python 3.11+, GDB and GNU nm. Keep debugger logs in private scratch.

```bash
set -euo pipefail
umask 077
test "$(git -C "$root" rev-parse HEAD)" = c6cb44caa636fb6f709c600e3670ff800742e8cf
out=$(mktemp -d -p "$scratch")
src="$kit/packed_mi_dispatch"
export LC_ALL=C DEBUGINFOD_URLS=
test -z "${LD_PRELOAD:-}${HSA_OVERRIDE_GFX_VERSION:-}${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}"
for arm in stock packed; do (
    lib=${!arm}
    export LD_LIBRARY_PATH="$(dirname "$lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    c++ -std=c++20 -O2 -g -Wall -Wextra -Wpedantic -Werror -I"$root/src/common" \
        "$src.cpp" "$lib" -o "$out/$arm"
    ldd "$out/$arm" | grep -F "$lib " > "$out/$arm.loader"
    sha256sum "$lib" "$out/$arm" "$src.cpp" "$src.py" > "$out/$arm.inputs"
    python3 -IBS "$src.py" emit "$arm" "$lib" > "$out/$arm.gdb"
    "$out/$arm" > "$out/$arm.direct"
    gdb -nx -batch -x "$out/$arm.gdb" --args "$out/$arm" > "$out/$arm.log" 2>&1
    sha256sum -c "$out/$arm.inputs" > "$out/$arm.verified"
); done
python3 -IBS "$src.py" check "$out"
```

Each independent sign triple occurs 16,385 times. The rows score A, D, AB
and ABC against one of A, AB or ABC. For a matching sign, each occupied
joint cell contains 65,540 samples. With `u = 1 / (131080 ln 2)` the corrected
normalized MI is `1 − u/2`. Independent signs score zero. At 96 bins D has
levels 0, 1 and 95. Its low two levels identify A when B is negative, so
D scores `1/2 − u` for either A or AB and zero for ABC. At 64 bins the two
low levels merge, leaving B alone and a zero score against A.

The typed adapter forwards the base protocol to ABI 1.1. A null hint array
with count zero and single hints of 0 or 95 each resolve to 96 bins here.
Each mixed graph must replay across explicit 96 and each equivalent request
in both directions. An eager MI64 overwrite zeros D before each recovery.
Replay must restore all bits with one launch and no new host submissions.
Switching between effective 64 and 96 at fixed descriptor generation, or
replacing or restoring the target, requires recapture.

Per arm expect 16 eager/capture/replay cases, 7 overwrite recoveries, 16
capture/instantiate sequences, 39 graph launches and 234 MI host stub hits.
Only mixed MI96 arities 1 and 2 use packed stubs in the enabled arm (32 hits
each). Arity 3, MI64, typed FP32 and legacy FP32 remain dense. The decoder
requires identical standalone transcripts and exact GDB event order and bits.
This fixture checks host dispatch and returned scores only. It establishes
no device instruction counts, performance, or release qualification.
