# Replay the target-scan controls

Use Python 3.11 or later in this directory. No accelerator, extension
module, compiler or network access is needed for the replay.

```bash
python3 -IB replay.py
python3 -IB placement.py
python3 -IB checks.py
python3 -IB replay.py --table
python3 -IB replay.py --git ../../..
```

The first two commands recheck the recorded measurements and the
exact [original](RESULTS.md) and [placement](LAYOUT.md) tables.
The third exercises 18 original and 8 placement rejection cases
in memory. The optional final command requires the original
baseline in local Git. It compares the trees and changed blob IDs
of available arms and reports unavailable experimental commits.
No command imports or executes archived programs.

## Files and provenance

- `raw.json.xz` contains the full 12 timing blocks, gate rows,
  host sampling and selected resource-guard fields for calibration
  3. Earlier setup and gate-only calibrations contribute no samples.
  `gate.manifest` gives each source commit, tree, source tar digest,
  build configuration, library digest and six-file build seal.
  `gate.build` includes compiler, flags, script and header identities.
  The gate runner checked the dynamically loaded allocation symbol's
  library path with `dladdr` and rechecked the six-file manifests on
  disk after each block. The original gate SHA-256 was
  `ed091d5622091db67355c41f8f26994bec60a51c39b28e8331c3cd871f5110a7`.
- `runner.json.xz` contains the exact probe, four generated or
  selected headers, original study scripts, the previous payload
  verifier module and B–E source patches relative to A. The scripts
  document the original workstation orchestration and require its
  private prerequisites. Use the portable source recipe below.
- `asm.json.xz` retains selected host instructions, ELF virtual
  addresses, sizes and SHA-256 function and loop fingerprints,
  bound to the five library hashes. Inspect with `xz -dc asm.json.xz
  | python3 -m json.tool`. To compare a fresh build use `nm -SC`
  and `objdump -d -M intel --no-show-raw-insn` on the library.
  The selections include the scalar max or call and its neighbors,
  and the two-column loop from offset `0x910` through `0x94c`.
  They omit symbol annotations and machine code.
- `placement.json.xz` covers the [separate placement experiment](PLACEMENT.md).
  Its B, C, D and F labels have different meanings from the original
  study. Keep the two tables separate.

All extracts are sorted, compact UTF-8 JSON with a trailing LF,
compressed using XZ. The replay pins compressed hashes before
decoding. The timing blocks reproduce the original SHA-256 values
with Python `json.dumps(block, sort_keys=True, allow_nan=False)`
using default separators and no newline. The gate and build retain
original digests as historical references. Redactions remove the
host name, absolute workstation paths and unrelated process data.
Those two original digests cannot be regenerated from these extracts.
No binary or independent authentication of the original machine
is provided.

## Build an independent probe

The recorded host was Linux x86-64, Ryzen AI 9 HX 370 with the
integrated Radeon 890M, gfx1150. The probe compiler was Ubuntu
G++ 15.2.0-16ubuntu1. The ROCm 10.2 Release payloads used AMD
Clang 24.0.0git revision `bdc35841c97ff51400273b91d7bc05c96e19c2d9`,
CMake 4.5.1 and Ninja `1.13.2.git.kitware.jobserver-pipe-1`.
Keep host compiler, loader and HIP runtime consistent between arms.
Do not override the GPU architecture. This recipe is for a separate
physical rerun on compatible hardware.

Set `GAFIME_CHECKOUT` and `ROCM` to absolute paths to the checkout
and ROCm core prefix. From this packet, use new scratch space with
sufficient headroom. Build one library at a time. Preserve source
and build hashes for each. F reuses A.

```bash
set -eu
base=4749185335e6c4c42d72e940a3028f11a61ddccd
scratch=$(mktemp -d)
git -C "$GAFIME_CHECKOUT" archive --format=tar -o "$scratch/A.tar" "$base"
for arm in A B C D E
do
  src="$scratch/$arm"
  mkdir "$src"
  tar xf "$scratch/A.tar" -C "$src"
  if test "$arm" != A
  then
    python3 -IB replay.py --source "$arm.patch" > "$scratch/$arm.patch"
    (cd "$src" && git apply --check "$scratch/$arm.patch" && git apply "$scratch/$arm.patch")
  fi
  cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
    -DCMAKE_HIP_COMPILER_ROCM_LIB="$ROCM/lib" \
    "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM --hip-path=$ROCM" \
    -DCMAKE_HIP_ARCHITECTURES=gfx1150 \
    -S "$src/src/rocm" -B "$src/native"
  cmake --build "$src/native" -j 1 --target gafime_rocm_v1
  sha256sum "$src/native/libgafime_rocm_v1.so"
done
for f in probe.cpp fixture.hpp gafime_gpu_abi.hpp gafime_gpu_internal_abi.hpp precision_abi_smoke_adapter.hpp
do
  python3 -IB replay.py --source "$f" > "$scratch/$f"
done
g++ -std=c++20 -O3 -Wall -Wextra -Werror -DNDEBUG -I "$scratch" \
  "$scratch/probe.cpp" -L "$scratch/A/native" -lgafime_rocm_v1 -ldl -o "$scratch/probe"
```

If the measured commits exist locally, a separate `git archive`
per exact SHA can replace patch application. The patches reproduce
the changed sources without recovering private branch history or
claiming byte-identical tar headers, paths or machine code.

## Physical protocol

Use an available quiet host with exclusive test scheduling. The
recorded supervisor held a workstation lock. Five admitted phases
covered build, gate, blocks 0–1, 2–6 and 7–11. Guard timestamps have
one-second resolution. Process timestamps, CPU 2/3 frequency samples,
load and GPU busy samples bound each launch. These snapshots cannot
rule out all contention. One process ran at a time pinned to logical
CPU 2. Keep CPU placement fixed within a comparison. For each fresh
process the first output line must identify the selected library.

```bash
unset HSA_OVERRIDE_GFX_VERSION LD_PRELOAD
export HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
probe_arm() {
  arm=$1
  if test "$arm" = F
  then
    arm=A
  fi
  LD_LIBRARY_PATH="$scratch/$arm/native${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    taskset -c 2 "$scratch/probe" "$2" "$3"
}
probe_arm A gate 201
```

1. Gate A–F, seed 201, before timing. Compare all `S` rows across
   libraries and check replay flags. Use `gate_rows` in [replay.py](replay.py)
   on the lines after the library identifier. Each arm uses 81,923
   then 4,099 rows, FP64 then FP32, two unary continuous candidates,
   eight targets and eager then two graph requests. The metrics
   are Pearson, Spearman, two-bin MI and R². At the larger size MI
   replaces Spearman in the second slot too. The second input column
   singles out the last row. In case 1 its two occupied bins have
   counts `n−1` and `1`. The corrected reference is
   `((n−1) log1p(1/(n−1)) + log(n) − 1/2) / (n log(2))`.
   The replay checks this one scalar within 5e−13 for FP64 or 2e−6
   for FP32 in addition to the exact cross-arm comparison.
2. Use `probe_arm ARM measure SEED` with seed `201+i` for block
   `i` from 0 to 11. The sequences are `ABFCED BCADFE CDBEAF DECFBA
   EFDACB FAEBDC DECFBA EFDACB FAEBDC ABFCED BCADFE CDBEAF`.
   Each arm occupies each position twice. Every directed neighbor
   pair occurs twice. These 12 blocks use six distinct fixed orders
   twice each. Profiles always run FP64 then FP32.
3. Each profile rotates cases 0–3 left by `seed mod 4`. Cases 0 and
   3 alternate identical dense target **sequences** across the two
   API paths. Case 0 replaces the target, 3 reuploads both the 81,923 × 2
   features and the target. Case 1 alternates all ones and all threes.
   Case 2 changes their final entries to 5 and 7 respectively. Each
   case performs 12 warmups, 61 individually timed operations with
   `steady_clock` in ns and a separate counter interval after eight
   further warmups. The first array is used 31 times in the clock run
   and 16 times in the counter run.
4. `T` rows hold nanoseconds. `C` rows hold grouped cycles and retired
   instructions as `count/enabled_ns/running_ns` over 32 calls.
   The events cover only the calling thread in user mode. Kernel and
   hypervisor time are excluded from these counts. The replay requires
   equal positive enabled and running times for both events without
   rescaling. Neither cycles nor instructions isolate a loop. The
   tables use medians across 12 per-process medians and separate
   medians of paired ratios, retaining outliers and the A/F control.
