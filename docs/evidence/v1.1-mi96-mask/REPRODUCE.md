# Verifying the MI96 mask study

## Offline replay

The first two commands work from a standalone copy with Python 3.11+
and the standard library. The third checks the recorded Git commits,
trees and selected source files using an existing local clone.

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --git "$(git rev-parse --show-toplevel)"
```

The [reader](replay.py) checks the [manifest](manifest.json), validates
each file before decompressing or using its contents, then loads the
captured numerical, protocol and provenance helpers from the verified
`.py.txt` bytes. It never launches the historical controller, compiler or
device. The math model may give slightly different host words on another
system. The reader reports whether those words matched the recorded
ones. The symbolic trees and device words are always checked exactly.

The [controls](checks.py) reject 38 altered inputs. Among them are a
changed gather that preserves both margins, a changed order within
one colliding stream, a changed score with unchanged p-value, a wrong
graph-requested response, a changed compiler receipt and a missing
reply. Two simulated client transcripts exercise the comparator.
The original guarded reader independently performed 17 rejection checks.

## Evidence lineage

| Run | Scope | SHA-256 of original gzip |
|---|---|---|
| [mask96g1](mask96g1.json.gz) | Six builds and 94 cases each | `b5770ad30d44570311b4f30f8190189eada056f6ae45e005a3bb65d7b0599eef` |
| [f96p4](prior/f96p4.json.gz) | Earlier CUDA OFF and fold, 47 cases | `dc03d64b4bdf202bfb651b39d14e19e37a90b3300eb656b804eccc32b7e26594` |
| [hf96g1](prior/hf96g1.json.gz) | Earlier HIP off, skip and fold, 56 cases | `d1d4e953cb520a84701d380a4b2ac5450bfd905c612d0f89369f70d44fa8e265` |
| [exc29a](prior/exc29a.json.gz) | Earlier five-build, eight-orientation exchange | `b46fe1e6ae1fb13f4aee4d1edcb8180418538116ab48d6fc9780f08b0b0503f9` |

The three earlier records used
`e2f861ab53633b5b08c43a54c4f6c7c0de9d697b`, tree
`a53e5e68d8268aa0f4eff22447c3f8660e24b530`. The separate
`v1.1-mi96-exchange` evidence describes the earlier four populations
and their distinct rotations. All three original receipts are included
here so this replay has no sibling-directory dependency.

The masked study used `cd075088090adb7d467c542f627e9ce7759ac608`,
tree `ab6084916481891702dc88f4210c72cf5ee8e2c9`. Its CUDA comparison
with f96p4 removes just the new `draws` fields that the older client
did not retain. All 56 corresponding HIP replies and all eight earlier
exchange replies on each device match verbatim after canonical JSON
encoding. Those historical matches establish continuity only for the
overlap. The earlier builds never exercised the new mask.

Each backend retains one complete response mapping and one SHA-256 per
arm in `results[backend].observed`. The collector compared each arm with
its own OFF build before discarding identical copies. The digest covers
the compact, sorted-key ASCII JSON of `proof` without a trailing newline.
The normalized [build pins](source/pins.json) bind both translation
units, source objects, architecture, flags, tool hashes, original build
record and library for each arm. The guarded collector verified build
files before and after execution and checked loaded GAFIME paths and
inodes in each client process. Build trees, shared libraries, executables,
supervisor scripts and original logs are excluded. Their hashes alone do
not reproduce those checks.

The new gate recorded zero listed CUDA compute clients at its two guard
boundaries. Earlier guards recorded one each. These are snapshots,
not evidence of exclusive service. There are no performance measurements
in the gate. Metadata in the older receipts remains tied to those runs.

## Reading the replies

The [host client](source/client.cpp.txt) receives a case configuration
followed by zero or more commands. The configuration lists numeric
profile (1 FP32, 2 mixed, 3 FP64), rows, columns, target and feature
recipes, maximum arity, metric count, bin count and a reserved timing
flag. The protocol uses only correctness commands.

- `score` holds unsigned IEEE words. The mixed profile has FP32 input
  and binary64 output. Each histogram record gives candidate, finite
  paired count, occupied X and Y counts, Y populations at zero, midpoint
  and last bin, then the binary64 word of the long-double host check.
  General mixed cases above 4,096 rows check the first two and last
  candidates where available. The eight-feature ordering witness checks
  them all. The reader uses stored scalar checks for general cases and
  independently rebuilds the new mixed populations and their draws.
- `null` tests seed-201 shuffles and a separately specified gather.
  The [ABI helpers](source/swapi.hpp.txt) fingerprint input bytes and
  64-bit offsets with FNV-1a in little-endian order. Earlier deliberate
  repeated offsets can omit rows. New identity, swap, identity schedules
  are bijections. The 52 commands retain 2,286 separately observed draw
  words in draw, candidate, metric order. The client calculated 366
  full-family maxima and 2,268 corrected p-value words and compared
  every requested prefix with the ABI. Stored `max` and `p` are those
  checked client calculations. This includes the hidden-winner control
  and absolute Pearson comparisons. New residue draws separately check
  graph and eager scores.
- `exchange` stores the full offsets, gathered target fingerprints,
  separately measured draw scores and the **actual ABI-returned**
  `eager` and `graph_requested` prefix values. Fourteen commands cover
  560 draw words and 168 p-value words. The earlier eight cases rotate
  equal-sized blocks. The six new ones repeat one map 20 times per
  schedule. Their one-candidate maxima equal the draw scores. Neither
  check records internal significance-kernel intermediates.
- `reject` tests a short target and invalid descriptor with restoration.
  Three-draw checks also test an out-of-range offset and zero schedule.
  End-of-case teardown and restoration must succeed.

## Optional fresh execution

The Bash example below requires a trusted source clone with both commits,
a fresh working directory, both devices and suitable Linux runtime
paths. The recorded build used GNU C++ 15.2.0, CMake 4.5.1, Ninja
1.13.2, CUDA 13.5.37 for SM89 and ROCm 10.2 with AMD Clang 24.0.0git
for gfx1150. Set `CUDA_HOME` and `ROCM_PATH` to the corresponding
toolkit and ROCm core prefixes. Reserve the devices and build resources
before starting. The comparator is strict about the reported driver,
runtime and hardware as well as every output word.

```bash
set -euo pipefail
: "${CUDA_HOME:?}" "${ROCM_PATH:?}"
repo=$(git rev-parse --show-toplevel)
head=cd075088090adb7d467c542f627e9ce7759ac608
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
mkdir "$work/source" "$work/host"
python3 -IB replay.py --git "$repo"
python3 -IB replay.py --commands > "$work/inputs"
git --no-replace-objects -C "$repo" archive --format=tar -o "$work/tree.tar" "$head"
tar xf "$work/tree.tar" -C "$work/source"
for name in client.cpp hip_order.hpp residue.hpp swapi.hpp threshold.hpp witness.hpp
do
  cp "source/$name.txt" "$work/host/$name"
done
for name in gafime_gpu_abi gafime_gpu_internal_abi precision_abi_smoke_adapter
do
  cp "$work/source/src/common/$name.hpp" "$work/host/"
done
(
  cd "$work/host"
  g++ -pipe -std=c++20 -O2 -fno-fast-math -ffp-contract=off -DNDEBUG \
    -frandom-seed=dm29 -Wall -Wextra -Werror -I. client.cpp -ldl -o client
)

export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
for pair in cuda-off cuda-on cuda-mask rocm-off rocm-fold rocm-mask
do
  backend=${pair%-*}
  arm=${pair#*-}
  build="$work/$pair"
  if [[ "$backend" == cuda ]]
  then
    fold=OFF
    mask=OFF
    if [[ "$arm" == on ]]; then fold=ON; fi
    if [[ "$arm" == mask ]]; then mask=ON; fi
    flags=("-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc"
           -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off
           -DGAFIME_CUDA_BUILD_TESTS=ON "-DGAFIME_CUDA_LOCAL_MI_FOLD96=$fold"
           "-DGAFIME_CUDA_LOCAL_MI_MASK96=$mask")
    test_name=gafime_cuda_mi_fold96
  else
    flags=("-DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++"
           "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH"
           "-DCMAKE_HIP_COMPILER_ROCM_LIB=$ROCM_PATH/lib"
           "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH --hip-path=$ROCM_PATH"
           -DCMAKE_HIP_ARCHITECTURES=gfx1150 -DGAFIME_ROCM_BUILD_TESTS=ON
           "-DGAFIME_ROCM_LOCAL_MI96=$arm")
    test_name=gafime_rocm_mi96
  fi
  cmake -G Ninja -DCMAKE_BUILD_TYPE=Release "${flags[@]}" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -S "$work/source/src/$backend" -B "$build"
  targets=("gafime_${backend}_v1")
  if [[ "$arm" != off ]]; then targets+=("${test_name}_test"); fi
  cmake --build "$build" -j 1 --target "${targets[@]}"
  if [[ "$arm" != off ]]
  then
    ctest --test-dir "$build" -R "^${test_name}$" --no-tests=error --output-on-failure
  fi
  lib="$build/libgafime_${backend}_v1.so"
  sha256sum "$lib"
  "$work/host/client" "$lib" < "$work/inputs" > "$work/$pair.out"
  python3 -IB replay.py --compare "$backend" "$work/$pair.out"
done
```

The example reproduces the stimuli and compares responses. It leaves
fresh records in the isolated directory. A new claim needs new source,
build, device, loaded-library and supervision evidence. A matching stdout
file cannot establish the identity of the process that produced it.
