# Reproducing the MI96 decision checks

## Offline checks

Use Python 3.11 or newer from this directory. The first two commands
need only this packet and the standard library. The optional third
command also checks the measured commit, its tree and the 11 files in
the [manifest](manifest.json) against an existing local Git clone.

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --git "$(git rev-parse --show-toplevel)"
```

The [reader](replay.py) verifies the compressed SHA-256 before expanding
either file, then checks the canonical JSON, host source bytes, build
identities and output digests. The [negative controls](checks.py)
recompute arm hashes on altered proofs so the numerical checks run
even when all arms agree. They cover a bijection preserving both margins
while changing the joint table, repeated rotations, a changed draw with
an unchanged inclusive decision, exclusion of ties, divergent graph
requests and a consistent one-ULP substitution across several copies.
The three simulated output round trips test the comparator only.

## Reading the records

| Original compressed JSON | SHA-256 |
|---|---|
| [hf96g1](hf96g1.json.gz) | `d1d4e953cb520a84701d380a4b2ac5450bfd905c612d0f89369f70d44fa8e265` |
| [exc29a](exc29a.json.gz) | `b46fe1e6ae1fb13f4aee4d1edcb8180418538116ab48d6fc9780f08b0b0503f9` |

The original compressed receipts contain one complete response mapping
per backend per study. Collection compared every experimental arm with
its backend's OFF mapping and retained one digest per arm in `observed`.
These digests cover sorted-key compact ASCII JSON with no terminal
newline. The records do not duplicate identical responses per arm.

- In **hf96g1**, follow `plan` to `proof[case]`. Each entry starts with
  the initial observation. Subsequent objects match commands in order.
  A `null` reply has two trials, a seed-201 Fisher–Yates schedule and an
  explicit schedule. The ordinary explicit controls include repeated
  indices. The masked and block-exchange controls are bijections.
  `draws` holds separately gathered observations in draw, candidate,
  metric order. The client computed `max` and `p` from them and required
  exact equality between each prefix's expected p-values and the
  permutation ABI responses. The reader recomputes all maxima from the
  full family, including unselected candidates and absolute Pearson.
- In **exc29a**, `results[backend].proof["c0-0"]` gives population 0,
  orientation 0. Each observation is followed by a rotation control and
  an exchange. Each schedule retains 20 full offset vectors flattened
  in draw order, 20 gathered FP32 target fingerprints, 20 separately
  observed binary64 score words and the actual `eager` and
  `graph_requested` permutation outputs for 18, 19 and 20 draws.
  These are observable ABI results. The internal draw stream of the
  significance kernel was not instrumented.
- A case configuration gives profile (1 FP32, 2 mixed, 3 FP64), rows,
  feature count, target recipe, feature recipe, maximum arity, metric
  count, bins and a reserved timing-mode flag. The gate checks eager
  and graph observations regardless of that last flag. Each mixed
  histogram row lists candidate, valid count, active X and Y counts,
  populations at Y bins zero, midpoint and last, and the binary64 word
  of a serial long-double reference. Above 4,096 rows the general
  client samples the first two and last candidates where present. The
  relabeling witness checks all eight. Offline checks use those stored
  references for general inputs and recompute the synthetic exchange
  examples independently.
- Scores and p-values are unsigned IEEE bit patterns. The mixed profile
  uses FP32 inputs and binary64 results. FNV-1a fingerprints use
  little-endian bytes, including signed zeros and 64-bit offsets. They
  aid reproducibility. SHA-256 binds the files and response mappings.

## Source and build provenance

The measured commit is `e2f861ab53633b5b08c43a54c4f6c7c0de9d697b`,
tree `a53e5e68d8268aa0f4eff22447c3f8660e24b530`. All five builds used
the same Git tar archive. The CUDA option was
`GAFIME_CUDA_LOCAL_MI_FOLD96` OFF or ON. The ROCm option was
`GAFIME_ROCM_LOCAL_MI96` off, skip or fold. The manifest records both
kernel and launcher commands with source and toolkit roots replaced by
placeholders. The receipt fields `sha256` (CUDA) and `manifest` (ROCm)
identify the original build records. The manifest's `data` hashes the
corresponding normalized build object in the compressed JSON.

The Linux builds used CMake 4.5.1, Ninja 1.13.2, GNU C++ 15.2.0,
CUDA 13.5.37 targeting SM89 and ROCm 10.2 with AMD Clang 24.0.0git
targeting gfx1150. The exact version strings and executable hashes are
in the receipts. The collector used one library per process, checked
loaded GAFIME file paths, device and inode numbers, and verified build
members before and after execution. During packet assembly the recorded
build and payload digests were checked again against the retained files.
The manifest includes exit codes, UTC bounds, process counts and private
log hashes for each physical gate and original offline read. Each
boundary had one compute client listed. Libraries, private controllers,
logs and build directories are excluded. Their digests alone cannot
reproduce those checks or authenticate new measurements.

## Optional new device run

The following Bash example reproduces the stimuli and checks fresh
stdout. Use a trusted Linux checkout with the historical commit, both
matching GPU classes, an isolated writable directory and configured
compiler and runtime paths. Set `CUDA_HOME` to the CUDA prefix and
`ROCM_PATH` to the ROCm core prefix. Reserve the hardware first.
The comparator checks the reported device, driver and runtime as well
as every result. A newer stack may legitimately produce different
results.

```bash
set -euo pipefail
: "${CUDA_HOME:?}" "${ROCM_PATH:?}"
repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
head=e2f861ab53633b5b08c43a54c4f6c7c0de9d697b
python3 -IB replay.py --git "$repo"
mkdir "$work/src"
git --no-replace-objects -C "$repo" archive --format=tar -o "$work/tree.tar" "$head"
tar xf "$work/tree.tar" -C "$work/src"

for tag in hf96g1 exc29a
do
  host="$work/$tag"
  mkdir "$host"
  python3 -IB replay.py --client "$tag" > "$host/client.cpp"
  python3 -IB replay.py --commands "$tag" > "$host/inputs"
  for name in swapi witness hip_order threshold
  do
    cp "source/$name.hpp.txt" "$host/$name.hpp"
  done
  for name in gafime_gpu_abi gafime_gpu_internal_abi precision_abi_smoke_adapter
  do
    cp "$work/src/src/common/$name.hpp" "$host/"
  done
  (
    cd "$host"
    g++ -pipe -std=c++20 -O2 -fno-fast-math -ffp-contract=off -DNDEBUG \
      -frandom-seed=dm29 -Wall -Wextra -Werror -I. client.cpp -ldl -o client
  )
done

export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER
for backend in cuda rocm
do
  if [[ "$backend" == cuda ]]
  then
    modes=(OFF ON)
    tags=(exc29a)
    flags=("-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc"
           -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off
           -DGAFIME_CUDA_BUILD_TESTS=ON)
    option=GAFIME_CUDA_LOCAL_MI_FOLD96
  else
    modes=(off skip fold)
    tags=(hf96g1 exc29a)
    flags=("-DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++"
           "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH"
           "-DCMAKE_HIP_COMPILER_ROCM_LIB=$ROCM_PATH/lib"
           "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH --hip-path=$ROCM_PATH"
           -DCMAKE_HIP_ARCHITECTURES=gfx1150 -DGAFIME_ROCM_BUILD_TESTS=ON)
    option=GAFIME_ROCM_LOCAL_MI96
  fi
  for mode in "${modes[@]}"
  do
    build="$work/$backend-$mode"
    cmake -G Ninja -DCMAKE_BUILD_TYPE=Release "${flags[@]}" "-D$option=$mode" \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -S "$work/src/src/$backend" -B "$build"
    cmake --build "$build" -j 1 --target "gafime_${backend}_v1"
    lib="$build/libgafime_${backend}_v1.so"
    sha256sum "$lib"
    for tag in "${tags[@]}"
    do
      "$work/$tag/client" "$lib" < "$work/$tag/inputs" > "$build/$tag.out"
      python3 -IB replay.py --compare "$tag" "$backend" "$build/$tag.out"
    done
  done
done
```

A fresh run needs its own source, compiler, loaded image, guard and
device records for any new evidence claim. The commands compare the
observable replies and leave fresh files in the isolated directory.
They do not reproduce the original collection order or workstation
supervision.
