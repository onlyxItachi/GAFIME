#!/usr/bin/env bash
# Linux SDK prefix, single gfx target, private new work directory.
set -euo pipefail
: "${ROCM_PATH:?set ROCM_PATH to the trusted ROCm SDK root}"
arch=${1:?expected a gfx target}
out=${2:?expected a new output directory}
[[ $arch =~ ^gfx[0-9a-f]+$ ]] || exit 2
mkdir -m 700 -- "$out"
out=$(realpath -- "$out")
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/llvm/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
compiler="$ROCM_PATH/lib/llvm/bin/clang++"
source_file=tests/gpu/experiments/hip_mi_geometry.hip
flags=(--rocm-path="$ROCM_PATH" --hip-path="$ROCM_PATH" --offload-arch="$arch"
    -std=c++23 -O3 -DNDEBUG -I src/rocm -I src/common -fPIC -fvisibility=hidden
    -ffp-contract=off -fno-fast-math "-fdenormal-fp-math=ieee,ieee")
"$compiler" --version > "$out/compiler.txt"
for mask in 0 1 3; do
    exe="$out/probe-$mask"
    defs=(-DGAFIME_HIP_WAVE_MI_MASK="$mask" "-DGAFIME_HIP_TARGET_ARCH_TAG=\"$arch\"")
    "$compiler" "${flags[@]}" "${defs[@]}" -c src/rocm/kernels.hip -o "$exe.o"
    "$compiler" "${flags[@]}" "${defs[@]}" -Wall -Wextra -Werror "$source_file" \
        "$exe.o" --hip-link -L"$ROCM_PATH/lib" -lamdhip64 -o "$exe"
    readelf -p .gafime.build "$exe" > "$exe.txt"
    grep -F "GAFIME_ROCM_BUILD_INFO:arch=$arch;wave_mi_mask=$mask;" "$exe.txt"
    sha256sum "$exe"
done
# Each mask occupies each process position exactly once.
masks=(0 1 3)
for phase in 0 1 2; do
    for position in 0 1 2; do
        mask=${masks[(phase + position) % 3]}
        file="$out/trial-$phase-$position.csv"
        "$out/probe-$mask" > "$file"
        awk -F, -v expected="$arch" -v mode="$mask" '
            NR > 1 {
                split($1, arch, ":")
                if (NF != 15 || arch[1] != expected || $4 != mode) exit 1
                for (i = 14; i <= 15; ++i) {
                    if ($i !~ /^[0-9]+[.][0-9]+$/ || $i + 0 <= 0) exit 1
                }
            }
            END {if (NR != 49) exit 1}' "$file"
        if [[ $phase$position == 00 ]]; then
            sed -n '1s/^/phase,position,/p' "$file" > "$out/results.partial"
        fi
        sed "1d;s/^/$phase,$position,/" "$file" >> "$out/results.partial"
    done
done
mv "$out/results.partial" "$out/results.csv"
