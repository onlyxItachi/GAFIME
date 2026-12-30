#!/usr/bin/env bash
# Run one architecture per guarded build, after sourcing ops/env.sh.
# bash ops/select68-build.sh cuda|rocm EXPORTED_SOURCE_ROOT FRESH_OUTPUT
# Under a separate device guard run FRESH_OUTPUT/select68 [all|fp32|mixed|fp64].
set -euo pipefail
umask 077
[[ $# == 3 && ( $1 == cuda || $1 == rocm ) ]] || exit 2
backend=$1
root=$(realpath -e "$2")
here=$(realpath -e "$(dirname "$0")")
src="$root/src/$backend"
common="$root/src/common"
[[ -d $src && -d $common && -f $here/select68.cpp ]] || exit 2
mkdir -- "$3"
out=$(realpath -e "$3")
cd "$out"
export TMPDIR="$out" LC_ALL=C

# Pin the harness and the two native source directories. The coordinator
# separately pins the export revision and the toolkit installation.
sha256sum "$here"/select68{.cpp,-build.sh} > sources.sha
find "$common" "$src" -type f -print0 | sort -z | xargs -0 sha256sum >> sources.sha
record() {
    printf '%q ' "$@" >> commands
    printf '\n' >> commands
    "$@"
}
flags=(-DGAFIME_GPU_BUILDING_DLL -I"$src" -I"$common" -O3 -DNDEBUG)
if [[ $backend == cuda ]]; then
    compiler="${c:?source ops/env.sh}/bin/nvcc"
    record "$compiler" --version > compiler-version
    cuda=("$compiler" --threads 1 -std=c++20 -rdc=true
          '--generate-code=arch=compute_89,code=[sm_89]' -Xcompiler=-pthread)
    flags+=(-Dgafime_cuda_v1_EXPORTS -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden -x cu -c)
    record "${cuda[@]}" "${flags[@]}" "$src/precision_kernels.cu" -o kernels.o
    record "${cuda[@]}" "${flags[@]}" -DSELECT68_CUDA "$here/select68.cpp" -o driver.o
    record "${cuda[@]}" --cudart=shared driver.o kernels.o -o select68
else
    compiler="${h:?source ops/env.sh}/lib/llvm/bin/clang++"
    record "$compiler" --version > compiler-version
    hip=("$compiler" --rocm-path="$h" --hip-path="$h" --offload-arch=gfx1150)
    flags+=(-Dgafime_rocm_v1_EXPORTS -DGAFIME_GPU_MI_ACCUMULATION_FP64=0
            -DGAFIME_HIP_PRECISION_PROFILE_MASK=7 -D__HIP_ROCclr__=1
            -std=c++23 -fPIC -fvisibility=hidden -x hip -c)
    record "${hip[@]}" "${flags[@]}" -DGAFIME_HIP_WAVE_MI_MASK=1 \
        '-DGAFIME_HIP_TARGET_ARCH_TAG="gfx1150"' "$src/kernels.hip" -o kernels.o
    # The driver includes launcher.hip, where the real selector template lives.
    record "${hip[@]}" "${flags[@]}" -DSELECT68_HIP "$here/select68.cpp" -o driver.o
    record "${hip[@]}" --hip-link --rtlib=compiler-rt -unwindlib=libgcc \
        driver.o kernels.o -pthread -L"$h/lib" -lamdhip64 -o select68
fi
sha256sum --check --quiet --strict sources.sha
sha256sum sources.sha commands compiler-version kernels.o driver.o select68 | tee files.sha
