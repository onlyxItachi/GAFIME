#!/usr/bin/env bash
# CI-only bootstrap: run inside cibuildwheel's Linux x86_64 manylinux container.
set -euo pipefail

fail() { printf 'GPU bootstrap: %s\n' "$*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail "requires Linux x86_64"
[[ $# == 1 ]] || fail "expected cuda or rocm"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
os_packages=()
case "$1" in
    cuda)
        manifest="$script_dir/cuda_13_5_rpms.sha256"
        repository=https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64
        key_url="$repository/D42D0685.pub"
        key_sha256=27e46a2d43e125859fb8a62c3b75bf798aeb95fa6f7d9bf790c1167ed9a0b39c
        signer=d42d0685
        expected_rpms=(
            cccl-13-5-13.3.5.0.6-1.x86_64.rpm
            cuda-crt-13-5-13.5.37-1.x86_64.rpm
            cuda-cudart-13-5-13.5.37-1.x86_64.rpm
            cuda-cudart-devel-13-5-13.5.37-1.x86_64.rpm
            cuda-culibos-devel-13-5-13.5.25-1.x86_64.rpm
            cuda-cuobjdump-13-5-13.5.37-1.x86_64.rpm
            cuda-nvcc-13-5-13.5.37-1.x86_64.rpm
            cuda-nvdisasm-13-5-13.5.37-1.x86_64.rpm
            cuda-toolkit-13-5-config-common-13.5.37-1.noarch.rpm
            cuda-toolkit-13-config-common-13.5.37-1.noarch.rpm
            cuda-toolkit-config-common-13.5.37-1.noarch.rpm
            libnvptxcompiler-13-5-13.5.37-1.x86_64.rpm
            libnvvm-13-5-13.5.37-1.x86_64.rpm
        )
        ;;
    rocm)
        manifest="$script_dir/rocm_10_2_0_rpms.sha256"
        repository=https://stable.repo.amd.com/rocm/core/packages/rhel8/x86_64
        key_url=https://stable.repo.amd.com/rocm/gpg/packages.gpg
        key_sha256=090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd
        signer=6c5bb456
        os_packages=(libstdc++-devel-8.5.0-31.el8_10.alma.1.x86_64)
        expected_rpms=(
            amdrocm-base10.2-10.2.0-2.x86_64.rpm
            amdrocm-llvm-devel10.2-10.2.0-2.x86_64.rpm
            amdrocm-llvm10.2-10.2.0-2.x86_64.rpm
            amdrocm-runtime-devel10.2-10.2.0-2.x86_64.rpm
            amdrocm-runtime10.2-10.2.0-2.x86_64.rpm
            amdrocm-sysdeps10.2-10.2.0-2.x86_64.rpm
        )
        ;;
    *) fail "expected cuda or rocm" ;;
esac
test -f "$manifest" || fail "missing RPM checksum manifest"
declare -A allowed=() seen=()
entry_count=0
for rpm_name in "${expected_rpms[@]}"; do allowed["$rpm_name"]=1; done
while read -r digest rpm_name extra || [[ -n "$digest" ]]; do
    [[ "$digest" =~ ^[0-9a-f]{64}$ && "$rpm_name" =~ ^[a-z0-9_.-]+\.rpm$ && -z "$extra" ]] \
        || fail "malformed RPM checksum entry"
    [[ -n "${allowed[$rpm_name]:-}" && -z "${seen[$rpm_name]:-}" ]] \
        || fail "unexpected or duplicate RPM: $rpm_name"
    seen["$rpm_name"]=1
    ((entry_count += 1))
done < "$manifest"
[[ $entry_count == "${#expected_rpms[@]}" ]] || fail "incomplete RPM checksum manifest"

download_dir=$(mktemp -d "${TMPDIR:-/tmp}/gafime-gpu-rpms.XXXXXX")
trap 'rm -rf -- "$download_dir"' EXIT
download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 3 --connect-timeout 30 --max-time 600 \
        --output "$download_dir/$1" "$2"
}
key=${key_url##*/}
download "$key" "$key_url"
(cd "$download_dir" && printf '%s  %s\n' "$key_sha256" "$key" | sha256sum --check --strict)
rpm_paths=()
for rpm_name in "${expected_rpms[@]}"; do
    download "$rpm_name" "$repository/$rpm_name"
    rpm_paths+=("$download_dir/$rpm_name")
done
(cd "$download_dir" && sha256sum --check --strict "$manifest")

rpm --import "$download_dir/$key"
for rpm_path in "${rpm_paths[@]}"; do
    signature_report=$(rpm --checksig --verbose "$rpm_path")
    printf '%s\n' "$signature_report"
    grep -Eq "Signature, key ID $signer: OK$" <<< "$signature_report" \
        || fail "missing verified vendor signature: $rpm_path"
done
# Keep the image's AlmaLinux repositories for host dependencies only.
dnf --disablerepo='cuda*' --disablerepo='rocm*' --setopt=localpkg_gpgcheck=1 \
    --setopt=install_weak_deps=False install -y "${rpm_paths[@]}" "${os_packages[@]}"

if [[ $1 == rocm ]]; then
    prefix=/opt/rocm/core-10.2
    for component in bin/hipcc lib/llvm/bin/{clang++,llvm-objcopy,clang-offload-bundler,llvm-readelf}; do
        test -x "$prefix/$component" || fail "missing executable: $component"
    done
    for component in include/hip/hip_runtime.h lib/libamdhip64.so.7 lib/libhsa-runtime64.so.1; do
        test -f "$prefix/$component" || fail "missing component: $component"
    done
    exit 0
fi
cuda_root=/usr/local/cuda-13.5
for component in bin/nvcc bin/ptxas bin/nvlink bin/cuobjdump bin/nvdisasm nvvm/bin/cicc; do
    test -x "$cuda_root/$component" || fail "missing executable: $component"
done
for component in include/cuda_runtime.h include/crt/host_config.h \
    nvvm/libdevice/libdevice.10.bc lib64/libcudart.so lib64/libcudart.so.13 lib64/libcudadevrt.a; do
    test -f "$cuda_root/$component" || fail "missing component: $component"
done
ln -sfn "$cuda_root" /usr/local/cuda
