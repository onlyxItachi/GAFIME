"""Export one private Linux/sm_89 library experiment from immutable Git objects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess

PIN = "edac659a49ec2601cef848e9675d880f56fac946"
TREE = "4beee6082e96d97ca61bab7c3632edcc6edd159e"
MANIFEST = "f62d04e5a2b7a85e4a9b9ae62131554276764ab5211e994ef129dc01f29ff3b2"
FIXTURE = "tests/gpu/experiments/cuda_spearman"
SOURCE = "src/cuda/precision_kernels.cu"
VARIANTS = ("stock", "scan", "base", "sparse", "joint")
KERNELS = {"base": "5d7932e65daf2855f1acb6ba4efb1a0a35c2bfda78c2bbf0459b91a4dbcc1020",
           "joint": "e03bf92e0345bd539e020d239884effaad1823804dcb9040ddee50f3b36aaae3",
           "sparse": "2c735b7076ac145a0aa51ea7a3334a84c8eec1ad4b21eb62f407da1e89d99dc5"}
ENTRY = """template <GafimePrecisionProfile Profile>
cudaError_t launch_spearman_erased("""
BEFORE = """}  // namespace gafime_cuda_v1::precision_kernel
#include "s104_private.cuh"
namespace gafime_cuda_v1::precision_kernel {

"""
HOOK = """    if constexpr (Profile == GAFIME_PRECISION_MIXED) {
        // This pointer is the launcher's proof for this specific unary
        // chunk. It certifies neither a general mask nor a public mode.
        if (arity == 1 && ranks && policy.threads_per_block == 256 &&
            n_samples > 1024 && n_samples <= 2048) {
            if (!combo_count || !gafime_gpu_abi::cuda_grid_x_fits(combo_count))
                return cudaErrorInvalidConfiguration;
            if (!features || !combos || !metric_values || metric_index >= metric_count ||
                descriptor_offset > UINT64_MAX - combo_count)
                return cudaErrorInvalidValue;
            ::s104::device_detail::score<Profile, ::s104::Arm::ARM, 8, false>
                <<<static_cast<uint32_t>(combo_count), 256, 0, stream>>>(
                    static_cast<const StorageFor<Profile>*>(features), ranks, combos,
                    static_cast<uint32_t>(n_samples), descriptor_offset, metric_count,
                    metric_index, static_cast<ResultFor<Profile>*>(metric_values), nullptr);
            return cudaGetLastError();
        }
    }
"""


def digest(data):
    return sha256(data).hexdigest()


def unique(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    return text.replace(anchor, replacement)


def prepare(repo, fresh, variant):
    if variant not in VARIANTS:
        raise ValueError("unrecognized private variant")
    git = ["git", "--no-replace-objects", "-C", str(repo.resolve(strict=True))]

    def read(*args):
        return subprocess.check_output(git + list(args))

    if read("rev-parse", PIN + "^{tree}").decode().strip() != TREE:
        raise ValueError("pinned tree unavailable")
    raw = {}
    for path in read("ls-tree", "-r", "--name-only", "-z", PIN, "--", "src/common", "src/cuda").split(b"\0"):
        if path:
            name = path.decode("ascii")
            raw[name] = read("show", PIN + ":" + name)
    index = "".join(f"{digest(data)}  {name}\n" for name, data in sorted(raw.items()))
    if digest(index.encode()) != MANIFEST:
        raise ValueError("unexpected common or CUDA sources")

    if variant != "stock":
        kit = Path(__file__).resolve().parent
        header = read("show", f"{PIN}:{FIXTURE}/device.cuh")
        key = "base" if variant == "scan" else variant
        if key != "base":
            for name in ("layout.py", "sparse.py"):
                if (kit / name).read_bytes() != read("show", f"{PIN}:{FIXTURE}/{name}"):
                    raise ValueError(name)
            header = runpy.run_path(str(kit / "layout.py"))["apply"](header, key)
        if digest(header) != KERNELS[key]:
            raise ValueError("unexpected device source")
        raw["src/cuda/s104_private.cuh"] = header
        src = unique(raw[SOURCE].decode(), ENTRY, BEFORE + ENTRY)
        ret = "    return launch_spearman_typed<StorageFor<Profile>, AccumulationFor<Profile>, ResultFor<Profile>>("
        raw[SOURCE] = unique(src, ret, HOOK.replace("ARM", "scan" if variant == "scan" else "radix") + ret).encode()
        cmake = "src/cuda/CMakeLists.txt"
        anchor = "gafime_cuda_add_v1_target(gafime_cuda_v1 gafime_cuda_v1 OFF)"
        raw[cmake] = unique(raw[cmake].decode(), anchor,
            f"gafime_cuda_add_v1_target(gafime_cuda_v1 private_spearman_{variant} OFF)").encode()

    fresh.mkdir(mode=0o700, exist_ok=False)
    for name, data in raw.items():
        path = fresh / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    return dict(revision=PIN, tree=TREE, variant=variant,
                files={name: digest(data) for name, data in raw.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("fresh", type=Path)
    cli.add_argument("variant", choices=VARIANTS)
    a = cli.parse_args()
    print(json.dumps(prepare(a.repo, a.fresh, a.variant), sort_keys=True))
