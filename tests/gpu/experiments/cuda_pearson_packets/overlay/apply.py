"""Generate bounded CUDA Pearson experiments in a clean, private GAFIME export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from textwrap import indent

KIT = Path(__file__).resolve().parent
BASE = "3fa430e4574f223c90c76cd2130e3f2a8de59937"
P98 = "a585ad5f69094c7bffebef258a6fce7869056257e3b1db1f578d4853b77cccbe"
KERNEL = "src/cuda/precision_kernels.cu"
LAUNCHER = "src/cuda/precision_launcher.cu"
PINS = {
    KERNEL: "8d5a8677a6bb1999577d109ab285afc8fe8aa139f455be043ece61ba4b6dcc52",
    LAUNCHER: "88d6437da2d45bdc10e60a42bb344964457bb4bdc269ed49d491d74bf16e6f17",
    "src/cuda/precision_kernels.cuh": "1c469db8567347c51bdc49b2286e8bbcd1dad46d02926e84f1a844e9f2aced96",
    "src/cuda/kernels.cuh": "46177a39384cd9f00240c61c2cf1db746fdd039675e1e0ec8e073e60ff5fdb7c",
    "src/cuda/cuda_api.hpp": "ce8a94248124c4ec9b83bd8c1007eebcfb6473f540f3445c34ecc02a63a0efa2",
    "src/cuda/cuda_internal.hpp": "5d9360d33eef58b2496d9ca3c56dbf756e033e577fe86cc9cd85bd9b95e89391",
    "src/cuda/CMakeLists.txt": "e41262f726a2d0cb64416b8277244e9f672e918a041002ced3f518cbda39d527",
    "src/common/covariance_policy.hpp": "fb17b2b504e8adb2c9f8e2b0c70a52c198598310767f1e65b96d9046e460873c",
    "src/common/gpu_abi_impl.hpp": "cb859ff3b93fc0bc5978d5295c21c65173ee07b6e1ddd2b03ac40a5d7a362924",
    "src/common/gafime_gpu_abi.hpp": "b477aef3a43d2826fe8047a488709170104b26f4353f11ddcc102e2c3b673a10",
    "src/common/feature_major.hpp": "52c52eea8587f282c92654018c5785ffa7d4193867e862c73a9390dc8814ecd8",
    "src/common/gpu_execution_gate.hpp": "e5b6b6a5f0abe0b79e0cb6d3fe7db9bc6aca267cd19834cc5a4e8a39d95d0b19",
    "src/common/precision_graph.hpp": "c4572d1e5384f195e088a64f413641537ff92061b1aaf69809d2aef2240391e9",
    "src/common/gafime_gpu_internal_abi.hpp": "20544f24e6332eb307fc8065b943fc66efc429a6b436f71f160aa6ff47ad8d7d",
    "src/common/gafime_gpu_exports.map": "7a3234f727fc7e80ae4e209e7cffa775f3efcc510c06a8e2b230973ac4ae422f",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"expected private regular file: {path}")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data.decode("utf-8")


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one anchor: {old[:64]!r}")
    return source.replace(old, new)


def render(root, width, fused):
    sources = {name: pinned(root / name, sha) for name, sha in PINS.items()}
    original = pinned(KIT.parent / "bank/pearson98.cu", P98)
    body = original[original.index("// One block covers"):original.index("\nvoid check(cudaError_t")]

    def template(name):
        return (KIT / name).read_text(encoding="utf-8").rstrip()

    interface = replace(template("interface.cuh"), "@WIDTH@", str(width))
    device = replace(template("device.cuh"), "@PEARSON98_BODY@", body.rstrip())
    kernel = sources[KERNEL] + "\n" + interface + "\n\n" + device + "\n"

    execute = template("execute.inc")
    post = template("reduce.inc")
    select, trace = "", ""
    if fused:
        extra = template("fusion/interface.cuh")
        kernel += "\n" + extra + "\n\n" + template("fusion/post.cuh") + "\n"
        interface += "\n\n" + extra
        select = """    const bool fuse101 = packet.bytes && total_rows <= packet101::threads &&
                         significance->row_count > 0 && significance->row_count <= total_rows;
"""
        trace = r'''        std::fprintf(stderr, "packet101,%u,%u,%" PRIu64 ",%" PRIu64 ",%u,%" PRIu64
                     ",%u,%u,%d\n", packet99::width, static_cast<unsigned>(matrix->profile),
                     matrix->rows, total_rows, base->permutations.permutation_count,
                     significance->row_count, static_cast<unsigned>(fuse101),
                     fuse101 ? completed_packets : 0u, status);
'''
        post = replace(template("fusion/reduce.inc"), "@ORDINARY_REDUCTION@", indent(post, "    "))
    execute = replace(execute, "@SELECT@", select)
    execute = replace(execute, "@POST@", post)
    execute = replace(execute, "@TRACE@", trace)

    launch = sources[LAUNCHER]
    anchor = "namespace {\n"
    includes = "#include <cinttypes>\n#include <cstdio>\n#include <cstdlib>\n\n"
    launch = replace(launch, anchor, includes + interface + "\n\n" + anchor)
    anchor = "uint64_t precision_permutation_peak(\n"
    launch = replace(launch, anchor, template("plan.inc") + "\n\n" + anchor)
    anchor = "    return tracker.peak_bytes();\n}\n\nuint64_t mix_permutation_seed("
    launch = replace(launch, anchor, r'''    const auto* base = protocol->base;
    const auto packet = packet99_plan(matrix, base, selected_rows);
    tracker.observe_transient(packet.bytes);
    if (packet99_trace()) {
        std::fprintf(stderr, "packet99_query,%u,%u,%" PRIu64 ",%" PRIu64 ",%u,%" PRIu64
                     ",%" PRIu64 ",%" PRIu64 "\n", packet99::width,
                     static_cast<unsigned>(matrix->profile), matrix->rows, planned_row_count(base),
                     base->permutations.permutation_count, selected_rows, packet.bytes, tracker.peak_bytes());
    }
''' + anchor)
    launch = replace(launch, "    status = ensure_pinned_target<Storage>(matrix, matrix->rows);",
                     """    const auto packet = packet99_plan(matrix, base, significance->row_count);
    status = ensure_pinned_target<Storage>(matrix, packet.bytes ? packet.targets : matrix->rows);""")
    first = launch.index("    begin_precision_target_mutation(matrix);\n    for (uint32_t permutation")
    last = launch.index("    const auto& original_target = precision_target_host<Storage>", first)
    old = launch[first:last]
    block = replace(execute, "@ORIGINAL_DRAW_LOOP@", indent(old.rstrip(), "    "))
    launch = replace(launch, old, block + "\n")
    return {name: text.encode("utf-8") for name, text in [(KERNEL, kernel), (LAUNCHER, launch)]}


def apply(root, width, fused):
    root = root.resolve(strict=True)
    if width not in (1, 2, 4) or any(os.path.lexists(p / ".git")
                                    for p in [root / "src/cuda", root / "src", root, *root.parents]):
        raise ValueError("use K=1,2,4 and a clean temporary export outside Git worktrees")
    outputs = render(root, width, fused)
    # Stage the two files on the same filesystem after all pin checks succeed.
    # Build only after exit zero. Discard an interrupted temporary export.
    with tempfile.TemporaryDirectory(dir=root / "src/cuda") as tmp:
        for name, data in outputs.items():
            (Path(tmp) / Path(name).name).write_bytes(data)
        for name in outputs:
            pinned(root / name, PINS[name])
            (Path(tmp) / Path(name).name).replace(root / name)
    hashes = {name: digest(data) for name, data in outputs.items()}
    for name, sha in hashes.items():
        pinned(root / name, sha)
    print(json.dumps({"base": BASE, "K": width, "fused": fused, "pearson98": P98, "outputs": hashes}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="clean, disposable source export containing src/")
    parser.add_argument("K", type=int, choices=(1, 2, 4))
    parser.add_argument("--fused", action="store_true", help="combine eligible max and count kernels")
    args = parser.parse_args()
    apply(args.root, args.K, args.fused)
