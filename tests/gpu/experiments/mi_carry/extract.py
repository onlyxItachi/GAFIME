"""Rebuild two archived MI probes from verified source bytes, without Git or CUDA."""

import argparse
import re
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = "src/cuda/precision_kernels.cu"
PARENT = "src/cuda/precision_kernels.parent.cu"
MODE = "GAFIME_CUDA_LOCAL_MI_RUNS"

# See DEVICE.md for the corresponding revisions. These two *file* hashes
# allow source archives and shallow checkouts as well as full repositories.
BASE = "fa2c1c8de245260b9d3417ac5b8503216cd30c75c73efafb28b3f3dec2ed2d59"
QUOTIENT = "8d5a8677a6bb1999577d109ab285afc8fe8aa139f455be043ece61ba4b6dcc52"
DIFFS = {
    "base.diff": "4c88c975f25f98fcda072bfe90cbff2777b62272ae237b36be5354de050b4eca",
    "parent.diff": "8303b59717ffd5279dd0f5cbca198d87032c6f01b84ada9e07a466df1d87dcd8",
    "carry.diff": "ada4111cf0c972007afe5027c4d1a4103d9b4d091b069bcc8ea91b09062db7f3",
}
HEADERS = {
    "src/common/covariance_policy.hpp": "fb17b2b504e8adb2c9f8e2b0c70a52c198598310767f1e65b96d9046e460873c",
    "src/common/gafime_gpu_abi.hpp": "b477aef3a43d2826fe8047a488709170104b26f4353f11ddcc102e2c3b673a10",
    "src/cuda/cuda_api.hpp": "ce8a94248124c4ec9b83bd8c1007eebcfb6473f540f3445c34ecc02a63a0efa2",
    "src/cuda/kernels.cuh": "46177a39384cd9f00240c61c2cf1db746fdd039675e1e0ec8e073e60ff5fdb7c",
    "src/cuda/precision_kernels.cuh": "1c469db8567347c51bdc49b2286e8bbcd1dad46d02926e84f1a844e9f2aced96",
}
DRIVERS = {
    "carry78host.hpp": "8276134b46c926418ee10d919e606307ab385aecdaac1af086e1193e33dbfc17",
    "carry78.cu": "6115b4d61b84c1e20a6dec90a528959b19786061db8997de5333c6761c43f299",
    "oracle80.cu": "7dfe154184eb1b4646f023a933874d1b0d6cd17b6fbe971d68ded47c0f15b86d",
}
GENERATED = {
    PARENT: "fe4987705c65ccd0325ffeab642453603b928811ecbc3c66208990530151ae8c",
    KERNEL: "e79484bdfc4fa4cca1b33868f43b10b5a8709b396f0cce23e23a0fc929fa836f",
    "src/cuda/carry78.cuh": "05a4f3ddcbb74361da85dea78932aa21349d9f2ad3d4d3512cbaa4548acb59a8",
    "src/cuda/oracle80.cuh": "9b794de5794c58914f840c7e3614fb5156bc418da4d2f3fd1d68cde084769c5c",
}


def checked(name, data, digest):
    actual = sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{name} has unexpected SHA-256 {actual}")
    return data


def amend(data, name):
    """Apply pinned zero-context hunks to one byte string, with no path handling."""
    patch = checked(name, (HERE / name).read_bytes(), DIFFS[name])
    lines = iter(patch.splitlines(keepends=True))
    if next(lines) != b"--- precision_kernels.cu\n" or next(lines) != b"+++ precision_kernels.cu\n":
        raise ValueError(f"{name} must describe a single kernel")
    before = data.splitlines(keepends=True)
    result = []
    cursor = 0
    for line in lines:
        match = re.fullmatch(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n", line)
        if not match:
            raise ValueError(f"invalid hunk in {name}")
        old, removed, new, added = map(int, match.groups(b"1"))
        # Empty ranges point to the preceding line. Other ranges start at one.
        old -= int(removed > 0)
        new -= int(added > 0)
        if not cursor <= old <= len(before) - removed or new != len(result) + old - cursor:
            raise ValueError(f"inconsistent line numbers in {name}")
        result.extend(before[cursor:old])
        cursor = old + removed
        for expected in before[old:cursor]:
            if next(lines, None) != b"-" + expected:
                raise ValueError(f"unexpected deletion in {name}")
        for _ in range(added):
            insertion = next(lines, b"")
            if not insertion.startswith(b"+"):
                raise ValueError(f"unexpected insertion in {name}")
            result.append(insertion[1:])
    result.extend(before[cursor:])
    return b"".join(result)


def unique(text, marker):
    if text.count(marker) != 1:
        raise ValueError(f"missing or repeated marker {marker!r}")
    return text.index(marker)


def parts(data):
    src = data.decode()
    end_helpers = unique(src, "template <typename Storage, typename Accumulation>\n"
                              "__global__ void target_stats_kernel(")
    start = unique(src, "// Private tally experiment.")
    end = unique(src, "template <typename Storage>\n"
                      "GAFIME_CUDA_PRECISION_INLINE uint64_t rank_twice_for_value(")
    body = src[start:end]
    unique(body, "__global__ void mutual_info_kernel(")
    unique(body, f"#ifndef {MODE}\n#define {MODE} 0\n")
    return src[:end_helpers], body


def observe(raw):
    # Copy the complete integer table only after the last histogram barrier.
    # Early exits leave the observer's poison intact.
    signature = "    Result* metric_values\n) {"
    unique(raw, signature)
    body = raw.replace(signature, "    Result* metric_values, unsigned int* observation\n) {")
    total = "    const Accumulation total = static_cast<Accumulation>(valid_count);"
    unique(body, "    __syncthreads();\n#endif\n" + total)
    point = unique(body, total)
    return body[:point] + """
    {
        const uint32_t n = effective_bins;
        unsigned int* obs = observation + combo_row * (1u + n * (n + 2u));
        if (threadIdx.x == 0) obs[0] = valid_count;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            obs[1 + i] = hist_x[i];
            obs[1 + n + i] = hist_y[i];
        }
        for (uint32_t i = threadIdx.x; i < n * n; i += blockDim.x)
            obs[1 + 2*n + i] = joint[i];
    }
""" + body[point:]


def count_events(observed):
    # Modes 8 and 9 also report warp events. All lanes execute the collectives.
    signature = "unsigned int* observation\n) {"
    unique(observed, signature)
    mi = observed.replace(signature, "unsigned int* observation, carry78::Trace* events\n) {")

    def record(marker, code, *, before=False):
        nonlocal mi
        unique(mi, marker)
        insert = "\n    " + code.replace("\n", "\n    ")
        update = insert + "\n" + marker if before else marker + insert
        mi = mi.replace(marker, update)

    record("    uint32_t round = 0;", "carry78::Trace tally{};")
    record("        const bool checkpoint = phase == 0;",
           "++tally.rounds;\n    tally.checkpoints += checkpoint;")
    record("            const uint32_t confirmation = __ballot_sync(mask, key == elected);",
           "++tally.confirmations; tally.kept += __popc(confirmation) > 16;")
    record("                const uint32_t mass = warp_reduce_sum(hits);",
           "++tally.hot_flushes; tally.hot_pairs += mass;")
    record("        if (elect_now) {", "++tally.matches;")
    record("            // No current majority key. All lanes agree on fallback.",
           "log78(tally.fallback_sites, tally.fallback_lanes, key != empty);")
    record("        const bool cold = key != empty && key != elected;",
           "\n    log78(tally.cold_sites, tally.cold_lanes, cold);\n"
           "#if GAFIME_CUDA_LOCAL_MI_RUNS == 8\n    tally.staged_votes += !elect_now;\n#endif")
    pending = "if (pending != empty) atomicAdd(&joint[pending], 1u);"
    for depth, label in ((16, "tail"), (12, "drain"), (8, "tail")):
        record("\n" + " " * depth + pending,
               f"log78(tally.{label}_sites, tally.{label}_lanes, pending != empty);", before=True)
    record("        const bool spill = cold && (packed >> 16) != 0;",
           "log78(tally.spill_sites, tally.spill_lanes, spill);")
    record("            const uint32_t high = packed >> 16;",
           "++tally.periodic_windows;\n"
           "        log78(tally.low_sites, tally.low_lanes, low != 0);\n"
           "        log78(tally.high_sites, tally.high_lanes, high != 0);")
    record("        hits = warp_reduce_sum(hits);",
           "++tally.hot_flushes; tally.hot_pairs += hits;")
    record("        if (lane == 0) atomicAdd(&joint[elected], hits);\n    }",
           "if (lane == 0) events[combo_row * warp_count_total + warp] = tally;")
    return mi


def header(prefix, raw, observed, *, parent=None):
    oracle = parent is not None
    sections = [prefix, f"#ifdef {MODE}\n#error unexpected external MI mode\n#endif\n"]

    def emit(name, mode, body):
        sections.append(f"namespace {name} {{\n")
        # The oracle exercises the actual default in both source revisions.
        # The carry probe explicitly selects every mode, including zero.
        if mode or not oracle:
            sections.append(f"#define {MODE} {mode}\n")
        sections.append(body)
        if oracle:
            sections.append(f"static_assert({MODE} == {mode});\n")
        sections.append(f"#undef {MODE}\n}}\n")

    if oracle:
        emit("original", 0, parent)
    for mode in (0, 2, 6, 8, 9):
        emit(f"raw{mode}", mode, raw)
        if oracle or mode >= 8:
            emit(f"observe{mode}", mode, observed)
    if oracle:
        # Modes 1 and 3 are used only by the standalone saturation checks.
        helpers = raw[:unique(raw, "template <\n    typename Storage,\n"
                                   "    typename Accumulation,\n    typename Result,")]
        for mode in (1, 3):
            emit(f"mode{mode}", mode, helpers)
    sections.append("}  // namespace gafime_cuda_v1::precision_kernel\n"
                    "#undef GAFIME_CUDA_PRECISION_INLINE\n")
    return "".join(sections).encode()


def assemble(root):
    files = {path: checked(path, (root / path).read_bytes(), digest)
             for path, digest in HEADERS.items()}
    for path, digest in DRIVERS.items():
        files[path] = checked(path, (HERE / path).read_bytes(), digest)
    data = (root / KERNEL).read_bytes()
    if sha256(data).hexdigest() == QUOTIENT:
        data = amend(data, "base.diff")
    base = checked(KERNEL, data, BASE)
    files[PARENT] = checked(PARENT, amend(base, "parent.diff"), GENERATED[PARENT])
    files[KERNEL] = checked(KERNEL, amend(files[PARENT], "carry.diff"), GENERATED[KERNEL])
    prefix, raw = parts(files[KERNEL])
    old_prefix, original = parts(files[PARENT])
    if old_prefix != prefix:
        raise ValueError("parent and carry helpers differ")
    observed = observe(raw)
    files["src/cuda/oracle80.cuh"] = header(prefix, raw, observed, parent=original)
    files["src/cuda/carry78.cuh"] = header(prefix, raw, count_events(observed))
    for path, digest in GENERATED.items():
        checked(path, files[path], digest)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="source root (defaults to this checkout)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify all source bytes in memory")
    mode.add_argument("--out", type=Path, help="new build directory outside any checkout")
    args = parser.parse_args()
    nested = HERE.parts[-4:] == ("tests", "gpu", "experiments", "mi_carry")
    checkout = HERE.parents[3] if nested else HERE
    root = args.root.resolve(strict=True) if args.root else checkout
    files = assemble(root)
    manifest = "".join(f"{sha256(data).hexdigest()}  {path}\n"
                       for path, data in sorted(files.items()))
    if args.out:
        # Resolve the parent, never a possibly occupied output name.
        out = args.out.parent.resolve(strict=True) / args.out.name
        if (out.is_relative_to(root) or out.is_relative_to(checkout)
                or any((parent / ".git").exists() for parent in out.parents)):
            raise ValueError("choose a new build directory outside the source tree")
        out.mkdir(mode=0o700)
        for path, data in [*files.items(), ("SHA256SUMS", manifest.encode())]:
            dest = out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
    print(manifest, end="")


if __name__ == "__main__":
    main()
