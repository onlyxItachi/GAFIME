"""Generate the isolated sparse105 device.cuh from the frozen spearman104 copy."""

import argparse
import hashlib
from pathlib import Path

SOURCE = Path(__file__).resolve().with_name("device.cuh")
SHA256 = "5d7932e65daf2855f1acb6ba4efb1a0a35c2bfda78c2bbf0459b91a4dbcc1020"

REDUCE = """\
__device__ __forceinline__ U warp_or(U v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(full, v);
#else
#pragma unroll
    for (U delta = warp / 2; delta; delta >>= 1)
        v |= __shfl_xor_sync(full, v, delta);
    return v;
#endif
}

__device__ __forceinline__ uint64_t warp_or(uint64_t v) {
    const U lo = warp_or(static_cast<U>(v));
    const U hi = warp_or(static_cast<U>(v >> 32));
    return (uint64_t{hi} << 32) | lo;
}

"""

SETUP = """\
    const K anchor = ordered_key(x[0]);
    K active = 0;
    K keys[Items];
#pragma unroll
    for (U j = 0; j < Items; ++j) {
        const U i = j * threads + t;
        keys[j] = i < n ? ordered_key(x[i]) : ~K{0};
        if (i < n) active |= keys[j] ^ anchor;
    }
    // Reduce only real differences. All-ones pads are maximal even on
    // the retained digits and stable ties leave the pads at the end.
    active = warp_or(active);
    if (lane == 0) work.keys[w] = active;
    __syncthreads();
    active = warp_or(lane < warps ? work.keys[lane] : K{0});
    __syncthreads();
    if (active == 0) {
#pragma unroll
        for (U j = 0; j < Items; ++j) work.keys[j * threads + t] = keys[j];
        __syncthreads();
        return;
    }
#pragma unroll 1
    for (U shift = 0; shift < bits; shift += 4) {
        const bool useful = (active & 15u) != 0;
        active >>= 4;
        if (!useful) continue;
"""


def transform(raw: bytes) -> bytes:
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("expected original device.cuh")
    code = raw.decode("ascii")
    helper = code.index("// Stable four-bit LSD sort")
    start = code.index("    K keys[Items];", helper)
    end = code.index("        U where[Items];", start)
    tail = code[end:].replace("if (shift + 4 == bits) break;", "if (active == 0) break;", 1)
    return (code[:helper] + REDUCE + code[helper:start] + SETUP + tail).encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    data = transform(args.source.read_bytes())
    out = args.output_dir
    out.mkdir(mode=0o700, exist_ok=True)
    if any(out.iterdir()):
        parser.error("output directory must be empty")
    with (out / "device.cuh").open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
