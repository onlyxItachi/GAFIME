"""Exact sparse MI96 scheduling controls for the dense29 experiment."""

from pathlib import Path
import hashlib
import runpy


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


origin = Path(__file__).resolve().parent.parent / "dense29" / "generate.py"
need(
    sha(origin.read_bytes())
    == "139f37e5a29e1ae5aac26fe08cc27176f23693b6731d3c48ead2e4e8cf4240a8",
    "parent identity",
)
A = runpy.run_path(str(origin))
REV = A["REV"]
ARMS = ("native", "skip", "fold", "skip3", "fold3", "spread")
SHA256 = {
    "native": "8a69b3374a39fbfcc18172ad7a7ffc3ec5308a5dce0f9be28e0c354fe5f3d0dd",
    "skip": "20493e0f6f0afdb5743f737f2842f272e37f929ac48b616ab89875b822337e42",
    "fold": "591845dd6e0e43cd37640d783d26e7efc2f296a8eb31f61a42db0122a6c44cc6",
    "skip3": "75e5962017f4b5bfe4feaf5616bd2f590909e9e82907bbd0ac704ccfd62fe0c0",
    "fold3": "3731db670b0d4d4a4db786665173c637cc3bef25dedd5b201804de6d8db7bf38",
    "spread": "649062c34c79d205d0400bd839617e6591bb488850f5a1cb6b064b06984760de",
}
LOW = b"""                const unsigned int low = hist_y[0];
                const unsigned int high = hist_y[95];
                if (low != 0u && high != 0u &&
                    static_cast<uint64_t>(low) + high == valid_count) {
"""
FIRST = b"""        uint32_t dense29_first = threadIdx.x;
        uint32_t dense29_stride = blockDim.x;
        if constexpr (dense29_mixed96) {
            if (dense29_enabled) {
"""
TAIL = b"""                    dense29_stride = 96u * 8u;
                }
            }
        }
        for (uint32_t index = dense29_first; index < effective_bins * effective_bins; index += dense29_stride) {
"""
SKIP3 = b"""                    // Ordinary lane 16 also carries the y=48 column.
                    const uint32_t extra = lane == 31u ? 2u : (lane == 16u ? 5u : 0u);
                    const uint32_t y = lane == 31u ? 95u : (lane == 16u ? 48u : 0u);
                    const uint32_t first_x = (3u * warp + extra) & 7u;
                    dense29_first = (lane == 0u || lane == 16u || lane == 31u)
                        ? 96u * first_x + y : 96u * 96u;
"""
FOLD = b"""                    // Native lane 0 combines 16 before 31. The first warp
                    // now holds all eight such triples in their reduction order.
                    const uint32_t extra = lane < 8u ? 0u : (lane < 16u ? 2u : 5u);
                    const uint32_t y = lane < 8u ? 0u : (lane < 16u ? 95u : 48u);
                    const uint32_t first_x = (3u * (lane & 7u) + extra) & 7u;
                    dense29_first = (threadIdx.x < 24u) ? 96u * first_x + y : 96u * 96u;
"""
PAIR = b"""                    // Eight native warp roots in lanes 0..7. The next
                    // eight lanes hold the second independent ordered stream.
                    const uint32_t side = (lane / 8u) & 1u;
                    const uint32_t first_x = (3u * (lane & 7u) + 2u * side) & 7u;
                    dense29_first = (threadIdx.x < 16u)
                        ? 96u * first_x + 95u * side : 96u * 96u;
"""
SPREAD = (
    b"""        bool dense29_parallel = false;
        if constexpr (dense29_mixed96) {
            if (dense29_enabled) {
"""
    + LOW
    + b"""                    dense29_parallel = true;
                    const uint32_t side = lane >> 4;
                    const uint32_t x_bin = ((3u * warp + 2u * side) & 7u) + 8u * (lane & 15u);
                    const uint32_t y_bin = 95u * side;
                    const unsigned int count = x_bin < 96u ? joint[x_bin * 96u + y_bin] : 0u;
                    Accumulation pxy = 0;
                    Accumulation term = 0;
                    if (count) {
                        pxy = static_cast<Accumulation>(count) / total;
                        const Accumulation px = static_cast<Accumulation>(hist_x[x_bin]) / total;
                        const Accumulation py = static_cast<Accumulation>(hist_y[y_bin]) / total;
                        term = device_log(pxy / (px * py));
                    }
                    // Move both operands before the multiply. Preserve possible
                    // contraction and the dependency of all twelve native terms.
                    Accumulation sum = 0;
                    #pragma unroll
                    for (int i=0; i<12; ++i) {
                        const int source = i + int(side) * 16;
                        sum += __shfl_sync(0xffffffffu, pxy, source) *
                               __shfl_sync(0xffffffffu, term, source);
                    }
                    if (lane == 0u || lane == 31u) local_mi = sum;
                }
            }
        }
        for (uint32_t index = dense29_parallel ? 96u * 96u : threadIdx.x;
             index < effective_bins * effective_bins; index += blockDim.x) {
"""
)


def variant(source, name):
    need(name in ARMS, "arm")
    if name in ("native", "skip"):
        return A["generate"](source, name)
    first = (
        LOW.replace(b"+ high ==", b"+ high + hist_y[48] ==")
        if name.endswith("3")
        else LOW
    )
    chunks = {"fold": PAIR, "skip3": SKIP3, "fold3": FOLD}
    patch = SPREAD if name == "spread" else FIRST + first + chunks[name] + TAIL
    return A["_once"](A["generate"](source, "skip"), A["SKIP"], patch)


def generate(source, name):
    out = variant(source, name)
    need(sha(out) == SHA256[name], "generated digest")
    return out


if __name__ == "__main__":
    source = A["read_git"](Path(__file__).resolve().parent.parent.parent / "hip-rotate")
    for name in ARMS:
        print(name, sha(generate(source, name)))
