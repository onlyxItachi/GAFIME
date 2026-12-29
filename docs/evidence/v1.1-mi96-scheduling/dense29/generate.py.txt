"""Read a pinned SW1 CUDA translation unit. Emit a private variant to stdout only."""

import argparse
import hashlib
import json
import subprocess
import sys


REV = "2d0980bd50dbde79e4856b442b68fc79566ec832"
PATH = "src/cuda/precision_kernels.cu"
SIZE = 86107
BASE = "8a69b3374a39fbfcc18172ad7a7ffc3ec5308a5dce0f9be28e0c354fe5f3d0dd"
SHA256 = {
    "native": BASE,
    "skip": "20493e0f6f0afdb5743f737f2842f272e37f929ac48b616ab89875b822337e42",
    "y": "6143c7f03c96ffbc4305df7e31ffac415ce27b305114bfd78e61b044bd55e24d",
    "y_skip": "edbb03233320bb2f36e060cbdf890780578bead9787616c34d8f138d6df22c03",
    "joint": "8114d16365bd61b063966d67498e3297a184a662bad8297c61fb3000132c021c",
    "joint_skip": "291bab0a4bf6fe47a3b82ed0a7e185f117d129bd0efeacf19d5c94312a5b6c44",
}
ARMS = tuple(SHA256)

BEGIN = b"__global__ void mutual_info_kernel(\n"
END = b"template <typename Storage>\nGAFIME_CUDA_PRECISION_INLINE uint64_t rank_twice_for_value("
INVERSE = b"    const Storage inverse_y = static_cast<Storage>(effective_bins) / (maximum_y - minimum_y);\n"
MARGINALS = b"""        atomicAdd(&hist_x[x_bin], 1u);
        atomicAdd(&hist_y[y_bin], 1u);
"""
READY = b"""    __syncthreads();
    const Accumulation total = static_cast<Accumulation>(valid_count);
"""
TRAVERSE = b"        for (uint32_t index = threadIdx.x; index < effective_bins * effective_bins; index += blockDim.x) {\n"

GUARD = b"""    // Private dense29 experiment. Keep the 128-thread and dynamic routes native.
    static_assert(kCudaWarpSize == 32 && kMiWarpsPerBlock == 8 && kMaxMiBins == 96);
    constexpr bool dense29_mixed96 = StaticBins == 96u &&
        std::is_same_v<Storage, float> && std::is_same_v<Accumulation, double> &&
        std::is_same_v<Result, double>;
    const bool dense29_enabled = dense29_mixed96 && blockDim.x == 256u &&
        n_samples <= 0xffffffffull;
"""
Y_LOCALS = b"""    unsigned int dense29_low = 0u;
    unsigned int dense29_high = 0u;
"""
Y_COUNT = b"""        atomicAdd(&hist_x[x_bin], 1u);
        if (dense29_enabled && (y_bin == 0u || y_bin == 95u)) {
            dense29_low += (y_bin == 0u);
            dense29_high += (y_bin == 95u);
        } else {
            atomicAdd(&hist_y[y_bin], 1u);
        }
"""
Y_FLUSH = b"""    if constexpr (dense29_mixed96) {
        if (dense29_enabled) {
            // Full warps participate after the row loop, including masked and ragged rows.
            dense29_low = warp_reduce_sum(dense29_low);
            dense29_high = warp_reduce_sum(dense29_high);
            if (lane == 0u) {
                if (dense29_low != 0u) atomicAdd(&hist_y[0], dense29_low);
                if (dense29_high != 0u) atomicAdd(&hist_y[95], dense29_high);
            }
        }
    }
"""
JOINT_COUNT = b"""        if (!dense29_enabled) {
            atomicAdd(&hist_x[x_bin], 1u);
            atomicAdd(&hist_y[y_bin], 1u);
        }
"""
JOINT_DERIVE = b"""    if constexpr (dense29_mixed96) {
        if (dense29_enabled) {
            // Joint atomics must be complete before either marginal is reconstructed.
            __syncthreads();
            #pragma unroll 1
            for (uint32_t x = warp; x < 96u; x += 8u) {
                const uint32_t cell = 96u * x + lane;
                const unsigned int count = warp_reduce_sum(
                    joint[cell] + joint[cell + 32u] + joint[cell + 64u]);
                if (lane == 0u) hist_x[x] = count;
            }
            if (threadIdx.x < 96u) {
                unsigned int count = 0u;
                #pragma unroll 1
                for (uint32_t x = 0u; x < 96u; ++x) {
                    count += joint[96u * x + threadIdx.x];
                }
                hist_y[threadIdx.x] = count;
            }
        }
    }
"""
SKIP = b"""        uint32_t dense29_first = threadIdx.x;
        uint32_t dense29_stride = blockDim.x;
        if constexpr (dense29_mixed96) {
            if (dense29_enabled) {
                const unsigned int low = hist_y[0];
                const unsigned int high = hist_y[95];
                if (low != 0u && high != 0u &&
                    static_cast<uint64_t>(low) + high == valid_count) {
                    // Preserve every contributing native lane and ascending term order.
                    const uint32_t side = static_cast<uint32_t>(lane == 31u);
                    const uint32_t first_x = (3u * warp + 2u * side) & 7u;
                    dense29_first = (lane == 0u || lane == 31u)
                        ? 96u * first_x + 95u * side : 96u * 96u;
                    dense29_stride = 96u * 8u;
                }
            }
        }
        for (uint32_t index = dense29_first; index < effective_bins * effective_bins; index += dense29_stride) {
"""


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(source):
    return hashlib.sha256(source).hexdigest()


def _once(body, before, after):
    _require(body.count(before) == 1, "missing or ambiguous CUDA anchor")
    return body.replace(before, after, 1)


def generate(source: bytes, arm: str) -> bytes:
    """Require the unmodified SW1 blob even for the native control."""
    _require(type(arm) is str and arm in ARMS, "unknown arm")
    _require(type(source) is bytes and len(source) == SIZE and _sha(source) == BASE,
             "source does not match SW1")
    if arm == "native":
        return source
    _require(source.count(BEGIN) == source.count(END) == 1, "ambiguous MI boundary")
    start, stop = source.index(BEGIN), source.index(END)
    body = source[start:stop]
    y = arm in ("y", "y_skip")
    body = _once(body, INVERSE, INVERSE + GUARD + (Y_LOCALS if y else b""))
    if y:
        body = _once(body, MARGINALS, Y_COUNT)
        body = _once(body, READY, Y_FLUSH + READY)
    if arm in ("joint", "joint_skip"):
        body = _once(body, MARGINALS, JOINT_COUNT)
        body = _once(body, READY, JOINT_DERIVE + READY)
    if arm in ("skip", "y_skip", "joint_skip"):
        body = _once(body, TRAVERSE, SKIP)
    result = source[:start] + body + source[stop:]
    _require(_sha(result) == SHA256[arm], "variant digest mismatch")
    return result


def read_git(repo) -> bytes:
    return subprocess.check_output([
        "git", "--no-replace-objects", "-C", str(repo), "cat-file", "blob", REV + ":" + PATH,
    ])


def _check_indices():
    for tid in range(256):
        warp, lane = divmod(tid, 32)
        side = int(lane == 31)
        x = (3 * warp + 2 * side) & 7
        start = 96 * x + 95 * side if lane in (0, 31) else 9216
        native = [i for i in range(tid, 9216, 256) if i % 96 in (0, 95)]
        _require(native == list(range(start, 9216, 768)), "lane traversal differs")
    x_cells = [96 * x + lane + offset for warp in range(8) for x in range(warp, 96, 8)
               for lane in range(32) for offset in (0, 32, 64)]
    _require(sorted(x_cells) == list(range(9216)), "joint marginal coverage differs")


def _warp_root(values):
    _require(len(values) == 32, "partial model warp")
    for offset in (16, 8, 4, 2, 1):
        values = [values[i] + values[i + offset] for i in range(offset)]
    return values[0]


def _check_counts():
    # Host integer model. Exercise ragged warps, masked rows and interior bins.
    for rows, interior in ((2, False), (255, True), (256, False), (257, False),
                           (4099, True), (73729, False)):
        low = [0] * 256
        high = [0] * 256
        native_x, native_y, variant_y = [0] * 96, [0] * 96, [0] * 96
        joint = [0] * 9216
        for row in range(rows):
            if row % 19 == 7:
                continue
            x = (row * 37) % 96
            y = (row % 94 + 1) if interior and row % 5 == 2 else 95 * (row & 1)
            native_x[x] += 1
            native_y[y] += 1
            joint[96 * x + y] += 1
            if y in (0, 95):
                (low if y == 0 else high)[row % 256] += 1
            else:
                variant_y[y] += 1
        for lane0 in range(0, 256, 32):
            variant_y[0] += _warp_root(low[lane0:lane0+32])
            variant_y[95] += _warp_root(high[lane0:lane0+32])
        _require(variant_y == native_y, "warp endpoint counts differ")
        reconstructed_x = [0] * 96
        for warp in range(8):
            for x in range(warp, 96, 8):
                reconstructed_x[x] = _warp_root([
                    joint[c] + joint[c + 32] + joint[c + 64]
                    for c in range(x * 96, x * 96 + 32)
                ])
        _require(reconstructed_x == native_x, "X counts differ")
        _require([sum(joint[y::96]) for y in range(96)] == native_y, "Y counts differ")
        _require((native_y[0] + native_y[95] == sum(native_x)) == (not interior),
                 "unexpected endpoint coverage")

    # Saturated typed-row allowance, without allocating the rows.
    limit = 2**32 - 1
    loads = [(limit + 255 - tid) // 256 for tid in range(256)]
    for ones in (0, 1, limit // 2, limit):
        high = [(ones + 255 - tid) // 256 for tid in range(256)]
        low = [count - positive for count, positive in zip(loads, high)]
        roots = [sum(_warp_root(v[i:i+32]) for i in range(0, 256, 32)) for v in (low, high)]
        _require(roots == [limit - ones, ones], "u32 endpoint count mismatch")


def check(source: bytes):
    arms = {arm: generate(source, arm) for arm in ARMS}
    _require(arms["native"] == source and len(set(arms.values())) == len(arms),
             "native drift or duplicate arm")
    for control, skip in (("native", "skip"), ("y", "y_skip"), ("joint", "joint_skip")):
        undone = _once(arms[skip], SKIP, TRAVERSE)
        if control == "native":
            undone = _once(undone, GUARD, b"")
        _require(undone == arms[control], "non-orthogonal Skip arm")
    for src, arm in ((source[:-1], "native"), (source + b" ", "skip"),
                     (source[:-1] + b"!", "y"), (arms["skip"], "joint"), (source, "other")):
        try:
            generate(src, arm)
        except ValueError:
            continue
        raise ValueError("fail-closed check failed")
    _check_indices()
    _check_counts()
    return {"source": REV + ":" + PATH, "sha256": {arm: _sha(src) for arm, src in arms.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--git", metavar="REPO", help="read pinned Git blob instead of stdin")
    parser.add_argument("--check", action="store_true", help="check generators and emit JSON only")
    args = parser.parse_args()
    if args.check == bool(args.arm):
        parser.error("choose one arm or --check")
    source = read_git(args.git) if args.git is not None else sys.stdin.buffer.read(SIZE + 1)
    try:
        if args.check:
            print(json.dumps(check(source), sort_keys=True))
        else:
            sys.stdout.buffer.write(generate(source, args.arm))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
