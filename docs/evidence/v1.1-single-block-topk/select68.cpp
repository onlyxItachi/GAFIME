// Private, untimed selector exerciser. Input words bypass scoring and the ABI.
// CUDA uses the production profile table. HIP includes the actual launcher
// independently of the supplemental helper in the native timing benchmark.
#if defined(SELECT68_CUDA)
#include "precision_kernels.cuh"
#define S68_API(name) cuda##name
namespace native = gafime_cuda_v1;
#elif defined(SELECT68_HIP)
#include "launcher.hip"
#define S68_API(name) hip##name
namespace native = gafime_rocm_v1;
#else
#error "Build with select68-build.sh"
#endif

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace s68 {
constexpr uint32_t guard = 16;
constexpr uint32_t poison = 0xa5a5a5a5u;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
void check(S68_API(Error_t) status, const char* where) {
    if (status != S68_API(Success)) {
        std::fprintf(stderr, "%s status=%d %s\n", where, int(status), S68_API(GetErrorString)(status));
        throw std::runtime_error("device API error");
    }
}

template<class T>
using Word = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;

// Device storage remains at fixed addresses throughout a profile. Compare the
// host-side raw words without ever forming a floating-point NaN or subnormal.
template<class T>
struct Buffer {
    T* p = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n + 2 * guard) {
        void* data = nullptr;
        check(S68_API(Malloc)(&data, count * sizeof(T)), "allocate");
        p = static_cast<T*>(data);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) (void)S68_API(Free)(p); }
    void close() {
        T* old = p;
        p = nullptr;
        check(S68_API(Free)(old), "free");
    }
    T* data() { return p + guard; }
    void write(const std::vector<Word<T>>& a) {
        require(a.size() <= count, "input capacity");
        check(S68_API(Memcpy)(p, a.data(), a.size() * sizeof(T), S68_API(MemcpyHostToDevice)), "upload");
    }
    void read(std::vector<Word<T>>& a) {
        require(a.size() <= count, "read capacity");
        check(S68_API(Memcpy)(a.data(), p, a.size() * sizeof(T), S68_API(MemcpyDeviceToHost)), "read");
    }
};

struct Device {
#ifdef SELECT68_CUDA
    native::CudaKernelLaunchPolicy policy{};
#endif
    uint32_t threads;
    Device() {
        check(S68_API(SetDevice)(0), "choose logical device 0");
#ifdef SELECT68_CUDA
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0), "CUDA properties");
        policy = native::cuda_kernel_launch_policy_for_device(prop.major, prop.maxThreadsPerBlock);
        require(native::cuda_kernel_launch_policy_supported(policy), "CUDA launch policy");
        threads = policy.threads_per_block;
        std::printf("select68 cuda sm_%d%d B=%u\n", prop.major, prop.minor, threads);
#else
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, 0), "HIP properties");
        threads = native::kTopKThreadsPerBlock;
        std::printf("select68 rocm %s B=%u\n", prop.gcnArchName, threads);
#endif
        require((threads == 128 || threads == 256) && native::kTopKMaxPartialBlocks == 4096,
                "unexpected selector geometry");
    }
    template<class T>
    void launch(GafimePrecisionProfile profile, const T* values, uint32_t n,
                uint32_t width, uint32_t col, uint32_t k, uint32_t desc,
                uint32_t* out, T* scratch, uint32_t* ids, uint32_t blocks) const {
#ifdef SELECT68_CUDA
        const auto* set = native::cuda_precision_kernel_set(profile);
        require(set && set->select_topk && set->result_bytes == sizeof(T), "CUDA result type");
        const auto rc = set->select_topk(values, n, width, col, k, desc, out,
                                         scratch, ids, blocks, policy, nullptr);
#else
        require(native::precision_lane_is_valid(profile) &&
                native::precision_lane_uses_f32_results(profile) == std::is_same_v<T, float>,
                "HIP result type");
#ifdef GAFIME_ROCM_HAS_DIRECT_TOPK
        require(blocks == native::topk_partial_block_count(n, k), "HIP grid mismatch");
#else
        require(blocks == topk_partial_block_count(n, k), "HIP grid mismatch");
#endif
        const auto rc = native::launch_precision_select_topk<T>(
            values, n, width, col, k, desc, out, scratch, ids, blocks, nullptr);
#endif
        // The first kernel can still be live if the second launch failed.
        const auto done = S68_API(DeviceSynchronize)();
        if (rc != S68_API(Success) || done != S68_API(Success)) {
            std::fprintf(stderr, "launch=%d (%s) completion=%d (%s)\n", int(rc),
                         S68_API(GetErrorString)(rc), int(done), S68_API(GetErrorString)(done));
            throw std::runtime_error("selector failed");
        }
    }
};

template<class T>
void suite(const Device& device, GafimePrecisionProfile profile, const char* name,
           const std::string& mode) {
    using W = Word<T>;
    static_assert(std::numeric_limits<T>::is_iec559);
    const W sign = W(1) << (sizeof(W) * 8 - 1);
    const W inf = std::bit_cast<W>(std::numeric_limits<T>::infinity());
    const W nan = inf | (W(1) << (std::numeric_limits<T>::digits - 2)) | W(23);
    const W one = std::bit_cast<W>(T(1));
    const W tiny_normal = std::bit_cast<W>(std::numeric_limits<T>::min());
    const W dirty = std::numeric_limits<W>::max() / 255 * 0xa5;
    const uint32_t b = device.threads, limit = native::kTopKMaxPartialBlocks;
    const uint32_t max_k = 2 * b + 3, max_partials = limit * 3;
    Buffer<T> input(b * limit + 9), scores(max_partials);
    Buffer<uint32_t> selected(max_k), partial(max_partials);
    std::vector<W> before_scores(scores.count, dirty);
    std::vector<uint32_t> before_ids(partial.count, poison);
    scores.write(before_scores);
    partial.write(before_ids);
    uint32_t cases = 0, singles = 0, proofs = 0;
    bool saw_reference = false, saw_direct = false;

    auto run = [&](const char* tag, const std::vector<W>& x, uint32_t width,
                   uint32_t col, uint32_t k, bool desc) {
        const uint32_t n = static_cast<uint32_t>(x.size());
        require(n && k && k <= n && k <= max_k && col < width, "bad case");
        const uint32_t blocks = std::min({1 + (n - 1) / b, 1 + (n - 1) / k, limit});
        require(blocks * k <= max_partials, "scratch capacity");
        ++cases;
        singles += (blocks == 1);
        std::printf("%s %u %s n=%u width=%u col=%u k=%u desc=%u blocks=%u",
                    name, cases, tag, n, width, col, k, unsigned(desc), blocks);
        std::fflush(stdout);
        std::vector<W> table(size_t(n) * width + 2 * guard, dirty);
        for (uint32_t row = 0; row < n; ++row) {
            for (uint32_t j = 0; j < width; ++j) {
                table[guard + size_t(row) * width + j] = j == col ? x[row] :
                    std::bit_cast<W>(T((row + 1) * (j + 1)));
            }
        }
        input.write(table);
        std::vector<uint32_t> actual(selected.count, poison);
        selected.write(actual);
        device.launch(profile, input.data(), n, width, col, k, desc, selected.data(),
                      scores.data(), partial.data(), blocks);
        selected.read(actual);
        std::vector<W> after_table(table.size()), after_scores(scores.count);
        std::vector<uint32_t> after_ids(partial.count);
        input.read(after_table);
        scores.read(after_scores);
        partial.read(after_ids);
        require(table == after_table, "score table or input guard changed");
        auto guards = [](const auto& old, const auto& now, uint32_t used) {
            return std::equal(old.begin(), old.begin() + guard, now.begin()) &&
                   std::equal(old.begin() + guard + used, old.end(), now.begin() + guard + used);
        };
        require(guards(before_scores, after_scores, blocks * k), "scratch score guard or tail changed");
        require(guards(before_ids, after_ids, blocks * k), "scratch ID guard or tail changed");
        require(guards(std::vector<uint32_t>(selected.count, poison), actual, k),
                "selected ID guard or tail changed");

        // Independent oracle: remove exponent-all-ones words, canonicalize zero
        // only for comparison, then stable-sort integer keys in input order.
        auto key = [sign](W value) {
            if ((value & ~sign) == 0) value = 0;
            return (value & sign) ? W(~value) : W(value | sign);
        };
        auto order = [&](std::vector<uint32_t>& rows) {
            std::stable_sort(rows.begin(), rows.end(), [&](uint32_t i, uint32_t j) {
                return desc ? key(x[i]) > key(x[j]) : key(x[i]) < key(x[j]);
            });
            rows.resize(k, UINT32_MAX);
        };
        std::vector<uint32_t> expected;
        std::vector<std::vector<uint32_t>> by_block(blocks);
        for (uint32_t i = 0; i < n; ++i) {
            if ((x[i] & ~sign) >= inf) continue;
            expected.push_back(i);
            by_block[(i / b) % blocks].push_back(i);
        }
        std::printf(" finite=%zu ids=", expected.size());
        order(expected);
        for (uint32_t j = 0; j < k; ++j) {
            const auto got = actual[guard + j];
            if (got != expected[j]) {
                std::fprintf(stderr, "%s/%u rank=%u got=%u want=%u\n", name, cases, j, got, expected[j]);
                throw std::runtime_error("wrong winner or missing sentinel");
            }
            std::printf("%s%u", j ? "," : "", got);
        }
        std::puts("");
        for (uint32_t block = 0; block < blocks; ++block) {
            auto& rows = by_block[block];
            order(rows);
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t pos = guard + block * k + j;
                const uint32_t winner = rows[j];
                const W word = winner == UINT32_MAX ? (desc ? sign | inf : inf) : x[winner];
                require(after_scores[pos] == word, "wrong partial score bits or exhausted score");
                if (blocks > 1) {
                    require(after_ids[pos] == winner, "wrong multi-block partial ID");
                } else if (before_ids[pos] != winner) {
                    ++proofs;
                    saw_reference |= after_ids[pos] == winner;
                    saw_direct |= after_ids[pos] == before_ids[pos];
                    require(after_ids[pos] == winner || after_ids[pos] == before_ids[pos],
                            "unknown single-block ID write");
                } else {
                    require(after_ids[pos] == winner, "unexpected single-block scratch value");
                }
            }
        }
        require(!(saw_reference && saw_direct), "mixed single-block scratch behavior");
        require(mode != "reference" || !saw_direct, "expected single-block scratch IDs");
        require(mode != "direct" || !saw_reference, "expected untouched single-block scratch IDs");
        // Keep both scratch buffers live and unchanged for the next launch.
        before_scores.swap(after_scores);
        before_ids.swap(after_ids);
    };

    const std::vector<W> special = {
        nan, sign | inf, inf, sign | nan, sign, 0, 1, sign | 1, 2, sign | 2,
        tiny_normal - 1, tiny_normal, sign | tiny_normal, sign | (tiny_normal - 1),
        one, one + 1, one - 1, sign | one, one, sign | one, inf - 1, sign | (inf - 1)
    };
    for (bool desc : {false, true}) {
        // First the warm multi -> single -> multi sequence with changed contents.
        std::vector<W> warm(2 * b + 3, one);
        warm[b] = warm[2 * b] = one + 1;
        warm[b - 1] = warm.back() = sign | one;
        run("warm-a", warm, 4, 2, 7, desc);
        run("warm-b", {sign, 0, sign, 0, sign}, 4, 3, 5, desc);
        std::reverse(warm.begin(), warm.end());
        run("warm-c", warm, 3, 1, 7, desc);
        run("one", {sign}, 1, 0, 1, desc);
        run("none", {nan, inf, sign | nan, sign | inf}, 4, 1, 4, desc);
        run("none-one", {inf, sign | inf, nan}, 1, 0, 1, desc);
        run("sparse", {sign | nan, inf, sign, nan, sign | inf}, 4, 2, 3, desc);
        run("subnormal", {0, sign, 1, sign | 1, 2, sign | 2, nan}, 3, 1, 1, desc);
        run("ulp", {one, sign | one, one + 1, sign | (one + 1)}, 1, 0, 1, desc);
        run("special", special, 4, 3, uint32_t(special.size()), desc);
        for (uint32_t n : {b - 1, b, b + 1, 2 * b + 3}) {
            std::vector<W> rows(n);
            for (uint32_t i = 0; i < n; ++i) rows[i] = special[(i * 13 + 7) % special.size()];
            run("edge-one", rows, 1, 0, 1, desc);
            run("edge-seven", rows, 4, 2, 7, desc);
            run("edge-almost", rows, 2, 1, n - 1, desc);
            run("edge-full", rows, 3, 1, n, desc);
        }
        // A full rank forces one block even beyond B. The only two finite
        // winners are in the second and third row visits of the same thread.
        std::vector<W> tail(max_k, nan);
        tail[b + 2] = one;
        tail.back() = sign | one;
        run("full-stride", tail, 4, 2, max_k, desc);
        run("sparse-multi", tail, 4, 2, 7, desc);
        std::vector<W> grid(b * limit + 9, nan);
        grid[0] = one;
        grid[b + 8] = grid[2 * b + 1] = sign;
        grid[grid.size() - 2] = sign | (one + 1);
        grid.back() = one + 1;
        run("grid-limit", grid, 1, 0, 3, desc);
    }
    require(cases == 58 && proofs && saw_reference != saw_direct, "incomplete suite");
    input.close();
    selected.close();
    partial.close();
    scores.close();
    std::printf("passed %s cases=%u single=%u multi=%u\n", name, cases, singles, cases - singles);
    std::fprintf(stderr, "%s observed %s scratch evidence=%u\n", name,
                 saw_direct ? "direct" : "reference", proofs);
}
} // namespace s68

int main(int argc, char** argv) try {
    const std::string lane = argc > 1 ? argv[1] : "all";
    const std::string mode = argc > 2 ? argv[2] : "auto";
    s68::require(argc <= 3 && (lane == "all" || lane == "fp32" || lane == "mixed" || lane == "fp64")
                 && (mode == "auto" || mode == "reference" || mode == "direct"),
                 "usage: select68 [all|fp32|mixed|fp64] [auto|reference|direct]");
    s68::Device device;
    if (lane == "all" || lane == "fp32") s68::suite<float>(device, GAFIME_PRECISION_FP32, "fp32", mode);
    if (lane == "all" || lane == "mixed") s68::suite<double>(device, GAFIME_PRECISION_MIXED, "mixed", mode);
    if (lane == "all" || lane == "fp64") s68::suite<double>(device, GAFIME_PRECISION_FP64, "fp64", mode);
    std::puts("select68 complete");
    s68::require(std::fflush(stdout) == 0 && !std::ferror(stdout), "write receipt");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "select68 failed: %s\n", error.what());
    return 1;
}
