// Mixed MI96 direct HIP check. Link the opt-in build's kernels.hip.o.
// No profiling, launcher, graph, planner, public API, or time measurements.
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace kernels = gafime_rocm_v1::kernel::precision_kernel;
using U = uint32_t;
using Bits = uint64_t;
using Pair = std::array<Bits, 2>;
using Host = std::vector<float>;
constexpr U threads = gafime_rocm_v1::kMiThreadsPerBlock;
static_assert(threads == 256);

void require(bool value, const char* why) {
    if (!value) throw std::runtime_error(why);
}

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;

    explicit Device(const std::vector<T>& v) {
        check(hipMalloc(&p, v.size() * sizeof(T)));
        const auto status = hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice);
        if (status != hipSuccess) {
            (void)hipFree(p);
            check(status);
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)hipFree(p); }
};

// Two candidates, three metric slots, output offset one. A third workgroup
// exercises the early exit. The input descriptor offset is three.
template<U A>
Pair compare(const char* test, const Host& x, const Host& y, std::vector<double> center) {
    const uint64_t n = y.size();
    require(n && n < (1u << 25) && x.size() == 3 * n && center.size() == 3, "geometry");
    std::vector<U> ids(3, 2);
    if constexpr (A == 1) ids.insert(ids.end(), {0, 1});
    else ids.insert(ids.end(), {0, 2, 1, 2});
    ids.insert(ids.end(), A, 0);
    Device<float> features(x), target(y);
    Device<U> combos(ids);
    Device<double> means(center), out(std::vector<double>(8));
    Pair reference{};
    for (U pass = 0; pass < 4; ++pass) {
        check(hipMemset(out.p, 0xff, sizeof(double) * 8));
        if (pass % 2 == 0) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME((kernels::score_mutual_info_chunk_kernel_static<float, double, double, A, 96>)),
                dim3(3), dim3(threads), 0, nullptr,
                features.p, target.p, means.p, combos.p, n, 3, 2, 3, 1, out.p + 1);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME((kernels::score_mi_packed_96<A>)),
                dim3(3), dim3(threads), 0, nullptr,
                features.p, target.p, means.p, combos.p, n, 3, 2, 3, 1, out.p + 1);
        }
        check(hipGetLastError());
        check(hipDeviceSynchronize());
        std::array<Bits, 8> words{};
        check(hipMemcpy(words.data(), out.p, sizeof(words), hipMemcpyDeviceToHost));
        for (U i = 0; i < words.size(); ++i) {
            if (i != 2 && i != 5) require(words[i] == UINT64_MAX, "guard");
            else require(std::isfinite(std::bit_cast<double>(words[i])), "finite");
        }
        const Pair got{words[2], words[5]};
        if (pass) require(reference == got, "bit difference");
        reference = got;
    }
    std::printf("%s,%u,%zu,%016llx,%016llx\n", test, A, y.size(),
                static_cast<unsigned long long>(reference[0]),
                static_cast<unsigned long long>(reference[1]));
    return reference;
}

template<U A>
void resources() {
    // Resource attributes and an occupancy model, never achieved throughput.
    const auto pair = std::array{
        kernels::score_mutual_info_chunk_kernel_static<float, double, double, A, 96>,
        kernels::score_mi_packed_96<A>};
    for (unsigned i = 0; i < pair.size(); ++i) {
        hipFuncAttributes f{};
        int active = 0;
        check(hipFuncGetAttributes(&f, reinterpret_cast<const void*>(pair[i])));
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, pair[i], threads, 0));
        require(active > 0 && f.sharedSizeBytes > 0 && f.maxThreadsPerBlock >= int(threads),
                "unexpected attributes");
        std::printf("resource,%s,%u,%zu,%d,%zu,%d\n", i ? "packed" : "dense", A,
                    size_t(f.sharedSizeBytes), f.numRegs, size_t(f.localSizeBytes), active);
    }
}

void tie() {
    // Unit bin scale. Each cell identifies Y and contributes (count/n)*ln 2.
    constexpr U n = 73744;
    Host x(3 * n, 1.f), y(n);
    for (U i = 0; i < n; ++i) {
        x[i] = i < 33520 ? 0.f : (i < 36872 ? 96.f : 2.f);
        x[n + i] = i < 33520 ? 0.f : (i < 36872 ? 4.f : 96.f);
        y[i] = i < 36872 ? 0.f : 96.f;
    }
    const auto unary = compare<1>("tie", x, y, {0., 0., 0.});
    // These are supplied means in a low-level fixture. Multiplication by
    // the third column of ones leaves the two unary features unchanged.
    require(compare<2>("tie", x, y, {0., 0., 0.}) == unary, "arity");
    const double log2 = std::log(2.);
    const auto score = [&](double v) {
        return std::bit_cast<Bits>((v - 1. / n) / log2);
    };
    const double a = (33520. / n) * log2, b = (3352. / n) * log2, c = 0.5 * log2;
    // P lanes (0,160,31), Q lanes (0,128,255). A 128-to-1 halving
    // tree sums (a+b)+c in both cases. Wave-first groups P as (a+c)+b.
    const auto tied = score((a + b) + c);
    const auto wrong = score((a + c) + b);
    require(unary == Pair{tied, tied} && wrong == tied + 1, "tie control");
    std::printf("wave_first_host,%016llx,%016llx\n",
                static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(tied));
}

void edges() {
    constexpr U n = 262153;
    Host x(3 * n, 2.f), y(n);
    const float huge = std::numeric_limits<float>::max();
    const float tiny = std::numeric_limits<float>::min();
    for (U i = 0; i < n; ++i) {
        x[i] = (i & 1) ? 1.f : -0.f;
        x[n + i] = (i & 1) ? tiny : 0.f;
        y[i] = (i & 1) ? 1.f : 0.f;
        if (i % 59 == 0) x[i] = NAN;
        if (i % 67 == 0) y[i] = INFINITY;
        if (i % 71 == 0) x[i] = huge;  // overflows when multiplied by two
        if (i % 73 == 0) x[n + i] = -INFINITY;
    }
    const auto left = compare<1>("finite", x, y, {0., 0., 0.});
    const auto right = compare<2>("finite", x, y, {0., 0., 0.});
    require(left[1] && right[0] && right[1], "paired count or tiny range");
    std::fill(y.begin(), y.end(), -0.f);
    require(compare<2>("constant", x, y, {0., 0., 0.}) == Pair{}, "constant");
    y[13] = 1.f;
    std::fill(x.begin(), x.end(), NAN);
    require(compare<1>("missing", x, y, {0., 0., 0.}) == Pair{}, "all missing");
    x[13] = x[n + 13] = 2.f;
    require(compare<1>("single", x, y, {0., 0., 0.}) == Pair{}, "single finite pair");
}
}  // namespace

int main() try {
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 0));
    const std::string arch(p.gcnArchName);
    require((arch == "gfx1150" || arch.starts_with("gfx1150:")) && p.warpSize == 32, "device");
    check(hipSetDevice(0));
    int driver = 0, runtime = 0;
    check(hipDriverGetVersion(&driver));
    check(hipRuntimeGetVersion(&runtime));
    std::printf("device,%s,%s,%d,%d,%d,%d\n", p.name, p.gcnArchName, p.multiProcessorCount,
                p.warpSize, driver, runtime);
    resources<1>();
    resources<2>();
    tie();
    edges();
    std::puts("PASS");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
