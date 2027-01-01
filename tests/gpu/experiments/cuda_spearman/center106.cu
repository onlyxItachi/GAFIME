// Offline comparison only. Build in a private directory, see README.
#include "precision_kernels.cu"
#include "device.cuh"
#include "input.hpp"
#include "centered.cuh"

#include <cfenv>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <utility>

#if defined(__FAST_MATH__) || (defined(__CUDA_FTZ) && __CUDA_FTZ)
#error "Use gradual underflow and strict division/sqrt."
#endif

namespace probe {
namespace gpu = gafime_cuda_v1;
namespace pk = gpu::precision_kernel;
using Policy = gpu::CudaKernelLaunchPolicy;
using control::Rank;
using control::U;
using control::guard;
using control::require;
using s106::Word;
using s106::I;
static_assert(std::is_same_v<U, unsigned> && control::width <= s106::radix::warp);

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

cudaError_t cleanup = cudaSuccess;
struct Free {
    void operator()(void* p) const noexcept {
        const auto result = cudaFree(p);
        if (cleanup == cudaSuccess) cleanup = result;
    }
};

// Explicitly ordered on the default stream. Every output is poisoned and
// checked for both prefix and suffix writes on readback.
template<class T>
struct Buffer {
    static_assert(std::is_trivially_copyable_v<T>);
    std::unique_ptr<T, Free> ptr;
    const size_t n;
    T* data() const { return ptr.get() + guard; }
    explicit Buffer(size_t size) : n(size) {
        require(n && n <= s106::capacity * control::width, "buffer extent");
        T* device = nullptr;
        const size_t bytes = (n + 2 * guard) * sizeof(T);
        check(cudaMalloc(&device, bytes));
        ptr.reset(device);
        check(cudaMemset(device, 0xff, bytes));
    }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        check(cudaMemcpy(data(), src.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> v(n + 2 * guard);
        check(cudaMemcpy(v.data(), ptr.get(), v.size() * sizeof(T), cudaMemcpyDeviceToHost));
        const auto* bytes = reinterpret_cast<const unsigned char*>(v.data());
        for (size_t j = 0; j < guard * sizeof(T); ++j)
            require(bytes[j] == 0xff && bytes[(n + guard) * sizeof(T) + j] == 0xff,
                    "guard damaged");
        return std::vector<T>(v.begin() + guard, v.begin() + guard + n);
    }
    void same(const std::vector<T>& src) const {
        require(n == src.size() && !std::memcmp(read().data(), src.data(), n * sizeof(T)),
                "changed input");
    }
};

template<class S>
struct Frame {
    std::vector<S> x, y;
    std::vector<U> ids;
    std::vector<Rank> xr, yr;
};

// Label consecutive tie blocks in increasing order, then pad with singletons.
template<class S>
std::vector<S> labels(std::initializer_list<U> prefix, std::initializer_list<U> tail,
                      U pairs = 0) {
    std::vector<S> v;
    U label = 0;
    for (auto sizes : {prefix, tail})
        for (U length : sizes) v.insert(v.end(), length, static_cast<S>(label++));
    for (U j = 0; j < pairs; ++j) v.insert(v.end(), 2, static_cast<S>(label++));
    require(v.size() <= s106::capacity, "tie pattern");
    while (v.size() < s106::capacity) v.push_back(static_cast<S>(label++));
    return v;
}

template<class S>
Frame<S> witness(std::string_view kind) {
    std::vector<S> a, b, y;
    if (kind == "binary") {
        for (U i = 0; i < 1980; ++i) {
            y.push_back(S(i < 990));
            a.push_back(S(i < 680 || (990 <= i && i < 1300)));
            b.push_back(S(i < 346 || (990 <= i && i < 1040)));
        }
    } else if (kind == "unequal") {
        const auto prefix = {955u, 112u, 28u, 11u, 5u, 2u, 2u, 2u};
        a = labels<S>(prefix, {3, 1});
        y = labels<S>(prefix, {2, 2});
        std::swap(y[1121], y[1143]);
        std::swap(y[1144], y[1148]);
        std::swap(y[1149], y[1151]);
        // Both magnitudes hit the same binary64 approximation. The two
        // true values straddle the midpoint of adjacent binary32 values.
        b = a;
        std::swap(b[1149], b[1150]);
        b[1153] = b[1154] = b[1152];
    } else if (kind == "adjacent") {
        y.resize(1024);
        std::iota(y.begin(), y.end(), S(0));
        a = b = y;
        std::swap(a[0], a[1]);
    } else if (kind == "ortho") {
        for (U i = 0; i < 128; ++i) {
            y.push_back(S(i % 2));
            a.push_back(S((i / 2) % 2));
        }
        b = y;
    } else if (kind == "deep") {
        // The digit permutation has zero covariance on each of the six
        // independent base-4 digits. Two overlapping ties leave C = -1.
        constexpr U digit[] = {2, 0, 3, 1};
        for (U i = 0; i < 4096; ++i) {
            U value = 0;
            for (U k = 0; k < 12; k += 2) value |= digit[(i >> k) & 3u] << k;
            y.push_back(S(value));
            a.push_back(S(i));
        }
        y[3] = y[1];
        a[1] = a[0];
        b = a;
        std::fill_n(b.begin() + 4, 4, S(4));
    } else if (kind.size() == 5 && kind.substr(0, 4) == "edge") {
        // Move w to exactly +9, +8, -8, -9 binary64 units around a
        // binary32 midpoint, on both sides of the inclusive filter.
        constexpr U pairs[] = {92, 131, 757, 796};
        require(kind[4] >= '0' && kind[4] <= '3', "edge");
        a = labels<S>({1, 24, 1797, 126, 20, 10, 5, 4}, {}, pairs[kind[4] - '0']);
        y = a;
        std::swap(y[0], y[1]);
        b = y;
    } else {
        const auto p = {1u, 24u, 1797u, 126u, 22u, 10u, 5u, 4u};
        const auto m = {1u, 44u, 917u, 82u, 25u, 11u, 5u, 4u};
        require(kind.size() == 2 && (kind[0] == 'p' || kind[0] == 'm'), "prefix");
        const auto prefix = kind[0] == 'p' ? p : m;
        switch (kind[1]) {
            case '0': a = labels<S>(prefix, {3}); break;
            case '1': a = labels<S>(prefix, {2, 2, 2}); break;
            case '2': a = labels<S>(prefix, {2, 2}); break;
            default: throw std::runtime_error("tail");
        }
        y = a;
        std::swap(y[0], y[1]);
        b = y;
    }
    require(a.size() == y.size() && b.size() == y.size(), "witness extent");
    Frame<S> f;
    f.y = std::move(y);
    const U n = static_cast<U>(f.y.size());
    f.yr = control::ranks(f.y.data(), n);
    for (U j = 0; j < 4; ++j) {
        f.ids.push_back(j);
        for (S v : (j % 2 ? b : a)) f.x.push_back(j >= 2 ? -v : v);
        const auto ranks = control::ranks(f.x.data() + j * n, n);
        f.xr.insert(f.xr.end(), ranks.begin(), ranks.end());
    }
    return f;
}

template<class S>
Frame<S> kit(U n, U y) {
    control::Input<S> f(n, y);
    auto first = f.ids.begin() + control::start;
    return {std::move(f.x), std::move(f.y), std::vector<U>(first, first + control::width),
            std::move(f.xr), std::move(f.yr)};
}

template<GafimePrecisionProfile P>
void run(const char* kind, U n, U target, Policy policy) {
    using S = pk::StorageFor<P>;
    using R = pk::ResultFor<P>;
    const auto* set = gpu::cuda_precision_kernel_set(P);
    require(set && set->storage_bytes == sizeof(S) && set->result_bytes == sizeof(R) &&
            set->accumulation_bytes == sizeof(R), "profile dispatch");
    const char* profile = P == GAFIME_PRECISION_FP32 ? "fp32" :
                          P == GAFIME_PRECISION_MIXED ? "mixed" : "fp64";
    const auto f = n ? kit<S>(n, target) : witness<S>(kind);
    require(f.y.size() >= 128 && f.y.size() <= s106::capacity && !f.ids.empty() &&
            f.ids.size() <= control::width, "population");
    n = static_cast<U>(f.y.size());
    const U count = static_cast<U>(f.ids.size());
    require(f.x.size() % n == 0 && f.xr.size() == n * count && f.yr.size() == n, "shape");
    for (U id : f.ids) require(id < f.x.size() / n, "column");
    Buffer<S> x(f.x), y(f.y);
    Buffer<U> ids(f.ids);
    Buffer<R> native(count);
    Buffer<Rank> xr(n * count);
    Buffer<uint64_t> yr(n);
    Buffer<s106::Estimate> output(count);
    Buffer<s106::Checks> controls(count);
    check(set->spearman(x.data(), y.data(), nullptr, nullptr, ids.data(), n, 1, 0,
                        count, 1, 0, native.data(), policy, nullptr));
    check(set->build_target_ranks(y.data(), n, yr.data(), policy, nullptr));
    check(cudaDeviceSynchronize());
    const std::vector<uint64_t> expected(f.yr.begin(), f.yr.end());
    yr.same(expected);
    s106::centered<S><<<count, s106::radix::threads>>>(
        x.data(), yr.data(), ids.data(), n, xr.data(), output.data());
    check(cudaGetLastError());
    s106::controls<<<1, s106::radix::warp>>>(output.data(), n, count, controls.data());
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    x.same(f.x);
    y.same(f.y);
    ids.same(f.ids);
    yr.same(expected);
    xr.same(f.xr);

    const auto stock = native.read();
    const auto estimates = output.read();
    const auto other = controls.read();
    for (U j = 0; j < count; ++j) {
        I a = 0, b = 0, c = 0;
        for (U i = 0; i < n; ++i) {
            const I dx = I(f.xr[j * n + i]) - (n - 1);
            const I dy = I(f.yr[i]) - (n - 1);
            a += dx * dx;
            b += dy * dy;
            c += dx * dy;
        }
        const auto& e = estimates[j];
        const auto& k = other[j];
        require(e.m.a == a && e.m.b == b && e.m.c == c, "centered moments");
        require(e.path <= 3 && e.bits == k.forced && (e.bits & 0x7fffffffu) <= 0x3f800000u,
                "rounding control");
        require(std::isfinite(stock[j]) && std::abs(stock[j]) <= R(1), "native result");
        const Word raw = std::bit_cast<control::Bits<R>>(stock[j]);
        if constexpr (sizeof(R) == 8) require(raw == k.scaled, "binary64 finalizer");
        std::printf("%s,%s,%u,%u,%u,%u,%lld,%lld,%lld,%0*llx,%016llx,%08x,%016llx,"
                    "%08x,%08x,%08x,%u\n", kind, profile, n, target, j, f.ids[j],
                    a, b, c, int(2 * sizeof(R)), raw, k.scaled, k.naive, k.w,
                    k.cast, e.bits, k.forced, e.path);
    }
}

void frame(const char* kind, U n, U target, Policy p) {
    run<GAFIME_PRECISION_FP32>(kind, n, target, p);
    check(cleanup);
    run<GAFIME_PRECISION_MIXED>(kind, n, target, p);
    check(cleanup);
    run<GAFIME_PRECISION_FP64>(kind, n, target, p);
    check(cleanup);
}
}  // namespace probe

int main(int argc, char** argv) try {
    using namespace probe;
    const std::string_view mode = argc == 2 ? argv[1] : "";
    require(mode == "full" || mode == "smoke" || mode == "witness",
            "usage: center106 full|smoke|witness");
    require(std::fegetround() == FE_TONEAREST, "rounding mode");
    check(cudaSetDevice(0));
    cudaDeviceProp dev{};
    int driver = 0, runtime = 0;
    check(cudaGetDeviceProperties(&dev, 0));
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    const auto p = gpu::cuda_kernel_launch_policy_for_device(dev.major, dev.maxThreadsPerBlock);
    require(dev.warpSize == 32 && p.threads_per_block == 256, "requires native T256");
    std::printf("center106,1,%s,sm%d%d,%d,%d\n", argv[1], dev.major, dev.minor, driver, runtime);
    if (mode != "witness") {
        for (U n : control::sizes) {
            if (mode == "smoke" && n != 131 && n != 513 && n != 1025 && n != 2049) continue;
            for (U y : {0u, 2u, 4u, 7u, 8u, 12u, 13u}) {
                if (mode == "smoke" && y != 12) continue;
                frame("kit", n, y, p);
            }
        }
    }
    for (const char* kind : {"binary", "p0", "p1", "p2", "m0", "m1", "m2", "unequal",
                             "adjacent", "ortho", "edge0", "edge1", "edge2", "edge3", "deep"})
        frame(kind, 0, 0, p);
    check(cudaDeviceSynchronize());
    std::puts("PASS");
    require(std::fflush(stdout) == 0 && !std::ferror(stdout), "output");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
