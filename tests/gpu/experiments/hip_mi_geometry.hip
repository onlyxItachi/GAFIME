// Standalone mixed-precision MI probe. Link the unchanged kernels.hip object
// built with the same mask as this translation unit.
#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

static_assert(GAFIME_HIP_WAVE_MI_MASK == 0 || GAFIME_HIP_WAVE_MI_MASK == 1 ||
              GAFIME_HIP_WAVE_MI_MASK == 3);
constexpr unsigned rows = 81923;  // Clears the 8 * 96 * 96 density guard with a ragged tail.
constexpr unsigned threads = gafime_rocm_v1::kMiThreadsPerBlock;

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template<class T>
struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&ptr, sizeof(T) * n)); }
    explicit Device(const std::vector<T>& values) : Device(values.size()) {
        check(hipMemcpy(ptr, values.data(), sizeof(T) * values.size(), hipMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)hipFree(ptr); }
};

// MI scores alone cannot distinguish permutations of occupied bin IDs.
// Check the production pointwise mapper before timing any kernels.
template<class T>
__global__ void extreme_labels(T m, T largest, unsigned* out) {
    using gafime_rocm_v1::kernel::precision_kernel::precision_fixed_mi_bin;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const T value = m * (1 + (i & 1u));
    const T wide = (i & 1u) ? largest : -largest;
    out[3 * i] = precision_fixed_mi_bin(value, m, T(8) / m, 8);
    out[3 * i + 1] = precision_fixed_mi_bin(value, m, T(8) / (4 * m), 8);
    out[3 * i + 2] = precision_fixed_mi_bin(wide, -largest, T(8) / (largest + largest), 8);
}

template<class T>
void check_extreme_labels() {
    std::vector<unsigned> labels(3 * 512);
    Device<unsigned> out(labels.size());
    check(hipMemset(out.ptr, 0xff, labels.size() * sizeof(unsigned)));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(extreme_labels<T>), dim3(2), dim3(256), 0, nullptr,
        std::numeric_limits<T>::min(), std::numeric_limits<T>::max(), out.ptr);
    check(hipGetLastError());
    check(hipMemcpy(labels.data(), out.ptr, labels.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < 512; ++i) {
        if (labels[3 * i] != 7 * (i & 1u) || labels[3 * i + 1] != 2 * (i & 1u) ||
            labels[3 * i + 2] != 0)
            throw std::runtime_error("fixed MI endpoint bin mismatch");
    }
}

struct Event {
    hipEvent_t event{};
    Event() { check(hipEventCreate(&event)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { (void)hipEventDestroy(event); }
};

// The generated fixture contains only bounded, finite values. Bin assignment
// stays in float, independently sum corrected normalized MI in long double.
template<unsigned bins>
double oracle(const std::vector<float>& x, const std::vector<float>& y) {
    auto encode = [](const auto& values) {
        const auto [lo, hi] = std::minmax_element(values.begin(), values.end());
        if (!(*hi > *lo)) throw std::runtime_error("unexpected constant in fixture");
        const float scale = float(bins) / (*hi - *lo);
        std::vector<unsigned> ids(rows);
        for (unsigned i = 0; i < rows; ++i) {
            ids[i] = std::min(bins - 1, unsigned((values[i] - *lo) * scale));
        }
        return ids;
    };
    const auto u = encode(x), v = encode(y);
    std::vector<unsigned> joint(bins * bins), a(bins), b(bins);
    for (unsigned i = 0; i < rows; ++i) {
        ++joint[u[i] * bins + v[i]];
        ++a[u[i]];
        ++b[v[i]];
    }
    const long double ax = bins - std::count(a.begin(), a.end(), 0u);
    const long double ay = bins - std::count(b.begin(), b.end(), 0u);
    long double sum = 0;
    for (unsigned k = 0; k < joint.size(); ++k) {
        const long double n = joint[k];
        if (n > 0) sum += n * std::log(n * rows / a[k / bins] / b[k % bins]);
    }
    return static_cast<double>(std::max(0.L, sum - (ax - 1) * (ay - 1) / 2)
                               / (rows * std::log(std::min(ax, ay))));
}

template<unsigned arity, unsigned bins>
void measure(const hipDeviceProp_t& prop) {
    using namespace gafime_rocm_v1::kernel::precision_kernel;
    constexpr unsigned cols = 32;
    std::vector<unsigned> ids;
    if constexpr (arity == 1) {
        for (unsigned a = 0; a < cols; ++a) ids.push_back(a);
    } else {
        for (unsigned a = 0; a < 24; ++a) {
            for (unsigned b = a + 1; b < 24; ++b) {
                ids.push_back(a);
                ids.push_back(b);
            }
        }
    }
    const unsigned count = ids.size() / arity;
    unsigned seed = 201;
    std::vector<float> x(rows * cols), y(rows), scratch(rows);
    std::vector<double> means(cols);
    for (unsigned col = 0; col < cols; ++col) {
        for (unsigned r = 0; r < rows; ++r) {
            seed = 1664525u * seed + 1013904223u;
            const float value = static_cast<float>(seed >> 8) / 16777216.0f;
            x[col * rows + r] = value;
            means[col] += value;
        }
        means[col] /= rows;
    }
    auto value = [&](unsigned i, unsigned r) {
        if constexpr (arity == 1) return x[ids[i] * rows + r];
        const unsigned a = ids[2 * i], b = ids[2 * i + 1];
        return (x[a * rows + r] - float(means[a])) * (x[b * rows + r] - float(means[b]));
    };
    for (unsigned r = 0; r < rows; ++r) y[r] = value(r % 11 == 0, r);

    Device<float> dx(x), dy(y);
    Device<unsigned> indices(ids);
    Device<double> centers(means), result(count);
    const auto kernel = score_mutual_info_chunk_kernel_static<float, double, double, arity, bins>;
    hipFuncAttributes attributes{};
    check(hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)));
    int active = 0;
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0));
    if (active < 1 || attributes.maxThreadsPerBlock < int(threads) ||
        prop.multiProcessorCount < 1 || attributes.sharedSizeBytes == 0)
        throw std::runtime_error("invalid reported resources");
    auto launch = [&] {
        hipLaunchKernelGGL(HIP_KERNEL_NAME((score_mutual_info_chunk_kernel_static<
            float, double, double, arity, bins>)), dim3(count), dim3(threads), 0, nullptr,
            dx.ptr, dy.ptr, centers.ptr, indices.ptr, uint64_t(rows), uint64_t(0),
            uint64_t(count), 1u, 0u, result.ptr);
        check(hipGetLastError());
    };
    check(hipMemset(result.ptr, 0xff, sizeof(double) * count));
    launch();
    std::vector<double> values(count);
    check(hipMemcpy(values.data(), result.ptr, sizeof(double) * count, hipMemcpyDeviceToHost));
    double error = 0;
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned r = 0; r < rows; ++r) scratch[r] = value(i, r);
        const double delta = std::abs(values[i] - oracle<bins>(scratch, y));
        if (!std::isfinite(delta) || delta > 2e-13) throw std::runtime_error("MI mismatch");
        error = std::max(error, delta);
    }

    Event start, end;
    constexpr int repeats = 8;
    for (int i = 0; i < repeats; ++i) launch();
    check(hipDeviceSynchronize());
    for (unsigned trial = 0; trial < 8; ++trial) {
        const auto wall = std::chrono::steady_clock::now();
        check(hipEventRecord(start.event));
        for (int i = 0; i < repeats; ++i) launch();
        check(hipEventRecord(end.event));
        check(hipEventSynchronize(end.event));
        const auto duration = std::chrono::steady_clock::now() - wall;
        float ms = 0;
        check(hipEventElapsedTime(&ms, start.event, end.event));
        std::printf("%s,%d,%d,%d,%u,%u,%u,%u,%u,%zu,%d,%d,%.9g,%.6f,%.6f\n",
            prop.gcnArchName, prop.multiProcessorCount, prop.warpSize, GAFIME_HIP_WAVE_MI_MASK,
            rows, arity, bins, count, trial, attributes.sharedSizeBytes, attributes.numRegs, active,
            error, 1000.0 * ms / repeats,
            std::chrono::duration<double, std::micro>(duration).count() / repeats);
    }
}
}  // namespace

int main() try {
    int device = 0;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&prop, device));
    check_extreme_labels<float>();
    check_extreme_labels<double>();
    std::puts("arch,units,wave_width,mask,rows,arity,bins,blocks,trial,lds_bytes,registers,active_blocks,max_abs_error,event_us,wall_us");
    measure<1, 48>(prop);
    measure<2, 48>(prop);
    measure<1, 64>(prop);
    measure<2, 64>(prop);
    measure<1, 96>(prop);
    measure<2, 96>(prop);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
