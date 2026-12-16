// Pointwise dispatch ablation. None of these specializations are payload routes.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
using Properties = hipDeviceProp_t;
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
using Properties = cudaDeviceProp;
#endif

#include "device_recipe_pointwise.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace dispatch {
using namespace recipe_experiment;

void check(GPU(Error_t) status) {
    if (status != GPU(Success)) throw std::runtime_error(GPU(GetErrorString)(status));
}

template <typename T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        check(GPU(Malloc)(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)GPU(Free)(data); }
};

struct Event {
    GPU(Event_t) event{};
    Event() { check(GPU(EventCreate)(&event)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { (void)GPU(EventDestroy)(event); }
};

// Mirror materialize's addressing, invalid-row reduction and output writes.
// Unary shape and identity output are established once before any launch.
// Both paths still load the column and fitted mean from device memory.
constexpr int runtime_op = -1;
template <typename T, int Op>
__global__ void unary(const T* resident, uint32_t rows, const Descriptor<T>* descriptors,
                      T* output, uint32_t* invalid_rows) {
    __shared__ uint32_t first_invalid;
    if (threadIdx.x == 0) first_invalid = kNoRow;
    __syncthreads();

    const uint32_t recipe = blockIdx.y;
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const auto& term = descriptors[recipe].input[0];
        T value = resident[size_t(term.column) * rows + row];
        if (term.centered) value -= term.mean;
        Operation<T> op;
        if constexpr (Op == runtime_op) op = term.operation;
        else op = {static_cast<Transform>(Op), T(0)};
        const bool valid = transform(value, op);
        output[size_t(recipe) * rows + row] = valid ? value : T(0);
        if (!valid) atomicMin(&first_invalid, row);
    }
    __syncthreads();
    if (threadIdx.x == 0 && first_invalid != kNoRow) {
        atomicMin(invalid_rows + recipe, first_invalid);
    }
}

enum Arm { original, shape, fixed };
constexpr const char* labels[] = {"original", "shape", "fixed"};

template <typename T, Transform Op>
void run(uint32_t rows) {
    static_assert(Op == Transform::square || Op == Transform::softplus);
    constexpr bool square = Op == Transform::square;
    constexpr T mean = T(0.125);
    validate_shape(rows, 2, 1);
    const auto descriptor = lower<T>(
        {{{1, {Op, 0}, mean}}, {}, {Transform::identity, 0}}, 2);
    if (descriptor.terms != 1 || descriptor.input[0].operation.kind != Op ||
        descriptor.output.kind != Transform::identity) throw std::logic_error("unmatched shape");

    // Column 0 is a decoy. Column 1 is dyadic, includes exact centered zero,
    // and spans both branches of the stable softplus formula.
    std::vector<T> host(2 * rows, T(127)), reference(rows), observed(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        host[rows + row] = T(int((row * 73) % 4093) - 2046) / T(256);
    }
    Buffer<T> input(host.size()), output(rows);
    Buffer<Descriptor<T>> table(1);
    Buffer<uint32_t> rejected(1);
    check(GPU(Memcpy)(table.data, &descriptor, sizeof(descriptor), GPU(MemcpyHostToDevice)));
    const auto blocks = (rows + kBlock - 1) / kBlock;
    auto launch = [&](Arm arm) {
        if (arm == original) {
            materialize<<<blocks, kBlock>>>(input.data, rows, table.data, output.data, rejected.data);
        } else if (arm == shape) {
            unary<T, runtime_op><<<blocks, kBlock>>>(input.data, rows, table.data, output.data, rejected.data);
        } else {
            unary<T, int(Op)><<<blocks, kBlock>>>(input.data, rows, table.data, output.data, rejected.data);
        }
    };
    auto reset = [&] { check(GPU(Memset)(rejected.data, 0xff, sizeof(uint32_t))); };
    auto status = [&] {
        uint32_t row;
        check(GPU(GetLastError)());
        check(GPU(Memcpy)(&row, rejected.data, sizeof(row), GPU(MemcpyDeviceToHost)));
        return row;
    };
    auto verify = [&](uint32_t expected) {
        check(GPU(Memcpy)(input.data, host.data(), host.size() * sizeof(T), GPU(MemcpyHostToDevice)));
        for (auto arm : {original, shape, fixed}) {
            reset();
            check(GPU(Memset)(output.data, 0xff, rows * sizeof(T)));
            launch(arm);
            if (status() != expected) throw std::runtime_error("invalid-row mismatch");
            check(GPU(Memcpy)(observed.data(), output.data, rows * sizeof(T), GPU(MemcpyDeviceToHost)));
            if (arm == original) reference = observed;
            else if (std::memcmp(reference.data(), observed.data(), rows * sizeof(T))) {
                throw std::runtime_error("signal differs from native materialize");
            }
        }
        for (uint32_t row = 0; row < rows; ++row) {
            const long double x = host[rows + row] - mean;
            const bool invalid = !std::isfinite(x) || (square && x * x > std::numeric_limits<T>::max());
            const long double want = invalid ? 0 : square ? x * x :
                std::max(x, 0.L) + std::log1p(std::exp(-std::abs(x)));
            const long double tolerance = (square ? 0 : 8 * std::numeric_limits<T>::epsilon()) * want;
            if (!std::isfinite(reference[row]) || std::abs(reference[row] - want) > tolerance) {
                throw std::runtime_error("host oracle mismatch on row " + std::to_string(row));
            }
        }
    };
    // Two different blocks reject, plus a partial final block. Exercise
    // overflow of a finite square separately from input nonfiniteness.
    const auto saved = host[rows + 17];
    const auto second = host[rows + 257];
    const auto last = host.back();
    host[rows + 17] = square ? std::numeric_limits<T>::max() : std::numeric_limits<T>::infinity();
    host[rows + 257] = std::numeric_limits<T>::quiet_NaN();
    host.back() = -std::numeric_limits<T>::infinity();
    verify(17);
    host[rows + 17] = saved;
    host[rows + 257] = second;
    host.back() = last;
    verify(kNoRow);

    Event start, stop;
    const int repeats = rows < 100'000 ? 128 : 8;
    auto time = [&](Arm arm) {
        reset();
        check(GPU(EventRecord)(start.event));
        for (int i = 0; i < repeats; ++i) launch(arm);
        check(GPU(EventRecord)(stop.event));
        check(GPU(EventSynchronize)(stop.event));
        if (status() != kNoRow) throw std::runtime_error("unexpected timed rejection");
        float ms;
        check(GPU(EventElapsedTime)(&ms, start.event, stop.event));
        if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid event interval");
        return 1000.0 * ms / repeats;
    };
    for (auto arm : {original, shape, fixed}) (void)time(arm);
    // Balance each arm across positions. Save every observation in run order.
    Arm order[] = {original, shape, fixed};
    for (int round = 0; round < 12; ++round) {
        for (auto arm : order) {
            std::printf("%zu,%s,%u,%d,%d,%s,%.6f\n", sizeof(T) * 8, square ? "square" : "softplus",
                        rows, repeats, round, labels[arm], time(arm));
        }
        std::next_permutation(order, order + 3);
    }
}
}  // namespace dispatch

int main() try {
    using namespace dispatch;
    Properties p{};
    int device, runtime, driver;
    check(GPU(GetDevice)(&device));
    check(GPU(GetDeviceProperties)(&p, device));
    check(GPU(RuntimeGetVersion)(&runtime));
    check(GPU(DriverGetVersion)(&driver));
    std::fprintf(stderr, "device=%s runtime=%d driverAPI=%d units=%d L2=%d\n",
                 p.name, runtime, driver, p.multiProcessorCount, p.l2CacheSize);
    std::puts("bits,operation,rows,launches,round,arm,event_us_per_launch");
    for (uint32_t rows : {65'539u, 4'194'307u}) {
        run<float, Transform::square>(rows);
        run<float, Transform::softplus>(rows);
        run<double, Transform::square>(rows);
        run<double, Transform::softplus>(rows);
    }
    std::fputs("matched signals, host oracles and first-invalid controls PASS\n", stderr);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
