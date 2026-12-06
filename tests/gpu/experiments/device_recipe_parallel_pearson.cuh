#pragma once

#include <cmath>

#include "device_recipe_pearson_stats.hpp"
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
#include <cstring>
#endif

// The producer has finished validating every signal row and the owner has
// admitted a finite target. Use the established scaled, centered covariance
// calculation across row blocks rather than one block for the whole pair.
namespace recipe_experiment {

namespace parallel_pearson {
constexpr unsigned kThreads = 128;
constexpr unsigned kRowsPerBlock = kThreads * 8;
constexpr unsigned kMaxBlocks = 1024;

enum class Phase { scale, mean, covariance };

template <typename T>
struct Partial {
    T x;
    T y;
    T xy;
};

template <Phase phase, typename T>
__device__ Partial<T> combine(Partial<T> left, Partial<T> right) {
    if constexpr (phase == Phase::scale) {
        return {left.x < right.x ? right.x : left.x,
                left.y < right.y ? right.y : left.y, T(0)};
    } else {
        return {left.x + right.x, left.y + right.y, left.xy + right.xy};
    }
}

template <Phase phase, typename T>
__device__ Partial<T> block_reduce(Partial<T> value) {
    __shared__ Partial<T> lanes[kThreads];
    lanes[threadIdx.x] = value;
    __syncthreads();
    for (unsigned step = kThreads / 2; step != 0; step /= 2) {
        if (threadIdx.x < step) {
            lanes[threadIdx.x] = combine<phase>(lanes[threadIdx.x], lanes[threadIdx.x + step]);
        }
        __syncthreads();
    }
    return lanes[0];
}

template <typename T>
__device__ T scaled_difference(T value, T anchor, T scale) {
    if (scale == 0) return T(0);
    // Close same-sign inputs can safely be subtracted at input scale. For
    // opposite signs, scale first so finite extremes cannot overflow.
    return (value < 0) == (anchor < 0)
        ? (value - anchor) / scale
        : value / scale - anchor / scale;
}

template <Phase phase, bool Prepared, typename Storage, typename T>
__global__ void reduce_rows(
    const Storage* signal, const Storage* target, unsigned rows, Partial<T>* scratch,
    ShiftedTargetStats<T> prepared
) {
    Partial<T> local{};
    Partial<T> scales{};
    Partial<T> means{};
    T anchor_x{};
    T anchor_y{};
    if constexpr (phase != Phase::scale) {
        scales = scratch[gridDim.x];
        anchor_x = static_cast<T>(signal[0]);
        if constexpr (!Prepared || phase == Phase::covariance) anchor_y = static_cast<T>(target[0]);
    }
    if constexpr (phase == Phase::covariance) means = scratch[gridDim.x + 1];
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
         row < rows; row += gridDim.x * blockDim.x) {
        T x = static_cast<T>(signal[row]);
        T y = 0;
        if constexpr (!Prepared || phase == Phase::covariance) y = static_cast<T>(target[row]);
        if constexpr (phase == Phase::scale) {
            local = combine<phase>(local, Partial<T>{x < 0 ? -x : x, y < 0 ? -y : y, T(0)});
        } else {
            x = scaled_difference(x, anchor_x, scales.x);
            if constexpr (phase == Phase::mean) {
                if constexpr (!Prepared) y = scaled_difference(y, anchor_y, scales.y);
                local = combine<phase>(local, Partial<T>{x, y, T(0)});
            } else {
                const T dy = scaled_difference(y, anchor_y, Prepared ? prepared.scale : scales.y)
                             - (Prepared ? prepared.mean : means.y);
                const T dx = x - means.x;
                local = combine<phase>(local, Partial<T>{dx * dx, Prepared ? T(0) : dy * dy, dx * dy});
            }
        }
    }
    local = block_reduce<phase>(local);
    if (threadIdx.x == 0) scratch[blockIdx.x] = local;
}

template <typename T>
__device__ T pearson(Partial<T> moments) {
    if (!isfinite(moments.x) || !isfinite(moments.y) || !isfinite(moments.xy) ||
        moments.x < 0 || moments.y < 0) {
        return static_cast<T>(NAN);
    }
    if (moments.x == 0 || moments.y == 0) return T(0);
    const T denominator = sqrt(moments.x * moments.y);
    if (!isfinite(denominator) || denominator <= 0) return static_cast<T>(NAN);
    const T value = moments.xy / denominator;
    if (!isfinite(value)) return static_cast<T>(NAN);
    return value < T(-1) ? T(-1) : (value > T(1) ? T(1) : value);
}

template <Phase phase, bool Prepared, bool CaptureTarget, typename T>
__global__ void reduce_partials(Partial<T>* scratch, unsigned blocks, unsigned rows,
                                ShiftedTargetStats<T> prepared) {
    Partial<T> local{};
    for (unsigned block = threadIdx.x; block < blocks; block += blockDim.x) {
        local = combine<phase>(local, scratch[block]);
    }
    local = block_reduce<phase>(local);
    if (threadIdx.x == 0) {
        if constexpr (phase == Phase::scale) {
            scratch[blocks] = local;
        } else if constexpr (phase == Phase::mean) {
            const T count = static_cast<T>(rows);
            scratch[blocks + 1] = {local.x / count, local.y / count, T(0)};
        } else {
            if constexpr (Prepared) local.y = prepared.variance;
            const T score = pearson(local);
            if constexpr (CaptureTarget) {
                // Means are no longer consumed after this final reduction.
                const T target_mean = scratch[blocks + 1].y;
                scratch[blocks + 1] = {scratch[blocks].y, target_mean, local.y};
                scratch[blocks + 2] = {score, T(0), T(0)};
            } else {
                scratch[blocks + 2].x = score;
            }
        }
    }
}

template <typename T>
struct Scratch {
    GPU(Stream_t) stream;
    Partial<T>* values = nullptr;

    ~Scratch() {
        if (values != nullptr) {
            static_cast<void>(GPU(StreamSynchronize)(stream));
            static_cast<void>(GPU(Free)(values));
        }
    }
};

template <Phase phase, bool Prepared = false, bool CaptureTarget = false, typename Storage, typename T>
GPU(Error_t) launch_phase(const Storage* signal, const Storage* target, unsigned rows,
    Partial<T>* scratch, unsigned blocks, GPU(Stream_t) stream, ShiftedTargetStats<T> prepared = {}) {
    reduce_rows<phase, Prepared><<<blocks, kThreads, 0, stream>>>(signal, target, rows, scratch, prepared);
    auto status = GPU(GetLastError)();
    if (status != GPU(Success)) return status;
    reduce_partials<phase, Prepared, CaptureTarget><<<1, kThreads, 0, stream>>>(scratch, blocks, rows, prepared);
    return GPU(GetLastError)();
}

template <typename Storage, typename T, bool Prepared = false, bool CaptureTarget = false>
GPU(Error_t) launch_pearson(const void* signal, const void* target, unsigned rows,
    Partial<T>* scratch, unsigned blocks, GPU(Stream_t) stream, ShiftedTargetStats<T> prepared = {}) {
    const auto* x = static_cast<const Storage*>(signal);
    const auto* y = static_cast<const Storage*>(target);
    auto status = launch_phase<Phase::scale, Prepared>(x, y, rows, scratch, blocks, stream, prepared);
    if (status != GPU(Success)) return status;
    status = launch_phase<Phase::mean, Prepared>(x, y, rows, scratch, blocks, stream, prepared);
    if (status != GPU(Success)) return status;
    return launch_phase<Phase::covariance, Prepared, CaptureTarget>(x, y, rows, scratch, blocks, stream, prepared);
}

template <typename Storage, typename T>
GPU(Error_t) compute(const void* signal, const void* target, unsigned rows, void* result,
    GPU(Stream_t) stream) {
    unsigned blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    Scratch<T> scratch{stream};
    auto status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.values),
        (blocks + 3) * sizeof(Partial<T>));
    if (status != GPU(Success)) return status;
    status = launch_pearson<Storage>(signal, target, rows, scratch.values, blocks, stream);
    if (status != GPU(Success)) return status;
    status = GPU(MemcpyAsync)(result, &scratch.values[blocks + 2].x, sizeof(T),
        GPU(MemcpyDeviceToHost), stream);
    if (status != GPU(Success)) return status;
    return GPU(StreamSynchronize)(stream);
}

#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
template <bool Prepared, typename Storage, typename T>
GPU(Error_t) compute_cache_lane(const void* signal, const void* target, unsigned rows, void* result,
    GPU(Stream_t) stream, ShiftedTargetStats<T> prepared, CudaRecipeTargetCache& cache, uint64_t generation) {
    unsigned blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    Partial<T> readback[2]{};
    // Stack readback must remain live through any failed queued transfer.
    Scratch<T> scratch{stream};
    auto status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.values),
        (blocks + 3) * sizeof(Partial<T>));
    if (status != GPU(Success)) return status;
    status = launch_pearson<Storage, T, Prepared, !Prepared>(
        signal, target, rows, scratch.values, blocks, stream, prepared);
    if (status != GPU(Success)) return status;
    status = GPU(MemcpyAsync)(readback, scratch.values + blocks + (Prepared ? 2 : 1),
        Prepared ? sizeof(T) : sizeof(readback), GPU(MemcpyDeviceToHost), stream);
    if (status != GPU(Success)) return status;
    status = GPU(StreamSynchronize)(stream);
    if (status != GPU(Success)) return status;

    if constexpr (!Prepared) {
        const auto& stats = readback[0];
        if (std::isfinite(stats.x) && stats.x >= T(0) && std::isfinite(stats.y) &&
            std::isfinite(stats.xy) && stats.xy >= T(0)) {
            cache.stats = ShiftedTargetStats<T>{stats.x, stats.y, stats.xy};
            cache.generation = generation;
        }
    }
    std::memcpy(result, &readback[Prepared ? 0 : 1].x, sizeof(T));
    return GPU(Success);
}

template <typename Storage, typename T>
GPU(Error_t) compute_with_cache(const void* signal, const void* target, unsigned rows, void* result,
    GPU(Stream_t) stream, CudaRecipeTargetCache& cache, uint64_t generation) {
    if (generation == 0) return compute<Storage, T>(signal, target, rows, result, stream);
    if (cache.generation == generation) {
        if (const auto* stats = std::get_if<ShiftedTargetStats<T>>(&cache.stats)) {
            return compute_cache_lane<true, Storage, T>(signal, target, rows, result, stream,
                                                        *stats, cache, generation);
        }
    }
    return compute_cache_lane<false, Storage, T>(signal, target, rows, result, stream,
                                                 {}, cache, generation);
}
#endif
}  // namespace parallel_pearson
}  // namespace recipe_experiment
