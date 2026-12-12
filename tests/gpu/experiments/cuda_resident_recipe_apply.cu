// The local CUDA and HIP payloads share the entire typed apply path.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
#define APPLY_RECIPE apply_hip_resident
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#define APPLY_RECIPE apply_cuda_resident
#endif

#include "device_resident_recipe_private.hpp"
#include "device_recipe_pointwise.cuh"
#ifdef GAFIME_CUDA_LOCAL_RECIPE_DEVICE_EXPORT
#include "cuda_resident_recipe_device_export.h"
#include <utility>
#endif
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON
#include "cuda_resident_recipe_pearson_private.cuh"
#endif
#if defined(GAFIME_CUDA_LOCAL_RECIPE_PEARSON_PARALLEL) || defined(GAFIME_ROCM_LOCAL_RECIPE_PEARSON_PARALLEL)
#include "device_recipe_parallel_pearson.cuh"
#endif
#ifdef GAFIME_ROCM_LOCAL_RECIPE_PEARSON
#include "rocm_resident_recipe_pearson_private.hpp"
#endif

#include <new>

namespace recipe_experiment {
namespace {

static_assert(kMaxTerms == GAFIME_LOCAL_RECIPE_MAX_TERMS);
static_assert(kNoRow == GAFIME_LOCAL_RECIPE_NO_ROW);

GafimeLocalRecipeResultV1 gpu_error(GPU(Error_t) error) {
    const auto status = error == GPU(ErrorMemoryAllocation)
        ? GAFIME_STATUS_OUT_OF_MEMORY : GAFIME_STATUS_DEVICE_ERROR;
    return {status, kNoRow};
}

Declaration decode(const GafimeLocalRecipeRequestV1& wire) {
    if (wire.term_count == 0 || wire.term_count > kMaxTerms ||
        wire.reserved != 0 || wire.output_transform > uint32_t(Transform::softplus)) {
        throw std::invalid_argument("invalid recipe request");
    }
    Declaration recipe{};
    recipe.output = {Transform(wire.output_transform), wire.output_parameter};
    recipe.terms.reserve(wire.term_count);
    recipe.fold.reserve(wire.term_count - 1);
    for (uint32_t i = 0; i < wire.term_count; ++i) {
        const auto& term = wire.terms[i];
        if (term.transform > uint32_t(Transform::softplus) || term.reserved != 0 ||
            (term.flags & ~GAFIME_LOCAL_RECIPE_CENTERED) != 0) {
            throw std::invalid_argument("unknown recipe transform or flags");
        }
        const bool centered = (term.flags & GAFIME_LOCAL_RECIPE_CENTERED) != 0;
        if (!centered && term.fitted_mean != 0.0) {
            throw std::invalid_argument("unexpected fitted mean");
        }
        recipe.terms.push_back({
            term.column,
            {Transform(term.transform), term.parameter},
            centered ? std::optional<double>{term.fitted_mean} : std::nullopt
        });
    }
    for (uint32_t i = 0; i + 1 < wire.term_count; ++i) {
        if (wire.combiners[i] > uint32_t(Combiner::minimum)) {
            throw std::invalid_argument("unknown recipe combiner");
        }
        recipe.fold.push_back(Combiner(wire.combiners[i]));
    }
    return recipe;
}

template <typename T>
struct Scratch {
    T* signal = nullptr;
    Descriptor<T>* descriptor = nullptr;
    uint32_t* invalid_row = nullptr;
    GPU(Stream_t) stream = nullptr;

    ~Scratch() {
        if (stream != nullptr) {
            static_cast<void>(GPU(StreamSynchronize)(stream));
            static_cast<void>(GPU(StreamDestroy)(stream));
        }
        if (invalid_row != nullptr) static_cast<void>(GPU(Free)(invalid_row));
        if (descriptor != nullptr) static_cast<void>(GPU(Free)(descriptor));
        if (signal != nullptr) static_cast<void>(GPU(Free)(signal));
    }
};

template <bool Apply, typename T>
void launch_materialize(const T* features, uint32_t rows, const Descriptor<T>& descriptor,
                        const Scratch<T>& scratch) {
    const auto blocks = (rows + kBlock - 1) / kBlock;
#ifdef GAFIME_LOCAL_RECIPE_UNARY
    // Match the *validated* host declaration. FP32 and mixed share float
    // storage. Pearson and device export retain the generic kernel.
    if constexpr (Apply && std::is_same_v<T, float>) {
        if (descriptor.terms == 1 && descriptor.output.kind == Transform::identity) {
            const auto op = descriptor.input[0].operation.kind;
            if (op == Transform::square) {
                materialize<T, UnaryKernel::square><<<blocks, kBlock, 0, scratch.stream>>>(
                    features, rows, scratch.descriptor, scratch.signal, scratch.invalid_row);
                return;
            }
            if (op == Transform::softplus) {
                materialize<T, UnaryKernel::softplus><<<blocks, kBlock, 0, scratch.stream>>>(
                    features, rows, scratch.descriptor, scratch.signal, scratch.invalid_row);
                return;
            }
        }
    }
#endif
    materialize<<<blocks, kBlock, 0, scratch.stream>>>(
        features, rows, scratch.descriptor, scratch.signal, scratch.invalid_row);
}

template <bool Apply = false, typename T, typename Consumer>
GafimeLocalRecipeResultV1 consume_recipe_typed(
    const T* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, const Consumer& consume
) {
    validate_shape(rows, cols, 1);
    const Descriptor<T> descriptor = lower<T>(decode(wire), cols);
    uint32_t first_invalid = kNoRow;
    Scratch<T> scratch;
    const size_t bytes = size_t(rows) * sizeof(T);
    auto status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.signal), bytes);
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.descriptor), sizeof(descriptor));
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.invalid_row), sizeof(first_invalid));
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(StreamCreateWithFlags)(&scratch.stream, GPU(StreamNonBlocking));
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(MemcpyAsync)(scratch.descriptor, &descriptor, sizeof(descriptor),
                             GPU(MemcpyHostToDevice), scratch.stream);
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(MemsetAsync)(scratch.invalid_row, 0xff, sizeof(first_invalid), scratch.stream);
    if (status != GPU(Success)) return gpu_error(status);
    launch_materialize<Apply>(features, rows, descriptor, scratch);
    status = GPU(GetLastError)();
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(MemcpyAsync)(&first_invalid, scratch.invalid_row, sizeof(first_invalid),
                             GPU(MemcpyDeviceToHost), scratch.stream);
    if (status != GPU(Success)) return gpu_error(status);
    status = GPU(StreamSynchronize)(scratch.stream);
    if (status != GPU(Success)) return gpu_error(status);
    if (first_invalid != kNoRow) return {GAFIME_STATUS_OK, first_invalid};

    return consume(scratch.signal, bytes, scratch.stream);
}

template <bool Apply = false, typename Consumer>
GafimeLocalRecipeResultV1 consume_recipe(
    const void* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, const Consumer& consume
) noexcept try {
    if (wire.profile == GAFIME_PRECISION_FP64) {
        return consume_recipe_typed(static_cast<const double*>(features), rows, cols, wire, consume);
    }
    if (wire.profile == GAFIME_PRECISION_FP32 || wire.profile == GAFIME_PRECISION_MIXED) {
        return consume_recipe_typed<Apply>(static_cast<const float*>(features), rows, cols, wire, consume);
    }
    return {GAFIME_STATUS_UNSUPPORTED_BACKEND, kNoRow};
} catch (const std::invalid_argument&) {
    return {GAFIME_STATUS_INVALID_ARGUMENT, kNoRow};
} catch (const std::bad_alloc&) {
    return {GAFIME_STATUS_OUT_OF_MEMORY, kNoRow};
} catch (...) {
    return {GAFIME_STATUS_DEVICE_ERROR, kNoRow};
}

}  // namespace

GafimeLocalRecipeResultV1 APPLY_RECIPE(
    const void* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_output
) noexcept {
    return consume_recipe<true>(features, rows, cols, wire,
        [host_output](const void* signal, size_t bytes, GPU(Stream_t) stream) {
            auto status = GPU(MemcpyAsync)(host_output, signal, bytes, GPU(MemcpyDeviceToHost), stream);
            if (status != GPU(Success)) return gpu_error(status);
            status = GPU(StreamSynchronize)(stream);
            if (status != GPU(Success)) return gpu_error(status);
            return GafimeLocalRecipeResultV1{GAFIME_STATUS_OK, kNoRow};
        });
}

#ifdef GAFIME_CUDA_LOCAL_RECIPE_DEVICE_EXPORT
GafimeLocalRecipeResultV1 export_cuda_recipe_signal(
    const void* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, float*& device_output
) noexcept try {
    if (wire.profile != GAFIME_PRECISION_FP32) {
        return {GAFIME_STATUS_UNSUPPORTED_BACKEND, kNoRow};
    }
    return consume_recipe_typed(static_cast<const float*>(features), rows, cols, wire,
        [&device_output](float*& signal, size_t, cudaStream_t) noexcept {
            device_output = std::exchange(signal, nullptr);
            return GafimeLocalRecipeResultV1{GAFIME_STATUS_OK, kNoRow};
        });
} catch (const std::invalid_argument&) {
    return {GAFIME_STATUS_INVALID_ARGUMENT, kNoRow};
} catch (const std::bad_alloc&) {
    return {GAFIME_STATUS_OUT_OF_MEMORY, kNoRow};
} catch (...) {
    return {GAFIME_STATUS_DEVICE_ERROR, kNoRow};
}
#endif

#if defined(GAFIME_CUDA_LOCAL_RECIPE_PEARSON) || defined(GAFIME_ROCM_LOCAL_RECIPE_PEARSON)
namespace {

struct PearsonScratch {
    GPU(Stream_t) stream;
    uint32_t* ids = nullptr;
    void* result = nullptr;

    ~PearsonScratch() {
        static_cast<void>(GPU(StreamSynchronize)(stream));
        if (result != nullptr) static_cast<void>(GPU(Free)(result));
        if (ids != nullptr) static_cast<void>(GPU(Free)(ids));
    }
};

template <typename Launch>
GafimeLocalRecipeResultV1 score_resident_pearson(
    const void* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_result,
    size_t result_bytes, const Launch& launch
) noexcept {
    return consume_recipe(features, rows, cols, wire,
        [&](const void* signal, size_t, GPU(Stream_t) stream) {
            const uint32_t ids[] = {0, GAFIME_METRIC_PEARSON};
            PearsonScratch scratch{stream};
            auto status = GPU(Malloc)(reinterpret_cast<void**>(&scratch.ids), sizeof(ids));
            if (status != GPU(Success)) return gpu_error(status);
            status = GPU(Malloc)(&scratch.result, result_bytes);
            if (status != GPU(Success)) return gpu_error(status);
            status = GPU(MemcpyAsync)(scratch.ids, ids, sizeof(ids), GPU(MemcpyHostToDevice), stream);
            if (status != GPU(Success)) return gpu_error(status);
            status = launch(signal, scratch.ids, scratch.result, stream);
            if (status != GPU(Success)) return gpu_error(status);
            status = GPU(MemcpyAsync)(
                host_result, scratch.result, result_bytes, GPU(MemcpyDeviceToHost), stream);
            if (status != GPU(Success)) return gpu_error(status);
            status = GPU(StreamSynchronize)(stream);
            if (status != GPU(Success)) return gpu_error(status);
            return GafimeLocalRecipeResultV1{GAFIME_STATUS_OK, kNoRow};
        });
}

}  // namespace
#endif

#if defined(GAFIME_CUDA_LOCAL_RECIPE_PEARSON_PARALLEL) || defined(GAFIME_ROCM_LOCAL_RECIPE_PEARSON_PARALLEL)
namespace {
GafimeLocalRecipeResultV1 score_parallel_resident_pearson(
    const void* features, const void* target, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_result
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
    , CudaRecipeTargetCache& cache, uint64_t target_generation
#endif
) noexcept {
    return consume_recipe(features, rows, cols, wire,
        [&](const void* signal, size_t, GPU(Stream_t) stream) {
            const auto compute = [&]<typename Storage, typename Result>() {
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
                return parallel_pearson::compute_with_cache<Storage, Result>(
                    signal, target, rows, host_result, stream, cache, target_generation);
#else
                return parallel_pearson::compute<Storage, Result>(
                    signal, target, rows, host_result, stream);
#endif
            };
            GPU(Error_t) status;
            if (wire.profile == GAFIME_PRECISION_FP32) {
                status = compute.template operator()<float, float>();
            } else if (wire.profile == GAFIME_PRECISION_MIXED) {
                status = compute.template operator()<float, double>();
            } else {
                status = compute.template operator()<double, double>();
            }
            if (status != GPU(Success)) return gpu_error(status);
            return GafimeLocalRecipeResultV1{GAFIME_STATUS_OK, kNoRow};
        });
}
}  // namespace
#endif

#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON
GafimeLocalRecipeResultV1 score_cuda_resident_pearson(
    const void* features, const void* target, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_result,
    const gafime_cuda_v1::CudaPrecisionKernelSet& kernels,
    const gafime_cuda_v1::CudaKernelLaunchPolicy& launch_policy
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
    , CudaRecipeTargetCache& cache, uint64_t target_generation
#endif
) noexcept {
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_PARALLEL
    (void)kernels;
    (void)launch_policy;
    return score_parallel_resident_pearson(features, target, rows, cols, wire, host_result
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
        , cache, target_generation
#endif
    );
#else
    return score_resident_pearson(features, rows, cols, wire, host_result, kernels.result_bytes,
        [&](const void* signal, const uint32_t* ids, void* result, cudaStream_t stream) {
            // The materialized signal has no host exponent bound.
            return kernels.continuous(signal, target, nullptr, ids, rows,
                1, 0, 1, 1, ids + 1, 1, result, launch_policy, stream);
        });
#endif
}
#endif

#ifdef GAFIME_ROCM_LOCAL_RECIPE_PEARSON
GafimeLocalRecipeResultV1 score_hip_resident_pearson(
    const void* features, const void* target, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_result,
    size_t result_bytes, HipPearsonLaunch launch
) noexcept {
#ifdef GAFIME_ROCM_LOCAL_RECIPE_PEARSON_PARALLEL
    (void)result_bytes;
    (void)launch;
    return score_parallel_resident_pearson(features, target, rows, cols, wire, host_result);
#else
    return score_resident_pearson(features, rows, cols, wire, host_result, result_bytes,
        [&](const void* signal, const uint32_t* ids, void* result, hipStream_t stream) {
            return launch(signal, target, rows, ids, result, stream);
        });
#endif
}
#endif

}  // namespace recipe_experiment
