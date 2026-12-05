#include <cuda_runtime.h>

#include "cuda_resident_recipe_apply.h"
#include "device_recipe_pointwise.cuh"

#include <new>

namespace recipe_experiment {
namespace {

static_assert(kMaxTerms == GAFIME_LOCAL_RECIPE_MAX_TERMS);
static_assert(kNoRow == GAFIME_LOCAL_RECIPE_NO_ROW);

GafimeLocalRecipeResultV1 gpu_error(cudaError_t error) {
    const auto status = error == cudaErrorMemoryAllocation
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
    cudaStream_t stream = nullptr;

    ~Scratch() {
        if (stream != nullptr) {
            static_cast<void>(cudaStreamSynchronize(stream));
            static_cast<void>(cudaStreamDestroy(stream));
        }
        if (invalid_row != nullptr) static_cast<void>(cudaFree(invalid_row));
        if (descriptor != nullptr) static_cast<void>(cudaFree(descriptor));
        if (signal != nullptr) static_cast<void>(cudaFree(signal));
    }
};

template <typename T>
GafimeLocalRecipeResultV1 apply_typed(
    const T* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_output
) {
    validate_shape(rows, cols, 1);
    const Descriptor<T> descriptor = lower<T>(decode(wire), cols);
    uint32_t first_invalid = kNoRow;
    Scratch<T> scratch;
    const size_t bytes = size_t(rows) * sizeof(T);
    auto status = cudaMalloc(reinterpret_cast<void**>(&scratch.signal), bytes);
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaMalloc(reinterpret_cast<void**>(&scratch.descriptor), sizeof(descriptor));
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaMalloc(reinterpret_cast<void**>(&scratch.invalid_row), sizeof(first_invalid));
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaMemcpyAsync(scratch.descriptor, &descriptor, sizeof(descriptor),
                             cudaMemcpyHostToDevice, scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaMemsetAsync(scratch.invalid_row, 0xff, sizeof(first_invalid), scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    materialize<<<(rows + kBlock - 1) / kBlock, kBlock, 0, scratch.stream>>>(
        features, rows, scratch.descriptor, scratch.signal, scratch.invalid_row);
    status = cudaGetLastError();
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaMemcpyAsync(&first_invalid, scratch.invalid_row, sizeof(first_invalid),
                             cudaMemcpyDeviceToHost, scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaStreamSynchronize(scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    if (first_invalid != kNoRow) return {GAFIME_STATUS_OK, first_invalid};

    status = cudaMemcpyAsync(host_output, scratch.signal, bytes, cudaMemcpyDeviceToHost, scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    status = cudaStreamSynchronize(scratch.stream);
    if (status != cudaSuccess) return gpu_error(status);
    return {GAFIME_STATUS_OK, kNoRow};
}

}  // namespace

GafimeLocalRecipeResultV1 apply_cuda_resident(
    const void* features, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& wire, void* host_output
) noexcept try {
    if (wire.profile == GAFIME_PRECISION_FP64) {
        return apply_typed(static_cast<const double*>(features), rows, cols, wire, host_output);
    }
    if (wire.profile == GAFIME_PRECISION_FP32 || wire.profile == GAFIME_PRECISION_MIXED) {
        return apply_typed(static_cast<const float*>(features), rows, cols, wire, host_output);
    }
    return {GAFIME_STATUS_UNSUPPORTED_BACKEND, kNoRow};
} catch (const std::invalid_argument&) {
    return {GAFIME_STATUS_INVALID_ARGUMENT, kNoRow};
} catch (const std::bad_alloc&) {
    return {GAFIME_STATUS_OUT_OF_MEMORY, kNoRow};
} catch (...) {
    return {GAFIME_STATUS_DEVICE_ERROR, kNoRow};
}

}  // namespace recipe_experiment
