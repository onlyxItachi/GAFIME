#include "cuda_resident_recipe_device_export.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

constexpr uint32_t rows = 517;
constexpr uint32_t cols = 2;
constexpr uint32_t no_row = GAFIME_LOCAL_RECIPE_NO_ROW;
constexpr uint32_t host_contiguous = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
Function symbol(void* library, const char* name) {
    auto* address = dlsym(library, name);
    require(address != nullptr, name);
    return reinterpret_cast<Function>(address);
}

void check(
    GafimeLocalRecipeResultV1 result, int status = GAFIME_STATUS_OK, uint32_t invalid = no_row
) {
    require(result.status == status && result.invalid_row == invalid, "device export status");
}

void run(void* library, const GafimeLocalCudaRecipeExportApiV1& api) {
    const auto alloc = symbol<decltype(&gafime_gpu_matrix_alloc_v2)>(
        library, "gafime_gpu_matrix_alloc_v2");
    const auto upload = symbol<decltype(&gafime_gpu_matrix_upload_v2)>(
        library, "gafime_gpu_matrix_upload_v2");
    const auto free = symbol<decltype(&gafime_gpu_matrix_free_v2)>(
        library, "gafime_gpu_matrix_free_v2");
    const auto get_routes = symbol<decltype(&gafime_gpu_numeric_routes_v2)>(
        library, "gafime_gpu_numeric_routes_v2");

    std::array<GafimeNumericRoute, 3> routes{};
    uint32_t count = 0;
    require(get_routes(0, GAFIME_PRECISION_ABI_VERSION, sizeof(GafimeNumericRoute),
                routes.data(), routes.size(), &count) == GAFIME_STATUS_OK,
            "numeric route enumeration");
    require(count == routes.size() && routes[0].profile == GAFIME_PRECISION_FP32,
            "numeric route FP32");
    std::array<float, rows * cols> features{};
    std::array<float, rows> target{}, host{};
    for (uint32_t row = 0; row < rows; ++row) {
        features[cols * row] = row == 17 || row == 362 ? -1.0f : static_cast<float>(row % 7 + 1);
        features[cols * row + 1] = static_cast<float>(row % 5 + 1) / 2.0f;
    }
    const GafimeNumericMatrixDesc spec{
        GAFIME_PRECISION_ABI_VERSION, sizeof(spec), routes[0],
        GAFIME_MATRIX_ROW_MAJOR, 0, rows, cols, cols, sizeof(features), {},
    };
    const GafimeConstBufferView x{
        GAFIME_PRECISION_ABI_VERSION, sizeof(x), GAFIME_DTYPE_F32, host_contiguous,
        features.data(), features.size(), sizeof(features), sizeof(float), {},
    };
    const GafimeConstBufferView y{
        GAFIME_PRECISION_ABI_VERSION, sizeof(y), GAFIME_DTYPE_F32, host_contiguous,
        target.data(), target.size(), sizeof(target), sizeof(float), {},
    };
    GafimeGpuMatrix raw = nullptr;
    require(alloc(0, &spec, &raw) == GAFIME_STATUS_OK && raw != nullptr, "matrix allocation");
    std::unique_ptr<void, decltype(free)> matrix(raw, free);

    GafimeLocalRecipeRequestV1 recipe{};
    recipe.version = GAFIME_LOCAL_RECIPE_APPLY_V1;
    recipe.struct_size = sizeof(recipe);
    recipe.profile = GAFIME_PRECISION_FP32;
    recipe.term_count = 2;
    recipe.terms[0] = {0, 0, GAFIME_LOCAL_RECIPE_CENTERED, 0, 0.0, 1.5};
    recipe.terms[1] = {1, 0, 0, 0, 0.0, 0.0};
    GafimeLocalCudaRecipeDeviceViewV1 view{};
    check(api.materialize(raw, &recipe, &view), GAFIME_STATUS_INVALID_ARGUMENT);
    require(upload(raw, &routes[0], &x, &y, rows, cols) == GAFIME_STATUS_OK, "matrix upload");

    auto invalid = recipe;
    invalid.terms[0] = {0, 1, 0, 0, 0.0, 0.0};
    check(api.materialize(raw, &invalid, &view), GAFIME_STATUS_OK, 17);
    auto wrong_width = recipe;
    wrong_width.profile = GAFIME_PRECISION_MIXED;
    check(api.materialize(raw, &wrong_width, &view), GAFIME_STATUS_INVALID_ARGUMENT);
    check(api.materialize(raw, &recipe, nullptr), GAFIME_STATUS_INVALID_ARGUMENT);
    require(view.owner == nullptr && view.data == nullptr && view.length == 0,
            "rejected call published an allocation");

    check(api.materialize(raw, &recipe, &view));
    std::unique_ptr<void, GafimeLocalCudaRecipeReleaseFnV1> owner(view.owner, api.release);
    require(owner && view.data != nullptr && view.length == rows &&
            view.device_id == 0 && view.reserved == 0, "device view metadata");
    cudaPointerAttributes attributes{};
    require(cudaPointerGetAttributes(&attributes, view.data) == cudaSuccess &&
            attributes.type == cudaMemoryTypeDevice && attributes.device == 0,
            "signal must be a native CUDA allocation");

    require(free(matrix.release()) == GAFIME_STATUS_OK, "matrix release");
    require(cudaMemcpy(host.data(), view.data, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess,
            "reading independent allocation after matrix release");
    for (uint32_t row = 0; row < rows; ++row) {
        require(host[row] == (features[cols * row] - 1.5f) * features[cols * row + 1],
                "device signal differs from independent formula");
    }
    int32_t released = GAFIME_STATUS_DEVICE_ERROR;
    std::thread consumer([&] { released = api.release(owner.release()); });
    consumer.join();
    require(released == GAFIME_STATUS_OK, "device owner release from consumer thread");
}
}  // namespace

int main(int argc, char** argv) try {
    const bool expect_absent = argc == 3 && std::string_view(argv[2]) == "--expect-absent";
    require(argc == 2 || expect_absent, "usage: fixture <payload> [--expect-absent]");
    const auto unload = [](void* loaded) noexcept { static_cast<void>(dlclose(loaded)); };
    std::unique_ptr<void, decltype(unload)> library(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), unload);
    require(library != nullptr, "load CUDA payload");
    const auto query = reinterpret_cast<GafimeLocalCudaRecipeExportQueryFnV1>(
        dlsym(library.get(), "gafime_gpu_query_recipe_device_export_v1"));
    require((query == nullptr) == expect_absent, "wrong optional export presence");
    if (expect_absent) return 0;

    const auto* api = query(GAFIME_LOCAL_CUDA_RECIPE_DEVICE_EXPORT_V1,
                            sizeof(GafimeLocalCudaRecipeExportApiV1));
    require(api && api->materialize && api->release && api->view_size == sizeof(GafimeLocalCudaRecipeDeviceViewV1) &&
            api->profile_mask == GAFIME_PRECISION_PROFILE_MASK_FP32, "device export table");
    require(query(api->version + 1, api->struct_size) == nullptr &&
            query(api->version, api->struct_size - 1) == nullptr, "exact table negotiation");
    run(library.get(), *api);
    std::puts("CUDA resident recipe device export passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "CUDA device recipe fixture: %s\n", error.what());
    return 1;
}
