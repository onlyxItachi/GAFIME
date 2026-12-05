#include "cuda_resident_recipe_apply.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t kRows = 517;
constexpr uint32_t kColumns = 2;
constexpr uint32_t kHost = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

class Library {
  public:
    explicit Library(const char* path) : handle_(dlopen(path, RTLD_LOCAL | RTLD_NOW)) {
        if (handle_ == nullptr) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle_); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    template <typename Fn>
    Fn symbol(const char* name) const {
        return reinterpret_cast<Fn>(dlsym(handle_, name));
    }

  private:
    void* handle_;
};

using Allocate = decltype(&gafime_gpu_matrix_alloc_v2);
using Upload = decltype(&gafime_gpu_matrix_upload_v2);
using Free = decltype(&gafime_gpu_matrix_free_v2);
using NumericRoutes = decltype(&gafime_gpu_numeric_routes_v2);

struct Matrix {
    GafimeGpuMatrix handle;
    Free release;
    ~Matrix() { static_cast<void>(release(handle)); }
};

void check_result(GafimeLocalRecipeResultV1 actual, int status, uint32_t row) {
    if (actual.status != status || actual.invalid_row != row) {
        throw std::runtime_error("unexpected recipe status " + std::to_string(actual.status) +
                                 ", row " + std::to_string(actual.invalid_row));
    }
}

template <typename T>
void test_profile(const Library& library, const GafimeLocalRecipeApiV1* api,
                  const GafimeNumericRoute& route) {
    const auto allocate = library.symbol<Allocate>("gafime_gpu_matrix_alloc_v2");
    const auto upload = library.symbol<Upload>("gafime_gpu_matrix_upload_v2");
    const auto release = library.symbol<Free>("gafime_gpu_matrix_free_v2");
    require(allocate && upload && release, "ordinary resident matrix ABI is missing");

    std::vector<T> features(kRows * kColumns);
    std::vector<T> target(kRows, T(1));
    std::vector<T> output(kRows, T(-123456));
    for (uint32_t row = 0; row < kRows; ++row) {
        features[2 * row] = row == 3 ? -T(0) : row == 257 ? T(-1) : T(row % 9 + 1);
        features[2 * row + 1] = T(row % 5 + 1) * T(0.5);
    }
    GafimeNumericMatrixDesc spec{
        GAFIME_PRECISION_ABI_VERSION, sizeof(spec), route, GAFIME_MATRIX_ROW_MAJOR, 0,
        kRows, kColumns, kColumns, features.size() * sizeof(T), {}
    };
    GafimeGpuMatrix handle = nullptr;
    require(allocate(0, &spec, &handle) == GAFIME_STATUS_OK && handle != nullptr,
            "ordinary ABI matrix allocation failed");
    Matrix matrix{handle, release};
    GafimeConstBufferView input_view{
        GAFIME_PRECISION_ABI_VERSION, sizeof(input_view), route.storage_dtype, kHost,
        features.data(), features.size(), features.size() * sizeof(T), sizeof(T), {}
    };
    GafimeConstBufferView target_view{
        GAFIME_PRECISION_ABI_VERSION, sizeof(target_view), route.storage_dtype, kHost,
        target.data(), target.size(), target.size() * sizeof(T), sizeof(T), {}
    };
    GafimeMutableBufferView result_view{
        GAFIME_PRECISION_ABI_VERSION, sizeof(result_view), route.pointwise_dtype, kHost,
        output.data(), output.size(), output.size() * sizeof(T), sizeof(T), {}
    };
    constexpr auto no_row = GAFIME_LOCAL_RECIPE_NO_ROW;

    GafimeLocalRecipeRequestV1 recipe{};
    recipe.version = GAFIME_LOCAL_RECIPE_APPLY_V1;
    recipe.struct_size = sizeof(recipe);
    recipe.profile = route.profile;
    recipe.term_count = 2;
    recipe.terms[0] = {0, 0, GAFIME_LOCAL_RECIPE_CENTERED, 0, 0.0, 0.5};
    recipe.terms[1] = {1, 0, 0, 0, 0.0, 0.0};
    recipe.combiners[0] = 0;  // Multiply.

    if (api != nullptr) {
        check_result(api->apply(matrix.handle, &recipe, &result_view),
                     GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    }
    require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                == GAFIME_STATUS_OK,
            "ordinary ABI matrix upload failed");
    if (api == nullptr) return;

    const auto check_valid = [&] {
        check_result(api->apply(matrix.handle, &recipe, &result_view), GAFIME_STATUS_OK, no_row);
        for (uint32_t row = 0; row < kRows; ++row) {
            const T expected = (features[row * 2] - T(0.5)) * features[row * 2 + 1];
            require(output[row] == expected, "materialized result differs from the independent pointwise calculation");
        }
    };
    check_valid();
    std::fill(output.begin(), output.end(), T(-123456));

    auto invalid = recipe;
    invalid.terms[0].transform = 1;  // Log.
    invalid.terms[0].flags = 0;
    invalid.terms[0].fitted_mean = 0.0;
    check_result(api->apply(matrix.handle, &invalid, &result_view), GAFIME_STATUS_OK, 3);

    auto wrong = recipe;
    wrong.terms[1].column = kColumns;
    check_result(api->apply(matrix.handle, &wrong, &result_view), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    wrong = recipe;
    wrong.terms[0].transform = 256;
    check_result(api->apply(matrix.handle, &wrong, &result_view), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    wrong = recipe;
    wrong.profile = GAFIME_PRECISION_FP64 + 1;
    check_result(api->apply(matrix.handle, &wrong, &result_view), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    alignas(GafimeLocalRecipeRequestV1) const uint32_t short_header[2]{1, 8};
    check_result(api->apply(matrix.handle,
                           reinterpret_cast<const GafimeLocalRecipeRequestV1*>(short_header),
                           &result_view), GAFIME_STATUS_ABI_MISMATCH, no_row);
    auto short_view = result_view;
    --short_view.element_capacity;
    check_result(api->apply(matrix.handle, &recipe, &short_view), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    require(std::all_of(output.begin(), output.end(), [](T value) { return value == T(-123456); }),
            "a rejected recipe changed the caller's output");
    check_valid();

    features[0] = T(13);
    require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                == GAFIME_STATUS_OK,
            "resident reupload failed");
    check_valid();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool absent = argc == 3 && std::string_view(argv[2]) == "--expect-absent";
        require(argc == 2 || absent, "provide a GPU payload path and optional --expect-absent");
        const Library library(argv[1]);
        const auto query = library.symbol<GafimeLocalRecipeQueryFnV1>(
            "gafime_gpu_query_recipe_apply_v1");
        require((query == nullptr) == absent, "unexpected optional local recipe symbol availability");
        const GafimeLocalRecipeApiV1* api = nullptr;
        if (query != nullptr) {
            api = query(GAFIME_LOCAL_RECIPE_APPLY_V1, sizeof(GafimeLocalRecipeApiV1));
            constexpr uint32_t profiles = GAFIME_PRECISION_PROFILE_MASK_FP32 |
                GAFIME_PRECISION_PROFILE_MASK_MIXED | GAFIME_PRECISION_PROFILE_MASK_FP64;
            require(api != nullptr && api->profile_mask == profiles && api->apply != nullptr,
                    "unexpected optional local recipe route table");
            require(query(2, sizeof(*api)) == nullptr && query(api->version, sizeof(*api) - 1) == nullptr,
                    "unknown recipe version or table size admitted");
        }
        const auto routes = library.symbol<NumericRoutes>("gafime_gpu_numeric_routes_v2");
        std::array<GafimeNumericRoute, 3> profiles{};
        uint32_t count = 0;
        require(routes && routes(0, GAFIME_PRECISION_ABI_VERSION, sizeof(GafimeNumericRoute),
                                 profiles.data(), profiles.size(), &count) == GAFIME_STATUS_OK &&
                    count == profiles.size(),
                "ordinary ABI numeric discovery unavailable");
        for (const auto& route : profiles) {
            if (route.storage_dtype == GAFIME_DTYPE_F64) {
                test_profile<double>(library, api, route);
            } else {
                require(route.storage_dtype == GAFIME_DTYPE_F32, "unexpected storage type");
                test_profile<float>(library, api, route);
            }
        }
        std::puts(absent ? "Local recipe route absent; ordinary resident path passed"
                         : "Local recipe apply fp32, mixed and fp64 passed");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
