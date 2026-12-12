#include "cuda_resident_recipe_apply.h"
#include "cuda_resident_recipe_pearson.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

#ifdef GAFIME_RECIPE_LARGE_PEARSON_FIXTURE
constexpr uint32_t kRows = 8195;
#else
constexpr uint32_t kRows = 517;
#endif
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
using UpdateTarget = decltype(&gafime_gpu_matrix_update_target_v2);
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
long double expected_pearson(const std::vector<T>& features, const std::vector<T>& target) {
    std::array<T, kRows> signal{};
    long double mean_x = 0;
    long double mean_y = 0;
    for (uint32_t row = 0; row < kRows; ++row) {
        signal[row] = (features[2 * row] - T(0.5)) * features[2 * row + 1];
        mean_x += signal[row];
        mean_y += target[row];
    }
    mean_x /= kRows;
    mean_y /= kRows;
    long double xx = 0;
    long double xy = 0;
    long double yy = 0;
    for (uint32_t row = 0; row < kRows; ++row) {
        const long double x = signal[row] - mean_x;
        const long double y = target[row] - mean_y;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    return xy / std::sqrt(xx * yy);
}

template <typename T>
void test_profile(const Library& library, const GafimeLocalRecipeApiV1* api,
                  const GafimeLocalRecipePearsonApiV1* pearson, const GafimeNumericRoute& route) {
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
        if (pearson != nullptr) target[row] = T(static_cast<int>(row % 7) - 3);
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

    // For every storage profile, move the same transform to the output
    // to force generic dispatch without changing the mathematical signal.
    for (const uint32_t op : {6u, 15u}) {  // Square, softplus.
        auto unary = recipe;
        unary.term_count = 1;
        unary.terms[0] = {1, op, GAFIME_LOCAL_RECIPE_CENTERED, 0, 0.0, 1.25};
        check_result(api->apply(matrix.handle, &unary, &result_view), GAFIME_STATUS_OK, no_row);
        const auto signal = output;
        for (uint32_t row = 0; row < kRows; ++row) {
            const long double x = features[2 * row + 1] - 1.25L;
            const long double expected = op == 6 ? x * x :
                std::max(x, 0.L) + std::log1p(std::exp(-std::abs(x)));
            const long double tolerance = op == 6 ? 0.L : 8 * std::numeric_limits<T>::epsilon() * expected;
            require(std::abs(output[row] - expected) <= tolerance, "unary host oracle mismatch");
        }
        auto generic = unary;
        generic.terms[0].transform = 0;
        generic.output_transform = op;
        std::fill(output.begin(), output.end(), T(-123456));
        check_result(api->apply(matrix.handle, &generic, &result_view), GAFIME_STATUS_OK, no_row);
        require(std::memcmp(signal.data(), output.data(), kRows * sizeof(T)) == 0,
                "unary signal differs from equivalent generic output transform");

        // A second term or nonidentity post-transform must retain the full evaluator.
        auto composed = unary;
        composed.output_transform = 7;  // Negate.
        check_result(api->apply(matrix.handle, &composed, &result_view), GAFIME_STATUS_OK, no_row);
        for (uint32_t row = 0; row < kRows; ++row) {
            require(output[row] == -signal[row], "unary dispatch skipped output transform");
        }
        composed = unary;
        composed.term_count = 2;
        composed.terms[1] = {0, 0, 0, 0, 0.0, 0.0};
        check_result(api->apply(matrix.handle, &composed, &result_view), GAFIME_STATUS_OK, no_row);
        for (uint32_t row = 0; row < kRows; ++row) {
            require(output[row] == signal[row] * features[2 * row], "unary dispatch skipped fold");
        }

        std::fill(output.begin(), output.end(), T(-123456));
        auto invalid_parameter = unary;
        invalid_parameter.terms[0].parameter = 0.5;
        check_result(api->apply(matrix.handle, &invalid_parameter, &result_view),
                     GAFIME_STATUS_INVALID_ARGUMENT, no_row);
        const auto saved = features;
        features[2 * 17 + 1] = op == 6 ? std::numeric_limits<T>::max() :
                                         std::numeric_limits<T>::infinity();
        features[2 * 257 + 1] = std::numeric_limits<T>::quiet_NaN();
        require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                    == GAFIME_STATUS_OK, "invalid unary fixture upload failed");
        check_result(api->apply(matrix.handle, &unary, &result_view), GAFIME_STATUS_OK, 17);
        require(std::all_of(output.begin(), output.end(), [](T value) { return value == T(-123456); }),
                "a rejected unary recipe changed output");
        std::copy(saved.begin(), saved.end(), features.begin());
        require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                    == GAFIME_STATUS_OK, "valid unary fixture restoration failed");
        check_valid();
    }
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

    if (pearson == nullptr) return;
    const auto update = library.symbol<UpdateTarget>("gafime_gpu_matrix_update_target_v2");
    require(update != nullptr, "ordinary target replacement route is missing");
    const auto check_pearson = [&]<typename Result>(Result canary) {
        Result result = canary;
        GafimeMutableBufferView scalar{
            GAFIME_PRECISION_ABI_VERSION, sizeof(scalar), route.result_dtype, kHost,
            &result, 1, sizeof(Result), sizeof(Result), {}
        };
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        const long double expected = expected_pearson(features, target);
        require(std::isfinite(result) &&
                    std::abs(result - expected) <= 128 * std::numeric_limits<Result>::epsilon(),
                "resident Pearson differs from the independent host calculation");
        const Result first_result = result;

        result = canary;
        check_result(pearson->score(matrix.handle, &invalid, &scalar), GAFIME_STATUS_OK, 3);
        auto wrong_dtype = scalar;
        wrong_dtype.dtype = route.result_dtype == GAFIME_DTYPE_F32
            ? GAFIME_DTYPE_F64 : GAFIME_DTYPE_F32;
        check_result(pearson->score(matrix.handle, &recipe, &wrong_dtype),
                     GAFIME_STATUS_INVALID_ARGUMENT, no_row);
        check_result(pearson->score(matrix.handle, &recipe, &result_view),
                     GAFIME_STATUS_INVALID_ARGUMENT, no_row);
        require(result == canary, "an invalid Pearson call changed the output");
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        require(result == first_result, "invalid-to-valid score replay differed");

#ifdef GAFIME_RECIPE_TARGET_CACHE_FIXTURE
        for (auto& value : target) value = -value;
        require(update(matrix.handle, &route, &target_view, kRows) == GAFIME_STATUS_OK,
                "replacement target setup failed");
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        require(std::abs(result + first_result) <= 128 * std::numeric_limits<Result>::epsilon(),
                "replacement scored against an old target");
        const Result replacement_result = result;
        require(update(matrix.handle, &route, &target_view, kRows - 1) == GAFIME_STATUS_INVALID_ARGUMENT,
                "invalid target replacement shape was accepted");
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        require(result == replacement_result, "rejected replacement changed the resident score");

        for (auto& value : target) value = -value;
        require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                    == GAFIME_STATUS_OK,
                "target reupload failed");
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        require(result == first_result, "full upload failed to restore the score");
#endif

        auto constant = recipe;
        constant.terms[0] = constant.terms[1];
        constant.combiners[0] = 3;  // Divide a positive value by itself.
        check_result(pearson->score(matrix.handle, &constant, &scalar), GAFIME_STATUS_OK, no_row);
        require(result == Result(0), "zero-variance feature should give a zero score");

        std::fill(target.begin(), target.end(), T(0));
        require(update(matrix.handle, &route, &target_view, kRows) == GAFIME_STATUS_OK,
                "constant target setup failed");
        check_result(pearson->score(matrix.handle, &recipe, &scalar), GAFIME_STATUS_OK, no_row);
        require(result == Result(0), "zero-variance target should give a zero score");

        target[3] = std::numeric_limits<T>::quiet_NaN();
        require(update(matrix.handle, &route, &target_view, kRows) == GAFIME_STATUS_OK,
                "nonfinite target setup failed");
        result = canary;
        check_result(pearson->score(matrix.handle, &recipe, &scalar),
                     GAFIME_STATUS_INVALID_ARGUMENT, no_row);
        require(result == canary, "a nonfinite target changed the score output");

        const auto high = std::numeric_limits<T>::max() / T(4);
        for (uint32_t row = 0; row < kRows; ++row) {
            features[2 * row] = row % 2 == 0 ? high : -high;
            target[row] = features[2 * row] / T(2);
        }
        require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                    == GAFIME_STATUS_OK,
                "extreme resident input setup failed");
        auto unary = recipe;
        unary.term_count = 1;
        unary.terms[0].flags = 0;
        unary.terms[0].fitted_mean = 0.0;
        check_result(pearson->score(matrix.handle, &unary, &scalar), GAFIME_STATUS_OK, no_row);
        require(std::isfinite(result) &&
                    std::abs(result - Result(1)) <= 8 * std::numeric_limits<Result>::epsilon(),
                "scaled resident Pearson lost a finite extreme correlation");

#ifdef GAFIME_RECIPE_LARGE_PEARSON_FIXTURE
        const T next = std::nextafter(T(1), T(2));
        for (uint32_t row = 0; row < kRows; ++row) {
            features[2 * row] = row == 17 ? next : T(1);
            target[row] = row == 91 ? next : T(1);
        }
        require(upload(matrix.handle, &route, &input_view, &target_view, kRows, kColumns)
                    == GAFIME_STATUS_OK,
                "nearly constant resident input setup failed");
        check_result(pearson->score(matrix.handle, &unary, &scalar), GAFIME_STATUS_OK, no_row);
        // Disjoint single-row deviations from a constant have correlation -1/(n-1).
        const auto disjoint = -1.0L / (kRows - 1);
        require(std::isfinite(result) &&
                    std::abs(result - disjoint) <= std::abs(disjoint) * 128 *
                        std::numeric_limits<Result>::epsilon(),
                "resident Pearson lost disjoint one-ULP deviations");
#endif
    };
    if (route.result_dtype == GAFIME_DTYPE_F32) {
        check_pearson(-17.0F);
    } else {
        require(route.result_dtype == GAFIME_DTYPE_F64, "unexpected pointwise score type");
        check_pearson(-17.0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool absent = argc == 3 && std::string_view(argv[2]) == "--expect-absent";
        const bool expect_pearson = argc == 3 && std::string_view(argv[2]) == "--expect-pearson";
        require(argc == 2 || absent || expect_pearson,
                "provide a GPU payload path and optional --expect-absent or --expect-pearson");
        const Library library(argv[1]);
        const auto query = library.symbol<GafimeLocalRecipeQueryFnV1>(
            "gafime_gpu_query_recipe_apply_v1");
        require((query == nullptr) == absent, "unexpected optional local recipe symbol availability");
        const auto pearson_query = library.symbol<GafimeLocalRecipePearsonQueryFnV1>(
            "gafime_gpu_query_recipe_pearson_v1");
        require((pearson_query != nullptr) == expect_pearson, "unexpected local Pearson availability");
        const GafimeLocalRecipeApiV1* api = nullptr;
        const GafimeLocalRecipePearsonApiV1* pearson = nullptr;
        if (query != nullptr) {
            api = query(GAFIME_LOCAL_RECIPE_APPLY_V1, sizeof(GafimeLocalRecipeApiV1));
            constexpr uint32_t profiles = GAFIME_PRECISION_PROFILE_MASK_FP32 |
                GAFIME_PRECISION_PROFILE_MASK_MIXED | GAFIME_PRECISION_PROFILE_MASK_FP64;
            require(api != nullptr && api->profile_mask == profiles && api->apply != nullptr,
                    "unexpected optional local recipe route table");
            require(query(2, sizeof(*api)) == nullptr && query(api->version, sizeof(*api) - 1) == nullptr,
                    "unknown recipe version or table size admitted");
        }
        if (pearson_query != nullptr) {
            pearson = pearson_query(GAFIME_LOCAL_RECIPE_PEARSON_V1,
                                    sizeof(GafimeLocalRecipePearsonApiV1));
            require(pearson != nullptr && pearson->score != nullptr &&
                        pearson->profile_mask == api->profile_mask,
                    "unexpected optional local Pearson route table");
            require(pearson_query(2, sizeof(*pearson)) == nullptr &&
                        pearson_query(pearson->version, sizeof(*pearson) - 1) == nullptr,
                    "unknown Pearson version or table size admitted");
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
                test_profile<double>(library, api, pearson, route);
            } else {
                require(route.storage_dtype == GAFIME_DTYPE_F32, "unexpected storage type");
                test_profile<float>(library, api, pearson, route);
            }
        }
        std::puts(absent ? "Local recipe route absent; ordinary resident path passed"
                         : "Local recipe apply fp32, mixed and fp64 passed");
        if (expect_pearson) std::puts("Resident recipe Pearson fp32, mixed and fp64 passed");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
