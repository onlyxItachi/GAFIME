#include "metal_resident_recipe_lowering.hpp"
#include "cuda_resident_recipe_pearson.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {

constexpr uint32_t rows = 517;
constexpr uint32_t cols = 2;
constexpr uint32_t no_row = GAFIME_LOCAL_RECIPE_NO_ROW;
constexpr uint32_t host_contiguous = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;

void require(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

GafimeLocalRecipeRequestV1 fitted_product() {
    GafimeLocalRecipeRequestV1 request{
        GAFIME_LOCAL_RECIPE_APPLY_V1, sizeof(GafimeLocalRecipeRequestV1), GAFIME_PRECISION_FP32, 2,
        {}, {}, RecipeTransform::relu, 0, 0.0,
    };
    request.terms[0] = {0, RecipeTransform::identity, GAFIME_LOCAL_RECIPE_CENTERED, 0, 0.0, 1.5};
    request.terms[1] = {1, RecipeTransform::identity, 0, 0, 0.0, 0.0};
    request.combiners[0] = RecipeCombine::multiply;
    return request;
}

void check_lowering() {
    auto request = fitted_product();
    MetalRecipeDescriptor descriptor{};
    require(recipe_experiment::lower_metal_recipe(request, cols, descriptor), "valid recipe");
    require(descriptor.term_count == 2 && descriptor.terms[0].mean == 1.5f &&
        descriptor.output_transform == RecipeTransform::relu, "lowered recipe fields");
    request.terms[0].fitted_mean = 1.0 + 0x1p-25;
    require(!recipe_experiment::lower_metal_recipe(request, cols, descriptor),
        "fitted mean must be representable in binary32");
    request = fitted_product();
    request.terms[1].column = cols;
    require(!recipe_experiment::lower_metal_recipe(request, cols, descriptor), "column bounds");
    request = fitted_product();
    request.terms[0].flags |= 2;
    require(!recipe_experiment::lower_metal_recipe(request, cols, descriptor), "flag bounds");
    request = fitted_product();
    request.combiners[0] = 256;
    require(!recipe_experiment::lower_metal_recipe(request, cols, descriptor), "combiner bounds");
    request = fitted_product();
    request.output_parameter = std::numeric_limits<double>::quiet_NaN();
    require(!recipe_experiment::lower_metal_recipe(request, cols, descriptor), "parameter bounds");
}

void check_status(GafimeLocalRecipeResultV1 result, int status, uint32_t row) {
    require(result.status == status && result.invalid_row == row, "wrong status or invalid row");
}

void check_payload(const char* library_path, bool default_payload, bool expect_pearson) {
    const auto close = [](void* library) { static_cast<void>(dlclose(library)); };
    std::unique_ptr<void, decltype(close)> lib(dlopen(library_path, RTLD_NOW | RTLD_LOCAL), close);
    require(lib != nullptr, "could not load Metal payload");
    auto* const library = lib.get();
    const auto query = reinterpret_cast<GafimeLocalRecipeQueryFnV1>(
        dlsym(library, "gafime_gpu_query_recipe_apply_v1"));
    require((query == nullptr) == default_payload, "wrong optional query availability");
    const auto score_query = reinterpret_cast<GafimeLocalRecipePearsonQueryFnV1>(
        dlsym(library, "gafime_gpu_query_recipe_pearson_v1"));
    require((score_query != nullptr) == expect_pearson, "wrong Pearson query availability");
    if (default_payload) return;
    const auto api = query(GAFIME_LOCAL_RECIPE_APPLY_V1, sizeof(GafimeLocalRecipeApiV1));
    require(api && api->apply && api->reserved == 0 &&
        api->profile_mask == GAFIME_PRECISION_PROFILE_MASK_FP32, "wrong route table");
    require(query(api->version + 1, api->struct_size) == nullptr &&
        query(api->version, api->struct_size - 1) == nullptr, "unknown query accepted");
    const auto routes = reinterpret_cast<decltype(&gafime_gpu_numeric_routes_v2)>(
        dlsym(library, "gafime_gpu_numeric_routes_v2"));
    const auto alloc = reinterpret_cast<decltype(&gafime_gpu_matrix_alloc_v2)>(
        dlsym(library, "gafime_gpu_matrix_alloc_v2"));
    const auto upload = reinterpret_cast<decltype(&gafime_gpu_matrix_upload_v2)>(
        dlsym(library, "gafime_gpu_matrix_upload_v2"));
    const auto release = reinterpret_cast<decltype(&gafime_gpu_matrix_free_v2)>(
        dlsym(library, "gafime_gpu_matrix_free_v2"));
    require(routes && alloc && upload && release, "ordinary resident ABI is missing");
    GafimeNumericRoute route{};
    uint32_t route_count = 0;
    require(routes(0, GAFIME_PRECISION_ABI_VERSION, sizeof(route), &route, 1, &route_count) ==
        GAFIME_STATUS_OK && route_count == 1 && route.profile == GAFIME_PRECISION_FP32,
        "Metal did not negotiate FP32");
    std::array<float, rows * cols> features{};
    for (uint32_t row = 0; row < rows; ++row) {
        features[row * cols] = (row == 19 || row == 257) ? -1.0f : float(row % 7 + 1);
        features[row * cols + 1] = float(row % 5 + 1) * 0.5f;
    }
    std::array<float, rows> target{}, signal{};
    for (uint32_t row = 0; row < rows; ++row) target[row] = float(int(row % 11) - 5);
    GafimeNumericMatrixDesc spec{
        GAFIME_PRECISION_ABI_VERSION, sizeof(spec), route, GAFIME_MATRIX_ROW_MAJOR, 0,
        rows, cols, cols, sizeof(features), {},
    };
    GafimeGpuMatrix raw = nullptr;
    require(alloc(0, &spec, &raw) == GAFIME_STATUS_OK && raw, "matrix allocation failed");
    std::unique_ptr<void, decltype(release)> matrix(raw, release);
    const GafimeConstBufferView input{
        GAFIME_PRECISION_ABI_VERSION, sizeof(input), GAFIME_DTYPE_F32, host_contiguous,
        features.data(), features.size(), sizeof(features), sizeof(float), {},
    };
    const GafimeConstBufferView labels{
        GAFIME_PRECISION_ABI_VERSION, sizeof(labels), GAFIME_DTYPE_F32, host_contiguous,
        target.data(), target.size(), sizeof(target), sizeof(float), {},
    };
    GafimeMutableBufferView output{
        GAFIME_PRECISION_ABI_VERSION, sizeof(output), GAFIME_DTYPE_F32, host_contiguous,
        signal.data(), signal.size(), sizeof(signal), sizeof(float), {},
    };
    const auto valid = fitted_product();
    check_status(api->apply(raw, &valid, &output), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    require(upload(raw, &route, &input, &labels, rows, cols) == GAFIME_STATUS_OK, "upload failed");
    const auto check_valid = [&] {
        check_status(api->apply(raw, &valid, &output), GAFIME_STATUS_OK, no_row);
        for (uint32_t row = 0; row < rows; ++row) {
            require(signal[row] == std::max(0.0f,
                (features[row * cols] - 1.5f) * features[row * cols + 1]), "wrong resident signal");
        }
    };
    check_valid();
    const auto accepted = signal;
    auto domain = valid;
    domain.terms[0].transform = RecipeTransform::natural_log;
    domain.terms[0].fitted_mean = 0.0;
    check_status(api->apply(raw, &domain, &output), GAFIME_STATUS_OK, 19);
    auto wrong_dtype = output;
    wrong_dtype.dtype = GAFIME_DTYPE_F64;
    check_status(api->apply(raw, &valid, &wrong_dtype), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    require(signal == accepted, "rejected call wrote to caller output");
    check_valid();

    if (score_query == nullptr) return;
    const auto scoring = score_query(
        GAFIME_LOCAL_RECIPE_PEARSON_V1, sizeof(GafimeLocalRecipePearsonApiV1));
    require(scoring && scoring->score && scoring->reserved == 0 &&
        scoring->profile_mask == GAFIME_PRECISION_PROFILE_MASK_FP32, "wrong Pearson route");
    require(score_query(scoring->version + 1, scoring->struct_size) == nullptr &&
        score_query(scoring->version, scoring->struct_size - 1) == nullptr,
        "unknown Pearson query accepted");
    float score = -17.0f;
    const GafimeMutableBufferView scalar{
        GAFIME_PRECISION_ABI_VERSION, sizeof(scalar), GAFIME_DTYPE_F32, host_contiguous,
        &score, 1, sizeof(score), sizeof(score), {},
    };
    check_status(scoring->score(raw, &domain, &scalar), GAFIME_STATUS_OK, 19);
    double wide_score = -19.0;
    const GafimeMutableBufferView wide_scalar{
        GAFIME_PRECISION_ABI_VERSION, sizeof(wide_scalar), GAFIME_DTYPE_F64, host_contiguous,
        &wide_score, 1, sizeof(wide_score), sizeof(wide_score), {},
    };
    check_status(scoring->score(raw, &valid, &wide_scalar), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    require(score == -17.0f && wide_score == -19.0, "invalid score changed output");
    check_status(scoring->score(raw, &valid, &scalar), GAFIME_STATUS_OK, no_row);
    const double mx = std::accumulate(accepted.begin(), accepted.end(), 0.0) / rows;
    const double my = std::accumulate(target.begin(), target.end(), 0.0) / rows;
    double xx = 0.0, xy = 0.0, yy = 0.0;
    for (uint32_t row = 0; row < rows; ++row) {
        const double x = accepted[row] - mx;
        const double y = target[row] - my;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    const double expected = xy / std::sqrt(xx * yy);
    require(std::isfinite(score) && std::abs(score - expected) < 2e-6, "wrong resident Pearson");
    const auto update = reinterpret_cast<decltype(&gafime_gpu_matrix_update_target_v2)>(
        dlsym(library, "gafime_gpu_matrix_update_target_v2"));
    require(update != nullptr, "missing target update");
    for (auto& value : target) value = -value;
    require(update(raw, &route, &labels, rows) == GAFIME_STATUS_OK, "target update failed");
    check_status(scoring->score(raw, &valid, &scalar), GAFIME_STATUS_OK, no_row);
    require(std::abs(score + expected) < 2e-6, "score ignored target replacement");
    target.fill(1.0f);
    require(update(raw, &route, &labels, rows) == GAFIME_STATUS_OK, "constant target update failed");
    check_status(scoring->score(raw, &valid, &scalar), GAFIME_STATUS_OK, no_row);
    require(score == 0.0f, "constant target should give a zero score");
    target[0] = std::numeric_limits<float>::quiet_NaN();
    require(update(raw, &route, &labels, rows) == GAFIME_STATUS_OK, "nonfinite target update failed");
    score = -17.0f;
    check_status(scoring->score(raw, &valid, &scalar), GAFIME_STATUS_INVALID_ARGUMENT, no_row);
    require(score == -17.0f, "rejected target changed the score");
}
}  // namespace

int main(int argc, char** argv) try {
    check_lowering();
    if (argc == 2 && std::string_view(argv[1]) == "--host-only") return 0;
    const bool default_payload = argc == 3 && std::string_view(argv[2]) == "--expect-absent";
    const bool expect_pearson = argc == 3 && std::string_view(argv[2]) == "--expect-pearson";
    require(argc == 2 || default_payload || expect_pearson, "pass a Metal DSO and optional expectation");
    check_payload(argv[1], default_payload, expect_pearson);
    std::puts("Metal resident recipe fixture passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Metal resident recipe fixture: %s\n", error.what());
    return 1;
}
