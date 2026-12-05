#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal_recipe_descriptor.h"

namespace {
constexpr unsigned rows = 1031;
constexpr unsigned no_invalid = std::numeric_limits<unsigned>::max();

struct Expected {
    float value;
    unsigned invalid_row;
};

struct Fixture {
    std::vector<float> features;
    std::vector<MetalRecipeDescriptor> recipes;
    std::vector<Expected> expected;

    unsigned column(float value) {
        const auto index = static_cast<unsigned>(features.size() / rows);
        features.insert(features.end(), rows, value);
        return index;
    }

    void unary(
        unsigned col, unsigned operation, float expected_value,
        unsigned invalid_row = no_invalid, float parameter = 0.0f,
        bool center = false, float mean = 0.0f
    ) {
        MetalRecipeDescriptor recipe{};
        recipe.terms[0] = {col, operation, center ? 1u : 0u, parameter, mean};
        recipe.term_count = 1;
        recipes.push_back(recipe);
        expected.push_back({expected_value, invalid_row});
    }

    void pair(unsigned left, unsigned right, unsigned operation, float expected_value) {
        MetalRecipeDescriptor recipe{};
        recipe.terms[0].column = left;
        recipe.terms[1].column = right;
        recipe.combiners[0] = operation;
        recipe.term_count = 2;
        recipes.push_back(recipe);
        expected.push_back({expected_value, no_invalid});
    }
};

Fixture fixture() {
    Fixture fixture;
    const auto two = fixture.column(2.0f);
    const auto three = fixture.column(3.0f);
    const auto four = fixture.column(4.0f);
    const auto one = fixture.column(1.0f);
    const auto negative = fixture.column(-2.0f);
    const auto softplus_tail = fixture.column(-20.0f);
    const auto zero = fixture.column(0.0f);
    const auto minus_zero = fixture.column(-0.0f);
    const auto large = fixture.column(16777216.0f);
    const auto huge = fixture.column(1e20f);
    const auto late = fixture.column(2.0f);
    fixture.features[late * rows + 19] = std::numeric_limits<float>::quiet_NaN();
    fixture.features[late * rows + 57] = std::numeric_limits<float>::infinity();

    fixture.unary(two, RecipeTransform::identity, 2.0f);
    fixture.unary(two, RecipeTransform::natural_log, std::log(2.0f));
    fixture.unary(two, RecipeTransform::exponential, std::exp(2.0f));
    fixture.unary(two, RecipeTransform::square_root, std::sqrt(2.0f));
    fixture.unary(two, RecipeTransform::hyperbolic_tangent, std::tanh(2.0f));
    fixture.unary(negative, RecipeTransform::sigmoid, 1.0f / (1.0f + std::exp(2.0f)));
    fixture.unary(two, RecipeTransform::square, 4.0f);
    fixture.unary(two, RecipeTransform::negate, -2.0f);
    fixture.unary(negative, RecipeTransform::absolute, 2.0f);
    fixture.unary(negative, RecipeTransform::inverse, -0.5f);
    fixture.unary(negative, RecipeTransform::cube, -8.0f);
    fixture.unary(negative, RecipeTransform::relu, 0.0f);
    fixture.unary(negative, RecipeTransform::leaky_relu, -0.5f, no_invalid, 0.25f);
    fixture.unary(one, RecipeTransform::gelu_tanh, 0.841192f);
    fixture.unary(negative, RecipeTransform::silu, -2.0f / (1.0f + std::exp(2.0f)));
    fixture.unary(negative, RecipeTransform::softplus, std::log1p(std::exp(-2.0f)));
    fixture.unary(softplus_tail, RecipeTransform::softplus, std::log1p(std::exp(-20.0f)));

    fixture.pair(four, three, RecipeCombine::multiply, 12.0f);
    fixture.pair(four, three, RecipeCombine::add, 7.0f);
    fixture.pair(four, three, RecipeCombine::subtract, 1.0f);
    fixture.pair(four, two, RecipeCombine::divide, 2.0f);
    fixture.pair(four, three, RecipeCombine::maximum, 4.0f);
    fixture.pair(four, three, RecipeCombine::minimum, 3.0f);
    fixture.pair(minus_zero, zero, RecipeCombine::maximum, -0.0f);
    fixture.pair(zero, minus_zero, RecipeCombine::minimum, 0.0f);

    fixture.unary(late, RecipeTransform::identity, 0.0f, 19);
    fixture.unary(negative, RecipeTransform::natural_log, 0.0f, 0);
    fixture.unary(negative, RecipeTransform::square_root, 0.0f, 0);
    fixture.unary(minus_zero, RecipeTransform::inverse, 0.0f, 0);
    fixture.unary(huge, RecipeTransform::square, 0.0f, 0);
    fixture.unary(four, RecipeTransform::identity, 0.75f, no_invalid, 0.0f, true, 3.25f);
    fixture.unary(1000, RecipeTransform::identity, 0.0f, 0);

    MetalRecipeDescriptor ordered{};
    ordered.terms[0].column = two;
    ordered.terms[1].column = three;
    ordered.terms[2].column = four;
    ordered.terms[3].column = one;
    ordered.terms[4].column = two;
    ordered.combiners[0] = RecipeCombine::multiply;
    ordered.combiners[1] = RecipeCombine::add;
    ordered.combiners[2] = RecipeCombine::subtract;
    ordered.combiners[3] = RecipeCombine::divide;
    ordered.output_transform = RecipeTransform::cube;
    ordered.term_count = 5;
    fixture.recipes.push_back(ordered);
    fixture.expected.push_back({91.125f, no_invalid});

    MetalRecipeDescriptor rounded{};
    rounded.terms[0].column = large;
    rounded.terms[1].column = one;
    rounded.terms[2].column = large;
    rounded.combiners[0] = RecipeCombine::add;
    rounded.combiners[1] = RecipeCombine::subtract;
    rounded.term_count = 3;
    fixture.recipes.push_back(rounded);
    fixture.expected.push_back({0.0f, no_invalid});
    return fixture;
}

std::runtime_error failure(const char* message, NSError* error = nil) {
    const char* detail = error ? error.localizedDescription.UTF8String : "";
    return std::runtime_error(std::string(message) + (detail ? detail : ""));
}

id<MTLBuffer> buffer(id<MTLDevice> device, const void* bytes, size_t length) {
    if (length == 0 || length > device.maxBufferLength) throw failure("buffer length outside device limits");
    id<MTLBuffer> result = bytes
        ? [device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared]
        : [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!result) throw failure("cannot allocate Metal buffer");
    return result;
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) throw failure("Metal function is missing");
    NSError* error = nil;
    id<MTLComputePipelineState> result = [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) throw failure("cannot create Metal pipeline: ", error);
    return result;
}

void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, size_t count) {
    const auto width = std::min<NSUInteger>(64, pipeline.maxTotalThreadsPerThreadgroup);
    if (width == 0) throw failure("Metal pipeline has no admitted threadgroup size");
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
}

bool close_enough(float actual, float expected) {
    if (expected == 0) {
        return std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected);
    }
    return std::isfinite(actual) && std::abs(actual - expected) <= 3e-6f * std::abs(expected);
}

void verify(NSString* library_path) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) throw failure("no Metal device");
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:library_path] error:&error];
    if (!library) throw failure("cannot load Metal library: ", error);
    const auto materialize = pipeline(device, library, @"recipe_pointwise");
    const auto consume = pipeline(device, library, @"recipe_probe");

    const auto cases = fixture();
    constexpr size_t max_values = 10'000'000;
    const size_t case_count = cases.recipes.size();
    if (case_count == 0 || case_count > max_values / rows ||
        cases.features.empty() || cases.features.size() > max_values ||
        cases.features.size() % rows != 0 || case_count != cases.expected.size()) {
        throw failure("fixture shape outside experiment limits");
    }
    const auto count = case_count * rows;
    const MetalRecipeShape shape{
        rows, static_cast<unsigned>(cases.features.size() / rows), static_cast<unsigned>(case_count),
    };
    const auto input = buffer(device, cases.features.data(), cases.features.size() * sizeof(float));
    const auto descriptors = buffer(device, cases.recipes.data(), case_count * sizeof(MetalRecipeDescriptor));
    const auto output = buffer(device, nullptr, count * sizeof(float));
    const auto status = buffer(device, nullptr, case_count * sizeof(unsigned));
    const auto probe = buffer(device, nullptr, case_count * sizeof(float));
    std::fill_n(static_cast<unsigned*>(status.contents), case_count, no_invalid);

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    if (!command) throw failure("cannot create Metal command buffer");
    id<MTLComputeCommandEncoder> first = [command computeCommandEncoder];
    if (!first) throw failure("cannot create Metal materialization encoder");
    [first setComputePipelineState:materialize];
    [first setBuffer:input offset:0 atIndex:0];
    [first setBuffer:descriptors offset:0 atIndex:1];
    [first setBytes:&shape length:sizeof(shape) atIndex:2];
    [first setBuffer:output offset:0 atIndex:3];
    [first setBuffer:status offset:0 atIndex:4];
    dispatch(first, materialize, count);

    id<MTLComputeCommandEncoder> second = [command computeCommandEncoder];
    if (!second) throw failure("cannot create Metal probe encoder");
    [second setComputePipelineState:consume];
    [second setBuffer:output offset:0 atIndex:0];
    [second setBuffer:status offset:0 atIndex:1];
    [second setBytes:&shape length:sizeof(shape) atIndex:2];
    [second setBuffer:probe offset:0 atIndex:3];
    dispatch(second, consume, case_count);
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        throw failure("Metal compute did not complete: ", command.error);
    }

    const auto* values = static_cast<const float*>(output.contents);
    const auto* invalid_rows = static_cast<const unsigned*>(status.contents);
    const auto* probe_values = static_cast<const float*>(probe.contents);
    size_t checked_values = 0;
    for (size_t i = 0; i < case_count; ++i) {
        const auto expected = cases.expected[i];
        if (invalid_rows[i] != expected.invalid_row) {
            throw std::runtime_error("first invalid row differs for fixture " + std::to_string(i));
        }
        if (expected.invalid_row != no_invalid) {
            if (probe_values[i] != -1.0f) throw failure("probe consumed a rejected recipe");
            continue;
        }
        for (unsigned row = 0; row < rows; ++row) {
            if (!close_enough(values[i * rows + row], expected.value)) {
                throw std::runtime_error("value differs for fixture " + std::to_string(i));
            }
            ++checked_values;
        }
        if (!close_enough(probe_values[i], expected.value + expected.value)) {
            throw failure("device-side probe differs");
        }
    }
    std::printf("METAL RECIPES: PASS device=%s rows=%u candidates=%zu values=%zu\n",
                device.name.UTF8String, rows, case_count, checked_values);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s recipe.metallib\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        try {
            verify([NSString stringWithUTF8String:argv[1]]);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "METAL RECIPES: FAIL %s\n", error.what());
            return 1;
        }
    }
    return 0;
}
