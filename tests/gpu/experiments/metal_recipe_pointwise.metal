#include <metal_stdlib>

#include "metal_recipe_descriptor.h"

using namespace metal;

#pragma clang fp contract(off)

static float stable_sigmoid(float x) {
    if (x < 0.0f) {
        const float e = exp(x);
        return e / (1.0f + e);
    }
    return 1.0f / (1.0f + exp(-x));
}

static float stable_softplus(float x) {
    const float tail = exp(-abs(x));
    const float sum = 1.0f + tail;
    // Restore the part rounded away in 1 + tail. The omitted square of
    // (tail - (sum - 1)) / sum is below binary32 rounding precision here.
    const float correction = (tail - (sum - 1.0f)) / sum;
    const float logarithm = log(sum) + correction;
    return max(x, 0.0f) + logarithm;
}

static bool transform(float x, unsigned op, float parameter, thread float& value) {
    if (!isfinite(x)) return false;
    switch (op) {
        case RecipeTransform::identity: value = x; break;
        case RecipeTransform::natural_log:
            if (x <= 0.0f) return false;
            value = log(x); break;
        case RecipeTransform::exponential: value = exp(x); break;
        case RecipeTransform::square_root:
            if (x < 0.0f) return false;
            value = sqrt(x); break;
        case RecipeTransform::hyperbolic_tangent: value = tanh(x); break;
        case RecipeTransform::sigmoid: value = stable_sigmoid(x); break;
        case RecipeTransform::square: value = x * x; break;
        case RecipeTransform::negate: value = -x; break;
        case RecipeTransform::absolute: value = abs(x); break;
        case RecipeTransform::inverse:
            if (x == 0.0f) return false;
            value = 1.0f / x; break;
        case RecipeTransform::cube: value = (x * x) * x; break;
        case RecipeTransform::relu: value = x < 0.0f ? 0.0f : x; break;
        case RecipeTransform::leaky_relu: value = x < 0.0f ? parameter * x : x; break;
        case RecipeTransform::gelu_tanh:
            if (x <= -10.0f) value = -0.0f;
            else if (x >= 10.0f) value = x;
            else value = 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
            break;
        case RecipeTransform::silu: value = x * stable_sigmoid(x); break;
        case RecipeTransform::softplus: value = stable_softplus(x); break;
        default: return false;
    }
    return isfinite(value);
}

static bool combine(float left, float right, unsigned op, thread float& value) {
    switch (op) {
        case RecipeCombine::multiply: value = left * right; break;
        case RecipeCombine::add: value = left + right; break;
        case RecipeCombine::subtract: value = left - right; break;
        case RecipeCombine::divide:
            if (right == 0.0f) return false;
            value = left / right; break;
        case RecipeCombine::maximum: value = right > left ? right : left; break;
        case RecipeCombine::minimum: value = right < left ? right : left; break;
        default: return false;
    }
    return isfinite(value);
}

static bool evaluate(
    device const float* features,
    device const MetalRecipeDescriptor& recipe,
    constant const MetalRecipeShape& shape,
    unsigned row,
    thread float& value
) {
    if (recipe.term_count == 0 || recipe.term_count > 5) return false;
    float acc = 0.0f;
    for (unsigned index = 0; index < recipe.term_count; ++index) {
        const auto term = recipe.terms[index];
        if (term.column >= shape.columns) return false;
        float x = features[term.column * shape.rows + row];
        if (term.center != 0) x -= term.mean;
        float operand;
        if (!transform(x, term.transform, term.parameter, operand)) return false;
        if (index == 0) acc = operand;
        else if (!combine(acc, operand, recipe.combiners[index - 1], acc)) return false;
    }
    return transform(acc, recipe.output_transform, recipe.output_parameter, value);
}

kernel void recipe_pointwise(
    device const float* features [[buffer(0)]],
    device const MetalRecipeDescriptor* recipes [[buffer(1)]],
    constant const MetalRecipeShape& shape [[buffer(2)]],
    device float* output [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    unsigned index [[thread_position_in_grid]]
) {
    if (index >= shape.rows * shape.candidates) return;
    const unsigned candidate = index / shape.rows;
    const unsigned row = index % shape.rows;
    float value;
    if (evaluate(features, recipes[candidate], shape, row, value)) {
        output[index] = value;
    } else {
        atomic_fetch_min_explicit(invalid + candidate, row, memory_order_relaxed);
    }
}

// The second dispatch proves status-gated consumption in the same command
// buffer without a host read or copying a candidate signal to the host first.
kernel void recipe_probe(
    device const float* signal [[buffer(0)]],
    device atomic_uint* invalid [[buffer(1)]],
    constant const MetalRecipeShape& shape [[buffer(2)]],
    device float* probe [[buffer(3)]],
    unsigned candidate [[thread_position_in_grid]]
) {
    if (candidate >= shape.candidates) return;
    const unsigned first = atomic_load_explicit(invalid + candidate, memory_order_relaxed);
    probe[candidate] = first == 0xffffffffu
        ? signal[candidate * shape.rows] + signal[(candidate + 1) * shape.rows - 1]
        : -1.0f;
}
