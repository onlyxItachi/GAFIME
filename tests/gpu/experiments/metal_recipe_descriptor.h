#ifndef GAFIME_METAL_RECIPE_DESCRIPTOR_H
#define GAFIME_METAL_RECIPE_DESCRIPTOR_H

// Private experiment layout, shared only by this host fixture and shader.
enum RecipeTransform : unsigned {
    identity, natural_log, exponential, square_root, hyperbolic_tangent,
    sigmoid, square, negate, absolute, inverse, cube, relu, leaky_relu,
    gelu_tanh, silu, softplus,
};

enum RecipeCombine : unsigned {
    multiply, add, subtract, divide, maximum, minimum,
};

struct MetalRecipeTerm {
    unsigned column;
    unsigned transform;
    unsigned center;
    float parameter;
    float mean;
};

struct MetalRecipeDescriptor {
    MetalRecipeTerm terms[5];
    unsigned combiners[4];
    unsigned output_transform;
    float output_parameter;
    unsigned term_count;
};

struct MetalRecipeShape {
    unsigned rows;
    unsigned columns;
    unsigned candidates;
};

static_assert(sizeof(MetalRecipeTerm) == 20);
static_assert(sizeof(MetalRecipeDescriptor) == 128);
static_assert(sizeof(MetalRecipeShape) == 12);

#endif
