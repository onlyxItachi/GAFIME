#pragma once

#include "device_resident_recipe_private.hpp"
#include "metal_recipe_descriptor.h"

#include <cmath>
#include <limits>

namespace recipe_experiment {

inline bool lower_metal_operation(uint32_t id, double parameter, float& narrowed) {
    if (id > RecipeTransform::softplus ||
        (id == RecipeTransform::leaky_relu ? !(0.0 <= parameter && parameter <= 1.0)
                                          : parameter != 0.0)) {
        return false;
    }
    narrowed = static_cast<float>(parameter);
    return true;
}

inline bool lower_metal_recipe(
    const GafimeLocalRecipeRequestV1& request, uint32_t columns, MetalRecipeDescriptor& lowered
) {
    if (request.term_count == 0 || request.term_count > GAFIME_LOCAL_RECIPE_MAX_TERMS ||
        request.reserved != 0 ||
        !lower_metal_operation(request.output_transform, request.output_parameter,
                              lowered.output_parameter)) {
        return false;
    }
    lowered.term_count = request.term_count;
    lowered.output_transform = request.output_transform;
    for (uint32_t i = 0; i < request.term_count; ++i) {
        const auto& term = request.terms[i];
        auto& out = lowered.terms[i];
        if (term.column >= columns || term.reserved != 0 ||
            (term.flags & ~GAFIME_LOCAL_RECIPE_CENTERED) != 0 ||
            !lower_metal_operation(term.transform, term.parameter, out.parameter)) {
            return false;
        }
        out.column = term.column;
        out.transform = term.transform;
        out.center = term.flags;
        if (out.center != 0) {
            if (!std::isfinite(term.fitted_mean)) return false;
            if (std::abs(term.fitted_mean) > std::numeric_limits<float>::max()) return false;
            out.mean = static_cast<float>(term.fitted_mean);
            if (static_cast<double>(out.mean) != term.fitted_mean) return false;
        } else if (term.fitted_mean != 0.0) {
            return false;
        }
    }
    for (uint32_t i = 0; i + 1 < request.term_count; ++i) {
        if (request.combiners[i] > RecipeCombine::minimum) return false;
        lowered.combiners[i] = request.combiners[i];
    }
    return true;
}
}  // namespace recipe_experiment
