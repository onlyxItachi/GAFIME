// Standalone, bounded mixed MI96 study. Never linked into a payload.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace tag_study {
constexpr unsigned bins = 96;
constexpr unsigned threads = 256;
constexpr unsigned max_rows = 131083;
constexpr unsigned max_cols = 64;
constexpr unsigned max_arity = 5;
constexpr unsigned max_count = 240;
constexpr unsigned max_draws = 21;  // includes observed target at zero

// x is column-major. Targets are draw-major. Combo list is candidate-major.
struct Shape {
    unsigned rows, cols, arity, count, draws;
};

struct Case {
    std::string name;
    Shape shape;
    std::vector<float> x, means, targets;
    std::vector<unsigned> combos;
};

enum class Route : unsigned { Raw = 0, Complete = 1, Witness = 2, Fallback = 3, Degenerate = 4 };
struct Audit {
    unsigned route, paired, x_active, y_active;
    std::uint64_t joint;  // FNV-1a of all logical joint counts (one xor per u32)
};
constexpr std::uint64_t basis = 14695981039346656037ULL;
constexpr std::uint64_t prime = 1099511628211ULL;
}  // namespace tag_study
