#pragma once

#include "cuda_mi_tags.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace tag_study {

struct Reference {
    std::vector<Audit> audit;
    std::vector<double> scores;
};

namespace oracle_detail {

constexpr std::uint8_t invalid = 255;
static_assert(bins == 96 && bins < invalid);
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24);

inline void validate(const Case& input) {
    const Shape s = input.shape;
    if (!s.rows || s.rows > max_rows || !s.cols || s.cols > max_cols ||
        !s.arity || s.arity > max_arity || !s.count || s.count > max_count ||
        !s.draws || s.draws > max_draws) {
        throw std::invalid_argument("MI96 oracle shape outside study bounds");
    }
    const std::size_t rows = s.rows;
    if (input.x.size() != rows * s.cols || input.means.size() != s.cols ||
        input.targets.size() != rows * s.draws ||
        input.combos.size() != std::size_t{s.count} * s.arity) {
        throw std::invalid_argument("MI96 oracle input lengths");
    }
    for (const unsigned column : input.combos) {
        if (column >= s.cols) throw std::invalid_argument("MI96 oracle column index");
    }
}

// Iterate in row order. Strict comparisons retain the first occurrence of
// tied extrema, including a tie between the two signs of zero.
struct Range {
    unsigned count = 0, first_low = 0, first_high = 0;
    float low = 0.0f, high = 0.0f;

    void add(float value, unsigned row) {
        if (!count || value < low) {
            low = value;
            first_low = row;
        }
        if (!count || value > high) {
            high = value;
            first_high = row;
        }
        ++count;
    }

    bool varies() const { return count >= 2 && high > low; }
};

// Keep all four pointwise operations in binary32. A nonconstant finite
// range may overflow on subtraction or on division. Its rows still count.
struct Map {
    float low, scale;

    explicit Map(const Range& r)
        : low(r.low), scale(r.varies() ? static_cast<float>(bins) / (r.high - r.low) : 0.0f) {}

    std::uint8_t operator()(float value) const {
        if (!std::isfinite(value)) return invalid;
        const float distance = value - low;
        const float coordinate = distance * scale;
        if (!(coordinate > 0.0f)) return 0;  // Includes NaN from zero times infinity.
        if (coordinate >= static_cast<float>(bins - 1)) return bins - 1;
        return static_cast<std::uint8_t>(coordinate);
    }
};

struct Axis {
    Range range;
    std::vector<std::uint8_t> tags;

    explicit Axis(std::span<const float> values) : tags(values.size()) {
        for (unsigned i = 0; i < values.size(); ++i) {
            if (std::isfinite(values[i])) range.add(values[i], i);
        }
        const Map tag(range);
        std::transform(values.begin(), values.end(), tags.begin(), tag);
    }
};

inline Route classify(const Axis& x, const Axis& y) {
    if (!x.range.varies() || !y.range.varies()) return Route::Degenerate;
    if (x.range.count == x.tags.size() && y.range.count == y.tags.size()) {
        return Route::Complete;
    }
    for (const unsigned i : {x.range.first_low, x.range.first_high,
                             y.range.first_low, y.range.first_high}) {
        if (x.tags[i] == invalid || y.tags[i] == invalid) return Route::Fallback;
    }
    return Route::Witness;
}

using Marginal = std::array<unsigned, bins>;

struct Histogram {
    Marginal x{}, y{};
    std::array<unsigned, bins * bins> cells{};

    void add(unsigned a, unsigned b) {
        if (a >= bins || b >= bins) throw std::logic_error("MI96 oracle nonfinite pair");
        ++x[a];
        ++y[b];
        ++cells[a * bins + b];
    }

    // Compute the information in count units. This avoids the CUDA kernel's
    // probability arithmetic and reduction order while retaining its estimator.
    double score(Audit& audit) const {
        Marginal x_sum{}, y_sum{};
        unsigned total = 0;
        std::uint64_t hash = basis;
        const long double n = audit.paired;
        long double information = 0.0L;
        for (unsigned a = 0; a < bins; ++a) {
            for (unsigned b = 0; b < bins; ++b) {
                const unsigned count = cells[a * bins + b];
                hash = (hash ^ static_cast<std::uint64_t>(count)) * prime;
                if (!count) continue;
                x_sum[a] += count;
                y_sum[b] += count;
                total += count;
                const long double denominator = static_cast<long double>(x[a]) * y[b];
                information += count * std::log((n * count) / denominator);
            }
        }
        if (total != audit.paired || x_sum != x || y_sum != y || !std::isfinite(information)) {
            throw std::logic_error("MI96 oracle inconsistent paired histogram");
        }
        audit.joint = hash;
        for (unsigned i = 0; i < bins; ++i) {
            audit.x_active += x[i] != 0;
            audit.y_active += y[i] != 0;
        }
        const unsigned active = std::min(audit.x_active, audit.y_active);
        if (active <= 1) return 0.0;
        const long double bias = 0.5L * (audit.x_active - 1) * (audit.y_active - 1);
        const long double normalizer = n * std::log(static_cast<long double>(active));
        return static_cast<double>(std::max(0.0L, information - bias) / normalizer);
    }
};

inline double evaluate(std::span<const float> signal, std::span<const float> target,
                       const Axis& x, const Axis& y, Audit& audit) {
    if (signal.size() != target.size() || signal.size() != x.tags.size() ||
        target.size() != y.tags.size()) {
        throw std::invalid_argument("MI96 oracle axis lengths");
    }
    const Route route = classify(x, y);
    // Always derive the reference ranges from the actual raw intersection,
    // regardless of whether independent axis tags are expected to be reusable.
    Range px, py;
    for (unsigned i = 0; i < signal.size(); ++i) {
        const bool paired = std::isfinite(signal[i]) && std::isfinite(target[i]);
        if (paired != (x.tags[i] != invalid && y.tags[i] != invalid)) {
            throw std::logic_error("MI96 oracle tag mask mismatch");
        }
        if (paired) {
            px.add(signal[i], i);
            py.add(target[i], i);
        }
    }
    if (px.count != py.count || px.count > x.range.count || py.count > y.range.count ||
        (x.range.count == signal.size() && px.count != y.range.count) ||
        (y.range.count == target.size() && py.count != x.range.count)) {
        throw std::logic_error("MI96 oracle inconsistent paired population");
    }
    audit = {static_cast<unsigned>(route), px.count, 0, 0, 0};
    const bool reuse = route == Route::Complete || route == Route::Witness;
    if (reuse && (px.low != x.range.low || px.high != x.range.high ||
                  py.low != y.range.low || py.high != y.range.high)) {
        throw std::logic_error("MI96 oracle lost an extremum");
    }
    if (!px.varies() || !py.varies()) return 0.0;
    const Map xb(px), yb(py);
    Histogram table;
    for (unsigned i = 0; i < signal.size(); ++i) {
        if (!std::isfinite(signal[i]) || !std::isfinite(target[i])) continue;
        const auto a = xb(signal[i]);
        const auto b = yb(target[i]);
        if (reuse && (a != x.tags[i] || b != y.tags[i])) {
            throw std::logic_error("MI96 oracle tag differs from paired bin");
        }
        table.add(a, b);
    }
    return table.score(audit);
}

}  // namespace oracle_detail

inline Reference reference(const Case& input) {
    oracle_detail::validate(input);
    const Shape s = input.shape;
    const std::size_t rows = s.rows;
    const std::size_t length = std::size_t{s.count} * s.draws;
    Reference result;
    result.audit.resize(length);
    result.scores.resize(length);

    // Each target owns one byte per row. Reuse a single product buffer and
    // a single candidate's tags regardless of the number of descriptors.
    const std::span<const float> targets(input.targets);
    std::vector<oracle_detail::Axis> axes;
    axes.reserve(s.draws);
    for (unsigned draw = 0; draw < s.draws; ++draw) {
        axes.emplace_back(targets.subspan(draw * rows, rows));
    }
    std::vector<float> signal(rows);
    for (unsigned c = 0; c < s.count; ++c) {
        const auto* combo = input.combos.data() + std::size_t{c} * s.arity;
        if (s.arity == 1) {
            std::copy_n(input.x.data() + combo[0] * rows, rows, signal.begin());
        } else {
            std::fill(signal.begin(), signal.end(), 1.0f);
            for (unsigned j = 0; j < s.arity; ++j) {
                const unsigned col = combo[j];
                const float* values = input.x.data() + col * rows;
                for (unsigned i = 0; i < s.rows; ++i) {
                    const float centered = values[i] - input.means[col];
                    signal[i] *= centered;
                }
            }
        }
        const oracle_detail::Axis x(signal);
        for (unsigned draw = 0; draw < s.draws; ++draw) {
            const std::size_t index = std::size_t{draw} * s.count + c;
            result.scores[index] = oracle_detail::evaluate(
                signal, targets.subspan(draw * rows, rows), x, axes[draw], result.audit[index]);
        }
    }
    return result;
}

}  // namespace tag_study
