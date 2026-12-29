#pragma once

#include "cuda_mi_draw_abi.hpp"

namespace {
namespace trial {

// Independently bin on the host and count both columns of the complete
// table. The binary target's two occupied bins are 0 and 95. Never change
// their logical coordinates in the device's floating-point reduction.
unsigned host_bin(float x, float lo, float hi) {
    if (!(hi > lo)) return 0;
    const float scale = float(bins) / (hi - lo);
    const float coordinate = (x - lo) * scale;
    if (!(coordinate > 0.f)) return 0;
    if (coordinate >= float(bins - 1)) return bins - 1;
    return static_cast<unsigned>(coordinate);
}

double information(Geometry g, const unsigned* joint) {
    unsigned active = 0;
    double information_sum = 0.;
    for (unsigned x = 0; x < bins; ++x) {
        const unsigned nx = joint[2*x] + joint[2*x+1];
        active += nx != 0;
        for (unsigned side : {0u, 1u}) {
            const unsigned count = joint[2*x+side];
            if (!count) continue;
            const unsigned ny = side ? g.ones : g.rows - g.ones;
            information_sum += count * std::log((double(count) * g.rows) / (double(nx) * ny));
        }
    }
    require(active > 0, "empty host histogram");
    if (active == 1) return 0.;
    return std::max(0., information_sum - double(active - 1) / 2.) / (g.rows * std::log(2.));
}

struct Reference {
    Geometry g;
    Bytes tags;
    Counts marginal, joint, hits;
    std::vector<float> bank;
    Values thresholds, scores, maxima, p;
    double worst = 0.;

    void count(const float* y, const Values& expected, unsigned* table) {
        for (unsigned c = 0; c < g.width; ++c) {
            auto* row = table + c * (2 * bins);
            auto* input = tags.data() + size_t(c) * g.rows;
            for (unsigned i = 0; i < g.rows; ++i) ++row[2 * input[i] + (y[i] == 1.f)];
            const auto error = std::abs(information(g, row) - expected[c]);
            require(error <= 2e-13, "independent normalized MI");
            worst = std::max(worst, error);
        }
    }

    explicit Reference(Resident& r)
        : g(r.input.test.shape), tags(g.xsize()), marginal(g.marginals()),
          joint(g.scores() * 2 * bins), thresholds(r.observed) {
        const auto& m = r.matrix();
        const auto& input = r.input;
        for (unsigned c = 0; c < g.width; ++c) {
            const auto col = r.descriptors[c];
            float lo = INFINITY, hi = -INFINITY;
            for (unsigned i = 0; i < g.rows; ++i) {
                const auto v = input.x[size_t(i) * g.width + col];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            for (unsigned i = 0; i < g.rows; ++i) {
                const unsigned x = host_bin(input.x[size_t(i) * g.width + col], lo, hi);
                tags[size_t(c) * g.rows + i] = static_cast<unsigned char>(x);
                ++marginal[c * bins + x];
            }
        }
        Counts observed_cells(g.width * 2 * bins);
        count(input.y.data(), r.observed, observed_cells.data());
        if (input.test.kind == Kind::Hidden) thresholds.resize(1);
        p.resize(thresholds.size());
        hits.assign(thresholds.size(), 0);
        for (unsigned d = 0; d < g.draws; ++d) {
            // The public ABI restores the target but leaves the last score
            // table, maximum, cumulative counts and host shuffle inspectable.
            r.native(d+1, false, thresholds, p);
            const auto row = read_back<double>(m.metric_values, g.width);
            const auto* target = static_cast<const float*>(m.permutation_target_host);
            bank.insert(bank.end(), target, target + g.rows);
            count(target, row, joint.data() + size_t(d) * g.width * (2 * bins));
            const double high = *std::max_element(row.begin(), row.end());
            maxima.push_back(high);
            scores.insert(scores.end(), row.begin(), row.end());
            for (size_t i = 0; i < p.size(); ++i) {
                hits[i] += high >= thresholds[i];
                require(p[i] == (1. + hits[i]) / (d + 2.), "inclusive ABI prefix");
            }
            for (bool graph : {false, true}) {
                if (graph) {
                    Values again(p.size());
                    r.native(d+1, true, thresholds, again);
                    equal_bits(p, again, "prefix graph p-values");
                    equal_bits(row, read_back<double>(m.metric_values, g.width), "prefix graph scores");
                    require(std::memcmp(bank.data() + size_t(d) * g.rows, m.permutation_target_host,
                        g.rows * sizeof(float)) == 0, "prefix graph shuffle");
                }
                equal_bits(hits, read_back<unsigned>(m.significance_exceedance_counts, p.size()),
                    "prefix hit counts");
                require(read_back<double>(m.significance_metric_max, 1)[0] == high, "prefix maximum");
                r.verify_target();
            }
        }
        if (input.test.kind == Kind::Hidden) {
            require(thresholds[0] > .9 && thresholds[0] == scores[1] && scores[0] < thresholds[0] &&
                hits[0] == 1 && p[0] == .5, "full null family must preserve one hidden tie");
        }
    }
};

}  // namespace trial
}  // namespace
