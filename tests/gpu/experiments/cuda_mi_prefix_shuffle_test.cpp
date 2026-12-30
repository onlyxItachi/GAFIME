// Standalone host control. CUDA headers only. No runtime calls or GPU needed.
#include "cuda_mi_prefix_shuffle.hpp"
#include <cstdio>

namespace {
using namespace tag_study::prefix;

void unique_words(unsigned rows, unsigned draws) {
    // Ordinary mixed fixtures repeat target words. Here every original row
    // can be identified, even when comparing several complete draw groups.
    std::vector<float> y(rows);
    for (unsigned i = 0; i < rows; ++i) y[i] = std::bit_cast<float>(0x3f800000u | i);
    const std::size_t n = std::size_t(rows) * draws;
    std::vector<float> expected(n);
    build_nulls(expected.data(), y.data(), rows, draws, false);
    shuffle::audit(y.data(), expected.data(), rows, draws);
    std::vector<float> padded(n + 2);
    for (auto generate : shuffle::generators<false>) {
        std::fill(padded.begin(), padded.end(), -1.f);
        generate(padded.data() + 1, y.data(), rows, draws);
        if (padded.front() != -1.f || padded.back() != -1.f ||
            std::memcmp(padded.data() + 1, expected.data(), n * sizeof(float)))
            throw std::logic_error("shuffle extent or row mapping");
        for (unsigned i = 0; i < rows; ++i)
            if (std::bit_cast<unsigned>(y[i]) != (0x3f800000u | i))
                throw std::logic_error("source mutation");
    }
}
}  // namespace

int main() try {
    tag_study::prefix::shuffle::representation_control();
    for (unsigned rows : {2u, 3u, 128u, 257u})
        for (unsigned draws = 1; draws < tag_study::max_draws; ++draws)
            unique_words(rows, draws);
    unique_words(tag_study::max_rows, tag_study::max_draws - 1);
    std::puts("PASS unique row words, mixed representations, tails, bounds and stream positions");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "MI96 shuffle: %s\n", ex.what());
    return 1;
}
