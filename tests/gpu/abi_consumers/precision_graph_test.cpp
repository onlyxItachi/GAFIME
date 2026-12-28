#include "../../../src/common/precision_graph.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #x); \
    std::exit(1); \
} } while (false)

int main() {
    using gafime_gpu::CapturedChunk;
    using gafime_gpu::CapturedMetrics;
    constexpr auto mi = GAFIME_METRIC_MUTUAL_INFO;
    constexpr auto pearson = GAFIME_METRIC_PEARSON;
    uint32_t ids[] = {mi, pearson, mi, GAFIME_METRIC_SPEARMAN, mi, pearson};
    GafimeLaunchProtocol p{};
    CapturedMetrics saved;
    CHECK(!saved.matches(p, false));
    for (uint32_t n : {4u, 6u, 1u, 5u, 2u}) {
        p.metric_ids = {ids, n};
        CHECK(saved.capture(p, false));
        CHECK(saved.matches(p, false));
        CHECK(!saved.matches(p, true));
        p.permutations.permutation_count = 3;
        CHECK(!saved.matches(p, false));
        p.permutations.permutation_count = 0;
        --p.metric_ids.len;
        CHECK(!saved.matches(p, false));
        ++p.metric_ids.len;
        for (uint32_t j = 0; j < n; ++j) {
            const auto before = ids[j];
            ids[j] = before == mi ? pearson : mi;
            CHECK(!saved.matches(p, false));
            ids[j] = before;
        }
        CHECK(saved.matches(p, false));
    }
    // Reject an invalid capture without retaining the previous schedule.
    p.metric_ids = {nullptr, 2};
    CHECK(!saved.capture(p, false));
    p.metric_ids = {ids, 2};
    CHECK(!saved.matches(p, false));
    p.metric_ids = {ids, UINT64_MAX};
    CHECK(!saved.capture(p, false));
    p.metric_ids = {ids, 6};
    CHECK(saved.capture(p, true));
    CHECK(saved.matches(p, true));
    saved.clear();
    CHECK(!saved.matches(p, true));

    GafimeArityChunk chunk{};
    chunk.arity = 2;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.combo_count = 17;
    chunk.descriptor_offset = uint64_t{1} << 33;
    const CapturedChunk original(chunk, 0, 96);
    CHECK(original == CapturedChunk(chunk, 0, 96));
    CHECK(original != CapturedChunk(chunk, 0, 64));
    CHECK(original != CapturedChunk(chunk, 1, 96));
    for (auto member : {&GafimeArityChunk::metric_mask, &GafimeArityChunk::family,
                        &GafimeArityChunk::arity}) {
        auto changed = chunk;
        ++(changed.*member);
        CHECK(original != CapturedChunk(changed, 0, 96));
    }
    for (auto member : {&GafimeArityChunk::descriptor_offset, &GafimeArityChunk::combo_count}) {
        auto changed = chunk;
        changed.*member += uint64_t{1} << 32;
        CHECK(original != CapturedChunk(changed, 0, 96));
    }
}
