// Standalone host-only state tests. They do not exercise either device launcher.
#include "../../../src/common/local_signed_replay.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace {

using Replay = gafime_gpu::SignedReplay;

struct Fixture {
    Replay slot;
    uint32_t profile = GAFIME_PRECISION_FP32;
    uint32_t descriptor_profile = profile;
    uint64_t descriptor_generation = 31;
    uint64_t descriptor_combo_len = 3;
    uint64_t descriptor_metric_id_len = 1;
    bool content_valid = true;
    bool legacy_abi10 = false;
    double storage[2]{};
    void* metric_values = storage;
    uint64_t metric_value_capacity = 2;

    uint32_t ids[2]{GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN};
    uint32_t columns[3]{0, 1, 2};
    GafimeArityChunk chunks[2]{};
    GafimeLaunchProtocol p{};
    uint64_t rows = 2;
    uint64_t capacity = 1;
    bool same_partition = true;
    bool canonical = true;

    Fixture() {
        p.family_count = 1;
        p.chunk_count = 2;
        p.chunks = chunks;
        for (unsigned i = 0; i < 2; ++i) {
            chunks[i].family = GAFIME_FAMILY_CONTINUOUS;
            chunks[i].arity = i + 1;
            chunks[i].combo_count = chunks[i].descriptor_count = 1;
            chunks[i].descriptor_offset = chunks[i].combo_row_offset = i;
            chunks[i].local_chunk_id = i;
        }
        p.combo_indices = {columns, 3};
        p.metric_ids = {ids, 1};
        p.rank.primary_metric = ids[0];
        p.rank.top_k = 1;
        p.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        p.reserved[0] = descriptor_generation;
    }

    Replay::Attempt begin(uint32_t descending) {
        p.rank.descending = descending;
        return slot.begin(*this, p, rows, capacity, [&] { return same_partition; });
    }

    bool run(uint32_t descending, int status = GAFIME_STATUS_OK) {
        Replay::Execution call(slot, canonical);
        const auto attempt = begin(descending);
        slot.finish(*this, attempt, status);
        return attempt.reuse;
    }
};

template<class Change>
void must_miss(Change change) {
    Fixture f;
    CHECK(!f.run(1));
    change(f);
    CHECK(!f.run(0));
}

}  // namespace

int main() {
    for (uint32_t profile : {GAFIME_PRECISION_FP32, GAFIME_PRECISION_MIXED, GAFIME_PRECISION_FP64}) {
        for (uint32_t metric : {GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN}) {
            Fixture f;
            f.profile = f.descriptor_profile = profile;
            f.ids[0] = f.p.rank.primary_metric = metric;
            CHECK(!f.run(0));
            CHECK(!f.run(1));
            CHECK(!f.run(1));
            CHECK(f.run(0));
            CHECK(!f.run(0));
            CHECK(!f.run(1, GAFIME_STATUS_DEVICE_ERROR));
            CHECK(!f.run(0));
            CHECK(!f.run(1));
            CHECK(f.run(0, GAFIME_STATUS_DEVICE_ERROR));
            CHECK(!f.run(0));
            CHECK(!f.run(1));
            CHECK(!f.run(2));
            CHECK(!f.run(0));
        }
    }

    must_miss([](auto& f) { f.slot.invalidate(); });
    must_miss([](auto& f) { f.legacy_abi10 = true; });
    must_miss([](auto& f) { f.content_valid = false; });
    must_miss([](auto& f) { f.canonical = false; });
    must_miss([](auto& f) { f.same_partition = false; });
    must_miss([](auto& f) { f.descriptor_profile = GAFIME_PRECISION_MIXED; });
    must_miss([](auto& f) { f.profile = f.descriptor_profile = GAFIME_PRECISION_MIXED; });
    must_miss([](auto& f) { f.descriptor_generation++; });
    must_miss([](auto& f) { f.p.reserved[0] = ++f.descriptor_generation; });
    must_miss([](auto& f) { f.p.reserved[0] = 0; });
    must_miss([](auto& f) { f.descriptor_combo_len++; });
    must_miss([](auto& f) { f.p.combo_indices.len++; });
    must_miss([](auto& f) { f.descriptor_metric_id_len++; });
    must_miss([](auto& f) { f.p.metric_ids.len++; });
    must_miss([](auto& f) { f.p.rank.primary_metric = GAFIME_METRIC_SPEARMAN; });
    must_miss([](auto& f) { f.ids[0] = f.p.rank.primary_metric = GAFIME_METRIC_SPEARMAN; });
    must_miss([](auto& f) { f.metric_values = f.storage + 1; });
    must_miss([](auto& f) { f.metric_value_capacity--; });
    must_miss([](auto& f) { f.rows--; });
    must_miss([](auto& f) { f.capacity++; });
    must_miss([](auto& f) { f.p.flags = 0; });
    must_miss([](auto& f) { f.p.flags |= GAFIME_LAUNCH_FLAG_GRAPH; });
    must_miss([](auto& f) { f.p.permutations.permutation_count++; });
    must_miss([](auto& f) { f.p.rank.include_ties = 1; });
    must_miss([](auto& f) { f.p.rank.top_k = 2; });
    must_miss([](auto& f) { f.chunks[1].family = GAFIME_FAMILY_DECISION_PATH; });
    must_miss([](auto& f) { f.chunks[1].arity = 6; });

    Fixture f;
    for (uint32_t metric : {GAFIME_METRIC_R2, GAFIME_METRIC_MUTUAL_INFO}) {
        f.ids[0] = f.p.rank.primary_metric = metric;
        CHECK(!f.run(1));
        CHECK(!f.run(0));
    }
    f.ids[0] = f.p.rank.primary_metric = GAFIME_METRIC_PEARSON;
    f.p.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
    CHECK(!f.run(1));
    CHECK(!f.run(0));
    f.p.flags &= ~GAFIME_LAUNCH_FLAG_GRAPH;
    CHECK(!f.run(1));
    { Replay::Execution rejected(f.slot, true); }  // rejected before typed dispatch
    CHECK(!f.run(0));
    CHECK(!f.run(1));
    { Replay::Execution delegated(f.slot, false); }
    CHECK(!f.run(0));
    f.canonical = false;
    CHECK(!f.run(1));
    f.canonical = true;
    CHECK(!f.run(0));
    CHECK(!f.run(1));
    { Replay::Execution aborted(f.slot, true); CHECK(f.begin(0).reuse); }
    CHECK(!f.run(0));
    {
        Replay::Execution call(f.slot, true);
        const auto attempt = f.begin(1);
        // A result store can overwrite caller-owned ABI metadata.
        f.p.rank.descending = 0;
        f.p.reserved[0] = 999;
        f.ids[0] = GAFIME_METRIC_R2;
        f.slot.finish(f, attempt, GAFIME_STATUS_OK);
    }
    f.p.reserved[0] = f.descriptor_generation;
    uint32_t new_id = GAFIME_METRIC_PEARSON;
    f.p.metric_ids = {&new_id, 1};
    CHECK(f.run(0));
    CHECK(!f.run(0));
}
