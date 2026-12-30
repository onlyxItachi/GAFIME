#ifndef GAFIME_LOCAL_SIGNED_REPLAY_HPP
#define GAFIME_LOCAL_SIGNED_REPLAY_HPP

#include "../../../src/common/gafime_gpu_abi.hpp"

#include <cstdint>

namespace gafime_gpu {

// Local experiment. One opaque matrix owns this state under the payload
// gate. The only retained address is that of its existing score allocation.
// ABI callers never lend storage across calls. Matrix mutations, delegated
// work and every writer to that allocation must retire the previous proof.
class SignedReplay {
    struct Key {
        uint64_t generation = 0;
        uint64_t words = 0;
        uint64_t rows = 0;
        uint32_t profile = 0;
        uint32_t metric = 0;
        uint32_t flags = 0;

        bool operator==(const Key&) const = default;
    };

    Key pending_{};
    const void* scores_ = nullptr;
    bool direct_ = false;

    template<class Matrix>
    static bool resident(const Matrix& m, const Key& key) noexcept {
        return key.generation != 0 && m.content_valid && !m.legacy_abi10 &&
            m.profile == key.profile && m.descriptor_profile == key.profile &&
            m.descriptor_generation == key.generation &&
            m.descriptor_combo_len == key.words && m.descriptor_metric_id_len == 1 &&
            m.metric_values != nullptr && m.metric_value_capacity >= key.rows;
    }

public:
    void invalidate() noexcept {
        pending_ = {};
        scores_ = nullptr;
        direct_ = false;
    }

    // A validated handle enters the outer v2 export once. Even an early
    // validation failure consumes the preceding opportunity. A delegated
    // table cannot take or publish one, even if it calls a typed helper.
    class Execution {
        SignedReplay& slot_;
    public:
        Execution(SignedReplay& slot, bool canonical) noexcept : slot_(slot) {
            if (!canonical) slot_.invalidate();
            slot_.direct_ = canonical;
        }
        Execution(const Execution&) = delete;
        Execution& operator=(const Execution&) = delete;
        ~Execution() {
            if (slot_.direct_) slot_.invalidate();  // begin() was never reached
        }
    };

    struct Attempt {
        Key producer{};
        bool reuse = false;
    };

    // Only after the ordinary route, shape, descriptor and result validation.
    // The existing immutable generation identifies the combination and metric
    // words. Check their interpretation and the ordered partition against
    // the saved native layout BEFORE any preparation can refresh that layout.
    template<class Matrix, class SamePartition>
    Attempt begin(const Matrix& m, const GafimeLaunchProtocol& p,
                  uint64_t rows, uint64_t capacity, SamePartition same_partition) noexcept {
        const Key previous = pending_;
        const void* scores = scores_;
        const bool direct = direct_;
        invalidate();

        if (!direct || m.legacy_abi10 || !m.content_valid || capacity != 1 ||
            !rows || rows > UINT32_MAX) return {};
        const uint64_t generation = p.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT];
        const uint32_t profile = m.profile;
        if ((profile != GAFIME_PRECISION_FP32 && profile != GAFIME_PRECISION_MIXED &&
             profile != GAFIME_PRECISION_FP64) ||
            !generation || !(p.flags & GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL) ||
            (p.flags & GAFIME_LAUNCH_FLAG_GRAPH) || p.permutations.permutation_count ||
            p.rank.top_k != 1 || p.rank.include_ties || p.rank.descending > 1 ||
            p.family_count != 1 || !p.chunk_count || !p.chunks || !p.combo_indices.len ||
            p.metric_ids.len != 1 || !p.metric_ids.ptr) return {};

        const uint32_t metric = p.metric_ids.ptr[0];
        if (p.rank.primary_metric != metric ||
            (metric != GAFIME_METRIC_PEARSON && metric != GAFIME_METRIC_SPEARMAN)) return {};
        for (uint32_t i = 0; i < p.chunk_count; ++i) {
            const auto& chunk = p.chunks[i];
            if (chunk.family != GAFIME_FAMILY_CONTINUOUS ||
                chunk.arity == 0 || chunk.arity > 5) return {};
        }
        const Key key{generation, p.combo_indices.len, rows, profile, metric, p.flags};
        if (p.rank.descending == 1) return {key, false};
        return {{}, previous == key && scores == m.metric_values &&
                    resident(m, key) && same_partition()};
    }

    // No reads of caller metadata after output begins. Only a completed
    // descending call can offer its column to the next ascending selector.
    template<class Matrix>
    void finish(const Matrix& m, const Attempt& attempt, int status) noexcept {
        if (status == GAFIME_STATUS_OK && resident(m, attempt.producer)) {
            pending_ = attempt.producer;
            scores_ = m.metric_values;
        }
    }
};

}  // namespace gafime_gpu

#endif
