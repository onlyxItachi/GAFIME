#ifndef GAFIME_PRECISION_GRAPH_HPP
#define GAFIME_PRECISION_GRAPH_HPP

#include "gafime_gpu_abi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace gafime_gpu {

// Private host snapshots. Metric slots select captured kernels and their
// output offsets. The device buffer address and a shape digest alone do
// not establish that the ordered slot sequence is unchanged.
class CapturedMetrics {
    static constexpr uint32_t kInline = 4;
    uint32_t count_ = 0;
    bool permutations_ = false;
    bool legacy_ = false;
    uint32_t local_[kInline]{};
    std::unique_ptr<uint32_t[]> wide_;

public:
    CapturedMetrics() = default;
    CapturedMetrics(const CapturedMetrics&) = delete;
    CapturedMetrics& operator=(const CapturedMetrics&) = delete;

    // Called only after ABI validation. Keep the four ordinary metrics
    // inline. Larger schedules (including duplicates) remain supported.
    // The launcher's capture path translates allocation failure.
    bool capture(const GafimeLaunchProtocol& protocol, bool legacy) {
        clear();
        const auto ids = protocol.metric_ids;
        if (!ids.ptr || !ids.len || ids.len > std::numeric_limits<uint32_t>::max() ||
            ids.len > std::numeric_limits<std::size_t>::max() / sizeof(uint32_t)) {
            return false;
        }
        const auto count = static_cast<uint32_t>(ids.len);
        wide_.reset(count > kInline ? new uint32_t[count] : nullptr);
        std::copy_n(ids.ptr, count, wide_ ? wide_.get() : local_);
        count_ = count;
        permutations_ = protocol.permutations.permutation_count != 0;
        legacy_ = legacy;
        return true;
    }

    bool matches(const GafimeLaunchProtocol& protocol, bool legacy) const noexcept {
        const auto ids = protocol.metric_ids;
        if (!count_ || ids.len != count_ || !ids.ptr || legacy_ != legacy ||
            permutations_ != (protocol.permutations.permutation_count != 0)) {
            return false;
        }
        const auto* first = wide_ ? wide_.get() : local_;
        return std::equal(first, first + count_, ids.ptr);
    }

    void clear() noexcept {
        count_ = 0;
        wide_.reset();
    }
};

// Both launchers supply the effective MI resolution and the current
// covariance policy, after refreshing the descriptor partition.
struct CapturedChunk {
    uint64_t descriptor_offset, combo_count;
    uint32_t arity, family, metric_mask, scaled_covariance, mi_bins;

    CapturedChunk(const GafimeArityChunk& chunk, uint32_t scaled, uint32_t bins) noexcept
        : descriptor_offset(chunk.descriptor_offset), combo_count(chunk.combo_count),
          arity(chunk.arity), family(chunk.family), metric_mask(chunk.metric_mask),
          scaled_covariance(scaled), mi_bins(bins) {}

    bool operator==(const CapturedChunk&) const = default;
};

}  // namespace gafime_gpu

#endif
