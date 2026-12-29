#pragma once

// Source-only fixture. As in cuda_descriptor_state_test.cu, include the
// unmodified launcher so the test can inspect the last null after restoration.
// Adapted from cuda_pearson_bank_abi.hpp at 77f6f2e49d0e243be8fa6855c6091dd3e8de205b.
// Link cuda_mi_draw_device.cu separately, never a second launcher or kernel TU.
#include "cuda_mi_draw_bank.hpp"
#include "../../../src/cuda/precision_launcher.cu"
#include "../../../src/common/precision_abi_smoke_adapter.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>
#include <bit>
#include <string_view>
#include <stdexcept>
#include <string>

namespace {
namespace trial {
using namespace mi_bank;

using Clock = std::chrono::steady_clock;
using Values = std::vector<double>;
using Counts = std::vector<uint32_t>;
using Bytes = std::vector<unsigned char>;
namespace smoke = gafime_precision_smoke;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void checked(cudaError_t code, const char* what) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
    }
}

void abi(int status, const char* what) {
    if (status != GAFIME_STATUS_OK) {
        throw std::runtime_error(std::string(what) + ": status " + std::to_string(status));
    }
}

uint64_t elapsed(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
}

template <typename T>
void equal_bits(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
    require(a.size() == b.size() &&
        std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0, what);
}

template <typename T>
std::vector<T> read_back(const void* device, size_t count) {
    std::vector<T> host(count);
    checked(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost),
        "read back for validation");
    return host;
}

enum class Kind { Spread, Skew, Boundary, Hidden };

struct Case {
    const char* name;
    Geometry shape;
    Kind kind;
    uint64_t seed = 201;
};

// Check-only shapes may specify 96 bins directly through the ABI even when
// the ordinary small-sample planner would choose a lower template.
constexpr Case controls[] = {
    {"tie", {8192, 3, 3, 4096}, Kind::Hidden},
    {"edge", {8193, 8, 3, 4097}, Kind::Boundary, 0x100000000c9ull},
    {"one", {73729, 4, 3, 1}, Kind::Skew},
    {"inverse", {73729, 4, 3, 73728}, Kind::Skew},
};
constexpr Case workloads[] = {
    {"short", {81923, 8, 3, 40961}, Kind::Spread},
    {"narrow", {131077, 8, 15, 65538}, Kind::Spread},
    {"wide", {131077, 48, 3, 65538}, Kind::Spread},
    {"balanced", {81923, 48, 15, 40961}, Kind::Spread},
    {"sparse", {81923, 48, 15, 320}, Kind::Spread},
    {"skew", {81923, 48, 15, 76803}, Kind::Skew},
};

unsigned ones_in(const std::vector<float>& y) {
    unsigned ones = 0;
    for (float v : y) {
        const unsigned word = std::bit_cast<uint32_t>(v);
        if (word == 0x3f800000u) ++ones;
        else if (word & 0x7fffffffu) return UINT32_MAX;
    }
    return ones;
}

struct Input {
    Case test;
    std::vector<float> x, y;
    explicit Input(Case s) : test(s) {
        const auto g = s.shape;
        require(g.eligible() && g.width >= 3, "fixture shape");
        y.resize(g.rows);
        x.resize(g.xsize());
        // Distribute the two labels deterministically, preserving both zero signs.
        unsigned acc = 0;
        for (unsigned i = 0; i < g.rows; ++i) {
            acc += g.ones;
            y[i] = acc >= g.rows ? 1.f : ((i >> 1) & 1u ? -0.f : 0.f);
            if (acc >= g.rows) acc -= g.rows;
        }
        require(ones_in(y) == g.ones, "class mass");
        auto hidden = y;
        uint64_t state = mix_permutation_seed(s.seed, 0, false);
        for (unsigned r = g.rows; r > 1; --r) {
            std::swap(hidden[r - 1], hidden[bounded_random(&state, r)]);
        }
        uint64_t rng = s.seed ^ 0x367cd4a62a91c413ull;
        for (unsigned i = 0; i < g.rows; ++i) {
            auto* row = x.data() + size_t(i) * g.width;
            for (unsigned c = 0; c < g.width; ++c) {
                unsigned value = splitmix64_next(&rng) >> 57;
                row[c] = (s.kind == Kind::Skew && value < 120) ? 0.f : float(value);
            }
            row[0] = y[i];
            if (s.kind == Kind::Hidden) {
                row[1] = hidden[i];
                row[2] = 0;
            } else if (s.kind == Kind::Boundary) {
                require(g.width == 8, "boundary shape");
                row[1] = (i & 1u) ? std::numeric_limits<float>::min() :
                    2.f * std::numeric_limits<float>::min();
                row[2] = (i & 1u) ? std::numeric_limits<float>::max() :
                    -std::numeric_limits<float>::max();
                row[3] = i % 3 ? -0.f : 0.f;
                row[4] = (i % 2 ? 2.f : 1.f) * std::numeric_limits<float>::denorm_min();
                row[5] = i % 4 == 0 ? 0.f : (i % 4 == 1 ? 1.f :
                    std::nextafter(0.5f, i % 4 == 2 ? 0.f : 1.f));
                row[6] = i == g.rows-1 ? 1.f : 0.f;
            }
        }
    }
};

struct Owner {
    GafimeGpuMatrix handle{};
    ~Owner() {
        if (handle) static_cast<void>(gafime_gpu_matrix_free_v2(handle));
    }
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
};

struct Resident {
    Owner owner;
    const Input& input;
    Counts descriptors;
    std::vector<uint64_t> ids;
    uint32_t metric = GAFIME_METRIC_MUTUAL_INFO;
    GafimeArityChunk chunk{};
    GafimeLaunchProtocol base{};
    GafimeNumericLaunchProtocol protocol{};
    Values observed;
    Bytes original_stats;

    PrecisionCudaMatrix& matrix() const {
        return *static_cast<PrecisionCudaMatrix*>(owner.handle);
    }

    explicit Resident(const Input& in) : input(in), descriptors(in.test.shape.width), ids(in.test.shape.width) {
        const auto s = input.test.shape;
        std::iota(descriptors.begin(), descriptors.end(), 0u);
        if (in.test.kind == Kind::Boundary) std::reverse(descriptors.begin(), descriptors.end());
        chunk.arity = 1;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        chunk.combo_count = chunk.descriptor_count = s.width;
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_CUDA;
        base.max_arity = base.family_count = base.chunk_count = 1;
        base.n_samples = s.rows;
        base.n_features = s.width;
        base.chunks = &chunk;
        base.metric_ids = {&metric, 1};
        base.combo_indices = {descriptors.data(), descriptors.size()};
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 1;
        base.permutations.seed = in.test.seed;
        protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
        protocol.struct_size = sizeof(protocol);
        protocol.route = smoke::route_for_profile(GAFIME_PRECISION_MIXED);
        protocol.base = &base;

        GafimeNumericMatrixDesc desc{};
        desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
        desc.struct_size = sizeof(desc);
        desc.route = protocol.route;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = s.rows;
        desc.cols = desc.row_stride = s.width;
        desc.bytes = input.x.size() * sizeof(float);
        abi(gafime_gpu_matrix_alloc_v2(0, &desc, &owner.handle), "allocate");
        const auto x = smoke::const_view(GAFIME_DTYPE_F32, input.x.data(), input.x.size());
        const auto y = smoke::const_view(GAFIME_DTYPE_F32, input.y.data(), input.y.size());
        abi(gafime_gpu_matrix_upload_v2(owner.handle, &protocol.route, &x, &y, s.rows, s.width),
            "upload");
        observed = execute();
        const auto& m = matrix();
        require(admits() && m.kernels->mutual_info && m.kernels->result_bytes == sizeof(double) &&
            m.launch_policy.threads_per_block == threads, "requires mixed MI96 on 256 threads");
        original_stats = read_back<unsigned char>(m.target_stats, m.kernels->target_stats_bytes);
    }

    bool admits() const {
        const auto& m = matrix();
        const auto g = input.test.shape;
        return g.eligible() && m.content_valid && m.features_are_finite && m.target_is_finite &&
            !m.legacy_abi10 && m.profile == GAFIME_PRECISION_MIXED &&
            base.flags == GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL && base.rank.top_k == 0 &&
            base.permutations.seed == input.test.seed &&
            base.permutations.target_offsets.len == 0 &&
            (base.permutations.permutation_count == 0 ||
                base.permutations.permutation_count == g.draws) &&
            base.chunk_count == 1 && base.chunks == &chunk && chunk.arity == 1 &&
            chunk.family == GAFIME_FAMILY_CONTINUOUS &&
            chunk.combo_count == g.width && chunk.descriptor_count == g.width &&
            chunk.descriptor_offset == 0 && descriptors.size() == g.width &&
            base.combo_indices.ptr == descriptors.data() &&
            base.combo_indices.len == g.width && base.metric_ids.ptr == &metric &&
            base.metric_ids.len == 1 && metric == GAFIME_METRIC_MUTUAL_INFO &&
            mi_bins_for_chunk(&base, chunk) == bins &&
            m.rows == g.rows && m.cols == g.width && m.target_host_f32.size() == g.rows &&
            ones_in(m.target_host_f32) == g.ones;
    }

    Values execute() {
        const auto n = descriptors.size();
        Counts combos(n), ranks(n), families(n), flags(n);
        Values scores(n);
        base.permutations.permutation_count = 0;
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        GafimeNumericResultTable table{};
        table.abi_version = GAFIME_PRECISION_ABI_VERSION;
        table.struct_size = sizeof(table);
        table.max_arity = table.metric_count = 1;
        table.capacity = n;
        table.combo_indices = combos.data();
        table.ranks = ranks.data();
        table.families = families.data();
        table.candidate_ids = ids.data();
        table.row_flags = flags.data();
        table.metric_values = smoke::mutable_view(GAFIME_DTYPE_F64, scores.data(), n);
        abi(gafime_gpu_execute_v2(owner.handle, &protocol, &table), "execute observations");
        require(table.row_count == n && combos == descriptors, "observed family");
        for (size_t i = 0; i < n; ++i) {
            require(ids[i] == i && std::isfinite(scores[i]) && scores[i] >= 0. && scores[i] <= 1.,
                "invalid observed score");
        }
        return scores;
    }

    // Only the public permutation call is inside this timing boundary.
    uint64_t native(uint32_t draws, bool graph, const Values& thresholds, Values& p) {
        require(thresholds.size() == p.size() && p.size() <= ids.size(), "selection shape");
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
            (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        base.permutations.permutation_count = draws;
        GafimeNumericSignificanceTable table{};
        table.abi_version = GAFIME_PRECISION_ABI_VERSION;
        table.struct_size = sizeof(table);
        table.metric_count = 1;
        table.row_count = p.size();
        table.candidate_ids = ids.data();
        table.observed_metric_values = smoke::const_view(
            GAFIME_DTYPE_F64, thresholds.data(), thresholds.size());
        table.p_values = smoke::mutable_view(GAFIME_DTYPE_F64, p.data(), p.size());
        const auto start = Clock::now();
        const int status = gafime_gpu_permutation_pvalues_v2(owner.handle, &protocol, &table);
        const auto ns = elapsed(start, Clock::now());
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        abi(status, "native significance");
        if (graph) require(matrix().graph_valid && matrix().graph_has_target_copy,
            "missing permutation graph");
        return ns;
    }

    void verify_target() const {
        const auto& m = matrix();
        require(m.content_valid && m.target_stats_profile == GAFIME_PRECISION_MIXED,
            "invalid restored resident state");
        equal_bits(input.y, m.target_host_f32, "host target changed");
        equal_bits(input.y, read_back<float>(m.target, input.y.size()), "device target changed");
        equal_bits(original_stats, read_back<unsigned char>(m.target_stats, original_stats.size()),
            "cached target statistics changed");
    }
};

}  // namespace trial
}  // namespace
