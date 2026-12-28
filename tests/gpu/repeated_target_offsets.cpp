// Device 0, linked CUDA or ROCm payload. Build with -std=c++20 -Isrc/common
// and -DGAFIME_OFFSET_BACKEND=GAFIME_BACKEND_CUDA (or GAFIME_BACKEND_ROCM).
// The ABI accepts in-range offsets with replacement. Only a bijection is
// guaranteed to preserve the original target moments.
#include "precision_abi_smoke_adapter.hpp"
#ifdef GAFIME_TEST_CUDA_OFFSETS
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace gafime_precision_smoke;
constexpr uint32_t backend = GAFIME_OFFSET_BACKEND;
static_assert(backend == GAFIME_BACKEND_CUDA || backend == GAFIME_BACKEND_ROCM);
constexpr uint32_t cols = 2;
constexpr uint32_t columns[]{0, 1};
constexpr uint64_t ids[]{0, 1};

// Orthogonal unit-sign columns X, Z. Original y = 2X + Z has Syy=20.
// Every sum, mean and centered product for these bijections is exact in
// binary32. A fresh upload and a cached permutation therefore see the same
// moments even though re-reducing arbitrary permuted data can change bits.
enum Draw { original, swap_axes, weak, narrow, negative, wide, flat, invalid };
constexpr uint64_t offsets[][4]{
    {0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 2, 1},
    {1, 1, 2, 2},  // X. Using old Syy misses a perfect hit.
    {2, 1, 2, 1},  // -Z. The other column alone wins the absolute maximum.
    {0, 2, 3, 3},  // Syy=24, Sxy=8. Old Syy creates a false inclusive tie.
    {2, 2, 2, 2},  // Constant. Neither observed threshold is reached.
    {0, 1, 2, 4},
};

void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

void check(int rc, const char* what, int expected = GAFIME_STATUS_OK) {
    if (rc != expected) {
        std::fprintf(stderr, "%s returned %d, expected %d\n", what, rc, expected);
        throw std::runtime_error(what);
    }
}

template <uint32_t Profile, uint32_t rows = 4>
struct Probe {
    static constexpr bool legacy = Profile == 0;
    using S = std::conditional_t<Profile == GAFIME_PRECISION_FP64, double, float>;
    using R = std::conditional_t<legacy || Profile == GAFIME_PRECISION_FP32, float, double>;
    using Grid = std::array<R, 4>;  // X Pearson, X R2, Z Pearson, Z R2
    static constexpr uint32_t result_type = sizeof(R) == 4 ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64;
    static constexpr S x[]{-1, -1, -1, 1, 1, -1, 1, 1}, y[]{-3, -1, 1, 3};

    struct Owner {
        GafimeGpuMatrix handle{};
        Owner() {
            std::conditional_t<legacy, GafimeMatrixDesc, GafimePrecisionMatrixDesc> desc{};
            desc.abi_version = legacy ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
            desc.layout = GAFIME_MATRIX_ROW_MAJOR;
            desc.dtype = sizeof(S) == 4 ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64;
            desc.rows = rows;
            desc.cols = desc.row_stride = cols;
            desc.bytes = rows * cols * sizeof(S);
            if constexpr (legacy) {
                check(gafime_gpu_matrix_alloc(0, &desc, &handle), "legacy alloc");
            } else {
                desc.profile = Profile;
                check(matrix_alloc(0, &desc, &handle), "alloc");
            }
        }
        Owner(const Owner&) = delete;
        Owner& operator=(const Owner&) = delete;
        ~Owner() { if (handle) close(); }

        int close() {
            const auto owned = handle;
            handle = nullptr;
            if constexpr (legacy) {
                gafime_gpu_matrix_free(owned);
                return GAFIME_STATUS_OK;
            }
            return matrix_free(owned);
        }

        void upload(Draw draw) {
            static_assert(rows == 4);
            S target[rows];
            for (uint32_t i = 0; i < rows; ++i) target[i] = y[offsets[draw][i]];
            upload(x, target);
        }

        void upload(const S* features, const S* target) {
            if constexpr (legacy) {
                check(gafime_gpu_matrix_upload(handle, features, target, rows, cols), "legacy upload");
            } else {
                check(matrix_upload(handle, route_for_profile(Profile).storage_dtype,
                                    features, target, rows, cols), "upload");
            }
        }
    };

    uint32_t metrics[2]{GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2};
    GafimeArityChunk chunk{};
    GafimeLaunchProtocol base{};
    GafimePrecisionLaunchProtocol typed{};
    Grid reference[invalid]{};

    Probe() {
        chunk.arity = 1;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        chunk.combo_count = chunk.descriptor_count = cols;
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = backend;
        base.max_arity = base.family_count = base.chunk_count = 1;
        base.n_samples = rows;
        base.n_features = cols;
        base.combo_indices = {columns, cols};
        base.metric_ids = {metrics, 2};
        base.chunks = &chunk;
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 1;
        typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
        typed.profile = Profile;
        typed.base = &base;
    }

    void request(bool graph) {
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
            (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
    }

    Grid score(const Owner& owner, bool graph) {
        request(graph);
        Grid grid;
        grid.fill(-99);
        uint32_t combo[cols], rank[cols], family[cols], flags[cols];
        uint64_t candidate[cols];
        for (uint32_t i = 0; i < cols; ++i) {
            combo[i] = rank[i] = family[i] = flags[i] = UINT32_MAX;
            candidate[i] = UINT64_MAX;
        }
        std::conditional_t<sizeof(R) == 4, GafimeResultTable, GafimeResultTableF64> out{};
        out.abi_version = sizeof(R) == 4 ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
        out.max_arity = 1;
        out.capacity = cols;
        out.metric_count = 2;
        out.combo_indices = combo;
        out.metric_values = grid.data();
        out.ranks = rank;
        out.families = family;
        out.candidate_ids = candidate;
        out.row_flags = flags;
        if constexpr (legacy) check(gafime_gpu_execute(owner.handle, &base, &out), "legacy score");
        else check(execute(owner.handle, &typed, &out, result_type), "score");
        const bool expect_graph = graph &&
            (backend == GAFIME_BACKEND_CUDA || !base.permutations.permutation_count);
        require(out.row_count == cols &&
                out.flags == (expect_graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u), "score shape");
        for (uint32_t i = 0; i < cols; ++i) {
            require(combo[i] == i && rank[i] == i && family[i] == chunk.family &&
                    candidate[i] == i && flags[i] == 0, "score metadata");
        }
        return grid;
    }

    void fresh_scores() {
        Owner fresh;
        const double a = 1 / std::sqrt(5.0), b = 1 / std::sqrt(6.0);
        const double expected[][2]{{2*a, a}, {a, 2*a}, {0, a}, {1, 0}, {0, -1}, {2*b, b}, {0, 0}};
        for (Draw d : {original, swap_axes, weak, narrow, negative, wide, flat}) {
            fresh.upload(d);
            reference[d] = score(fresh, false);
            for (uint32_t c = 0; c < cols; ++c) {
                const double r = expected[d][c];
                const double tol = sizeof(R) == 4 ? 1e-6 : 1e-13;
                require(std::abs(reference[d][2*c] - r) <= tol &&
                        std::abs(reference[d][2*c+1] - r*r) <= tol, "fresh Pearson or R2");
            }
        }
        check(fresh.close(), "fresh free");
    }

    Grid significance(const Owner& owner, const Grid& observed,
                      const std::vector<uint64_t>& order, bool graph, int& status) {
        request(graph);
        base.permutations.permutation_count = static_cast<uint32_t>(order.size() / rows);
        base.permutations.target_offsets = {order.data(), order.size()};
        Grid actual;
        actual.fill(-99);
        std::conditional_t<sizeof(R) == 4, GafimePermutationSignificanceTable,
                           GafimePermutationSignificanceTableF64> out{};
        out.abi_version = sizeof(R) == 4 ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
        out.metric_count = 2;
        out.row_count = base.rank.top_k ? base.rank.top_k : cols;
        out.candidate_ids = ids;
        out.observed_metric_values = observed.data();
        out.p_values = actual.data();
        if constexpr (legacy) status = gafime_gpu_permutation_pvalues(owner.handle, &base, &out);
        else status = permutation_pvalues(owner.handle, &typed, &out, result_type);
        base.permutations = {};
        return actual;
    }

    void reduction_order(bool graph) {
        // The current four-row CUDA tree gives means 2 and 2.25 before
        // and after swapping the middle elements. The observed cross sum
        // is -2.5. Using the original mean gives -2.75 on the bijection
        // (a hit), while the shuffled mean gives -1.875 (a miss).
        // Require a hit with and without the preceding constant gather.
        const S a = std::ldexp(S{1}, sizeof(R) == 4 ? 25 : 54);
        const S features[]{0, 0, 0, 0, 0, 0, 1, 1}, target[]{a, -a, 9, 0};
        Owner owner;
        owner.upload(features, target);
        const auto observed = score(owner, graph);
        int status;
        const auto single = significance(owner, observed, {0, 2, 1, 3}, graph, status);
        check(status, "single bijection");
        const auto both = significance(owner, observed, {3, 3, 3, 3, 0, 2, 1, 3}, graph, status);
        check(status, "constant then bijection");
        for (size_t i = 0; i < observed.size(); ++i) {
            require(std::abs(observed[i]) > 0 && single[i] == R(1), "original target moments");
            require(both[i] == R(2) / R(3), "bijection reduction order");
        }
        require(score(owner, graph) == observed, "restore after constant then bijection");
        check(owner.close(), "free");
    }

    void transition(bool graph, const S (&features)[rows*cols], const S (&target)[rows],
                    const std::vector<uint64_t>& order, const char* name) {
        Owner owner;
        owner.upload(features, target);
        const auto observed = score(owner, graph);
        // Identical X columns. Compare each draw against its own ordinary
        // eager score, without prescribing a kernel-specific reduction tree.
        Grid expected{};
        Owner fresh;
        for (size_t k = 0; k < order.size(); k += rows) {
            S draw[rows];
            for (uint32_t i = 0; i < rows; ++i) draw[i] = target[order[k+i]];
            fresh.upload(features, draw);
            const auto slot = score(fresh, false);
            for (size_t i = 0; i < slot.size(); ++i) {
                if (std::abs(slot[i]) >= std::abs(observed[i])) ++expected[i];
            }
        }
        for (auto& p : expected) p = (p + 1) / R(order.size()/rows + 1);
        int status;
        const auto both = significance(owner, observed, order, graph, status);
        check(status, name);
        require(both == expected, name);
        require(score(owner, graph) == observed, "restore transition");
        check(fresh.close(), "fresh free");
        check(owner.close(), "free");
    }

    void cuda_transitions(bool graph) {
        reduction_order(graph);
        // Omit the only nonfinite value, preserving scale but changing
        // eligibility for the finite unary kernel.
        const S a = std::ldexp(S{1}, sizeof(R) == 4 ? 25 : 54);
        transition(graph, {0, 0, 0, 0, 1, 1, 1, 1},
                   {a, -a, 1, std::numeric_limits<S>::quiet_NaN()},
                   {0, 0, 0, 3, 2, 2, 0, 1}, "nonfinite to finite");
        // Cross the chunk scaling boundary in both directions, with
        // complete finite rows. The high example straddles exponent 120.
        const S high = std::ldexp(S{1}, 55);
        const S low = std::ldexp(S{1}, sizeof(S) == 4 ? -100 : -600);
        transition(graph, {0, 0, 1, 1, 1, 1, -2, -2},
                   {2*high, -high, high, std::ldexp(S{1}, sizeof(R) == 4 ? 30 : 1)},
                   {0, 0, 0, 0, 3, 1, 2, 3}, "scaled to ordinary");
        transition(graph, {-1, -1, -1, -1, 1, 1, 1, 1}, {-low, low, 0, 1},
                   {3, 3, 3, 3, 0, 0, 1, 1}, "ordinary to scaled");
    }

    void hidden_winner(bool graph) {
        static_assert(rows == 136);
        metrics[1] = GAFIME_METRIC_SPEARMAN;
        Owner owner;
        S x_rank[rows*cols], y_rank[rows];
        std::vector<uint64_t> order(2*rows);
        for (uint32_t i = 0; i < rows; ++i) {
            x_rank[2*i] = y_rank[i] = (i & 1) ? 1 : -1;
            x_rank[2*i+1] = (i & 2) ? 1 : -1;
            // Independent of both, then the hidden second column. Read
            // opposite signs from the end of word 0 and start of word 2.
            order[i] = (i & 4) ? 63 : 128;
            order[rows+i] = (i & 2) ? 63 : 128;
        }
        owner.upload(x_rank, y_rank);
        const auto observed = score(owner, graph);
        require(observed == Grid{1, 1, 0, 0}, "rank observations");
        base.permutations.permutation_count = 2;
        require(score(owner, graph) == observed, "pending schedule");
        base.permutations = {};
        require(score(owner, graph) == observed, "warm observed rank cache");
        base.rank = {1, GAFIME_METRIC_PEARSON, 1, 0, {}};
        int status;
        const auto selected = significance(owner, observed, order, graph, status);
        check(status, "ranked hidden");
        require(selected == Grid{R(2)/R(3), R(2)/R(3), -99, -99}, "ranked full-family maximum");
        base.rank = {};
        require(score(owner, graph) == observed, "rank restore");
        check(owner.close(), "free");
    }

    int run(const char* name, bool graph) {
        Owner owner;
        owner.upload(original);
        const auto observed = score(owner, graph);
        require(observed == reference[original], "observed");
        int failures = 0;
        const auto schedule = [&](const char* label, std::initializer_list<Draw> draws) {
            std::vector<uint64_t> order;
            Grid expected{};
            bool reject = false;
            for (Draw d : draws) {
                order.insert(order.end(), offsets[d], offsets[d] + rows);
                if (d == invalid) {
                    reject = true;
                    continue;
                }
                for (size_t i = 0; i < observed.size(); ++i) {
                    const size_t m = i % 2;
                    const R maximum = std::max(std::abs(reference[d][m]), std::abs(reference[d][2+m]));
                    if (maximum >= std::abs(observed[i])) ++expected[i];
                }
            }
            for (R& p : expected) p = reject ? R(-99) : (p + 1) / R(draws.size() + 1);
            int status;
            const auto actual = significance(owner, observed, order, graph, status);
            check(status, label, reject ? GAFIME_STATUS_INVALID_ARGUMENT : GAFIME_STATUS_OK);
            // Eager verification leaves a CUDA target-copy graph available to
            // the next schedule. Recheck observed capture at the end as well.
            const auto restored = score(owner, false);
            require(!std::memcmp(restored.data(), observed.data(), sizeof(R)*observed.size()), "restore");
            std::printf("%s %s %s rc=%d actual=%g,%g,%g,%g expected=%g,%g,%g,%g %s\n",
                        name, graph ? "G" : "E", label, status, actual[0], actual[1], actual[2],
                        actual[3], expected[0], expected[1], expected[2], expected[3],
                        actual == expected ? "PASS" : "FAIL");
            failures += actual != expected;
        };
        schedule("bijections", {swap_axes, weak, original});
        schedule("miss", {narrow});
        schedule("extra", {wide});
        schedule("mixed", {narrow, swap_axes, negative, weak, narrow, original, flat});
        schedule("reject", {narrow, swap_axes, invalid});
        schedule("reject-live-gather", {narrow, invalid});
        schedule("recover", {weak, original, swap_axes});
        schedule("repeat", {negative, original, narrow});
        require(score(owner, graph) == observed, "final score");
        check(owner.close(), "free");
        return failures;
    }
};

template <uint32_t Profile>
int exercise(const char* name) {
    Probe<Profile, 136> ranked;
    ranked.hidden_winner(false);
    ranked.hidden_winner(true);
    Probe<Profile> probe;
    probe.fresh_scores();
    if constexpr (backend == GAFIME_BACKEND_CUDA) {
        probe.cuda_transitions(false);
        probe.cuda_transitions(true);
    }
    int failures = probe.run(name, false);
    return failures + probe.run(name, true);
}
}  // namespace

int main() try {
#ifdef GAFIME_TEST_CUDA_OFFSETS
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::fprintf(stderr, "CUDA device unavailable for offset schedules\n");
        return 77;
    }
    require(status == cudaSuccess, "cudaGetDeviceCount");
#endif
    GafimeGpuDeviceInfo device{};
    GafimeGpuGraphCapability graph{};
    check(gafime_gpu_device_info(0, &device), "device");
    check(gafime_gpu_graph_capability(0, &graph), "graph capability");
    require(device.backend_kind == backend && graph.backend_kind == backend &&
            (device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) &&
            graph.graph_mode == GAFIME_GRAPH_STREAM_CAPTURE, "backend or graph capability");
    std::printf("backend=%u device=0 driver=%u runtime=%u\n", backend, device.driver_version,
                device.runtime_version);
    int failures = 0;
    if constexpr (backend == GAFIME_BACKEND_CUDA) failures += exercise<0>("legacy");
    failures += exercise<GAFIME_PRECISION_FP32>("fp32");
    failures += exercise<GAFIME_PRECISION_MIXED>("mixed");
    failures += exercise<GAFIME_PRECISION_FP64>("fp64");
    std::printf("schedule mismatches=%d\n", failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "offset check failed: %s\n", e.what());
    return 2;
}
