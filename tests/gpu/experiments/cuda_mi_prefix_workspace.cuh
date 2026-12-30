// Warm, fixed-family, single-metric controlled comparison. No production dispatch.
#pragma once
#include "cuda_mi_tag_device.cuh"
#include "cuda_mi_tag_host.hpp"
#include "cuda_mi_prefix_cases.hpp"
#include "cuda_mi_prefix_payload.hpp"
#include "../../../src/common/gpu_abi_impl.hpp"

namespace tag_study::prefix {
using Clock = std::chrono::steady_clock;
using Policy = gafime_cuda_v1::CudaKernelLaunchPolicy;
using Values = std::vector<double>;
using Counts = std::vector<std::uint32_t>;
constexpr unsigned arms = 8;
enum Arm : unsigned { Eager, Graph, Native, Grid, Recount, Lean, GridSwap, LeanSwap };
constexpr std::array<const char*, arms> names{
    "eager", "graph", "native", "grid", "recount", "lean", "grid_swap", "lean_swap"
};

struct Pinned {
    float* p = nullptr;
    explicit Pinned(std::size_t n) {
        check(n && n <= max_rows * (max_draws-1), "target bank size");
        cu(cudaHostAlloc(&p, n * sizeof(float), cudaHostAllocDefault));
    }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() {
        if (p) {
            // If a later launch fails, a previous asynchronous transfer
            // can still be reading the host bank on the default stream.
            (void)cudaStreamSynchronize(nullptr);
            (void)cudaFreeHost(p);
        }
    }
    void close() { cu(cudaFreeHost(std::exchange(p, nullptr))); }
};

inline std::uint64_t elapsed(Clock::time_point a, Clock::time_point b) {
    const auto count = std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    check(count > 0, "empty clock interval");
    return std::uint64_t(count);
}

struct Reading {
    std::uint64_t request_ns;
    std::uint64_t shuffle_ns;
};

inline Shape null_shape(const Case& data, const Resident& r) {
    auto g = detail::validate(data, seed);
    --g.draws;
    check(!r.ids.empty() && r.ids.size() <= g.count &&
          r.scores.size() == g.draws * g.count &&
          r.maxima.size() == g.draws &&
          r.thresholds.size() == r.ids.size(), "null shape");
    return g;
}

inline bool eligible(GafimeSliceU64 offsets) {
    // Deliberately no private gather path, even for a true permutation.
    return offsets.len == 0 && offsets.ptr == nullptr;
}

class Workspace {
    friend class Delivery;  // TG33 reuses this private bank and its scoring path.
    // This executable constructs a single immutable case, its DSO resident
    // control, and a separate private copy. No pointer aliases DSO storage.
    const Case& data;
    const Resident& r;
    const Policy policy;
    const Shape g; // number of nulls only
    const gafime_cuda_v1::CudaPrecisionKernelSet* k;
    Buffer<float> x, means, targets;
    Buffer<unsigned> combos, metric, counts;
    Buffer<double> observations, result, maxima;
    Buffer<unsigned char> tags;
    Buffer<Axis> axes;
    Pinned bank;
    Values score_copy, max_copy, p;
    Counts hits;
    Data buffers;

    void score(Arm arm) const {
        if (arm == Native) {
            for (unsigned d = 0; d < g.draws; ++d) {
                cu(k->mutual_info(x.p, targets.p + d * g.rows, means.p, combos.p,
                        g.rows, g.arity, 0, g.count, 1, 0, bins,
                        result.p + d * g.count, policy, nullptr));
            }
            return;
        }
        const dim3 grid(g.count, g.draws);
        if (arm == Grid || arm == GridSwap) {
            scores<false, true, false><<<grid, threads>>>(g, buffers);
        } else {
            if (arm == Recount) {
                prepare<true><<<g.count + g.draws, threads>>>(g, buffers);
            } else {
                check(arm == Lean || arm == LeanSwap, "unknown score arm");
                prepare<false><<<g.count + g.draws, threads>>>(g, buffers);
            }
            cu(cudaGetLastError());
            // The lean producer does not write marginal bins. This specific
            // consumer always constructs both counts from the paired rows.
            scores<true, true, false><<<grid, threads>>>(g, buffers);
        }
        cu(cudaGetLastError());
    }

    void invalidate(unsigned pattern) {
        // Every host bank is regenerated on the clock. Use a bitwise
        // different finite/NaN control before the untimed gate.
        for (std::size_t j = 0; j < targets.n; ++j) {
            const unsigned w = std::bit_cast<unsigned>(data.targets[g.rows+j]) ^ (1u << 31);
            std::memcpy(bank.p+j, &w, sizeof(w));
        }
        targets.fill(0xff);
        result.fill(0xff);
        maxima.fill(0xff);
        observations.fill(0xff);
        counts.fill(0xff);
        tags.fill(pattern % bins);
        axes.fill(0);
        cu(cudaDeviceSynchronize());
    }

public:
    Workspace(const Case& input, const Resident& control, Policy policy)
        : data(input), r(control), policy(policy), g(null_shape(input, control)),
          k(gafime_cuda_v1::cuda_precision_kernel_set(GAFIME_PRECISION_MIXED)),
          x(data.x.size()), means(data.means.size()), targets(g.rows * g.draws),
          combos(data.combos.size()), metric(1), counts(r.ids.size()),
          observations(r.ids.size()), result(r.scores.size()), maxima(g.draws),
          tags(g.rows * (g.count + g.draws)), axes(g.count + g.draws), bank(targets.n),
          score_copy(result.n), max_copy(maxima.n), p(counts.n), hits(counts.n),
          buffers{x.p, means.p, targets.p, combos.p, tags.p, axes.p, result.p, nullptr} {
        check(k && policy.threads_per_block == threads, "mixed launch");
        x.put(data.x);
        means.put(data.means);
        combos.put(data.combos);
        metric.put({GAFIME_METRIC_MUTUAL_INFO});
        cu(cudaDeviceSynchronize());
    }

    std::size_t pinned_bytes() const { return targets.bytes(); }
    std::size_t label_bytes() const { return tags.bytes() + axes.bytes(); }
    std::size_t device_bytes() const {
        return x.bytes() + means.bytes() + targets.bytes() + combos.bytes() +
            metric.bytes() + counts.bytes() + observations.bytes() + result.bytes() +
            maxima.bytes() + label_bytes();
    }
    // Even when estimator correction floors every score to zero, check
    // the paired counts in an instrumented specialization outside timing.
    // 'expected' includes the observation, while the private bank does not.
    std::uint64_t audit_lean(const std::vector<Audit>& expected) {
        run(Lean, true);
        return audit_loaded(expected, r.scores);
    }

private:
    // Inspect the currently loaded axes without rebuilding the target bank.
    std::uint64_t audit_loaded(const std::vector<Audit>& expected, const Values& expected_scores) {
        Buffer<Audit> records(result.n);
        std::vector<Audit> actual(result.n);
        records.fill(255);
        Data traced = buffers;
        traced.audit = records.p;
        result.fill(255);
        scores<true, true, true><<<dim3(g.count, g.draws), threads>>>(g, traced);
        cu(cudaGetLastError());
        result.get(score_copy);
        records.get(actual);
        records.release();
        detail::same(score_copy, expected_scores, "instrumented lean scores");
        std::uint64_t hash = basis;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto& v = actual[i];
            const auto& e = expected.at(g.count + i);
            check(v.route == e.route && v.paired == e.paired &&
                  v.x_active == e.x_active && v.y_active == e.y_active &&
                  v.joint == e.joint, "instrumented lean counts");
            hash = (hash ^ v.joint) * prime;
        }
        return hash;
    }

public:
    void close() {
        cu(cudaDeviceSynchronize());
        bank.close();
        axes.release(); tags.release();
        maxima.release(); result.release(); observations.release();
        counts.release(); metric.release(); combos.release();
        targets.release(); means.release(); x.release();
    }

    // TG32 changes only the producer of this private, disjoint pinned bank.
    // All trial producers share the same measured request and scoring code.
    using Producer = void (*)(float*, const float*, unsigned, unsigned);

    Reading run(Arm arm, bool gate, GafimeSliceU64 offsets = {}, Producer produce = nullptr) {
        check(!produce || arm == LeanSwap, "trial shuffle requires lean scoring");
        check(eligible(offsets), "private schedule excludes explicit offsets");
        if (arm == Eager || arm == Graph) return {r.run(arm == Graph), 0};
        if (gate) invalidate(unsigned(arm) * 13);
        const auto start = Clock::now();
        if (produce) {
            produce(bank.p, data.targets.data(), g.rows, g.draws);
            __asm__ __volatile__("" : : "r"(bank.p) : "memory");
        } else {
            build_nulls(bank.p, data.targets.data(), g.rows, g.draws,
                        arm == GridSwap || arm == LeanSwap);
        }
        const auto ready = Clock::now();
        observations.put(r.thresholds);
        cu(cudaMemsetAsync(counts.p, 0, counts.bytes(), nullptr));
        cu(cudaMemcpyAsync(targets.p, bank.p, targets.bytes(), cudaMemcpyHostToDevice, nullptr));
        score(arm);
        for (unsigned d = 0; d < g.draws; ++d) {
            cu(k->selected_metric_max(result.p + d*g.count, g.count, metric.p, 1,
                maxima.p + d, policy, nullptr));
            cu(k->accumulate_exceedances(maxima.p + d, metric.p, 1, observations.p,
                observations.n, counts.p, policy, nullptr));
        }
        // All submissions use one stream. This synchronous readback also
        // ends use of the pinned bank. The original target was never changed.
        counts.get(hits);
        for (std::size_t j = 0; j < hits.size(); ++j)
            p[j] = gafime_gpu_abi::permutation_pvalue<double>(hits[j], g.draws);
        if (produce) __asm__ __volatile__("" : : "r"(p.data()) : "memory");
        const auto finish = Clock::now();
        check(hits == r.hits, "complete-family hits");
        detail::same(p, r.p, "p-value words");
        check(!std::memcmp(bank.p, data.targets.data()+g.rows, targets.bytes()),
              "shuffle bank drift");
        result.get(score_copy);
        maxima.get(max_copy);
        detail::same(score_copy, r.scores, "signed score words");
        detail::same(max_copy, r.maxima, "maxT words");
        if (gate) {
            std::vector<float> device(targets.n);
            targets.get(device);
            check(!std::memcmp(device.data(), bank.p, targets.bytes()), "uploaded bank");
        }
        return {elapsed(start, finish), elapsed(start, ready)};
    }
};
}  // namespace tag_study::prefix
