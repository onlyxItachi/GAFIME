// TG33. Warm transport experiment, bounded to TG31's mixed MI96 fixtures.
#pragma once
#include "cuda_mi_prefix_workspace.cuh"
#include <new>

namespace tag_study::prefix {
enum class Via { Device, Copy, Mapped };
struct Request {
    const Case& data;
    const Resident& oracle;
};

class Delivery {
    // One spare double at either end. Only [1,D] may be written by CUDA.
    struct Packet {
        double words[max_draws + 1];
    };
    struct Slot {
        Packet* p = nullptr;
        explicit Slot(unsigned flags) {
            void* raw = nullptr;
            cu(cudaHostAlloc(&raw, sizeof(Packet), flags));
            p = ::new (raw) Packet{};
        }
        Slot(const Slot&) = delete;
        Slot& operator=(const Slot&) = delete;
        ~Slot() {
            if (p) {
                (void)cudaStreamSynchronize(nullptr);
                (void)cudaFreeHost(p);
            }
        }
        void close() { cu(cudaFreeHost(std::exchange(p, nullptr))); }

        static constexpr double poison = -0x1.234p+20;
        void reset() { std::fill_n(p->words, max_draws + 1, poison); }
        void guards(unsigned written) const {
            for (unsigned i = 0; i <= max_draws; ++i)
                if (!i || i > written) check(p->words[i] == poison, "host slot overwrite");
        }
    };

    Request states[2];
    Workspace w;
    Slot pinned{cudaHostAllocDefault}, mapped{cudaHostAllocMapped};
    double* alias = nullptr;

    // Private routes accept only finite MI responses. For this subset the
    // public metric_extremeness is the identity, including either zero sign.
    static void finite(const Request& s) {
        for (const auto* v : {&s.data.x, &s.data.means, &s.data.targets})
            for (float x : *v) check(std::isfinite(x), "nonfinite fixture");
        for (const auto* v : {&s.oracle.observed, &s.oracle.scores, &s.oracle.maxima})
            for (double x : *v) check(std::isfinite(x) && x >= 0., "invalid MI");
    }

    // Gate only. Public Resident::gate checks the identical score replay
    // against separate eager and graph-requested calls for each prefix.
    void prefix(const Resident& r, unsigned draws) const {
        for (std::size_t j = 0; j < w.hits.size(); ++j) {
            unsigned expected = 0;
            for (unsigned d = 0; d < draws; ++d) expected += r.maxima[d] >= r.thresholds[j];
            check(w.hits[j] == expected &&
                  gafime_gpu_abi::permutation_pvalue<double>(w.hits[j], draws) ==
                      double(expected + 1) / double(draws + 1), "prefix correction");
        }
    }

public:
    Delivery(Request a, Request b, Policy policy)
        : states{a, b}, w(a.data, a.oracle, policy) {
        const auto g = null_shape(b.data, b.oracle);
        check(w.g.rows == g.rows && w.g.cols == g.cols && w.g.arity == g.arity &&
              w.g.count == g.count && w.g.draws == g.draws &&
              a.oracle.ids == b.oracle.ids && a.data.combos == b.data.combos &&
              !std::memcmp(a.data.x.data(), b.data.x.data(), w.x.bytes()) &&
              !std::memcmp(a.data.means.data(), b.data.means.data(), w.means.bytes()) &&
              std::memcmp(a.data.targets.data(), b.data.targets.data(), g.rows * sizeof(float)),
              "expected one family, two different targets");
        finite(a);
        finite(b);
        void* addr = nullptr;
        cu(cudaHostGetDevicePointer(&addr, mapped.p, 0));
        check(addr && reinterpret_cast<std::uintptr_t>(addr) % alignof(double) == 0,
              "mapped result alias");
        alias = static_cast<double*>(addr) + 1;
    }

    std::size_t pinned_bytes() const { return w.pinned_bytes() + 2 * sizeof(Packet); }
    std::size_t device_bytes() const { return w.device_bytes(); }
    void close() {
        cu(cudaStreamSynchronize(nullptr));
        mapped.close();
        pinned.close();
        w.close();
    }

    // Gate-only instrumentation uses the last request's actual labels.
    std::uint64_t audit(unsigned state, const std::vector<Audit>& expected) {
        check(state < 2, "audit state");
        return w.audit_loaded(expected, states[state].oracle.scores);
    }

    Reading run(Via via, unsigned state, bool gate, bool inspect_upload = false) {
        check(state < 2, "request state");
        const auto& [data, r] = states[state];
        const unsigned draws = w.g.draws, rows = w.g.rows;
        if (gate) {
            w.invalidate(13 * unsigned(via) + state);
            std::memset(w.bank.p, 0xff, w.targets.bytes());
        }
        pinned.reset();
        mapped.reset();
        std::fill(w.hits.begin(), w.hits.end(), UINT32_MAX);
        std::fill(w.p.begin(), w.p.end(), Slot::poison);
        const bool device = via == Via::Device;
        auto* const out = via == Via::Mapped ? alias : w.maxima.p;
        const double* const host = (via == Via::Mapped ? mapped.p : pinned.p)->words + 1;

        const auto start = Clock::now();
        build_nulls(w.bank.p, data.targets.data(), rows, draws, true);
        __asm__ __volatile__("" : : "r"(w.bank.p) : "memory");
        const auto ready = Clock::now();
        if (device) {
            w.observations.put(r.thresholds);
            cu(cudaMemsetAsync(w.counts.p, 0, w.counts.bytes(), nullptr));
        }
        cu(cudaMemcpyAsync(w.targets.p, w.bank.p, w.targets.bytes(), cudaMemcpyHostToDevice, nullptr));
        w.score(LeanSwap);
        for (unsigned d = 0; d < draws; ++d) {
            cu(w.k->selected_metric_max(w.result.p + d*w.g.count, w.g.count, w.metric.p, 1,
                                        out + d, w.policy, nullptr));
            if (device) {
                cu(w.k->accumulate_exceedances(out + d, w.metric.p, 1, w.observations.p,
                                               w.observations.n, w.counts.p, w.policy, nullptr));
                if (gate) {
                    w.counts.get(w.hits);
                    prefix(r, d+1);
                }
            }
        }
        if (device) {
            w.counts.get(w.hits);
        } else {
            if (via == Via::Copy)
                cu(cudaMemcpyAsync(pinned.p->words + 1, out, w.maxima.bytes(),
                                   cudaMemcpyDeviceToHost, nullptr));
            cu(cudaStreamSynchronize(nullptr));
            std::fill(w.hits.begin(), w.hits.end(), 0u);
            for (unsigned d = 0; d < draws; ++d) {
                const double maximum = host[d];
                for (std::size_t j = 0; j < w.hits.size(); ++j)
                    w.hits[j] += maximum >= r.thresholds[j];
                if (gate) prefix(r, d+1);
            }
        }
        for (std::size_t j = 0; j < w.hits.size(); ++j)
            w.p[j] = gafime_gpu_abi::permutation_pvalue<double>(w.hits[j], draws);
        __asm__ __volatile__("" : : "r"(w.p.data()) : "memory");
        const auto finish = Clock::now();

        check(w.hits == r.hits, "hit vector");
        detail::same(w.p, r.p, "corrected words");
        check(!std::memcmp(w.bank.p, data.targets.data()+rows, w.targets.bytes()),
              "generated bank");
        pinned.guards(via == Via::Copy ? draws : 0);
        mapped.guards(via == Via::Mapped ? draws : 0);
        if (!device)
            check(!std::memcmp(host, r.maxima.data(), w.maxima.bytes()), "returned maxima");
        w.result.get(w.score_copy);
        detail::same(w.score_copy, r.scores, "null scores");
        // Same post-clock copy traffic in all arms. The mapped route leaves
        // this device buffer unused, so its contents are not evidence there.
        w.maxima.get(w.max_copy);
        if (via != Via::Mapped) detail::same(w.max_copy, r.maxima, "device maxima");
        if (gate || inspect_upload) {
            std::vector<float> uploaded(w.targets.n);
            w.targets.get(uploaded);
            check(!std::memcmp(uploaded.data(), w.bank.p, w.targets.bytes()), "uploaded bank");
            if (device) {
                Values observed(w.observations.n);
                w.observations.get(observed);
                detail::same(observed, r.thresholds, "uploaded thresholds");
            }
        }
        return {elapsed(start, finish), elapsed(start, ready)};
    }
};
}  // namespace tag_study::prefix
