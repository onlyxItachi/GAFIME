#pragma once

#include "cuda_mi_draw_reference.hpp"
#include <array>
#include <type_traits>
#include <utility>

namespace {
namespace trial {

constexpr std::array methods{
    Arm::Abi, Arm::Graph, Arm::Native, Arm::Scalar, Arm::Stripe,
    Arm::Labels, Arm::Margin, Arm::Mask, Arm::Gather, Arm::Resident, Arm::Skip, Arm::Fold,
    Arm::Inv4, Arm::Inv8, Arm::Emit, Arm::EmitFold, Arm::Select4, Arm::Select8
};
constexpr std::array names{
    "abi", "graph", "native", "scalar", "stripe",
    "labels", "margin", "mask", "gather", "resident", "skip", "fold",
    "inv4", "inv8", "emit", "emit_fold", "select4", "select8"
};

// m = floor((B-1)/n), B=2^64, so 1 <= B-m*n <= n. For x<B,
// x*m/B is at most x/n and less than one below it. The quotient
// needs at most one correction. Keep the full remainder until then.
template<bool Select>
inline uint64_t reduce_draw(uint64_t x, uint64_t n, uint64_t m) {
    const auto q = uint64_t((__uint128_t(x) * m) >> 64);
    const uint64_t r = x - q * n;
    if constexpr (Select) {
        // Select either zero or n with an unsigned all-zero/all-one mask.
        return r - (n & (uint64_t{0} - uint64_t(r >= n)));
    }
    return r >= n ? r - n : r;
}

template<unsigned L, class F>
inline void each_draw(F&& f) {
    static_assert(L == 1 || L == 2 || L == 4 || L == 8);
    [&]<size_t... I>(std::index_sequence<I...>) {
        (f(std::integral_constant<unsigned, I>{}), ...);
    }(std::make_index_sequence<L>{});
}

template<class T, bool Pinned = false>
struct Buffer {
    T* data = nullptr;
    size_t size;
    explicit Buffer(size_t count) : size(count * sizeof(T)) {
        void* p = nullptr;
        checked(Pinned ? cudaMallocHost(&p, size) : cudaMalloc(&p, size), "workspace");
        data = static_cast<T*>(p);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if constexpr (Pinned) static_cast<void>(cudaFreeHost(data));
        else static_cast<void>(cudaFree(data));
    }
};

struct Time {
    uint64_t wall, admission, shuffle;
};

// Residency compares the *current* matrix and launch. Packed X tags and
// thresholds also need to match the observation that created this trial.
// The fixture owns a single matrix and exactly one immutable unary family.
struct ObservedInputs {
    uint64_t features, target, descriptor;
    Counts order;

    explicit ObservedInputs(const Resident& r)
        : features(r.matrix().feature_generation), target(r.matrix().target_generation),
          descriptor(r.matrix().descriptor_generation), order(r.descriptors) {}

    bool matches(const Resident& r) const {
        const auto& m = r.matrix();
        return m.feature_generation == features && m.target_generation == target &&
            m.descriptor_generation == descriptor && r.descriptors == order;
    }
};

struct Trial {
    Resident& r;
    const Reference& ref;
    Geometry g;
    size_t selected;
    Buffer<float, true> host;
    Buffer<uint8_t, true> bits;
    Buffer<unsigned, true> masks, ids;
    Bytes initial, scratch;
    Buffer<float> targets;
    Buffer<uint8_t> classes;
    Buffer<unsigned> indices;
    Buffer<Range> ranges;
    Buffer<uint8_t> tags, saved_tags;
    Buffer<unsigned> counts, saved_counts, words, joint;
    Buffer<double> scores, maxima, observations;
    Buffer<unsigned> hits;
    Counts actual;
    Values p;
    const ObservedInputs observed;
    uint64_t preparation;

    Trial(Resident& resident, const Reference& reference)
        : r(resident), ref(reference), g(ref.g), selected(ref.p.size()),
          host(g.ysize()), bits(g.ysize()), masks(g.words() * g.draws), ids(g.minority() * g.draws),
          initial(g.rows), scratch(8 * size_t(g.rows)), targets(g.ysize()), classes(g.ysize()),
          indices(g.minority() * g.draws), ranges(g.width), tags(g.xsize()), saved_tags(g.xsize()),
          counts(g.marginals()), saved_counts(g.marginals()), words(g.words() * g.draws),
          joint(g.table(Arm::Scalar)), scores(g.scores()), maxima(g.draws),
          observations(selected), hits(selected), actual(selected), p(selected),
          observed(r), preparation(0) {
        // This separate pair of buffers is never reused as writable scratch.
        // No work is in flight on entry, and each subsequent call synchronizes.
        require(reusable(), "workspace preconditions");
        const auto start = Clock::now();
        const auto built = prepare(Arm::Resident, g, buffers(Arm::Resident));
        const auto complete = cudaDeviceSynchronize();
        checked(built, "prepack immutable X");
        checked(complete, "prepack completion");
        preparation = elapsed(start, Clock::now());
        equal_bits(ref.tags, read_back<uint8_t>(saved_tags.data, g.xsize()), "saved X tags");
        equal_bits(ref.marginal, read_back<unsigned>(saved_counts.data, g.marginals()), "saved counts");
    }

    ~Trial() { static_cast<void>(cudaDeviceSynchronize()); }

    Buffers buffers(Arm a) const {
        const auto& m = r.matrix();
        const bool keep = a == Arm::Resident;
        const void* y = gather(a) ? static_cast<void*>(indices.data) : static_cast<void*>(classes.data);
        return {static_cast<const float*>(m.features), m.combo_indices, y, ranges.data,
            keep ? saved_tags.data : tags.data, keep ? saved_counts.data : counts.data,
            words.data, joint.data, scores.data};
    }

    // Extra live device payload for one trial route, excluding the loaded
    // matrix, runtime overhead and the other preallocated control arms.
    size_t live(Arm a) const {
        if (a == Arm::Abi || a == Arm::Graph) return 0;
        size_t n = scores.size + maxima.size + observations.size + hits.size + g.transfer(a);
        if (!compact(a)) return n;
        if (a != Arm::Resident) n += ranges.size;
        return n + (labels(a) ? tags.size : 0) + (margin(a) ? counts.size : 0)
            + (gather(a) || host_mask(a) ? 0 : words.size) + sizeof(unsigned) * g.table(a);
    }

    size_t allocated() const {
        return targets.size + classes.size + indices.size + ranges.size + tags.size + saved_tags.size
            + counts.size + saved_counts.size + words.size + joint.size + scores.size + maxima.size
            + observations.size + hits.size;
    }

    // One terminal position per stream, one shared inverse per n.
    // No extra RNG draws and no persistent table.
    template<unsigned L, bool Audit, bool Select>
    void masks_at(unsigned first) {
        std::array<uint64_t, L> states;
        std::array<uint8_t*, L> slots;
        std::array<unsigned*, L> out;
        each_draw<L>([&](auto i) {
            const unsigned d = first + i;
            states[i] = mix_permutation_seed(r.base.permutations.seed, d, false);
            slots[i] = scratch.data() + size_t(i) * g.rows;
            std::copy(initial.begin(), initial.end(), slots[i]);
            out[i] = masks.data + size_t(d) * g.words();
        });
        for (unsigned n = g.rows; n;) {
            const unsigned w = (n - 1) / 32;
            std::array<unsigned, L> packed{};
            do {
                const unsigned pos = n - 1;
                const uint64_t m = n > 1 ? UINT64_MAX / n : 0;
                each_draw<L>([&](auto i) {
                    const uint64_t x = n > 1 ? splitmix64_next(&states[i]) : 0;
                    const auto j = reduce_draw<Select>(x, n, m);
                    if constexpr (Audit) require(j == x % n, "bounded draw index");
                    packed[i] |= unsigned(slots[i][j]) << (pos % 32);
                    slots[i][j] = slots[i][pos];
                });
            } while (--n % 32);
            each_draw<L>([&](auto i) { out[i][w] = packed[i]; });
        }
    }

    template<bool Audit, bool Select>
    void groups(Arm a) {
        unsigned d = 0;
        if (a == Arm::Inv8 || a == Arm::Select8) {
            for (; d + 8 <= g.draws; d += 8) masks_at<8, Audit, Select>(d);
        }
        for (; d + 4 <= g.draws; d += 4) masks_at<4, Audit, Select>(d);
        if (d + 2 <= g.draws) {
            masks_at<2, Audit, Select>(d);
            d += 2;
        }
        if (d < g.draws) masks_at<1, Audit, Select>(d);
    }

    template<bool Audit>
    void across_draws(Arm a) {
        if (select_bits(a)) groups<Audit, true>(a);
        else groups<Audit, false>(a);
    }

    void make_bank(Arm a) {
        const auto& source = r.matrix().target_host_f32;
        if (compact(a)) {
            for (unsigned i = 0; i < g.rows; ++i) initial[i] = source[i] == 1.f;
        }
        if (interleaved(a)) return across_draws<false>(a);
        for (unsigned d = 0; d < g.draws; ++d) {
            uint64_t state = mix_permutation_seed(r.base.permutations.seed, d, false);
            const auto off = size_t(d) * g.rows;
            if (a == Arm::Native) {
                auto* out = host.data + off;
                std::copy(source.begin(), source.end(), out);
                for (unsigned n = g.rows; n > 1; --n) {
                    std::swap(out[n-1], out[bounded_random(&state, n)]);
                }
            } else if (host_mask(a)) {
                // Same final-position observation as in the sparse variant.
                // Descend in blocks of at most 32, clearing the ragged tail.
                std::copy(initial.begin(), initial.end(), scratch.begin());
                auto* out = masks.data + size_t(d) * g.words();
                for (unsigned n = g.rows; n > 0;) {
                    const unsigned word = (n - 1) / 32;
                    unsigned bits_out = 0;
                    do {
                        const auto j = bounded_random(&state, n);
                        --n;
                        bits_out |= unsigned(scratch[j]) << (n % 32);
                        scratch[j] = scratch[n];
                    } while (n % 32);
                    out[word] = bits_out;
                }
            } else if (!gather(a)) {
                auto* out = bits.data + off;
                std::copy(initial.begin(), initial.end(), out);
                for (unsigned n = g.rows; n > 1; --n) {
                    std::swap(out[n-1], out[bounded_random(&state, n)]);
                }
            } else if (emit(a)) {
                // The caller proved minority > 0. Write the next available
                // slot unconditionally. Only advance it for minority items.
                std::copy(initial.begin(), initial.end(), scratch.begin());
                auto* out = ids.data + size_t(d) * g.minority();
                unsigned emitted = 0;
                for (unsigned n = g.rows; n > 0 && emitted < g.minority(); --n) {
                    const auto j = bounded_random(&state, n);
                    out[emitted] = n - 1;
                    emitted += scratch[j] == g.side();
                    scratch[j] = scratch[n - 1];
                }
                require(emitted == g.minority(), "early minority mass");
            } else {
                // After a Fisher-Yates step the selected item is final at
                // n-1. Emit that position, then only preserve the prefix.
                std::copy(initial.begin(), initial.end(), scratch.begin());
                auto* out = ids.data + size_t(d) * g.minority();
                unsigned emitted = 0;
                for (unsigned n = g.rows; n > 0; --n) {
                    const auto j = bounded_random(&state, n);  // n=1 consumes no draw.
                    if (scratch[j] == g.side()) {
                        require(emitted < g.minority(), "minority capacity");
                        out[emitted++] = n-1;
                    }
                    scratch[j] = scratch[n-1];
                }
                require(emitted == g.minority(), "minority mass");
            }
        }
    }

    // Check every retained label and both compact axes outside the timer.
    void audit(Arm a) const {
        if (a == Arm::Native) {
            equal_bits(ref.bank, read_back<float>(targets.data, g.ysize()), "shuffled target");
            return;
        }
        const auto b = buffers(a);
        const auto table = read_back<unsigned>(b.joint, g.table(a));
        if (labels(a)) equal_bits(ref.tags, read_back<uint8_t>(b.tags, g.xsize()), "X tags");
        if (margin(a)) equal_bits(ref.marginal,
            read_back<unsigned>(b.counts, g.marginals()), "global X histogram");
        for (size_t j = 0; j < g.scores() * bins; ++j) {
            if (margin(a)) {
                // The independent marginal plus the selected count determine
                // both cells, including cases where zero is the minority.
                require(table[j] == ref.joint[2*j + g.side()] &&
                    table[j] <= ref.marginal[j % g.marginals()], "minority cell");
            } else {
                require(table[2*j] == ref.joint[2*j] && table[2*j+1] == ref.joint[2*j+1], "joint");
            }
        }
        if (gather(a)) {
            const auto rows = read_back<unsigned>(indices.data, g.minority() * g.draws);
            size_t pos = 0;
            for (unsigned d = 0; d < g.draws; ++d) {
                for (unsigned n = g.rows; n > 0; --n) {
                    if (ref.bank[size_t(d) * g.rows + n-1] == float(g.side())) {
                        require(rows.at(pos++) == n-1, "minority address");
                    }
                }
            }
            require(pos == rows.size(), "address count");
        } else {
            Counts expected_masks(g.words() * g.draws);
            for (unsigned d = 0; d < g.draws; ++d) {
                for (unsigned i = 0; i < g.rows; ++i) {
                    if (ref.bank[size_t(d) * g.rows + i] == 1.f)
                        expected_masks[d * g.words() + i/32] |= 1u << (i%32);
                }
            }
            equal_bits(expected_masks, read_back<unsigned>(words.data, expected_masks.size()),
                "target masks or tail");
        }
    }

    bool reusable() const { return reusable_for(observed); }

    bool reusable_for(const ObservedInputs& saved) const {
        GafimePrecisionLaunchProtocol p{};
        p.abi_version = GAFIME_PRECISION_ABI_VERSION;
        p.profile = GAFIME_PRECISION_MIXED;
        p.base = &r.base;
        const auto& m = r.matrix();
        return r.base.permutations.permutation_count == g.draws &&
            r.admits() && descriptors_resident(&m, &p) && saved.matches(r);
    }

    // Avoid stale answers across arms. A skipped gather write must still
    // produce an in-range address so the audit itself cannot cause an OOB.
    void poison_targets(Arm a) {
        if (gather(a)) {
            size_t pos = 0;
            for (unsigned d = 0; d < g.draws; ++d) {
                for (unsigned n = g.rows; n; --n) {
                    if (ref.bank[size_t(d) * g.rows + n-1] == float(g.side())) {
                        require(pos < g.minority() * g.draws, "poison capacity");
                        ids.data[pos++] = n == 1 ? 1u : 0u;
                    }
                }
            }
            require(pos == g.minority() * g.draws, "poison mass");
            checked(cudaMemcpy(indices.data, ids.data, ids.size, cudaMemcpyHostToDevice),
                "poison address list");
        } else if (host_mask(a)) {
            std::fill_n(masks.data, size_t(g.words()) * g.draws, UINT32_MAX);
            for (unsigned d = 0; d < g.draws; ++d) {
                for (unsigned i = 0; i < g.rows; ++i) {
                    if (ref.bank[size_t(d) * g.rows + i] == 1.f)
                        masks.data[d * g.words() + i/32] ^= 1u << (i%32);
                }
            }
            checked(cudaMemcpy(words.data, masks.data, masks.size, cudaMemcpyHostToDevice),
                "poison mask words");
        }
    }

    Time run(Arm a, bool full) {
        auto& m = r.matrix();
        const auto& k = *m.kernels;
        Time result{};
        std::fill(p.begin(), p.end(), -1.);
        if (a == Arm::Abi || a == Arm::Graph) {
            const auto graph = m.graph_exec;
            result.wall = r.native(g.draws, a == Arm::Graph, ref.thresholds, p);
            if (a == Arm::Graph) require(graph && graph == m.graph_exec, "warm graph lost");
            equal_bits(ref.hits, read_back<unsigned>(m.significance_exceedance_counts, selected),
                "public hit count");
        } else {
            if (full) {
                // Poison before the live interval. Do not poison immutable packed X.
                checked(cudaMemset(scores.data, 0xff, scores.size), "poison scores");
                checked(cudaMemset(joint.data, 0xff, joint.size), "poison joint");
                checked(cudaMemset(tags.data, 0xff, tags.size), "poison X");
                checked(cudaMemset(counts.data, 0xff, counts.size), "poison marginals");
                checked(cudaMemset(words.data, 0xff, words.size), "poison Y");
                poison_targets(a);
                checked(cudaDeviceSynchronize(), "poison complete");
            }
            const auto start = Clock::now();
            require(reusable(), "unsupported reuse");
            const auto admitted = Clock::now();
            make_bank(a);
            const auto built = Clock::now();
            checked(cudaMemcpy(observations.data, ref.thresholds.data(), observations.size,
                cudaMemcpyHostToDevice), "observed thresholds");
            checked(cudaMemsetAsync(hits.data, 0, hits.size, nullptr), "clear hits");
            if (a == Arm::Native) {
                checked(cudaMemcpyAsync(targets.data, host.data, host.size,
                    cudaMemcpyHostToDevice, nullptr), "native bank");
                for (unsigned d = 0; d < g.draws; ++d) {
                    checked(k.mutual_info(m.features, targets.data + size_t(d) * g.rows, m.column_means,
                        m.combo_indices, g.rows, 1, 0, g.width, 1, 0, bins,
                        scores.data + d * g.width, m.launch_policy, nullptr), "native fixed MI");
                }
            } else {
                const auto b = buffers(a);
                if (gather(a)) checked(cudaMemcpyAsync(indices.data, ids.data, ids.size,
                    cudaMemcpyHostToDevice, nullptr), "address upload");
                else if (host_mask(a)) checked(cudaMemcpyAsync(words.data, masks.data, masks.size,
                    cudaMemcpyHostToDevice, nullptr), "mask upload");
                else checked(cudaMemcpyAsync(classes.data, bits.data, bits.size,
                    cudaMemcpyHostToDevice, nullptr), "class upload");
                if (a != Arm::Resident) checked(prepare(a, g, b), "build X");
                checked(score(a, g, b), "compact score");
            }
            // Same full-family max and inclusive count kernels for all custom arms.
            for (unsigned d = 0; d < g.draws; ++d) {
                checked(k.selected_metric_max(scores.data + d * g.width, g.width, m.metric_ids, 1,
                    maxima.data + d, m.launch_policy, nullptr), "full family maximum");
                checked(k.accumulate_exceedances(maxima.data + d, m.metric_ids, 1,
                    observations.data, selected, hits.data, m.launch_policy, nullptr), "maxT hits");
            }
            checked(cudaMemcpy(actual.data(), hits.data, hits.size, cudaMemcpyDeviceToHost), "hit readback");
            for (size_t i = 0; i < selected; ++i) {
                p[i] = gafime_gpu_abi::permutation_pvalue<double>(actual[i], g.draws);
            }
            const auto stop = Clock::now();
            result = {elapsed(start, stop), elapsed(start, admitted), elapsed(admitted, built)};
            equal_bits(ref.hits, actual, "private hits");
            equal_bits(ref.scores, read_back<double>(scores.data, g.scores()), "private score bits");
            equal_bits(ref.maxima, read_back<double>(maxima.data, g.draws), "private max bits");
            if (full) audit(a);
        }
        equal_bits(ref.p, p, "corrected p-values");
        if (full) r.verify_target();
        return result;
    }
};

}  // namespace trial
}  // namespace
