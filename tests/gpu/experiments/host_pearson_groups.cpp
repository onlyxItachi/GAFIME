// Standalone x86-64 control for cuda_pearson_groups. Never shipped as a backend.
// One target per packed column. All implementations read every active candidate.
#include "pearson_group_fixture.hpp"

#include <immintrin.h>

#if !defined(__x86_64__) || !(defined(__GNUC__) || defined(__clang__))
#error "Build this research control on x86-64 with GCC or Clang."
#endif

namespace {
constexpr unsigned words = kRows / 64;
static_assert(kGroups == 2 && kWidth == 32 && words == 16);
struct alignas(64) Column { Word v[words]; };
struct alignas(64) Stripe { Word v[words][8]; };
struct Dataset {
    Column x[kWidth], y[kDraws];
    Stripe tiles[kWidth / 8];
};

// The fixture has already been packed. Copy pairs of words as bytes to
// avoid type punning. Stripe padding is deliberately all ones in verification.
void load(Dataset& data) {
    static_assert(sizeof(data.x) == sizeof(kX) && sizeof(data.y) == sizeof(kY));
    std::memcpy(data.x, kX, sizeof(kX));
    std::memcpy(data.y, kY, sizeof(kY));
}

__attribute__((noinline)) void stripe(Dataset& data, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        for (unsigned w = 0; w < words; ++w)
            data.tiles[i / 8].v[w][i % 8] = data.x[i].v[w];
}

__attribute__((target("popcnt")))
unsigned pop(const Column& x, const Column& y) {
    unsigned n = 0;
    for (unsigned i = 0; i < words; ++i) n += __builtin_popcountll(x.v[i] & y.v[i]);
    return n;
}

using Kernel = void (*)(const Dataset&, const Plan&, unsigned, Result&);
template <bool Signed>
__attribute__((noinline, target("popcnt")))
void scalar(const Dataset& data, const Plan& p, unsigned draws, Result& result) {
    for (unsigned j = 0; j < draws; ++j) {
        unsigned hits[2]{};
        for (unsigned i = 0; i < p.width; ++i) {
            const unsigned g = i % kGroups;
            const int a = int(kRows * pop(data.x[i], data.y[j])) - int(p.center[g]);
            if constexpr (Signed) {
                const double s = (double(a) / kRows) / p.norm[g];
                hits[g] |= std::abs(std::clamp(s, -1., 1.)) >= p.q;
            } else {
                hits[g] |= unsigned(std::abs(a)) >= p.cuts[g];
            }
        }
        result.hit[2 * j] = hits[0];
        result.hit[2 * j + 1] = hits[1];
    }
}

#define GAFIME_GROUP_SIMD __attribute__((target("avx512f,avx512vpopcntdq")))
GAFIME_GROUP_SIMD unsigned horizontal(const Column& x, __m512i lo, __m512i hi) {
    const auto a = _mm512_popcnt_epi64(_mm512_and_si512(lo, _mm512_load_si512(x.v)));
    const auto b = _mm512_popcnt_epi64(_mm512_and_si512(hi, _mm512_load_si512(x.v + 8)));
    alignas(64) Word lanes[8];
    _mm512_store_si512(lanes, _mm512_add_epi64(a, b));
    unsigned n = 0;
    for (Word v : lanes) n += unsigned(v);
    return n;
}

GAFIME_GROUP_SIMD __attribute__((noinline))
void direct(const Dataset& data, const Plan& p, unsigned draws, Result& result) {
    for (unsigned j = 0; j < draws; ++j) {
        const auto lo = _mm512_load_si512(data.y[j].v);
        const auto hi = _mm512_load_si512(data.y[j].v + 8);
        unsigned hits[2]{};
        for (unsigned i = 0; i < p.width; ++i) {
            const unsigned g = i % kGroups;
            const int a = int(kRows * horizontal(data.x[i], lo, hi)) - int(p.center[g]);
            hits[g] |= unsigned(std::abs(a)) >= p.cuts[g];
        }
        result.hit[2 * j] = hits[0];
        result.hit[2 * j + 1] = hits[1];
    }
}

// Keep one 64-bit sum per column. The largest joint count is 1024.
// Four independent accumulation chains feed one comparison per stripe.
GAFIME_GROUP_SIMD __m512i intersections(const Stripe& tile, const Column& y) {
    __m512i counts[4]{};
    for (unsigned base = 0; base < words; base += 4) {
        for (unsigned k = 0; k < 4; ++k) {
            const auto x = _mm512_load_si512(tile.v[base + k]);
            const auto mask = _mm512_set1_epi64(static_cast<long long>(y.v[base + k]));
            const auto ones = _mm512_popcnt_epi64(_mm512_and_si512(x, mask));
            counts[k] = _mm512_add_epi64(counts[k], ones);
        }
    }
    return _mm512_add_epi64(_mm512_add_epi64(counts[0], counts[1]),
                            _mm512_add_epi64(counts[2], counts[3]));
}

GAFIME_GROUP_SIMD __attribute__((noinline))
void blocked(const Dataset& data, const Plan& p, unsigned draws, Result& result) {
    const auto center = _mm512_mask_blend_epi64(
        0xaa, _mm512_set1_epi64(p.center[0]), _mm512_set1_epi64(p.center[1]));
    const auto cut = _mm512_mask_blend_epi64(
        0xaa, _mm512_set1_epi64(p.cuts[0]), _mm512_set1_epi64(p.cuts[1]));
    for (unsigned j = 0; j < draws; ++j) {
        unsigned hits = 0;
        for (unsigned first = 0; first < p.width; first += 8) {
            const auto h = intersections(data.tiles[first / 8], data.y[j]);
            const auto a = _mm512_sub_epi64(_mm512_maskz_slli_epi64(0xff, h, 10), center);
            const auto distance = _mm512_maskz_abs_epi64(0xff, a);
            const unsigned active = (1u << std::min(8u, p.width - first)) - 1;
            hits |= active & _mm512_cmp_epu64_mask(distance, cut, _MM_CMPINT_GE);
        }
        result.hit[2 * j] = (hits & 0x55) != 0;
        result.hit[2 * j + 1] = (hits & 0xaa) != 0;
    }
}

GAFIME_GROUP_SIMD void verify_cells(const Dataset& data, const Supports& s) {
    const auto p = prepare(Cell, s, kCases[1]);
    for (unsigned j = 0; j < kDraws; ++j) {
        const auto lo = _mm512_load_si512(data.y[j].v);
        const auto hi = _mm512_load_si512(data.y[j].v + 8);
        for (unsigned first = 0; first < kWidth; first += 8) {
            alignas(64) Word values[8];
            _mm512_store_si512(values, intersections(data.tiles[first / 8], data.y[j]));
            for (unsigned l = 0; l < 8; ++l) {
                const unsigned i = first + l, g = i % kGroups;
                const unsigned h = pop(data.x[i], data.y[j]);
                require(h == values[l] && h == horizontal(data.x[i], lo, hi), "joint count");
                const int a = int(kRows * h) - int(p.center[g]);
                const double score = (double(a) / kRows) / p.norm[g];
                require(word(std::clamp(score, -1., 1.)) == kScores[j * kWidth + i],
                        "signed coefficient");
            }
        }
    }
}
#undef GAFIME_GROUP_SIMD

constexpr const char* strategies[] = {"cell", "cut", "direct", "stripe"};
constexpr Kernel routines[] = {scalar<true>, scalar<false>, direct, blocked};
using Ns = std::chrono::nanoseconds;

// The host compiler can defer even the final p-value division until printf
// after the end clock. Require every field to be available at the boundary.
// This is a compiler barrier on the x86 GNU/Clang control, not a CPU fence.
template <class T>
void materialize(const T& value) {
    __asm__ __volatile__("" : : "m"(value) : "memory");
}

// A correct intersection alone does not prove that the last active lane
// contributed to the group vote. Drive every prefix with its final column's
// represented score and its successor. Oracle scores come from the fixture.
void prefix_votes(Dataset& data, const Supports& s) {
    unsigned sole = 0;
    for (unsigned n = 2; n <= kWidth; ++n) {
        std::memset(data.tiles, 0xff, sizeof(data.tiles));
        stripe(data, n);
        for (unsigned j = 0; j < kDraws; ++j) {
            const auto score = [j](unsigned i) {
                return std::abs(real(kScores[j * kWidth + i]));
            };
            const double last = score(n - 1);
            for (double q : {last, std::nextafter(last, 2.)}) {
                Case c{};
                c.width = n;
                c.draws = j + 1;
                c.observed = word(q);
                unsigned expected[2]{};
                unsigned count = 0;
                for (unsigned d = 0; d <= j; ++d) {
                    double maximum = 0;
                    for (unsigned i = 0; i < n; ++i) {
                        const double v = std::abs(real(kScores[d * kWidth + i]));
                        if (v >= q)
                            expected[i % 2] |= 1u << d;
                        maximum = std::max(maximum, v);
                    }
                    count += maximum >= q;
                }
                for (unsigned a = 0; a < 4; ++a) {
                    Result result;
                    std::memset(&result, 0xff, sizeof(result));
                    const auto p = prepare(a == 0 ? Cell : Cut, s, c);
                    routines[a](data, p, c.draws, result);
                    const auto value = answer(c, result);
                    require(value.count == count &&
                            value.p == word((count + 1.) / (c.draws + 1.)), "prefix maxT");
                    for (unsigned g = 0; g < 2; ++g)
                        require(value.masks[g] == expected[g], "prefix vote");
                }
            }
            if (n == 9 && j == 1) {
                for (unsigned i = 0; i + 1 < n; i += 2)
                    require(score(i) < last, "last lane no longer decisive");
                ++sole;
            }
        }
    }
    require(sole == 1, "missing last-lane witness");
}

void request(const Dataset& data, const Supports& s, unsigned id, unsigned arm, int sweep) {
    const Case& c = kCases[id];
    Result out;
    std::memset(&out, 0xff, sizeof(out));
    const auto mode = arm == 0 ? Cell : Cut;
    auto fn = routines[arm];
    const auto begin = Clock::now();
    const auto plan = prepare(mode, s, c);
    materialize(plan);
    const auto ready = Clock::now();
    fn(data, plan, c.draws, out);
    const auto value = answer(c, out);
    materialize(value);
    const auto end = Clock::now();
    compare(c, mode, plan, value);
    if (id == 0) require(value.count == 0 && value.p == 0x3fa8618618618618ULL, "narrow tie");
    if (id == 1) require(value.count == 6 && value.p == 0x3fd5555555555555ULL, "wide tie");
    if (id == 4) require(value.count == 1 && value.p == 0x3ff0000000000000ULL, "overlap");
    if (sweep >= 0) {
        std::printf("{\"case\":%u,\"arm\":\"%s\",\"round\":%d,\"masks\":[%u,%u],"
                    "\"p\":\"%016llx\",\"plan_ns\":%lld,\"request_ns\":%lld}\n",
                    id, strategies[arm], sweep, value.masks[0], value.masks[1], value.p,
                    static_cast<long long>(std::chrono::duration_cast<Ns>(ready-begin).count()),
                    static_cast<long long>(std::chrono::duration_cast<Ns>(end-begin).count()));
    }
}

void study(bool bench, unsigned launch) {
    auto s = validate();
    Dataset data;
    load(data);
    stripe(data, kWidth);
    verify_cells(data, s);
    for (unsigned i = 0; i < kCasesCount; ++i) {
        std::memset(data.tiles, 0xff, sizeof(data.tiles));
        stripe(data, kCases[i].width);
        for (unsigned arm = 0; arm < 4; ++arm) request(data, s, i, arm, -1);
    }
    if (!bench) {
        prefix_votes(data, s);
        std::puts("PASS 640 joint counts and signed scores, 52 decisions, 4960 prefix comparisons");
        return;
    }
    for (unsigned offset = 0; offset < 2; ++offset) {
        const unsigned id = (offset + launch) % 2;
        const auto width = kCases[id].width;
        stripe(data, width);
        for (unsigned arm = 0; arm < 4; ++arm) request(data, s, id, arm, -1);
        for (unsigned round = 0; round < 24; ++round) {
            // Retiling is a separate cost for the stripe arm. Check all live
            // words after the interval to keep the full transform observable.
            std::memset(data.tiles, 0xff, sizeof(data.tiles));
            const auto a = Clock::now();
            stripe(data, width);
            materialize(data.tiles);
            const auto b = Clock::now();
            for (unsigned i = 0; i < width; ++i)
                for (unsigned w = 0; w < words; ++w)
                    require(data.tiles[i / 8].v[w][i % 8] == data.x[i].v[w], "stripe");
            std::printf("{\"case\":%u,\"round\":%u,\"stripe_ns\":%lld}\n", id, round,
                        static_cast<long long>(std::chrono::duration_cast<Ns>(b-a).count()));
            constexpr unsigned order[] = {0, 1, 3, 2};
            for (unsigned col = 0; col < 4; ++col) {
                const unsigned pos = (launch + round / 4) % 2 ? 3 - col : col;
                request(data, s, id, (order[pos] + launch + round) % 4, int(round));
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    const bool bench = argc == 3 && std::string_view(argv[1]) == "bench";
    require(bench || (argc == 2 && std::string_view(argv[1]) == "verify"),
            "host verify | host bench 0..7");
    if (bench) require(std::strlen(argv[2]) == 1 && argv[2][0] >= '0' && argv[2][0] <= '7',
                       "launch index");
    if (!__builtin_cpu_supports("popcnt") || !__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512vpopcntdq")) {
        std::fputs("Unavailable POPCNT or AVX512F/VPOPCNTDQ\n", stderr);
        return 77;
    }
    study(bench, bench ? unsigned(argv[2][0] - '0') : 0);
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
