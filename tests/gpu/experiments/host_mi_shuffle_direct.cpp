// L36. Standalone Linux host control for TG32's four-draw selector.
#include "cuda_mi_prefix_shuffle.hpp"
#include <ctime>
#include <iostream>
#include <sched.h>

namespace {
using namespace tag_study;
using namespace tag_study::prefix;
using shuffle::Word;
constexpr unsigned panels[]{8197, 131083};
constexpr unsigned ways = 4;
constexpr unsigned draws = 4;

void need(bool ok, const char* reason) {
    if (!ok) throw std::logic_error(reason);
}

// Keep TG32's group entry, seed, initial each_draw, copies and descending
// bounds. Replace only the inner each_draw with four direct lane calls.
template<bool Audit>
[[gnu::noinline]] void direct4(float* bank, const float* y, unsigned rows, unsigned first) {
    std::array<Word, 4> state;
    std::array<float*, 4> out;
    mi_draw::each_draw<4>([&](auto i) {
        const Word d = first + i;
        state[i] = seed ^ (d * 0xD1B54A32D192ED03ull) ^ 0xA5A5A5A59E3779B9ull;
        out[i] = bank + d * rows;
        std::memcpy(out[i], y, rows * sizeof(float));
    });
    for (unsigned end = rows; end > 1; --end) {
        const Word m = UINT64_MAX / end;
        auto lane = [&](auto i) {
            const Word x = tag_cases::step(state[i]);
            const Word j = mi_draw::reduce_draw<true>(x, end, m);
            if constexpr (Audit) {
                const Word start = 0xa5a5a5a59e377970ull ^ (Word(first+i)*0xd1b54a32d192ed03ull);
                const Word ref = start + Word(rows-end+1)*0x9e3779b97f4a7c15ull;
                Word z = (ref ^ (ref >> 30)) * 0xbf58476d1ce4e5b9ull;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                z ^= z >> 31;
                need(state[i] == ref && x == z && j == z % end, "direct stream or index");
            }
            shuffle::exchange_words(out[i] + end - 1, out[i] + j);
        };
        lane(std::integral_constant<unsigned, 0>{});
        lane(std::integral_constant<unsigned, 1>{});
        lane(std::integral_constant<unsigned, 2>{});
        lane(std::integral_constant<unsigned, 3>{});
    }
}

struct Arm { const char* name; shuffle::Producer group; unsigned width; };
template<bool Audit>
constexpr Arm arms[ways] = {
    {"select4", shuffle::group<4, true, Audit>, 4},
    {"control4", shuffle::group<4, true, Audit>, 4},
    {"direct4", direct4<Audit>, 4},
    {"select2", shuffle::group<2, true, Audit>, 2},
};

void produce(const Arm& arm, float* bank, const float* y, unsigned rows) {
    for (unsigned d = 0; d < draws; d += arm.width) arm.group(bank, y, rows, d);
}

// Same one-float page skew, guards, word sequence and gather oracle as L34.
struct Buffer {
    std::vector<float> owner;
    float* p;
    unsigned n;
    explicit Buffer(unsigned size) : owner(size + 2048, -3.f), n(size) {
        const auto off = reinterpret_cast<std::uintptr_t>(owner.data()) % 4096;
        p = owner.data() + (4096-off)/sizeof(float) + 1;
    }
    void guard() const { need(p[-1] == -3.f && p[n] == -3.f, "canary"); }
    Word hash() const {
        Word h = basis;
        for (unsigned i = 0; i < n; ++i)
            h = (h ^ std::bit_cast<std::uint32_t>(p[i])) * prime;
        return h;
    }
};

struct Fixture {
    Buffer y, bank;
    std::vector<float> source, expected;
    explicit Fixture(unsigned n) : y(n), bank(n*draws), source(n), expected(n*draws) {
        constexpr std::uint32_t special[]{
            0, 0x80000000u, 1, 0x80000001u, 0x7f800000u, 0xff800000u,
            0x7fc01234u, 0xffc05678u, 0x7f800001u, 0x00800000u
        };
        for (unsigned i = 0; i < n; ++i) {
            const std::uint32_t word = i < std::size(special) ? special[i] : 0x3f800000u | i;
            std::memcpy(source.data()+i, &word, sizeof(word));
        }
        std::memcpy(y.p, source.data(), n*sizeof(float));
        build_nulls(expected.data(), y.p, n, draws, false);
    }
    void poison() { std::fill_n(bank.p, bank.n, -1.f); }
    void validate() const {
        y.guard();
        bank.guard();
        need(!std::memcmp(source.data(), y.p, y.n*sizeof(float)), "changed input");
        need(!std::memcmp(expected.data(), bank.p, bank.n*sizeof(float)), "wrong bank");
    }
};

void check() {
    shuffle::representation_control();
    need(arms<false>[0].group == arms<false>[1].group, "A/A identity");
    for (unsigned n : {2u, 3u, 67u, 512u, 513u, panels[0], panels[1]}) {
        Fixture f(n);
        for (const auto* set : {arms<true>, arms<false>}) {
            for (unsigned a = 0; a < ways; ++a) {
                f.poison();
                produce(set[a], f.bank.p, f.y.p, n);
                f.validate();
            }
        }
    }
    std::cout << "PASS L36 streams, indices, target words and guards\n";
}

Word ticks(clockid_t clock) {
    timespec ts{};
    need(clock_gettime(clock, &ts) == 0, "clock read");
    return Word(ts.tv_sec)*1000000000ull + Word(ts.tv_nsec);
}
struct Sample { Word wall, cpu; };

[[gnu::noinline]] void noop(float*, const float*, unsigned, unsigned) {
    __asm__ __volatile__("" : : : "memory");
}
constexpr Arm empty{"empty", noop, 4};

[[gnu::noinline]] Sample timed(const Arm& arm, Fixture& f) {
    __asm__ __volatile__("" : : "r"(f.bank.p), "r"(f.y.p) : "memory");
    const Word cpu = ticks(CLOCK_THREAD_CPUTIME_ID);
    const Word wall = ticks(CLOCK_MONOTONIC_RAW);
    __asm__ __volatile__("" : : : "memory");
    produce(arm, f.bank.p, f.y.p, f.y.n);
    __asm__ __volatile__("" : : "r"(f.bank.p), "r"(f.y.p) : "memory");
    const Word stop = ticks(CLOCK_MONOTONIC_RAW);
    const Word end = ticks(CLOCK_THREAD_CPUTIME_ID);
    need(stop > wall && end > cpu, "clock order");
    return {stop-wall, end-cpu};
}

int pinned_cpu() {
    cpu_set_t mask{};
    const int cpu = sched_getcpu();
    need(cpu >= 0 && cpu < CPU_SETSIZE && !sched_getaffinity(0, sizeof(mask), &mask) &&
         CPU_COUNT(&mask) == 1 && CPU_ISSET(cpu, &mask), "single pinned CPU required");
    return cpu;
}

void bench(unsigned launch) {
    const int cpu = pinned_cpu();
#ifdef __clang__
    constexpr auto compiler = "clang";
#elif defined(__GNUC__)
    constexpr auto compiler = "gcc";
#else
#error "Use Clang or GCC for this host control"
#endif
    std::cout << "{\"study\":\"L36\",\"compiler\":\"" << compiler << "\",\"launch\":" << launch
              << ",\"cpu\":" << cpu << ",\"arms\":[";
    for (unsigned a = 0; a < ways; ++a)
        std::cout << (a ? ",\"" : "\"") << arms<false>[a].name << '"';
    std::cout << "]}\n";
    for (unsigned k = 0; k < 2; ++k) {
        const unsigned n = panels[k ^ ((launch ^ (launch >> 2)) & 1u)];
        Fixture f(n);
        std::array<Sample, 8> calibration{};
        for (unsigned i = 0; i < 4; ++i) calibration[i] = timed(empty, f);
        // Four Williams squares. The leading duplicate primes each row
        // so each measured arm has all four predecessors equally often.
        constexpr unsigned order[]{0, 0, 1, 3, 2};
        struct Entry { unsigned arm; Sample time; };
        std::array<Entry, 16*std::size(order)> samples{};
        unsigned cursor = 0;
        for (unsigned row = 0; row < 16; ++row) {
            for (unsigned offset : order) {
                const unsigned a = (launch + row + row/4 + offset) % ways;
                f.poison();
                samples[cursor++] = {a, timed(arms<false>[a], f)};
                f.validate();
            }
        }
        for (unsigned i = 4; i < 8; ++i) calibration[i] = timed(empty, f);
        f.validate();
        need(cpu == pinned_cpu(), "CPU changed");
        std::cout << "{\"rows\":" << n << ",\"draws\":4,\"input_fnv\":" << f.y.hash()
                  << ",\"result_fnv\":" << f.bank.hash() << ",\"empty\":[";
        for (unsigned i = 0; i < calibration.size(); ++i)
            std::cout << (i ? ",[" : "[") << calibration[i].wall << ',' << calibration[i].cpu << ']';
        std::cout << "],\"samples\":[";
        for (unsigned i = 0; i < samples.size(); ++i) {
            const auto& e = samples[i];
            std::cout << (i ? ",[" : "[") << e.arm << ',' << e.time.wall << ',' << e.time.cpu << ']';
        }
        std::cout << "]}\n";
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "check") check();
    else {
        need(argc == 3 && std::string(argv[1]) == "bench", "check | bench LAUNCH");
        const std::string launch(argv[2]);
        need(launch.size() == 1 && launch[0] >= '0' && launch[0] <= '7', "launch 0..7");
        bench(unsigned(launch[0] - '0'));
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& ex) {
    std::cerr << "host direct: " << ex.what() << '\n';
    return 1;
}
