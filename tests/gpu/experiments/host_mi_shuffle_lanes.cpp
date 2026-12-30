// Host-only TG32 control. No payload link, CUDA calls or production dispatch.
#include "cuda_mi_prefix_shuffle.hpp"
#include <ctime>
#include <iostream>
#include <sched.h>
#ifdef GAFIME_L34_PMU
#include "host_mi_shuffle_perf.hpp"
#endif

namespace {
using namespace tag_study;
using namespace tag_study::prefix;
using shuffle::Word;
using States = std::array<Word, max_draws - 1>;
constexpr Word gamma_step = 0x9e3779b97f4a7c15ULL;
constexpr Word draw_step = 0xd1b54a32d192ed03ULL;
constexpr unsigned panels[] = {2049, 8197, 32771, 49157, 65536, 65537, 81923, 98317, 131072, 131083};
constexpr unsigned draws = 4;

void need(bool ok, const char* what) {
    if (!ok) throw std::logic_error(what);
}

// lW_aA uses W simultaneous streams per inner step. The task order keeps
// A draw buffers active over the same logical prefix before moving on.
struct Arm { const char* name; unsigned width, active; };
constexpr Arm arms[] = {
    {"l1_a1",1,1}, {"l1_a2",1,2}, {"l1_a4",1,4}, {"l2_a2",2,2},
    {"l2_a4",2,4}, {"l4_a4",4,4}, {"select2",2,0}, {"select4",4,0}
};
struct Task {
    unsigned first, lanes, high, low;
    bool operator==(const Task&) const = default;
};
using Plan = std::vector<Task>;

void schedule(Plan& plan, Arm a, unsigned n, unsigned d, unsigned tile) {
    plan.clear();
    if (!a.active) return;
    for (unsigned first = 0; first < d;) {
        unsigned live = a.active;
        while (live > d-first) live /= 2;
        const unsigned lanes = std::min(live, a.width);
        for (unsigned high = n; high > 1;) {
            const unsigned low = high - std::min(tile, high-1);
            for (unsigned i = first; i < first + live; i += lanes)
                plan.push_back({i, lanes, high, low});
            high = low;
        }
        first += live;
    }
}

// Independent closed form for each step. Unlike the candidate this uses
// an absolute stream offset and native unsigned remainder.
Word initial(unsigned draw) { return 0xa5a5a5a59e377970ULL ^ (Word(draw) * draw_step); }

template<unsigned L, bool Audit>
[[gnu::noinline]] void segment(float* bank, unsigned n, States& state, const Task& task) {
    std::array<Word, L> local;
    std::array<float*, L> out;
    mi_draw::each_draw<L>([&](auto i) {
        const unsigned d = task.first + i;
        local[i] = state[d];
        out[i] = bank + std::size_t(d) * n;
    });
    for (unsigned end = task.high; end > task.low; --end) {
        const Word reciprocal = UINT64_MAX / end;
        mi_draw::each_draw<L>([&](auto i) {
            const Word x = tag_cases::step(local[i]);
            const Word j = mi_draw::reduce_draw<true>(x, end, reciprocal);
            if constexpr (Audit) {
                const Word ref = initial(task.first+i) + Word(n - end + 1)*gamma_step;
                auto z = (ref ^ (ref >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= z >> 31;
                need(local[i] == ref && x == z && j == z % end, "stream or index");
            }
            shuffle::exchange_words(out[i] + end - 1, out[i] + j);
        });
    }
    mi_draw::each_draw<L>([&](auto i) { state[task.first+i] = local[i]; });
}

// For a given width there is only one non-audit inner function. No active
// width, tile size or panel flag is passed to it. Only task order changes.
template<bool Audit>
[[gnu::noinline]] void play(float* bank, unsigned n, States& state, const Plan& plan) {
    for (const auto& task : plan) {
        switch (task.lanes) {
        case 1: segment<1, Audit>(bank, n, state, task); break;
        case 2: segment<2, Audit>(bank, n, state, task); break;
        case 4: segment<4, Audit>(bank, n, state, task); break;
        default: throw std::logic_error("task width");
        }
    }
}

Word word_hash(const float* v, std::size_t count) {
    Word hash = basis;
    for (std::size_t i = 0; i < count; ++i)
        hash = (hash ^ std::bit_cast<std::uint32_t>(v[i])) * prime;
    return hash;
}

// Use a page boundary plus a whole float. Misalign cache lines without
// violating the C++ alignment of float. Every arm reuses these same pointers.
struct Storage {
    std::vector<float> owner;
    float* p;
    std::size_t size;
    explicit Storage(std::size_t length, unsigned skew)
        : owner(length + 2048, -2.f), size(length) {
        const auto residue = reinterpret_cast<std::uintptr_t>(owner.data()) % 4096;
        p = owner.data() + (4096 - residue) / sizeof(float) + skew;
        p[-1] = p[size] = -3.f;
    }
    Storage(const Storage&) = delete;
    void guard() const { need(p[-1] == -3.f && p[size] == -3.f, "buffer guard"); }
};

Word ticks(clockid_t clock) {
    timespec ts{};
    if (clock_gettime(clock, &ts) != 0) throw std::runtime_error("clock");
    return Word(ts.tv_sec)*1000000000ULL + Word(ts.tv_nsec);
}
#ifdef GAFIME_L34_PMU
struct Sample { Word wall, cpu; l34_perf::Counts counts; };

// These clocks include the PMU control calls. The group read is outside.
struct Window {
    const Word cpu = ticks(CLOCK_THREAD_CPUTIME_ID);
    const Word start = ticks(CLOCK_MONOTONIC_RAW);
    Window() { l34_perf::group.begin(); }
    Sample finish() const {
        l34_perf::group.end();
        const Word stop = ticks(CLOCK_MONOTONIC_RAW);
        const Word end = ticks(CLOCK_THREAD_CPUTIME_ID);
        need(stop > start && end > cpu, "clock order");
        return {stop - start, end - cpu, l34_perf::group.delta()};
    }
};
Sample empty_window() {
    Window window;
    __asm__ __volatile__("" : : : "memory");
    return window.finish();
}
void write_sample(const Sample& s) {
    std::cout << s.wall << ',' << s.cpu;
    l34_perf::group.print(s.counts);
    std::cout << ']';
}
#else
struct Sample { Word wall, cpu; };
#endif

struct CaseData {
    unsigned n, d;
    Storage y, bank;
    std::vector<float> source, expected;
    States state{};
    Plan plan;

    CaseData(unsigned rows, unsigned count, unsigned skew)
        : n(rows), d(count), y(n, 1), bank(n*d, skew), source(n), expected(n*d) {
        need(n >= 2 && n <= max_rows && d && d < max_draws, "shape");
        constexpr std::uint32_t special[] = {
            0, 0x80000000u, 1, 0x80000001u, 0x7f800000u, 0xff800000u,
            0x7fc01234u, 0xffc05678u, 0x7f800001u, 0x00800000u
        };
        for (unsigned i = 0; i < n; ++i) {
            const std::uint32_t word = i < std::size(special) ? special[i] : 0x3f800000u | i;
            std::memcpy(source.data()+i, &word, sizeof(word));
        }
        std::memcpy(y.p, source.data(), n*sizeof(float));
        build_nulls(expected.data(), y.p, n, d, false);
        plan.reserve(std::size_t(d)*((n-2)/512+1));
    }

    // Check every segment boundary, the global draw order and 4+2+1
    // residues independently from the schedule builder.
    void ordered(Arm arm, unsigned tile) const {
        std::size_t cursor = 0;
        for (unsigned base = 0; base < d;) {
            const unsigned live = std::bit_floor(std::min(arm.active, d-base));
            const unsigned width = std::min(live, arm.width);
            const unsigned groups = live/width;
            const unsigned chunks = (n-2)/tile + 1;
            for (unsigned k = 0; k < chunks * groups; ++k) {
                const auto& task = plan.at(cursor++);
                const unsigned high = n - (k/groups)*tile;
                const unsigned low = high > tile ? high-tile : 1;
                need(task.first == base + (k%groups)*width && task.lanes == width &&
                     task.high == high && task.low == low, "schedule order");
            }
            base += live;
        }
        need(cursor == plan.size(), "extra task");
    }

    template<bool Audit>
    Sample take(Arm arm, unsigned tile, bool reverse) {
        schedule(plan, arm, n, d, tile);
        if (arm.active) {
            ordered(arm, tile);
            for (unsigned i = 0; i < d; ++i) {
                const unsigned draw = reverse ? d-1-i : i;
                state[draw] = seed ^ (Word(draw)*draw_step) ^ 0xa5a5a5a59e3779b9ULL;
                std::memcpy(bank.p + draw*n, y.p, n*sizeof(float));
            }
        } else {
            std::fill_n(bank.p, n*d, -1.f);
        }
        __asm__ __volatile__("" : : "r"(bank.p), "r"(state.data()) : "memory");
#ifdef GAFIME_L34_PMU
        Window window;
#else
        const Word cpu = ticks(CLOCK_THREAD_CPUTIME_ID);
        const Word start = ticks(CLOCK_MONOTONIC_RAW);
#endif
        __asm__ __volatile__("" : : : "memory");
        if (arm.active) play<Audit>(bank.p, n, state, plan);
        else if (arm.width == 2) shuffle::interleave<2,true,Audit>(bank.p, y.p, n, d);
        else shuffle::interleave<4,true,Audit>(bank.p, y.p, n, d);
        __asm__ __volatile__("" : : "r"(bank.p), "r"(state.data()) : "memory");
#ifdef GAFIME_L34_PMU
        const Sample sample = window.finish();
#else
        const Word stop = ticks(CLOCK_MONOTONIC_RAW);
        const Word end = ticks(CLOCK_THREAD_CPUTIME_ID);
        need(stop > start && end > cpu, "clock order");
#endif
        bank.guard();
        y.guard();
        need(!std::memcmp(source.data(), y.p, n*sizeof(float)), "source changed");
        need(!std::memcmp(expected.data(), bank.p, n*d*sizeof(float)), "permutation mismatch");
        if (arm.active)
            for (unsigned draw = 0; draw < d; ++draw)
                need(state[draw] == initial(draw) + Word(n-1)*gamma_step, "terminal state");
#ifdef GAFIME_L34_PMU
        return sample;
#else
        return {stop - start, end - cpu};
#endif
    }
};

void verify(unsigned n, unsigned d, unsigned offset, unsigned tile) {
    CaseData data(n, d, offset);
    for (const auto& arm : arms) {
        data.take<true>(arm, tile, false);
        data.take<false>(arm, tile, true);
    }
}

void gate() {
    shuffle::representation_control();
    // At one full tile only the label changes between same-width cases.
    for (unsigned width : {1u, 2u}) {
        Plan reference, alternative;
        for (const auto& arm : arms) {
            if (arm.width != width || arm.active == 0) continue;
            schedule(alternative, arm, 2049, draws, 2048);
            if (reference.empty()) reference = alternative;
            need(reference == alternative, "single-tile control");
        }
        need(reference.size() == draws / width, "missing single-tile control");
    }
    for (unsigned tile : {512u, 2048u}) {
        for (unsigned n : {2u, 3u, tile, tile+1, tile+2, 2*tile+7}) {
            for (unsigned d = 1; d < max_draws; ++d) verify(n, d, d % 2, tile);
        }
        // Exercise odd tails and the observed 12- and 15-draw groups.
        verify(8197, 7, 1, tile);
        verify(81923, 15, 0, tile);
        verify(131083, 12, 1, tile);
        for (unsigned n : panels) verify(n, draws, 1, tile);
    }
    std::cout << "PASS L34 order, stream, index, terminal state, emitted words and guards\n";
}

void bench(unsigned launch, unsigned tile) {
    const int cpu = sched_getcpu();
    need(cpu >= 0, "CPU identity");
    const bool reverse = (launch & 1u) != 0;
    constexpr unsigned order[]{0,1,7,2,6,3,5,4};
    constexpr unsigned ways = std::size(arms);
    static_assert(ways == std::size(order));
#ifdef GAFIME_L34_PMU
    l34_perf::group.header();
    std::cout << launch << ",\"cpu\":" << cpu
#else
    std::cout << "{\"study\":\"L34\",\"launch\":" << launch << ",\"cpu\":" << cpu
#endif
              << ",\"tile\":" << tile << ",\"reverse_copy\":" << unsigned(reverse)
              << ",\"arms\":[";
    for (unsigned i = 0; i < ways; ++i)
        std::cout << (i ? ",\"" : "\"") << arms[i].name << '"';
    std::cout << "]}\n";
    constexpr unsigned count = std::size(panels);
    for (unsigned k = 0; k < count; ++k) {
        const unsigned position = (launch & 2u) ? count-1-k : k;
        const unsigned n = panels[(position + 5*(launch/4)) % count];
        CaseData data(n, draws, 1);
#ifdef GAFIME_L34_PMU
        std::array<Sample,8> empty{};
        for (unsigned i = 0; i < 4; ++i) empty[i] = empty_window();
#endif
        for (unsigned i = 0; i < ways; ++i)
            data.take<false>(arms[(launch+i)%ways], tile, reverse);

        struct Entry { unsigned arm; Sample time; };
        std::array<Entry, ways*ways> samples{};
        for (unsigned row = 0; row < ways; ++row) {
            for (unsigned col = 0; col < ways; ++col) {
                const unsigned arm = (launch + row + order[col]) % ways;
                samples[row*ways+col] = {arm, data.take<false>(arms[arm], tile, reverse)};
            }
        }
#ifdef GAFIME_L34_PMU
        for (unsigned i = 4; i < 8; ++i) empty[i] = empty_window();
#endif
        need(cpu == sched_getcpu(), "CPU changed");
        std::cout << "{\"rows\":" << n << ",\"draws\":" << draws
                  << ",\"input_fnv\":" << word_hash(data.y.p, n)
                  << ",\"result_fnv\":" << word_hash(data.expected.data(), n*draws)
#ifdef GAFIME_L34_PMU
                  << ",\"empty\":[";
        for (unsigned i = 0; i < empty.size(); ++i) {
            std::cout << (i ? ",[" : "[");
            write_sample(empty[i]);
        }
        std::cout << "],\"samples\":[";
#else
                  << ",\"samples\":[";
#endif
        for (unsigned i = 0; i < samples.size(); ++i) {
            if (i) std::cout << ',';
            const auto& x = samples[i];
#ifdef GAFIME_L34_PMU
            std::cout << '[' << x.arm << ',';
            write_sample(x.time);
#else
            std::cout << '[' << x.arm << ',' << x.time.wall << ',' << x.time.cpu << ']';
#endif
        }
        std::cout << "]}\n";
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "check") gate();
    else {
#ifdef GAFIME_L34_PMU
        need(argc == 5 && std::string(argv[1]) == "count", "check | count LAUNCH TILE GROUP");
#else
        need(argc == 4 && std::string(argv[1]) == "bench", "check | bench LAUNCH TILE");
#endif
        const std::string launch(argv[2]), tile(argv[3]);
        need(launch.size() == 1 && launch[0] >= '0' && launch[0] <= '7', "launch 0..7");
        need(tile == "512" || tile == "2048", "tile 512 or 2048");
#ifdef GAFIME_L34_PMU
        l34_perf::group.open(argv[4]);
#endif
        bench(unsigned(launch[0]-'0'), tile == "512" ? 512u : 2048u);
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& ex) {
    std::cerr << "host shuffle lanes: " << ex.what() << '\n';
    return 1;
}
