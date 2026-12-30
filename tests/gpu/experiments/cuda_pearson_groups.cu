// Standalone CUDA decision control. No engine dispatch or input file parsing.
// Generate pearson_groups_fixture.cuh with pearson_groups.py --header.
// Compile with CUDA C++17, --prec-div=true --prec-sqrt=true --ftz=false.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#if __cplusplus < 201703L || defined(__FAST_MATH__)
#error "Requires C++17 or later and precise floating-point operations"
#endif

namespace {
using Word = unsigned long long;
using Clock = std::chrono::steady_clock;
constexpr unsigned kRows = 1024, kWidth = 32, kDraws = 20, kGroups = 2, kBatch = 32;
static_assert(sizeof(unsigned) == 4 && sizeof(Word) == 8 && sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559 && kDraws < 32);
static_assert(kRows == 32 * 32 && kRows * kRows < 0x7fffffffU);

struct Case {
    unsigned width, draws;
    Word observed;
    unsigned cuts[kGroups], masks[kGroups];
};
#include "pearson_groups_fixture.cuh"

static_assert(sizeof(kX) == kWidth * 32 * sizeof(unsigned));
static_assert(sizeof(kY) == kDraws * 32 * sizeof(unsigned));
static_assert(sizeof(kScores) == kWidth * kDraws * sizeof(Word));
constexpr unsigned kCasesCount = sizeof(kCases) / sizeof(Case);
static_assert(kCasesCount == 13);

enum Arm : unsigned { Cell, Group, Cut };
constexpr const char* kNames[] = {"cell", "group", "cut"};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Device {
    T* data = nullptr;
    explicit Device(unsigned size) {
        checked(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data); }
};

double real(Word bits) {
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

Word word(double v) {
    Word bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

unsigned population(unsigned value) {
    unsigned n = 0;
    while (value) {
        value &= value - 1;
        ++n;
    }
    return n;
}

struct Supports {
    unsigned x[kGroups], y;
};

Supports validate() {
    require(std::fegetround() == FE_TONEAREST, "host rounding");
    const auto ones = [](const unsigned* data) {
        unsigned k = 0;
        for (unsigned i = 0; i < 32; ++i) k += population(data[i]);
        return k;
    };
    Supports s{{ones(kX), ones(kX + 32)}, ones(kY)};
    require(s.x[0] == 128 && s.x[1] == 448 && s.y == 256, "support");
    for (unsigned i = 0; i < kWidth; ++i) {
        require(ones(kX + i * 32) == s.x[i % kGroups], "feature class");
    }
    for (unsigned j = 0; j < kDraws; ++j) {
        require(ones(kY + j * 32) == s.y, "draw support");
    }
    for (const Case& c : kCases) {
        require(c.width >= kGroups && c.width <= kWidth && c.draws && c.draws <= kDraws,
                "case shape");
        require(std::abs(real(c.observed)) <= 1., "finite observation magnitude");
    }
    return s;
}

struct Plan {
    unsigned width, center[kGroups], cuts[kGroups];
    double norm[kGroups], q;
};

Plan prepare(Arm arm, const Supports& s, const Case& c) {
    Plan p{};
    p.width = c.width;
    const double q = std::abs(real(c.observed));
    p.q = arm == Cut ? std::numeric_limits<double>::quiet_NaN() : q;
    const double sy = s.y * (kRows - s.y) / double(kRows);
    for (unsigned g = 0; g < kGroups; ++g) {
        p.center[g] = s.x[g] * s.y;
        const double sx = s.x[g] * (kRows - s.x[g]) / double(kRows);
        const double d = std::sqrt(sx * sy);
        const double scale = kRows * d;
        if (arm == Cut) {
            // scale <= 2^18 here. B-1 is below the exact quotient midpoint
            // by much more than the product rounding error. B+1 is above
            // q*scale. Probe only B with the original rounded division.
            const unsigned b = static_cast<unsigned>(q * scale);
            p.cuts[g] = b + unsigned(double(b) / scale < q);
            p.norm[g] = std::numeric_limits<double>::quiet_NaN();
        } else {
            p.norm[g] = arm == Cell ? d : scale;
        }
    }
    return p;
}

struct Result {
    unsigned hit[kDraws * kGroups];
};
struct Trace {
    unsigned h[kDraws * kWidth];
    Word scores[kDraws * kWidth], best[kDraws * kGroups];
};

// One block per (draw, support class). One full warp intersects each
// candidate's 32 packed words. Padding warps never read a column or vote.
template <Arm A, bool Audit>
__global__ void decide(const unsigned* x, const unsigned* y, Plan p, Result* result, Trace* trace) {
    using Value = std::conditional_t<A == Cell, double, unsigned>;
    __shared__ Value values[kWidth / kGroups];
    const unsigned g = blockIdx.x, draw = blockIdx.y;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned col = kGroups * warp + g;
    const bool active = col < p.width;
    unsigned h = active ? __popc(x[32 * col + lane] & y[32 * draw + lane]) : 0;
    for (int step = 16; step; step >>= 1) {
        h += __shfl_down_sync(0xffffffffU, h, step);
    }
    if (lane == 0) {
        Value v{};
        if (active) {
            const unsigned index = draw * kWidth + col;
            if constexpr (Audit) trace->h[index] = h;
            const int a = int(kRows * h) - int(p.center[g]);
            if constexpr (A == Cell) {
                const double score = __ddiv_rn(double(a) / kRows, p.norm[g]);
                // Exact binary inputs. Preserve the signed score and clamp.
                const double clipped = fmin(1., fmax(-1., score));
                if constexpr (Audit) trace->scores[index] = __double_as_longlong(clipped);
                v = fabs(clipped);
            } else {
                v = unsigned(a < 0 ? -a : a);
            }
        }
        values[warp] = v;
    }
    __syncthreads();
    if (warp != 0) return;
    Value high = lane < blockDim.x / 32 ? values[lane] : Value{};
    for (int step = 16; step; step >>= 1) {
        const Value other = __shfl_down_sync(0xffffffffU, high, step);
        high = high < other ? other : high;
    }
    if (lane == 0) {
        const unsigned index = draw * kGroups + g;
        if constexpr (Audit) {
            if constexpr (A == Cell) trace->best[index] = __double_as_longlong(high);
            else trace->best[index] = high;
        }
        if constexpr (A == Cell) result->hit[index] = high >= p.q;
        if constexpr (A == Group) result->hit[index] = __ddiv_rn(double(high), p.norm[g]) >= p.q;
        if constexpr (A == Cut) result->hit[index] = high >= p.cuts[g];
    }
}

struct Work {
    Device<unsigned> x{kWidth * 32}, y{kDraws * 32};
    Device<Result> output{kBatch};
    Device<Trace> trace{1};

    Work() {
        checked(cudaMemcpy(x.data, kX, sizeof(kX), cudaMemcpyHostToDevice));
        checked(cudaMemcpy(y.data, kY, sizeof(kY), cudaMemcpyHostToDevice));
    }

    template <bool Audit>
    void launch(Arm arm, unsigned draws, Plan p, unsigned index = 0) {
        const dim3 grid(kGroups, draws);
        const unsigned threads = 32 * ((p.width + kGroups - 1) / kGroups);
        Result* out = output.data + index;
        Trace* proof = Audit ? trace.data : nullptr;
        switch (arm) {
        case Cell: decide<Cell, Audit><<<grid, threads>>>(x.data, y.data, p, out, proof); break;
        case Group: decide<Group, Audit><<<grid, threads>>>(x.data, y.data, p, out, proof); break;
        case Cut: decide<Cut, Audit><<<grid, threads>>>(x.data, y.data, p, out, proof); break;
        }
        checked(cudaGetLastError());
    }

    void poison() {
        checked(cudaMemset(output.data, 0xff, kBatch * sizeof(Result)));
        checked(cudaMemset(trace.data, 0xff, sizeof(Trace)));
        checked(cudaDeviceSynchronize());
    }
};

void audit(const Case& c, Arm arm, const Supports& s, const Trace& trace) {
    for (unsigned j = 0; j < kDraws; ++j) {
        Word best[kGroups]{};
        for (unsigned i = 0; i < kWidth; ++i) {
            const unsigned idx = j * kWidth + i;
            const bool active = j < c.draws && i < c.width;
            unsigned h = 0;
            if (active) {
                for (unsigned b = 0; b < 32; ++b) {
                    h += population(kX[32 * i + b] & kY[32 * j + b]);
                }
                const unsigned g = i % kGroups;
                const int a = int(kRows * h) - int(s.x[g] * s.y);
                const Word v = arm == Cell ? word(std::abs(real(kScores[idx]))) : Word(std::abs(a));
                best[g] = std::max(best[g], v);
            }
            require(trace.h[idx] == (active ? h : ~0U), "intersection or tail");
            require(trace.scores[idx] == (active && arm == Cell ? kScores[idx] : ~0ULL),
                    "signed score or tail");
        }
        for (unsigned g = 0; g < kGroups; ++g) {
            require(trace.best[kGroups * j + g] == (j < c.draws ? best[g] : ~0ULL),
                    "group maximum or tail");
        }
    }
}

struct Answer {
    unsigned masks[kGroups], count;
    Word p;
};

Answer answer(const Case& c, const Result& result) {
    Answer out{};
    for (unsigned j = 0; j < kDraws; ++j) {
        for (unsigned g = 0; g < kGroups; ++g) {
            const unsigned hit = result.hit[j * kGroups + g];
            if (j < c.draws) {
                require(hit <= 1, "unwritten decision");
                out.masks[g] |= hit << j;
            } else {
                require(hit == ~0U, "draw tail overwritten");
            }
        }
    }
    out.count = population(out.masks[0] | out.masks[1]);
    out.p = word(double(out.count + 1) / double(c.draws + 1));
    return out;
}

void compare(const Case& c, Arm arm, const Plan& plan, const Answer& out) {
    for (unsigned g = 0; g < kGroups; ++g) {
        require(arm != Cut || plan.cuts[g] == c.cuts[g], "cut mismatch");
        require(out.masks[g] == c.masks[g], "decision mismatch");
    }
}

struct Timing {
    long long plan_ns, request_ns, batch_ns;
};

void emit(unsigned index, Arm arm, int round, const Plan& plan, const Answer& out, Timing timing) {
    const auto& c = kCases[index];
    std::printf("{\"case\":%u,\"arm\":\"%s\",\"round\":%d,\"width\":%u,\"draws\":%u,"
                "\"q\":\"%016llx\",\"cuts\":[", index, kNames[arm], round, c.width,
                c.draws, c.observed);
    if (arm == Cut) std::printf("%u,%u", plan.cuts[0], plan.cuts[1]);
    std::printf("],\"masks\":[%u,%u],\"hits\":%u,\"p\":\"%016llx\"",
                out.masks[0], out.masks[1], out.count, out.p);
    if (round >= 0) {
        std::printf(",\"plan_ns\":%lld,\"request_ns\":%lld,\"batch_ns\":%lld",
                    timing.plan_ns, timing.request_ns, timing.batch_ns);
    }
    std::puts("}");
}

void verify(Work& w, const Supports& supports) {
    for (unsigned index = 0; index < kCasesCount; ++index) {
        const auto& c = kCases[index];
        for (const Arm arm : {Cell, Group, Cut}) {
            const Plan plan = prepare(arm, supports, c);
            w.poison();
            w.launch<true>(arm, c.draws, plan);
            Trace trace{};
            checked(cudaMemcpy(&trace, w.trace.data, sizeof(trace), cudaMemcpyDeviceToHost));
            audit(c, arm, supports, trace);
            Result result{};
            checked(cudaMemcpy(&result, w.output.data, sizeof(result), cudaMemcpyDeviceToHost));
            compare(c, arm, plan, answer(c, result));

            // A separately instantiated kernel has no tracing stores.
            w.poison();
            w.launch<false>(arm, c.draws, plan);
            checked(cudaMemcpy(&result, w.output.data, sizeof(result), cudaMemcpyDeviceToHost));
            const auto actual = answer(c, result);
            compare(c, arm, plan, actual);
            emit(index, arm, -1, plan, actual, {});
        }
    }
}

long long nanos(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

void bench(Work& w, const Supports& supports) {
    cudaEvent_t start{}, stop{};
    checked(cudaEventCreate(&start));
    checked(cudaEventCreate(&stop));
    for (unsigned index = 0; index < 2; ++index) {
        const auto& c = kCases[index];
        std::array<Arm, 3> order{Cell, Group, Cut};
        int round = 0;
        do {
            for (Arm arm : order) {
                w.poison();
                Result result{};
                const auto begin = Clock::now();
                const Plan plan = prepare(arm, supports, c);
                const auto prepared = Clock::now();
                w.launch<false>(arm, c.draws, plan);
                checked(cudaMemcpy(&result, w.output.data, sizeof(result), cudaMemcpyDeviceToHost));
                const auto actual = answer(c, result);
                const auto finish = Clock::now();
                compare(c, arm, plan, actual);

                // CUDA events span a train of launches. Host feeding gaps can
                // contribute. Each launch has its own freshly poisoned output.
                w.poison();
                checked(cudaEventRecord(start));
                for (unsigned b = 0; b < kBatch; ++b) w.launch<false>(arm, c.draws, plan, b);
                checked(cudaEventRecord(stop));
                checked(cudaEventSynchronize(stop));
                float ms = 0;
                checked(cudaEventElapsedTime(&ms, start, stop));
                require(ms > 0 && std::isfinite(ms), "event interval");
                Result batch[kBatch]{};
                checked(cudaMemcpy(batch, w.output.data, sizeof(batch), cudaMemcpyDeviceToHost));
                for (const auto& r : batch) compare(c, arm, plan, answer(c, r));
                emit(index, arm, round, plan, actual,
                     {nanos(begin, prepared), nanos(begin, finish), std::llround(ms * 1.0e6)});
            }
            ++round;
        } while (std::next_permutation(order.begin(), order.end()));
    }
    checked(cudaEventDestroy(stop));
    checked(cudaEventDestroy(start));
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view mode(argv[1]);
    if (mode != "verify" && mode != "bench") return 2;
    const auto supports = validate();
    checked(cudaSetDevice(0));
    cudaDeviceProp properties{};
    checked(cudaGetDeviceProperties(&properties, 0));
    require(properties.warpSize == 32 && properties.maxThreadsPerBlock >= 512, "warp32 required");
    Work work;
    verify(work, supports);
    if (mode == "bench") bench(work, supports);
    checked(cudaDeviceSynchronize());
    return std::fflush(stdout) == 0 && std::ferror(stdout) == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "pearson_groups failed: %s\n", error.what());
    return 1;
}
