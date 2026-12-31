// Count-only physical check. Include the unchanged experimental device header.
#include <rocm_packed_mi96.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace {
using U = std::uint32_t;
using Wide = std::uint64_t;
using gafime_rocm_v1::packed_mi::Mixed96;
constexpr U B = 96, Cells = B * B, T = 256, M = 65536, Limit = 1u << 25;
constexpr U Poison = 0xa5a5a5a5u;
struct Run { U x, y, count; };
struct Table {
    U before, cells[Cells], x[B], y[B], raw[Cells / 2], events, wave, after;
};

template<U Arity>
__device__ __forceinline__ void insert(Mixed96<Arity>& h, const Run* runs, U count) {
    if (!count) return;
    // Run j uses lanes t with t % count == j when count <= T. Larger lists
    // assign one lane to each run, striding through the list by T.
    const U t = threadIdx.x, owner = t % count;
    const U offset = t / count, workers = 1 + (T - 1 - owner) / count;
    for (U j = owner; j < count; j += T) {
        const Run r = runs[j];
        for (U i = offset; i < r.count; i += workers) h.add(r.x, r.y);
    }
}

template<U Arity>
__global__ void census(const Run* runs, U count, U first, Table* out) {
    using H = Mixed96<Arity>;
    static_assert(sizeof(H::joint) == (Cells / 2) * sizeof(U));
    static_assert(H::threads == T && H::bins == B);
    if (warpSize != 32 || blockDim.x != T || blockDim.y != 1 || blockDim.z != 1) return;
    __shared__ H h;
    h.clear();
    insert(h, runs, first);
    __syncthreads();  // Force the indicated insertion order across phases.
    insert(h, runs + first, count - first);
    h.finish();
    const U t = threadIdx.x;
    for (U i = t; i < Cells; i += T) out->cells[i] = h.cell(i);
    for (U i = t; i < Cells / 2; i += T) out->raw[i] = h.joint[i];
    if (t < B) {
        out->x[t] = h.hist_x[t];
        out->y[t] = h.hist_y[t];
    }
    if (!t) {
        out->events = h.events;
        out->wave = warpSize;
    }
}

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template<class P>
struct Device {
    P* ptr;
    explicit Device(U count) {
        void* mem = nullptr;
        check(hipMalloc(&mem, count * sizeof(P)));
        ptr = static_cast<P*>(mem);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        const auto e = hipFree(ptr);
        if (e != hipSuccess) {
            std::fprintf(stderr, "hipFree failed: %s\n", hipGetErrorString(e));
            std::exit(1);
        }
    }
};

void compare(const char* label, const U* got, const U* expected, U count) {
    for (U i = 0; i < count; ++i) {
        if (got[i] == expected[i]) continue;
        std::fprintf(stderr, "%s[%u] got %u expected %u\n", label, i, got[i], expected[i]);
        throw std::runtime_error("count mismatch");
    }
}

struct Case {
    const char* name;
    Wide rows;
    U runs, first, keys, min_events, max_events;
    bool reject = false;
};

template<U Arity>
bool probe(const Case& c, const Run* input) {
    require(c.runs && c.runs <= Cells && c.first <= c.runs, "invalid fixture length");
    Wide rows = 0;
    for (U i = 0; i < c.runs; ++i) {
        const Run r = input[i];
        require(r.x < B && r.y < B, "invalid bin");
        rows += r.count;
    }
    require(rows == c.rows, "unexpected fixture row count");
    // This is the standalone driver's guard. No device allocation or launch on refusal.
    if (!rows || rows >= Limit) {
        require(c.reject, "unexpected refusal");
        std::printf("REFUSE,%u,%s,%llu\n", Arity, c.name, static_cast<unsigned long long>(rows));
        return false;
    }
    require(!c.reject, "invalid input admitted");

    Table expected{}, actual{};
    for (U i = 0; i < c.runs; ++i) {
        const Run r = input[i];
        require(r.count != 0, "empty run");
        expected.cells[B * r.x + r.y] += r.count;
        expected.x[r.x] += r.count;
        expected.y[r.y] += r.count;
    }
    U keys = 0;
    bool groups[Cells / 32]{};
    for (U i = 0; i < Cells / 2; ++i) {
        const U a = expected.cells[2 * i], b = expected.cells[2 * i + 1];
        if (a >= M || b >= M) {
            ++keys;
            groups[i / 16] = true;
        }
        expected.raw[i] = static_cast<U>(Wide{a} + Wide{M} * b);
    }
    require(keys == c.keys && c.min_events <= c.max_events && c.max_events <= 512,
            "unexpected fixture envelope");
    if (keys == 511) {
        for (bool used : groups) require(used, "missing carry group");
    }
    {
        Device<Run> runs(c.runs);
        Device<Table> output(1);
        check(hipMemcpy(runs.ptr, input, c.runs * sizeof(Run), hipMemcpyHostToDevice));
        check(hipMemset(output.ptr, 0xa5, sizeof(Table)));
        hipLaunchKernelGGL(HIP_KERNEL_NAME(census<Arity>), dim3(1), dim3(T), 0, nullptr,
                           runs.ptr, c.runs, c.first, output.ptr);
        check(hipGetLastError());
        check(hipDeviceSynchronize());
        check(hipMemcpy(&actual, output.ptr, sizeof(Table), hipMemcpyDeviceToHost));
    }
    require(actual.before == Poison && actual.after == Poison && actual.wave == 32,
            "bad output guard or device wave");
    compare("cells", actual.cells, expected.cells, Cells);
    compare("X", actual.x, expected.x, B);
    compare("Y", actual.y, expected.y, B);
    compare("raw", actual.raw, expected.raw, Cells / 2);
    require(actual.events >= c.min_events && actual.events <= c.max_events, "event count");
    std::printf("OK,%u,%s,%u,%u,%u\n", Arity, c.name, static_cast<U>(rows), keys, actual.events);
    return true;
}

template<U Arity>
void panel() {
    Run r[Cells]{};
    U accepted = 0, refused = 0;
    auto run = [&](Case c) {
        try {
            if (probe<Arity>(c, r)) ++accepted;
            else ++refused;
        } catch (...) {
            std::fprintf(stderr, "arity %u fixture %s\n", Arity, c.name);
            throw;
        }
    };
    r[0] = {0, 0, 0};
    run({"zero", 0, 1, 0, 0, 0, 0, true});
    r[0] = {0, 0, Limit};
    run({"limit", Limit, 1, 0, 0, 0, 0, true});
    r[0] = {0, 0, 0xffffffffu};
    r[1] = {95, 95, 2};
    run({"wide", (Wide{1} << 32) + 1, 2, 0, 0, 0, 0, true});

    r[0] = {95, 95, 1};
    run({"one", 1, 1, 0, 0, 0, 0});
    r[0] = {0, 1, M - 1};
    r[1] = {0, 0, M - 1};
    run({"below", 2 * M - 2, 2, 0, 0, 0, 0});
    r[1].count = M;
    run({"both", 2 * M - 1, 2, 1, 1, 1, 1});
    std::swap(r[0], r[1]);
    run({"split", 2 * M - 1, 2, 1, 1, 2, 2});
    run({"race", 2 * M - 1, 2, 0, 1, 1, 2});

    // 40 records in group 1 between two singletons, misaligned at both ends.
    for (U j = 0; j < 18; ++j) {
        const U repeats = j && j < 17 ? 1 + (j - 1) % 4 : 1;
        r[j] = {0, 2 * (15 + j) + (j & 1u), repeats * M + j};
    }
    run({"seams", 42 * M + 153, 18, 0, 18, 42, 42});

    // All 288 groups. Fill a second key in 223 of them, then wrap word zero.
    for (U j = 0; j < 511; ++j) {
        const U key = 16 * (j % 288) + (j + (j < 288 ? 0 : 7)) % 16;
        r[j] = {key / 48, 2 * (key % 48) + (j & 1u), M};
    }
    r[511] = {0, 1, M - 1};
    run({"max_keys", Limit - 1, 512, 511, 511, 512, 512});

    // One key with K,L = (511,1) or (1,511), and a zero raw word.
    const U low = Arity == 1 ? 511 : 1;
    r[0] = {95, 94, low * M};
    r[1] = {95, 95, (512 - low) * M - low};
    run({"hot", Limit - low, 2, 1, 1, 512, 512});

    constexpr U n = 25000000, base = n / Cells;
    for (U i = 0; i < Cells; ++i) {
        const U delta = (i / 2 * 73) % base;
        const U amount = (i & 1u) ? base - delta : base + delta;
        r[i] = {i / B, i % B, amount + (i < n % Cells)};
    }
    run({"spread", n, Cells, 0, 0, 0, 0});
    require(accepted == 9 && refused == 3, "incomplete panel");
}
} // namespace

int main() try {
    const char* override_gfx = std::getenv("HSA_OVERRIDE_GFX_VERSION");
    require(!override_gfx || !*override_gfx, "architecture override");
    int device = 0;
    hipDeviceProp_t p{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&p, device));
    require(!std::strncmp(p.gcnArchName, "gfx1150", 7) &&
            (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':') && p.warpSize == 32 &&
            p.maxThreadsPerBlock >= int(T) && p.maxThreadsDim[0] >= int(T) &&
            p.sharedMemPerBlock >= sizeof(Mixed96<1>), "requires gfx1150 wave32 and 256 threads");
    std::printf("DEVICE,%s,%d\n", p.gcnArchName, p.warpSize);
    panel<1>();
    panel<2>();
    std::puts("PASS,18,6");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
