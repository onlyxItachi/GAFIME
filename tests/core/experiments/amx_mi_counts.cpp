// Standalone Linux x86-64 experiment. Compile for a baseline x86-64 host.
// Input is one pre-binned candidate and one target with 16 classes each.
#include <algorithm>
#include <array>
#include <asm/prctl.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cpuid.h>
#include <immintrin.h>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Counts = std::array<std::uint32_t, 16 * 16>;
struct Input {
    std::vector<Byte> x, y;
};
constexpr unsigned max_rows = 1u << 24; // Every nonnegative partial fits int32.
constexpr unsigned timed_rows = 1'048'583;
constexpr unsigned batch = 8;

struct alignas(64) Panel {
    Byte a[16][64], b[16][64];
};
static_assert(sizeof(Panel) == 2048);

// X^T has one row per candidate bin. B holds four adjacent Y rows
// interleaved per class for each dword of a tile dot product.
void pack(Panel& p, const Byte* x, const Byte* y, unsigned rows) {
    p = {};
    for (unsigned k = 0; k < rows; ++k) {
        p.a[x[k]][k] = 1;
        p.b[k / 4][4 * y[k] + k % 4] = 1;
    }
}

struct alignas(64) Config {
    Byte palette = 1, start = 0, reserved[14]{};
    std::uint16_t col_bytes[16]{64, 64, 64}; // Last eight entries reserved.
    Byte rows[16]{16, 16, 16};
};
static_assert(sizeof(Config) == 64 && offsetof(Config, col_bytes) == 16
              && offsetof(Config, rows) == 48);
constexpr Config config{};

// Each call owns the complete tile lifecycle. No packing or library calls
// with live TMM state. GCC's tile-load asm takes addresses as register inputs.
extern "C" __attribute__((target("amx-tile,amx-int8"), noinline))
void amx_accumulate(const Panel* panels, unsigned count, std::uint32_t* output) {
    _tile_loadconfig(&config);
    asm volatile("" ::: "memory");
    _tile_loadd(0, output, 64);
    for (unsigned i = 0; i < count; ++i) {
        _tile_loadd(1, panels[i].a, 64);
        _tile_loadd(2, panels[i].b, 64);
        _tile_dpbuud(0, 1, 2);
    }
    _tile_stored(0, output, 64);
    _tile_release();
}

__attribute__((target("xsave"), noinline))
std::uint64_t xcr0() { return _xgetbv(0); }

// Only --check and --bench request tile permission for this process.
const char* unsupported() {
    unsigned a, b, c, d;
    // CPUID.7.0:EDX feature names vary between GCC and Clang headers.
    constexpr unsigned tile_int8 = (1U << 24) | (1U << 25);
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & tile_int8) != tile_int8)
        return "CPUID lacks AMX-TILE or AMX-INT8";
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) || CPU_COUNT(&mask) != 1)
        return "pin this process to one logical CPU before requesting tile access";
    if (!__get_cpuid_count(0x1d, 0, &a, &b, &c, &d) || a < 1 ||
        !__get_cpuid_count(0x1d, 1, &a, &b, &c, &d) ||
        (a & 0xffff) < 3072 || (a >> 16) < 1024 || (b & 0xffff) != 64 ||
        (b >> 16) < 3 || (c & 0xffff) < 16 ||
        !__get_cpuid_count(0x1e, 0, &a, &b, &c, &d) ||
        (b & 0xff) < 16 || ((b >> 8) & 0xffff) < 64)
        return "incompatible tile palette or dot product geometry";
    constexpr unsigned tile_data = 18;
    constexpr unsigned long state = (1ul << 17) | (1ul << tile_data);
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_XSAVE) || !(c & bit_OSXSAVE)
        || (xcr0() & state) != state)
        return "tile XSTATE disabled";
    unsigned long bits = 0;
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_SUPP, &bits) || (bits & state) != state)
        return "tile XSTATE unavailable to Linux userspace";
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bits))
        return "cannot query XSTATE permission";
    if ((bits & state) != state && syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, tile_data))
        return "XTILEDATA permission request denied";
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bits) || (bits & state) != state)
        return "tile XSTATE permission unconfirmed";
    return nullptr;
}

Counts packed_amx(const Input& in) {
    Counts out{};
    std::array<Panel, batch> panels;
    unsigned filled = 0;
    for (std::size_t r = 0; r < in.x.size(); r += 64) {
        const auto count = std::min<std::size_t>(64, in.x.size() - r);
        pack(panels[filled++], in.x.data() + r, in.y.data() + r, count);
        if (filled == batch || r + count == in.x.size()) {
            amx_accumulate(panels.data(), filled, out.data());
            filled = 0;
        }
    }
    return out;
}

template<unsigned stripes>
Counts direct(const Input& in) {
    std::array<Counts, stripes> counters{};
    for (std::size_t i = 0; i < in.x.size(); ++i)
        ++counters[i % stripes][16 * in.x[i] + in.y[i]];
    for (unsigned lane = 1; lane < stripes; ++lane)
        for (unsigned c = 0; c < 256; ++c)
            counters[0][c] += counters[lane][c];
    return counters[0];
}

enum class Pattern { broad, skew, hot };
Input fixture(unsigned rows, Pattern pattern) {
    if (rows > max_rows) throw std::invalid_argument("count domain exceeded");
    Input in{std::vector<Byte>(rows), std::vector<Byte>(rows)};
    std::uint32_t seed = 201;
    const auto next = [&seed]() {
        seed = seed * 1664525U + 1013904223U;
        return Byte(seed >> 28);
    };
    for (unsigned i = 0; i < rows; ++i) {
        in.x[i] = next();
        in.y[i] = next();
        if (pattern == Pattern::skew && i % 32) in.x[i] = 0;
        if (pattern == Pattern::hot) in.x[i] = in.y[i] = 15;
    }
    return in;
}

// Independent row-major 64-bit oracle. Validate the complete generated
// domain here before entering any unchecked producer or direct counter.
Counts reference(const Input& in) {
    if (in.x.size() > max_rows || in.y.size() != in.x.size())
        throw std::invalid_argument("bad shape");
    std::array<std::array<std::uint64_t, 16>, 16> cells{};
    for (std::size_t r = 0; r < in.x.size(); ++r)
        ++cells.at(in.x[r]).at(in.y[r]);
    Counts expected{};
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j)
            expected[16 * i + j] = static_cast<std::uint32_t>(cells[i][j]);
    return expected;
}

// Inspect every byte including the padded tail. Decode B by physical byte
// position, then check the actual four-byte group contraction on small cases.
// This is an untimed host oracle and never reports an AMX result.
void check_layout(const Input& in, const Counts& expected) {
    Panel panel;
    Counts decoded{};
    for (std::size_t r = 0; r < in.x.size(); r += 64) {
        const auto count = std::min<std::size_t>(64, in.x.size() - r);
        pack(panel, in.x.data() + r, in.y.data() + r, count);
        for (unsigned i = 0; i < 16; ++i) {
            for (unsigned j = 0; j < 64; ++j) {
                const unsigned k = i * 4 + j % 4;
                if (panel.a[i][j] != (j < count && in.x[r + j] == i)
                    || panel.b[i][j] != (k < count && in.y[r + k] == j / 4))
                    throw std::runtime_error("incorrect membership or padding");
            }
        }
        if (in.x.size() <= 8195) {
            for (unsigned i = 0; i < 16; ++i)
                for (unsigned j = 0; j < 16; ++j)
                    for (unsigned g = 0; g < 16; ++g)
                        for (unsigned lane = 0; lane < 4; ++lane)
                            decoded[16 * i + j] +=
                                panel.a[i][4 * g + lane] * panel.b[g][4 * j + lane];
        }
    }
    if (in.x.size() <= 8195 && decoded != expected)
        throw std::runtime_error("packed product mismatch");
}

struct Arm {
    const char* name;
    Counts (*run)(const Input&);
};
constexpr Arm arms[] = {{"direct", direct<1>}, {"striped", direct<4>}, {"packed_amx", packed_amx}};

void validate(bool device) {
    unsigned checked = 0;
    for (auto pattern : {Pattern::broad, Pattern::skew, Pattern::hot}) {
        const auto check = [&](unsigned rows) {
            const auto input = fixture(rows, pattern);
            const auto expected = reference(input);
            check_layout(input, expected);
            for (unsigned i = 0; i < (device ? 3U : 2U); ++i)
                if (arms[i].run(input) != expected) throw std::runtime_error("joint mismatch");
            ++checked;
        };
        for (unsigned rows = 0; rows <= 128; ++rows) check(rows);
        for (unsigned rows : {511U, 512U, 513U, 8195U, timed_rows}) check(rows);
    }
    std::fprintf(stderr, "host_layout_cases=%u amx_cases=%u\n", checked, device ? checked : 0);
}

void benchmark() {
    std::puts("rows,seed,skew,trial,position,route,ns");
    for (auto pattern : {Pattern::broad, Pattern::skew}) {
        const auto input = fixture(timed_rows, pattern);
        const auto expected = reference(input);
        for (const auto& arm : arms)
            if (arm.run(input) != expected) throw std::runtime_error("warmup mismatch");
        for (unsigned trial = 0; trial < 12; ++trial) {
            for (unsigned pos = 0; pos < 3; ++pos) {
                const auto& arm = arms[(trial + pos) % 3];
                using Clock = std::chrono::steady_clock;
                const auto start = Clock::now();
                const auto actual = arm.run(input);
                const auto end = Clock::now();
                if (actual != expected) throw std::runtime_error("timed count mismatch");
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
                std::printf("%u,201,%d,%u,%u,%s,%lld\n", timed_rows, pattern == Pattern::skew,
                            trial, pos, arm.name, static_cast<long long>(elapsed.count()));
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    if (mode != "--layout" && mode != "--check" && mode != "--bench") {
        std::fprintf(stderr, "expected --layout, --check or --bench\n");
        return 2;
    }
    if (mode != "--layout") {
        if (const auto* reason = unsupported()) {
            std::fprintf(stderr, "unsupported: %s, AMX execution skipped\n", reason);
            return 77;
        }
    }
    validate(mode != "--layout");
    if (mode == "--bench") benchmark();
}
