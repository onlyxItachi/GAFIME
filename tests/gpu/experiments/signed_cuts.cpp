// CPU-only driver for the signed experiment's actual host routines.
// Build separately with C++20, -fno-fast-math and -ffp-contract=off.
#include "s65_envelope.hpp"

#include <bit>
#include <cfenv>
#include <iostream>
#include <limits>

#if defined(__FAST_MATH__)
#error "requires strict host floating point"
#endif

namespace {
using namespace gafime_s61;

int read_int(int low, int high) {
    int v;
    std::cin >> v;
    check(low <= v && v <= high, "integer out of range");
    return v;
}

// Expand a sparse histogram once per axis to exercise axis() itself.
Axis read_axis(int n) {
    std::vector<std::int8_t> values;
    values.reserve(n);
    int previous = -129, left = n;
    for (int bins = read_int(1, 256); bins; --bins) {
        previous = read_int(previous + 1, 127);
        const int count = read_int(1, left);
        values.insert(values.end(), count, static_cast<std::int8_t>(previous));
        left -= count;
    }
    check(!left, "incomplete histogram");
    return axis(values.data(), n);
}

void run() {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
    check(std::fegetround() == FE_TONEAREST, "requires round to nearest");
    volatile double tiny = std::numeric_limits<double>::denorm_min();
    volatile double normal = std::numeric_limits<double>::min();
    check(tiny > 0 && normal * 0.5 > 0, "requires gradual underflow");
    std::cin.exceptions(std::ios::badbit | std::ios::failbit);
    std::cin.tie(nullptr);
    for (int pairs = read_int(1, 512); pairs; --pairs) {
        const int n = read_int(3, 1 << 18);
        const Axis x = read_axis(n), y = read_axis(n);
        const auto e = envelope(x, y, n);
        const I cap = certified_through(bound(x, n), bound(y, n), n);
        std::cout << e.negative << ' ' << e.positive << ' ' << e.period << ' ' << cap << '\n';
        for (int levels = read_int(1, 128); levels; --levels) {
            U dw, qw;
            std::cin >> dw >> qw;
            const double d = std::bit_cast<double>(dw);
            check((d == 0) == (x.low == x.high || y.low == y.high), "constant axis");
            const Cut c = make_cut(n, d, std::bit_cast<double>(qw));
            std::cout << c.lo << ' ' << c.hi << ' ' << c.exact << ' '
                      << static_cast<int>(classify(e, c, cap)) << '\n';
        }
    }
    std::cin >> std::ws;
    check(std::cin.eof(), "trailing input");
    check(bool(std::cout.flush()), "output failure");
}
}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& e) {
        std::cerr << "signed cuts: " << e.what() << '\n';
        return 1;
    }
}
