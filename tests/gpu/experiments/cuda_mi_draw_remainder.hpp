// Host-only arithmetic shared by the bounded MI draw experiments.
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace mi_draw {
using std::size_t;
using std::uint64_t;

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

}  // namespace mi_draw
