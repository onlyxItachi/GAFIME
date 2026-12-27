// Isolate the CPU traversal inside the ABI matrix upload. Compile without
// relaxed math. Preallocate all destination vectors before starting the clock.
#include "../../../src/common/covariance_policy.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using std::size_t;

template <typename T>
struct Output {
    std::vector<T> features;
    std::vector<T> means;
    std::vector<int> exponents;
    std::vector<unsigned char> flags;

    Output(size_t rows, size_t cols)
        : features(rows * cols), means(cols), exponents(cols), flags(cols) {}
};

template <typename T>
auto bits(T x) {
    return std::bit_cast<std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>(x);
}

template <typename T>
void check(const Output<T>& actual, const Output<T>& expected) {
    if (actual.exponents != expected.exponents || expected.flags != actual.flags)
        throw std::runtime_error("metadata mismatch");
    for (size_t i = 0; i < actual.features.size(); ++i) {
        if (bits(actual.features[i]) != bits(expected.features[i]))
            throw std::runtime_error("resident cell mismatch");
    }
    for (size_t i = 0; i < actual.means.size(); ++i) {
        if (bits(actual.means[i]) != bits(expected.means[i]))
            throw std::runtime_error("mean mismatch");
    }
}

template <typename T, typename A>
void column(const T* x, size_t n, size_t d, Output<T>& out, size_t first) {
    for (size_t j = first; j < d; ++j) {
        A sum = 0;
        gafime_gpu_abi::FiniteMagnitude<T> m;
        for (size_t i = 0; i < n; ++i) {
            const T v = x[i * d + j];
            out.features[j * n + i] = v;
            sum += static_cast<A>(v);
            m.observe(v);
        }
        out.means[j] = static_cast<T>(sum / static_cast<A>(n));
        out.flags[j] = m.all_finite;
        out.exponents[j] = m.exponent();
    }
}

template <typename T, typename A, size_t Width, size_t Height = 0>
void stripes(const T* x, size_t n, size_t d, Output<T>& out) {
    size_t first = 0;
    for (; d - first >= Width; first += Width) {
        std::array<gafime_gpu_abi::FiniteMagnitude<T>, Width> m{};
        std::array<T*, Width> ptr{};
        for (size_t c = 0; c < Width; ++c)
            ptr[c] = out.features.data() + (first+c)*n;
        A sums[Width]{};
        if constexpr (Height == 0) {
            for (size_t i = 0; i < n; ++i) {
                const T* source = x + i*d + first;
                for (size_t c = 0; c < Width; ++c) {
                    const T v = source[c];
                    sums[c] += static_cast<A>(v);
                    m[c].observe(v);
                    ptr[c][i] = v;
                }
            }
        } else {
            for (size_t base = 0; base < n; base += Height) {
                const size_t count = std::min(Height, n-base);
                T tile[Height][Width];
                for (size_t r = 0; r < count; ++r) {
                    const T* source = x + (base+r)*d + first;
                    std::copy_n(source, Width, tile[r]);
                }
                for (size_t c = 0; c < Width; ++c) {
                    auto mag = m[c];
                    A sum = sums[c];
                    for (size_t r = 0; r < count; ++r) {
                        const T v = tile[r][c];
                        sum += static_cast<A>(v);
                        mag.observe(v);
                        ptr[c][base+r] = v;
                    }
                    sums[c] = sum;
                    m[c] = mag;
                }
            }
        }
        for (size_t c = 0; c < Width; ++c) {
            out.means[first+c] = static_cast<T>(sums[c] / static_cast<A>(n));
            out.flags[first+c] = m[c].all_finite;
            out.exponents[first+c] = m[c].exponent();
        }
    }
    column<T,A>(x, n, d, out, first);
}

template <typename T, typename A>
void run(std::string_view label, size_t n, size_t d, bool special, bool reverse) {
    std::vector<T> x(n*d);
    for (size_t i = 0; i < x.size(); ++i) {
        const auto v = static_cast<int>((i * 112231 + 17) % 13313) - 6100;
        x[i] = static_cast<T>(v) / T(19);
        if (i % 197 == 0) x[i] = -T(0);
        if (special && i % 379 == 28) x[i] = std::numeric_limits<T>::quiet_NaN();
        if (special && i % 347 == 14) x[i] = std::numeric_limits<T>::infinity();
    }
    Output<T> expected(n,d), out(n,d);
    column<T,A>(x.data(), n, d, expected, 0);
    using F = void(*)(const T*, size_t, size_t, Output<T>&);
    static constexpr std::array<F,6> functions{
        [](const T* a, size_t b, size_t c, Output<T>& o) {column<T,A>(a,b,c,o,0);},
        stripes<T,A,4>, stripes<T,A,8>, stripes<T,A,16>, stripes<T,A,16,32>, stripes<T,A,32,64>};
    static constexpr const char* names[]{"column","w4","w8","w16","tile16x32","tile32x64"};
    for (F f : functions) {
        f(x.data(), n, d, out);
        check(out, expected);
    }
    for (size_t r = 0; r < functions.size(); ++r) {
        for (size_t j = 0; j < functions.size(); ++j) {
            const size_t p = reverse ? functions.size()-1-j : j;
            const size_t arm = (r + p) % functions.size();
            auto start = std::chrono::steady_clock::now();
            functions[arm](x.data(), n, d, out);
            auto stop = std::chrono::steady_clock::now();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            check(out, expected);
            std::cout << label << ',' << n << ',' << d << ',' << special << ','
                      << r << ',' << j << ',' << names[arm] << ',' << ns << '\n';
        }
    }
}

struct Shape { size_t n; size_t d; bool special; };
} // namespace

int main(int argc, char** argv) {
    const bool reverse = argc == 2 && std::string_view(argv[1]) == "--reverse";
    if (argc != 1 && !reverse) return 2;
    constexpr std::array<Shape,9> shapes{{
        {257,256,false}, {4096,256,false}, {65537,32,false}, {65537,33,false},
        {8192,127,false}, {1048583,1,false}, {255,8192,false},
        {16384,31,true}, {104857,3,false}
    }};
    std::cout << "profile,rows,cols,nonfinite,cycle,position,layout,ns\n";
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto [n,d,special] = shapes[reverse ? shapes.size()-i-1 : i];
        run<float,float>("fp32",n,d,special,reverse);
        run<float,double>("mixed",n,d,special,reverse);
        run<double,double>("fp64",n,d,special,reverse);
    }
}
