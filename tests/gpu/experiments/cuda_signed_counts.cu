// Bounded, standalone functional experiment. This TU includes the production
// definitions to use the real cached statistics, without mirroring a private
// layout or adding an ABI. Do not link a second precision_kernels.o.
#include "precision_kernels.cu"
#include "s61_cut.hpp"
#include "s61_counts.cuh"
#include "s61_sparse.cuh"
#include "s65_envelope.hpp"

#include <array>
#include <cfenv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>

#if defined(__FAST_MATH__)
#error "requires strict host floating point"
#endif
#include <string>
#include <type_traits>

namespace gafime_s61 {
using Word = std::uint32_t;
using Byte = std::int8_t;
using Real = std::vector<double>;
namespace gpu = gafime_cuda_v1;
using Ys = gpu::precision_kernel::TargetStatsDevice<double>;
using Xs = gpu::precision_kernel::UnaryFeatureStatsDevice<double>;

void ok(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Launches, copies and releases all run on the single harness thread.
// Preserve a release failure without throwing from a destructor.
cudaError_t release_error = cudaSuccess;
struct Release {
    void operator()(void* p) const noexcept {
        cudaError_t rc = cudaFree(p);
        if (release_error == cudaSuccess) release_error = rc;
    }
};

template<class T>
class Buffer {
    std::unique_ptr<T, Release> p_;
    std::size_t n_;
public:
    explicit Buffer(std::size_t n) : n_(n) {
        check(n > 0 && n <= (1u << 22), "buffer size");
        T* raw = nullptr;
        ok(cudaMalloc(&raw, n_ * sizeof(T)));
        p_.reset(raw);
        ok(cudaMemset(get(), 0xff, n_ * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) { send(src); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return p_.get(); }
    void send(const std::vector<T>& src) {
        check(src.size() == n_, "upload size");
        ok(cudaMemcpy(get(), src.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> fetch() const {
        std::vector<T> out(n_);
        ok(cudaMemcpy(out.data(), get(), n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

template<class T>
void read_into(T* dst, std::size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    check(count <= (1u << 22), "wire size");
    check(bool(std::cin.read(reinterpret_cast<char*>(dst), count * sizeof(T))), "truncated wire");
}
template<class T>
T take() {
    T value;
    read_into(&value, 1);
    return value;
}

int dimension(Word minimum, Word maximum) {
    Word value = take<Word>();
    check(value >= minimum && value <= maximum, "wire shape");
    return int(value);
}

struct Report { int id; bool supplied; double value; };
struct Trial {
    int n, w, draws;
    std::vector<Report> reports;
    std::vector<Byte> x, y, z;
};

Trial read_trial() {
    Trial a{};
    const int n = a.n = dimension(3, 262144);
    const int w = a.w = dimension(1, 8);
    const int m = a.draws = dimension(1, 25);
    const int r = dimension(1, w);
    check(I(n) * w * m <= (1 << 22), "work cap");
    for (int i = 0; i < r; ++i) {
        int id = dimension(0, w - 1);
        bool supplied = dimension(0, 1) != 0;
        double value = take<double>();
        check(std::isfinite(value) && (supplied || value == 0), "observation");
        a.reports.push_back({id, supplied, value});
    }
    a.x.resize(w * n);
    a.y.resize(n);
    a.z.resize(m * n);
    read_into(a.x.data(), a.x.size());
    read_into(a.y.data(), a.y.size());
    std::vector<Word> order(n);
    std::vector<Byte> stamp(n, -1);
    for (int j = 0; j < m; ++j) {
        read_into(order.data(), n);
        for (int t = 0; t < n; ++t) {
            Word k = order[t];
            check(k < Word(n) && stamp[k] != j, "non-bijection");
            stamp[k] = Byte(j);
            a.z[j * n + t] = a.y[k];
        }
    }
    return a;
}

struct Pair {
    I product, cap;
    I offset, slope;  // H = offset + slope * intersection for two levels
};

struct Plan {
    Pair pair[8];
    Cut cut[8][8];
    int n, width, reports;
    Word live, fixed_hits, pending[8];
};

struct Decision {
    I h[8], k[8];
    Word unresolved[8];
    Word hits, replay;
};

template<bool Pruned>
__global__ void decide(const I* values, const Plan* plan, bool binary, Decision* output, int draws) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draws) return;
    Decision& row = output[j];
    const int w = plan->width;
    for (int i = 0; i < w; ++i) {
        if (Pruned && !(plan->live & (1u << i))) {
            row.h[i] = row.k[i] = 0;
            continue;
        }
        const Pair& p = plan->pair[i];
        I v = values[j * w + i];
        if (binary ? (v < 0 || v > plan->n) : (v < -(I{1} << 32) || v > (I{1} << 32)))
            return;
        I h = binary ? p.offset + p.slope * v : v;
        I signed_k = h * plan->n - p.product;
        row.h[i] = h;
        row.k[i] = signed_k < 0 ? -signed_k : signed_k;
    }
    Word hits = Pruned ? plan->fixed_hits : 0, replay = 0;
    for (int r = 0; r < plan->reports; ++r) {
        Word missing = 0;
        bool hit = false;
        for (int i = 0; i < w; ++i) {
            if (Pruned && !(plan->pending[r] & (1u << i))) continue;
            I k = row.k[i];
            const Cut& cut = plan->cut[r][i];
            if (k < cut.lo) continue;
            if (k >= cut.hi || (k <= plan->pair[i].cap && k >= cut.exact)) {
                hit = true;
                break;
            }
            if (k > plan->pair[i].cap) missing |= 1u << i;
        }
        if (hit) hits |= 1u << r;
        row.unresolved[r] = hit ? 0 : missing;
        replay |= row.unresolved[r];
    }
    row.hits = hits;
    row.replay = replay;
}

std::vector<Word> packed(const std::vector<Byte>& values, int n, const std::vector<Axis>& axes, bool binary) {
    int per = binary ? 32 : 4;
    int words = (n + per - 1) / per;
    int count = int(values.size()) / n;
    check(axes.size() == 1 || int(axes.size()) == count, "axes");
    std::vector<Word> result(count * words, 0);
    for (int j = 0; j < count; ++j) {
        const Axis& a = axes[axes.size() == 1 ? 0 : j];
        for (int i = 0; i < n; ++i) {
            Byte v = values[j * n + i];
            Word part = binary ? Word(v == a.high) : Word(std::uint8_t(v));
            result[j * words + i / per] |= part << ((i % per) * (32 / per));
        }
    }
    return result;
}

template<bool Pruned = false, class Launch>
std::vector<Decision> filtered(const Trial& a, const Buffer<Plan>& p, bool binary,
                               const std::vector<I>& expected, Launch launch) {
    Buffer<I> values(expected.size());
    Buffer<Decision> decisions(a.draws);
    values.send(std::vector<I>(expected.size(), std::numeric_limits<I>::min()));
    launch(values.get());
    ok(cudaGetLastError());
    decide<Pruned><<<1, 32>>>(values.get(), p.get(), binary, decisions.get(), a.draws);
    ok(cudaGetLastError());
    auto result = decisions.fetch();
    check(values.fetch() == expected, "raw count");
    return result;
}

// Score one full family or just the missing descriptor set, with the
// original Y statistics. The verification copies below are not timings.
struct Native {
    const gpu::CudaPrecisionKernelSet* set = gpu::cuda_precision_kernel_set(GAFIME_PRECISION_FP64);
    gpu::CudaKernelLaunchPolicy launch;
    int n, w;
    Buffer<double> x, y, z;
    Buffer<Xs> xs;
    Buffer<Ys> ys{1};
    Buffer<Word> metric{std::vector<Word>{GAFIME_METRIC_PEARSON}};
    std::vector<Word> family;
    Real ds;

    Native(const Trial& a, gpu::CudaKernelLaunchPolicy policy)
        : launch(policy), n(a.n), w(a.w),
          x(Real(a.x.begin(), a.x.end())), y(Real(a.y.begin(), a.y.end())),
          z(Real(a.z.begin(), a.z.end())), xs(w), family(w), ds(w) {
        check(set && set->target_stats_bytes == sizeof(Ys) && set->feature_stats_bytes == sizeof(Xs)
              && set->storage_bytes == 8 && set->accumulation_bytes == 8 && set->result_bytes == 8,
              "native FP64 ABI");
        std::iota(family.begin(), family.end(), 0u);
        ok(set->target_stats(y.get(), n, ys.get(), launch, nullptr));
        ok(set->feature_stats(x.get(), n, w, xs.get(), launch, nullptr));
        const Ys target = ys.fetch().at(0);
        auto features = xs.fetch();
        check(target.finite == 1 && target.finite_count == U(n), "target stats");
        for (int i = 0; i < w; ++i) {
            check(features[i].finite == 1 && features[i].finite_count == U(n), "feature stats");
            ds[i] = std::sqrt(features[i].sxx * target.syy);
        }
    }

    Real scores(const double* target, const std::vector<Word>& ids) const {
        check(!ids.empty() && ids.size() <= family.size(), "descriptor count");
        for (auto i : ids) check(i < Word(w), "descriptor");
        Buffer<Word> combo(ids);
        Buffer<double> results(ids.size());
        ok(set->continuous_unary(x.get(), target, ys.get(), xs.get(), combo.get(),
                                 n, 0, ids.size(), metric.get(), 1, results.get(), launch, nullptr));
        Real h = results.fetch();
        for (auto v : h) check(std::isfinite(v) && std::abs(v) <= 1, "native Pearson");
        return h;
    }
};

template<class T>
void emit(const T* values, int n) {
    std::cout << '[';
    for (int i = 0; i < n; ++i) std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

void verify(const Trial& a, gpu::CudaKernelLaunchPolicy launch) {
    const int n = a.n, w = a.w, m = a.draws, r = int(a.reports.size());
    Native native(a, launch);
    const auto original = native.scores(native.y.get(), native.family);
    Real observations;
    for (auto report : a.reports)
        observations.push_back(report.supplied ? report.value : original.at(report.id));

    Plan plan{};
    plan.n = n;
    plan.width = w;
    plan.reports = r;
    Axis y = axis(a.y.data(), n);
    std::vector<Axis> xs;
    xs.reserve(w);
    Verdict outcomes[8][8]{};
    bool binary = y.binary;
    for (int i = 0; i < w; ++i) {
        xs.push_back(axis(a.x.data() + i * n, n));
        const Axis& x = xs.back();
        binary &= x.binary;
        // Each operand has <= 8 significant magnitude bits; form all
        // products with row counts explicitly in int64.
        const I dx = x.high - x.low, dy = y.high - y.low;
        I offset = I{n} * x.low * y.low + dx * x.high_count * y.low + dy * y.high_count * x.low;
        plan.pair[i] = {x.total * y.total, certified_through(bound(x, n), bound(y, n), n), offset, dx * dy};
        check((native.ds[i] == 0) == (x.low == x.high || y.low == y.high), "constant axis");
        const Envelope e = envelope(x, y, n);
        for (int k = 0; k < r; ++k) {
            plan.cut[k][i] = make_cut(n, native.ds[i], std::abs(observations[k]));
            outcomes[k][i] = classify(e, plan.cut[k][i], plan.pair[i].cap);
            if (outcomes[k][i] == Verdict::hit) plan.fixed_hits |= 1u << k;
            if (outcomes[k][i] == Verdict::pending) plan.pending[k] |= 1u << i;
        }
    }
    for (int k = 0; k < r; ++k) {
        // Every descriptor competes, even when absent from the reports.
        if (plan.fixed_hits & (1u << k)) plan.pending[k] = 0;
        plan.live |= plan.pending[k];
    }

    // Independent CPU check, including the constants and final word.
    std::vector<I> h(m * w), intersection(m * w);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < w; ++i) {
            for (int k = 0; k < n; ++k) {
                int x = a.x[i * n + k], z = a.z[j * n + k];
                h[j * w + i] += x * z;
                intersection[j * w + i] += (x == xs[i].high && z == y.high);
            }
        }
    }

    Buffer<Plan> cfg(std::vector<Plan>{plan});
    Buffer<Word> x8(packed(a.x, n, xs, false)), z8(packed(a.z, n, {y}, false));
    auto rows = filtered(a, cfg, false, h, [&](I* out) {
        dots<1><<<m, 256>>>(x8.get(), z8.get(), n, w, m, out);
    });
    auto scalar = filtered(a, cfg, false, h, [&](I* out) {
        dots<0><<<m, 256>>>(x8.get(), z8.get(), n, w, m, out);
    });

    auto packed_x = sparse::pack(a.x, n, xs);
    Buffer<sparse::Entry> entries(packed_x.entries);
    Buffer<Byte> targets(a.z);
    auto sparse_rows = filtered(a, cfg, false, h, [&](I* out) {
        sparse::dots<<<m, 256>>>(entries.get(), targets.get(), packed_x.layout,
                                 m, y.total, (1u << w) - 1, out);
    });
    // A second, actually pruned path. Leave a sentinel at every suppressed
    // location. If the entire family is settled, issue neither kernel.
    std::vector<Decision> pruned;
    if (plan.live) {
        auto active = h;
        for (int j = 0; j < m; ++j)
            for (int i = 0; i < w; ++i)
                if (!(plan.live & (1u << i))) active[j * w + i] = std::numeric_limits<I>::min();
        pruned = filtered<true>(a, cfg, false, active, [&](I* out) {
            sparse::dots<<<m, 256>>>(entries.get(), targets.get(), packed_x.layout,
                                     m, y.total, plan.live, out);
        });
    } else {
        pruned.resize(m, Decision{});
        for (auto& row : pruned) row.hits = plan.fixed_hits;
    }
    std::vector<Decision> bits;
    if (binary) {
        Buffer<Word> x1(packed(a.x, n, xs, true)), z1(packed(a.z, n, {y}, true));
        bits = filtered(a, cfg, true, intersection, [&](I* out) {
            dots<2><<<m, 256>>>(x1.get(), z1.get(), n, w, m, out);
        });
    }

    std::cout << "{\"n\":" << n << ",\"width\":" << w << ",\"binary\":" << binary
              << ",\"sparse\":[";
    const auto& layout = packed_x.layout;
    for (int i = 0; i < w; ++i) {
        if (i) std::cout << ',';
        std::cout << '[' << int(layout.mode[i]) << ','
                  << layout.offset[i + 1] - layout.offset[i] << ']';
    }
    std::cout << "],\"envelope\":[";
    for (int k = 0; k < r; ++k) {
        int codes[8]{};
        for (int i = 0; i < w; ++i) codes[i] = int(outcomes[k][i]);
        if (k) std::cout << ',';
        emit(codes, w);
    }
    std::cout << "],\"live\":" << plan.live << ",\"denominators\":";
    emit(native.ds.data(), w);
    std::cout << ",\"observed\":";
    emit(observations.data(), r);
    std::cout << ",\"draws\":[";
    for (int j = 0; j < m; ++j) {
        const auto& row = rows[j];
        auto same = [&](const Decision& other) {
            check(row.hits == other.hits && row.replay == other.replay &&
                  std::equal(row.h, row.h+w, other.h) && std::equal(row.k, row.k+w, other.k) &&
                  std::equal(row.unresolved, row.unresolved+r, other.unresolved), "mode disagreement");
        };
        same(scalar[j]);
        same(sparse_rows[j]);
        if (binary) same(bits[j]);
        const Decision& kept = pruned[j];
        check(kept.hits == row.hits && kept.replay == row.replay &&
              std::equal(kept.unresolved, kept.unresolved+r, row.unresolved),
              "pruned decision");
        for (int i = 0; i < w; ++i) {
            const bool live = plan.live & (1u << i);
            check(kept.h[i] == (live ? row.h[i] : 0) && kept.k[i] == (live ? row.k[i] : 0),
                  "pruned moment");
        }
        check(row.replay < (1u << w) && row.hits < (1u << r), "mask");
        const double* target = native.z.get() + j * n;
        std::vector<Word> ids;
        for (int i = 0; i < w; ++i) {
            I numerator = I{n} * h[j * w + i] - plan.pair[i].product;
            check(row.h[i] == h[j * w + i] && row.k[i] == std::abs(numerator) && row.k[i] <= limit,
                  "moment");
            if (row.replay & (1u << i)) ids.push_back(Word(i));
        }
        std::array<bool, 8> hits{};
        for (int k = 0; k < r; ++k) hits[k] = (row.hits & (1u << k)) != 0;
        Real replay;
        if (!ids.empty()) {
            replay = native.scores(target, ids);
            for (int k = 0; k < r; ++k)
                for (std::size_t t = 0; t < ids.size(); ++t)
                    if (row.unresolved[k] & (1u << ids[t]))
                        hits[k] |= std::abs(replay[t]) >= std::abs(observations[k]);
        }
        // Only after resolution, evaluate every null score as the control.
        const auto full = native.scores(target, native.family);
        for (std::size_t t = 0; t < ids.size(); ++t)
            check(std::memcmp(&replay[t], &full[ids[t]], sizeof(double)) == 0, "replay bits");
        double best = 0;
        for (auto score : full) best = std::max(best, std::abs(score));
        for (int k = 0; k < r; ++k) check(hits[k] == (best >= std::abs(observations[k])), "maxT");
        std::cout << (j ? ",{\"H\":" : "{\"H\":");
        emit(row.h, w);
        std::cout << ",\"K\":";
        emit(row.k, w);
        std::cout << ",\"unresolved\":";
        emit(kept.unresolved, r);
        std::cout << ",\"replay\":";
        emit(ids.data(), int(ids.size()));
        std::cout << ",\"hits\":";
        emit(hits.data(), r);
        std::cout << ",\"scores\":";
        emit(full.data(), w);
        std::cout << '}';
    }
    std::cout << "]}\n";
}

int run() {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
    const Word one = 1;
    check(*reinterpret_cast<const unsigned char*>(&one) == 1 &&
          std::fegetround() == FE_TONEAREST, "requires little endian, round to nearest");
    volatile double input = std::numeric_limits<double>::denorm_min();
    volatile double minimum = std::numeric_limits<double>::min();
    volatile double output = minimum * 0.5;
    check(input > 0 && output > 0, "requires gradual underflow");
    auto count = dimension(1, 48);
    int device, driver, runtime;
    ok(cudaGetDevice(&device));
    ok(cudaDriverGetVersion(&driver));
    ok(cudaRuntimeGetVersion(&runtime));
    cudaDeviceProp info{};
    ok(cudaGetDeviceProperties(&info, device));
    const auto launch = gpu::cuda_kernel_launch_policy_for_device(info.major, info.maxThreadsPerBlock);
    const int sm = info.major * 10 + info.minor;
    check(sm >= 61 && info.warpSize == 32 && info.maxThreadsPerBlock >= 256 &&
          gpu::cuda_kernel_launch_policy_supported(launch), "device");
    std::cout << std::boolalpha << std::scientific << std::setprecision(17)
              << "{\"sm\":" << sm << ",\"threads\":" << launch.threads_per_block
              << ",\"driver\":" << driver << ",\"runtime\":" << runtime << "}\n";
    while (count--) {
        verify(read_trial(), launch);
        ok(release_error);
    }
    check(std::cin.peek() == std::char_traits<char>::eof() && !std::cin.bad(), "trailing input");
    ok(cudaDeviceSynchronize());
    check(bool(std::cout.flush()), "stdout");
    return 0;
}
}  // namespace gafime_s61

int main() {
    try {
        return gafime_s61::run();
    } catch (const std::exception& e) {
        std::cerr << "signed counts: " << e.what() << '\n';
        return 1;
    }
}
