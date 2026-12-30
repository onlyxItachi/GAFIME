// Standalone TG33 driver. See cuda_mi_prefix_delivery.md.
#include "cuda_mi_prefix_delivery.cuh"
#include "cuda_mi_tag_oracle.hpp"

namespace tag_study::prefix {
namespace {
constexpr std::array<const char*, 4> timed{"five_hidden", "hidden", "five_tall", "five_wide"};
constexpr std::array<const char*, 3> routes{"device", "copy", "mapped"};

Case change_target(const Case& a) {
    auto b = a;
    const auto n = a.shape.rows;
    auto* y = b.targets.data();
    if (a.name == "five_hidden" || a.name == "five_alone") {
        // Candidate zero is 2*(i%96)-95. Each of 96*96 cells gets nine rows.
        check(n == 9*bins*bins, "Cartesian control");
        for (unsigned i = 0; i < n; ++i) y[i] = float(2*int(i/bins%bins) - 95);
    } else if (a.name == "hidden") {
        // X0 alternates 0,1. Every pair of binary labels gets n/4 rows.
        for (unsigned i = 0; i < n; ++i) y[i] = float((i >> 1) & 1u);
    } else {
        std::rotate(y, y+1, y+n);  // preserve the marginal on tall and wide
    }
    build_nulls(y+n, y, n, a.shape.draws-1, false);
    return b;
}

void witness(Request a, Request b) {
    const auto& name = a.data.name;
    const auto& x = a.oracle;
    const auto& y = b.oracle;
    if (name == "five_wide") {
        for (const auto* v : {&x.observed, &x.scores})
            for (double score : *v) check(score == 0., "wide zero control");
        return;
    }
    if (name == "five_tall") return;
    const bool hidden = name != "five_alone";
    const unsigned hits = hidden ? 1 : 0;
    check(x.ids == detail::Ids{0} && x.maxima.size() == 20 && x.thresholds[0] > .9 &&
          x.hits[0] == hits && x.p[0] == double(hits + 1)/21., "A alpha control");
    if (hidden)
        check(x.scores[0] < x.thresholds[0] && x.scores[1] == x.thresholds[0] &&
              x.maxima[0] == x.thresholds[0], "A omitted tie");
    check(y.thresholds[0] == 0. && y.hits[0] == 20 && y.p[0] == 1., "B zero threshold");
    const auto stale = [](const Resident& r, double old) {
        unsigned count = 0;
        for (double m : r.maxima) count += m >= old;
        check(count != r.hits[0], "stale threshold indistinguishable");
    };
    stale(x, y.thresholds[0]);
    stale(y, x.thresholds[0]);
}

struct AuditResult {
    double error = 0.;
    std::uint64_t joint = 0;
};

AuditResult audit(Delivery& w, Request input, unsigned state) {
    const auto& r = input.oracle;
    r.gate();
    const auto ref = reference(input.data);
    const auto n = r.observed.size();
    AuditResult result;
    for (std::size_t i = 0; i < ref.scores.size(); ++i) {
        const double score = i < n ? r.observed[i] : r.scores.at(i - n);
        const double error = std::abs(score - ref.scores[i]);
        check(std::isfinite(error) && error <= 2e-13, "independent histogram");
        result.error = std::max(result.error, error);
    }
    if (input.data.name == "five_hidden" || input.data.name == "five_alone") {
        for (const auto& v : ref.audit)
            check(v.x_active == bins && v.y_active == bins, "expected 96 occupied bins");
        if (state) {
            auto uniform = basis;
            for (unsigned i = 0; i < bins*bins; ++i) uniform = (uniform ^ 9u) * prime;
            check(ref.scores[0] == 0. && ref.audit[0].joint == uniform, "Cartesian joint");
        }
    }
    for (unsigned i = 0; i < routes.size(); ++i) {
        w.run(Via(i), state, true);
        // Force a round trip through a different request without poisoning
        // device storage. Inspect the final bank even for zero-only scores.
        w.run(Via(i), state ^ 1u, false, true);
        w.run(Via(i), state, false, true);
        const auto hash = w.audit(state, ref.audit);
        if (i) check(hash == result.joint, "arm audit differs");
        result.joint = hash;
    }
    return result;
}

template<class T>
std::uint64_t digest(const std::vector<T>& v) {
    const auto* p = reinterpret_cast<const unsigned char*>(v.data());
    auto h = basis;
    for (std::size_t i = 0; i < v.size()*sizeof(T); ++i) h = (h ^ p[i]) * prime;
    return h;
}

template<class T>
void emit(const std::vector<T>& v) {
    std::cout << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ',';
        if constexpr (std::is_same_v<T, double>) std::cout << std::bit_cast<std::uint64_t>(v[i]);
        else std::cout << v[i];
    }
    std::cout << ']';
}

struct Sample {
    unsigned arm, state;
    Reading clock;
};
using Trials = std::array<Sample, 36>;

Trials bench(Delivery& w, unsigned launch) {
    const unsigned first = launch % 2;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 2; ++j) w.run(Via((i+launch)%3), first ^ j, true);
    Trials trials{};
    unsigned index = 0;
    // Each of the six arm permutations pairs each arm with both targets.
    // Change target on every request. Reverse A/B order in odd workers.
    for (unsigned row = 0; row < 6; ++row) {
        for (unsigned column = 0; column < 3; ++column) {
            const unsigned arm = (launch/2 + row + (row < 3 ? column : 2*column)) % 3;
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned state = first ^ j;
                trials[index++] = {arm, state, w.run(Via(arm), state, false)};
            }
        }
    }
    return trials;
}

void study(Library& lib, Policy policy, const std::string& name, int launch) {
    const auto a = fixture(name), b = change_target(a);
    const bool all = name == "five_wide" || name == "five_tall";
    const auto selection = all ? detail::Ids{} : detail::Ids{0};
    Resident one(lib, a, seed, selection), two(lib, b, seed, selection);
    const Request states[]{{a, one}, {b, two}};
    Delivery w(states[0], states[1], policy);
    witness(states[0], states[1]);
    AuditResult checked[2]{};
    Trials trials{};
    if (launch < 0) {
        for (unsigned i = 0; i < 2; ++i) checked[i] = audit(w, states[i], i);
        // The normal path never invalidates device storage between requests.
        for (unsigned i = 0; i < routes.size(); ++i)
            for (unsigned state : {0u, 0u, 1u, 0u, 1u, 1u, 0u})
                w.run(Via(i), state, false, true);
    } else {
        trials = bench(w, unsigned(launch));
    }
    one.restore_check();
    two.restore_check();

    const auto g = a.shape;
    std::cout << "{\"fixture\":" << std::quoted(name)
              << ",\"shape\":[" << g.rows << ',' << g.cols << ',' << g.arity << ','
              << g.count << ',' << (g.draws-1) << "],\"seed\":" << seed
              << ",\"pinned_bytes\":" << w.pinned_bytes()
              << ",\"private_device_bytes\":" << w.device_bytes()
              << ",\"fnv\":[" << digest(a.x) << ',' << digest(a.means) << ',' << digest(a.combos)
              << "],\"ids\":";
    emit(one.ids);
    std::cout << ",\"states\":[";
    for (unsigned i = 0; i < 2; ++i) {
        if (i) std::cout << ',';
        const auto& r = states[i].oracle;
        std::cout << "{\"dso_forecast\":" << r.forecast
                  << ",\"target_fnv\":" << digest(states[i].data.targets)
                  << ",\"scores_fnv\":" << digest(r.scores) << ",\"thresholds\":";
        emit(r.thresholds);
        std::cout << ",\"hits\":"; emit(r.hits);
        std::cout << ",\"corrected\":"; emit(r.p);
        if (launch < 0) {
            std::cout << ",\"joint_fnv\":" << checked[i].joint
                      << ",\"max_abs_host\":" << checked[i].error << ",\"observed\":";
            emit(r.observed);
            std::cout << ",\"nulls\":"; emit(r.scores);
            std::cout << ",\"maxima\":"; emit(r.maxima);
        }
        std::cout << '}';
    }
    std::cout << ']';
    if (launch >= 0) {
        std::cout << ",\"launch\":" << launch << ",\"samples\":[";
        for (std::size_t i = 0; i < trials.size(); ++i) {
            if (i) std::cout << ',';
            const auto& s = trials[i];
            std::cout << '[' << std::quoted(routes[s.arm]) << ',' << s.state << ','
                      << s.clock.request_ns << ',' << s.clock.shuffle_ns << ']';
        }
        std::cout << ']';
    }
    w.close();
    two.close();
    one.close();
    std::cout << "}\n";
}

int driver(int argc, char** argv) {
    std::cout << std::setprecision(17);
    check(argc == 4 || argc == 6, "delivery DSO DIGEST check|bench [LAUNCH PANEL]");
    const std::string mode(argv[3]);
    check((mode == "check" && argc == 4) || (mode == "bench" && argc == 6), "mode");
    cu(cudaSetDeviceFlags(cudaDeviceMapHost));
    cu(cudaSetDevice(0));
    const auto policy = device();
    cudaDeviceProp props{};
    cu(cudaGetDeviceProperties(&props, 0));
    check(props.major == 8 && props.minor == 9 && props.canMapHostMemory, "SM89 mapping required");
    Library lib(argv[1], argv[2]);
    std::cout << "{\"dso\":" << std::quoted(lib.sha)
              << ",\"mode\":" << std::quoted(mode) << ",\"study\":\"TG33\"}\n";
    if (mode == "check") {
        study(lib, policy, "five_alone", -1);
        for (auto* name : timed) study(lib, policy, name, -1);
    } else {
        const std::string number(argv[4]), name(argv[5]);
        check(number.size() == 1 && number[0] >= '0' && number[0] <= '7', "launch");
        check(std::find(timed.begin(), timed.end(), name) != timed.end(), "fixture");
        study(lib, policy, name, number[0]-'0');
    }
    lib.close();
    return std::cout.flush() ? 0 : 1;
}

}  // namespace
}  // namespace tag_study::prefix

int main(int argc, char** argv) try {
    return tag_study::prefix::driver(argc, argv);
} catch (const std::exception& error) {
    std::cerr << "MI96 delivery: " << error.what() << '\n';
    return 1;
}
