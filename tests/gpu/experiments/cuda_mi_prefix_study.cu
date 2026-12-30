// Fixed-family MI96 maxT. Separate public DSO calls and private null banks.
// Compile only for the bounded experiment in cuda_mi_prefix.md.
#include "cuda_mi_prefix_workspace.cuh"
#include "cuda_mi_tag_oracle.hpp"
#ifdef GAFIME_MI_PREFIX_SHUFFLE
#include "cuda_mi_prefix_shuffle.hpp"
#endif

namespace tag_study::prefix {
namespace {

template<class T>
std::uint64_t digest(const std::vector<T>& data) {
    const auto* p = reinterpret_cast<const unsigned char*>(data.data());
    auto h = basis;
    for (std::size_t i = 0; i < data.size() * sizeof(T); ++i) h = (h ^ p[i]) * prime;
    return h;
}

template<class T>
void emit(const std::vector<T>& v) {
    std::cout << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ",";
        if constexpr (std::is_same_v<T, double>) {
            std::cout << std::bit_cast<std::uint64_t>(v[i]);
        } else std::cout << v[i];
    }
    std::cout << "]";
}

void identify(const Case& data, const Resident& r, const Workspace& w) {
    const auto g = data.shape;
    std::cout << "{\"fixture\":" << std::quoted(data.name)
              << ",\"shape\":[" << g.rows << "," << g.cols << "," << g.arity << ","
              << g.count << "," << (g.draws-1) << "],\"seed\":" << seed
              << ",\"dso_forecast\":" << r.forecast
              << ",\"pinned_bytes\":" << w.pinned_bytes()
              << ",\"private_device_bytes\":" << w.device_bytes()
              << ",\"label_bytes\":" << w.label_bytes()
              << ",\"fnv\":[" << digest(data.x) << "," << digest(data.targets)
              << "," << digest(data.means) << "," << digest(data.combos)
              << "," << digest(r.scores) << "],\"ids\":";
    emit(r.ids);
    std::cout << ",\"hits\":"; emit(r.hits);
    std::cout << ",\"corrected\":"; emit(r.p);
}

void gate(const Case& data, Resident& r, Workspace& w) {
    r.gate();  // two public paths, every prefix, all members of the fixed family
    const bool planted = data.name == "five_alone" || data.name == "five_hidden";
    if (data.name == "alone" || data.name == "hidden" || planted) {
        const unsigned hits = data.name == "hidden" || data.name == "five_hidden" ? 1 : 0;
        check(r.hits[0] == hits && r.p[0] == double(hits+1)/21., "alpha control");
        if (hits) {
            check(r.scores[0] < r.thresholds[0] && r.scores[1] == r.thresholds[0] &&
                  r.maxima[0] == r.thresholds[0], "omitted competitor must tie");
        }
    }
    if (data.name == "tie") {
        std::vector<std::uint64_t> offsets(std::size_t(data.shape.rows)*3, 0);
        bool rejected = false;
        try {
            w.run(Lean, true, {offsets.data(), offsets.size()});
        } catch (const std::runtime_error& ex) {
            rejected = std::string(ex.what()) == "private schedule excludes explicit offsets";
        }
        check(rejected, "private repeated gather");
        r.repeated_control();
        r.gate();
    }
    for (unsigned a = Native; a < arms; ++a) w.run(Arm(a), true);
#ifdef GAFIME_MI_PREFIX_SHUFFLE
    const auto n = data.shape.rows;
    shuffle::audit(data.targets.data(), data.targets.data() + n, n, data.shape.draws - 1);
    for (auto produce : shuffle::generators<false>) {
        if (data.name == "tie") {
            std::uint64_t zero = 0;
            bool rejected = false;
            try {
                w.run(LeanSwap, true, {&zero, 0}, produce);
            } catch (const std::runtime_error& ex) {
                rejected = std::string(ex.what()) == "private schedule excludes explicit offsets";
            }
            check(rejected, "private noncanonical empty offsets");
        }
        w.run(LeanSwap, true, {}, produce);
    }
#endif
    const auto ref = reference(data);
    if (planted) {
        check(r.thresholds[0] > 0.9, "planted score");
        for (const auto& v : ref.audit)
            check(v.x_active == bins && v.y_active == bins, "full histogram");
    }
    const auto audit = w.audit_lean(ref.audit);
    const auto width = data.shape.count;
    double error = 0.;
    for (std::size_t i = 0; i < ref.scores.size(); ++i) {
        const double expected = i < width ? r.observed[i] : r.scores.at(i - width);
        const double e = std::abs(expected - ref.scores.at(i));
        check(std::isfinite(e) && e <= 2e-13, "independent global histogram");
        error = std::max(error, e);
    }
    r.restore_check();
    identify(data, r, w);
    std::cout << ",\"joint_fnv\":" << audit << ",\"max_abs_host\":" << error << ",\"observed\":";
    emit(r.observed);
    std::cout << ",\"nulls\":"; emit(r.scores);
    std::cout << ",\"maxima\":"; emit(r.maxima);
    std::cout << "}\n";
}

void bench(const Case& data, Resident& r, Workspace& w, unsigned launch) {
#ifdef GAFIME_MI_PREFIX_SHUFFLE
    constexpr unsigned ways = shuffle::generators<false>.size();
    constexpr std::array<unsigned, ways> order{0, 1, 3, 2};
    const auto& labels = shuffle::names;
    const auto run = [&](unsigned i, bool gate) {
        return w.run(LeanSwap, gate, {}, shuffle::generators<false>[i]);
    };
#else
    constexpr unsigned ways = arms;
    constexpr std::array<unsigned, ways> order{0, 1, 7, 2, 6, 3, 5, 4};
    const auto& labels = names;
    const auto run = [&](unsigned i, bool gate) { return w.run(Arm(i), gate); };
#endif
    for (unsigned a = 0; a < ways; ++a) run((a + launch) % ways, true);
    r.restore_check();
    identify(data, r, w);
    std::cout << ",\"launch\":" << launch << ",\"samples\":[";
    // Each complete Williams square balances positions and within-row
    // predecessor pairs. TG31 takes one square, TG32 two in opposite directions.
    for (unsigned row = 0; row < 8; ++row) {
        for (unsigned col = 0; col < ways; ++col) {
            const unsigned j = (launch + row / ways) % 2 ? ways - 1 - col : col;
            const unsigned arm = (order[j] + row + launch * 3) % ways;
            const auto v = run(arm, false);
            if (row || col) std::cout << ",";
            std::cout << "[" << std::quoted(labels[arm]) << ","
                      << v.request_ns << "," << v.shuffle_ns << "]";
        }
        r.restore_check();
    }
    std::cout << "]}\n";
}

void study(Library& lib, Policy policy, const std::string& name, int launch) {
    const auto data = fixture(name);
    const auto ids = (name == "tie" || name == "hidden" || name == "five_hidden")
        ? detail::Ids{0} : detail::Ids{};
    Resident r(lib, data, seed, ids);
    Workspace w(data, r, policy);
    if (launch < 0) gate(data, r, w);
    else bench(data, r, w, unsigned(launch));
    w.close();
    r.close();
}

int driver(int argc, char** argv) {
    std::cout << std::setprecision(17);
    check(argc == 4 || argc == 6, "prefix DSO DIGEST check|bench [LAUNCH PANEL]");
    const std::string mode(argv[3]);
    check((mode == "check" && argc == 4) || (mode == "bench" && argc == 6), "mode");
    cu(cudaSetDevice(0));
    const auto policy = device();
    int id = -1;
    cudaDeviceProp props{};
    cu(cudaGetDevice(&id));
    cu(cudaGetDeviceProperties(&props, id));
    check(id == 0 && props.major == 8 && props.minor == 9, "sm89 control");
    Library lib(argv[1], argv[2]);
    std::cout << "{\"dso\":" << std::quoted(lib.sha) << ",\"mode\":" << std::quoted(mode);
#ifdef GAFIME_MI_PREFIX_SHUFFLE
    if (mode == "check") shuffle::representation_control();
    std::cout << ",\"study\":\"TG32\"";
#endif
    std::cout << "}\n";
    if (mode == "check") {
        study(lib, policy, "tie", -1);
        for (auto* name : {"alone", "hidden", "five_alone", "five_hidden"})
            study(lib, policy, name, -1);
        for (const auto* key : panels) study(lib, policy, key, -1);
    } else {
        const std::string number(argv[4]), name(argv[5]);
        check(number.size() == 1 && number[0] >= '0' && number[0] <= '7', "launch");
        check(std::find(panels.begin(), panels.end(), name) != panels.end(), "fixture");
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
    std::cerr << "MI96 null bank: " << error.what() << '\n';
    return 1;
}
