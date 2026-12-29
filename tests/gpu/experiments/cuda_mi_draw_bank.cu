// Opt-in, single-owner, SM89 laboratory. See cuda_mi_draw_bank.md.
#include "cuda_mi_draw_workspace.hpp"

#include <cinttypes>

namespace {
namespace trial {

constexpr unsigned arms = methods.size();
static_assert(arms == 18 && arms == names.size() && std::size(workloads) == 6);

void device() {
    checked(cudaSetDevice(0), "select device");
    cudaDeviceProp p{};
    checked(cudaGetDeviceProperties(&p, 0), "device properties");
    require(p.major == 8 && p.minor == 9 && p.warpSize == 32 &&
        p.maxThreadsPerBlock >= int(threads), "this trial requires SM89");
    int driver = 0, runtime = 0;
    checked(cudaDriverGetVersion(&driver), "driver API version");
    checked(cudaRuntimeGetVersion(&runtime), "runtime version");
    // Emit a short hardware label only, without UUID, PCI address or machine name.
    for (const char* s = p.name; *s; ++s) {
        require(*s >= ' ' && *s < 127 && *s != '"' && *s != '\\', "non-JSON device label");
    }
    std::printf("{\"device\":\"%s\",\"sm\":89,\"sms\":%d,\"warp\":32,"
        "\"driver_api\":%d,\"runtime\":%d,\"headers\":%d,\"arms\":[",
        p.name, p.multiProcessorCount, driver, runtime, CUDART_VERSION);
    for (unsigned a = 0; a < arms; ++a) std::printf("%s\"%s\"", a ? "," : "", names[a]);
    std::printf("]}\n");
}

template<typename T>
uint64_t digest(const std::vector<T>& v) {
    // FNV-1a is a repeatability fingerprint. Keep the actual score bits;
    // the receipt itself is bound separately with SHA-256.
    uint64_t h = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(T); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
    return h;
}

void bits(const char* field, const Values& v) {
    std::printf(",\"%s\":[", field);
    for (size_t i = 0; i < v.size(); ++i)
        std::printf("%s\"%016" PRIx64 "\"", i ? "," : "", std::bit_cast<uint64_t>(v[i]));
    std::printf("]");
}

void rejection_controls(Resident& r, const Reference& ref, const Trial& t) {
    const auto g = ref.g;
    require(ones_in({-0.f, +0.f, 1.f}) == 1, "signed zeros");
    for (float bad : {std::nextafter(0.f, 1.f), std::nextafter(1.f, 0.f),
                      -1.f, float(INFINITY), std::numeric_limits<float>::quiet_NaN()}) {
        require(ones_in({0.f, 1.f, bad}) == UINT32_MAX, "not a binary target");
    }
    for (auto bad : {Geometry{g.rows, g.width, g.draws, 0}, Geometry{g.rows, g.width, g.draws, g.rows},
                     Geometry{max_rows+1, 3, 3, 1}, Geometry{g.rows, max_features+1, 3, 1},
                     Geometry{g.rows, 3, max_draws+1, 1}, Geometry{g.rows, 3, 0, 1}}) {
        require(!bad.eligible(), "unsafe shape");
    }
    // Even an in-range explicit schedule may gather one row repeatedly.
    // Prove that it falls outside the experiment, then use the ordinary ABI.
    std::vector<uint64_t> offsets(g.ysize(), 0);
    r.base.permutations.target_offsets = {offsets.data(), offsets.size()};
    require(!r.admits(), "admitted gather");
    Values p(ref.p.size());
    r.native(g.draws, false, ref.thresholds, p);
    require(p.size() == 1 && p[0] == .25, "repeated offsets must change the null");
    r.base.permutations.target_offsets = {};
    r.verify_target();
    r.base.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
    require(!t.reusable(), "admitted graph");
    r.base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;

    // Separate saved input checks from residency. Never submit with forged
    // generations. Challenge only the read-only test for matching inputs.
    require(t.reusable(), "expected current trial");
    for (auto member : {&ObservedInputs::features, &ObservedInputs::target,
                        &ObservedInputs::descriptor}) {
        auto other = t.observed;
        other.*member ^= 1;
        require(!t.reusable_for(other), "ignored saved generation");
    }
    auto other = t.observed;
    std::swap(other.order[0], other.order[1]);
    require(!t.reusable_for(other), "ignored saved order");
    const auto refresh = [&]() {
        const auto scores = r.execute();
        r.base.permutations.permutation_count = g.draws;
        require(t.reusable_for(ObservedInputs(r)), "descriptor refresh failed");
        require(!t.reusable(), "admitted stale observations after refresh");
        return scores;
    };

    // Verify fail-closed admission against an actual late target replacement.
    auto changed = r.input.y;
    changed.back() = std::nextafter(1.f, 0.f);
    const auto update = [&r](const std::vector<float>& target) {
        const auto view = smoke::const_view(GAFIME_DTYPE_F32, target.data(), target.size());
        abi(gafime_gpu_matrix_update_target_v2(r.owner.handle, &r.protocol.route, &view,
            target.size()), "update target");
    };
    update(changed);
    require(!r.admits(), "admitted one-ulp target");
    update(r.input.y);
    require(r.admits() && r.matrix().target_generation != t.observed.target && !t.reusable(),
        "admitted stale observations");
    equal_bits(r.observed, refresh(), "target restore");
    const auto upload = [&r, g](const std::vector<float>& x) {
        const auto xv = smoke::const_view(GAFIME_DTYPE_F32, x.data(), x.size());
        const auto yv = smoke::const_view(GAFIME_DTYPE_F32, r.input.y.data(), r.input.y.size());
        abi(gafime_gpu_matrix_upload_v2(r.owner.handle, &r.protocol.route, &xv, &yv,
            g.rows, g.width), "replace X");
    };
    auto missing = r.input.x;
    missing.back() = std::numeric_limits<float>::quiet_NaN();
    upload(missing);
    require(!r.admits(), "admitted incomplete X");
    upload(r.input.x);
    require(r.admits() && r.matrix().feature_generation != t.observed.features && !t.reusable(),
        "admitted stale X tags");
    equal_bits(r.observed, refresh(), "feature restore");
    // A different but fully resident descriptor order must still be rejected.
    const auto before = ObservedInputs(r);
    std::swap(r.descriptors[0], r.descriptors[1]);
    ++r.base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT];
    auto expected = r.observed;
    std::swap(expected[0], expected[1]);
    equal_bits(expected, refresh(), "new descriptor order");
    require(!t.reusable_for(before), "admitted reordered resident descriptors");
    std::swap(r.descriptors[0], r.descriptors[1]);
    ++r.base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT];
    equal_bits(r.observed, refresh(), "original descriptor order");
    require(!t.reusable_for(before), "admitted later descriptor generation");
    r.verify_target();
}

struct Sample {
    unsigned arm;
    Time time;
};

// Williams square, even arm count. Each ordered predecessor pair occurs
// exactly once within rounds, and each arm occupies every position.
unsigned arm_at(unsigned launch, unsigned round, unsigned i) {
    if (launch & 1u) i = arms - 1 - i;
    const unsigned offset = i & 1u ? (i + 1)/2 : arms - i/2;
    return (round + launch*3 + offset) % arms;
}

void study(Case spec, int launch) {
    std::fprintf(stderr, "case=%s\n", spec.name);
    Input input(spec);
    Resident r(input);
    Reference ref(r);
    const auto g = ref.g;
    uint64_t peak = 0;
    abi(gafime_gpu_permutation_memory_peak_v2(r.owner.handle, &r.protocol, ref.p.size(), &peak),
        "ordinary permutation memory query");
    require(peak > 0, "missing memory forecast");
    Trial t(r, ref);
    std::array<Sample, arms * arms> samples{};
    unsigned collected = 0;
    for (unsigned a = 0; a < arms; ++a) {
        std::fprintf(stderr, "audit=%s\n", names[a]);
        t.run(methods[a], true);
        if (interleaved(methods[a])) t.across_draws<true>(methods[a]);
    }
    if (launch >= 0) {
        for (auto method : methods) t.run(method, false);
        for (unsigned round = 0; round < arms; ++round) {
            for (unsigned i = 0; i < arms; ++i) {
                const auto a = arm_at(launch, round, i);
                samples[collected++] = {a, t.run(methods[a], false)};
            }
        }
        for (auto method : methods) t.run(method, true);
    }
    if (spec.kind == Kind::Hidden) rejection_controls(r, ref, t);
    equal_bits(r.observed, r.execute(), "ordinary observation after trial");
    r.verify_target();
    std::printf("{\"case\":\"%s\",\"rows\":%u,\"width\":%u,\"draws\":%u,"
        "\"ones\":%u,\"seed\":%" PRIu64 ",\"launch\":%d,\"max_error\":%.17g,"
        "\"abi_forecast\":%" PRIu64 ",\"all_device\":%zu,\"all_pinned\":%zu,"
        "\"prefix_pool\":%zu,\"prepack_ns\":%" PRIu64 ",\"device\":[", spec.name, g.rows, g.width, g.draws,
        g.ones, spec.seed, launch, ref.worst, peak, t.allocated(),
        t.host.size + t.bits.size + t.masks.size + t.ids.size,
        t.initial.size() + t.scratch.size(), t.preparation);
    for (unsigned a = 0; a < arms; ++a) std::printf("%s%zu", a ? "," : "", t.live(methods[a]));
    std::printf("],\"input_fnv64\":[");
    bool first = true;
    for (auto h : {digest(input.x), digest(input.y), digest(r.descriptors), digest(ref.bank),
                   digest(ref.tags), digest(ref.marginal), digest(ref.joint)}) {
        std::printf("%s\"%016" PRIx64 "\"", first ? "" : ",", h);
        first = false;
    }
    std::printf("],\"hits\":[");
    for (size_t i = 0; i < ref.hits.size(); ++i)
        std::printf("%s%u", i ? "," : "", ref.hits[i]);
    std::printf("]");
    bits("observed", r.observed);
    bits("null", ref.scores);
    bits("maxima", ref.maxima);
    bits("p", ref.p);
    std::printf(",\"ns\":[");
    for (unsigned i = 0; i < collected; ++i) {
        const auto s = samples[i];
        std::printf("%s[%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
            i ? "," : "", i/arms, s.arm, s.time.wall, s.time.admission, s.time.shuffle);
    }
    std::printf("]}\n");
    require(std::fflush(stdout) == 0, "receipt write");
}

unsigned index(const char* arg, unsigned max_value) {
    require(arg[0] >= '0' && arg[0] <= '0' + int(max_value) && arg[1] == '\0', "invalid index");
    return arg[0] - '0';
}

}  // namespace trial
}  // namespace

int main(int argc, char** argv) try {
    const bool check = argc == 2 && std::string_view(argv[1]) == "check";
    const bool timing = argc == 4 && std::string_view(argv[1]) == "bench";
    trial::require(check || timing, "usage: bank check | bank bench <group 0..2> <launch 0..3>");
    const auto group = check ? 0 : trial::index(argv[2], 2);
    const auto launch = check ? 0 : trial::index(argv[3], 3);
    trial::device();
    if (check) {
        for (auto c : trial::controls) trial::study(c, -1);
        for (auto c : trial::workloads) trial::study(c, -1);
    } else {
        for (unsigned i = 0; i < 2; ++i)
            trial::study(trial::workloads[2*group + (i ^ (launch & 1u))], launch);
    }
    trial::checked(cudaDeviceSynchronize(), "final device status");
    std::printf("{\"complete\":true,\"mode\":\"%s\",\"group\":%u,\"launch\":%u}\n",
        check ? "check" : "bench", group, launch);
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "trial failed: %s\n", e.what());
    return 1;
}
