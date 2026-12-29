// Standalone mixed MI96 candidate × draw experiment, no payload changes.
#include "cuda_mi_tag_device.cuh"
#include "cuda_mi_tag_cases.hpp"
#include "cuda_mi_tag_oracle.hpp"

#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace tag_study {
namespace {
using Clock = std::chrono::steady_clock;
using Scores = std::vector<double>;
constexpr unsigned arms = 4;
constexpr const char* names[] = {"native", "grid", "recount", "reuse"};

void check(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}
void cu(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T>
struct Buffer {
    T* p = nullptr;
    const std::size_t n;
    explicit Buffer(std::size_t count) : n(count) {
        check(n && n <= (std::size_t{1} << 26) / sizeof(T), "allocation outside study");
        cu(cudaMalloc(&p, bytes()));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) (void)cudaFree(p); }
    void release() {
        T* base = p;
        p = nullptr;
        cu(cudaFree(base));
    }
    std::size_t bytes() const { return n * sizeof(T); }
    void put(const std::vector<T>& data) const {
        check(data.size() == n, "upload size");
        cu(cudaMemcpy(p, data.data(), bytes(), cudaMemcpyHostToDevice));
    }
    void get(std::vector<T>& data) const {
        check(data.size() == n, "download size");
        cu(cudaMemcpy(data.data(), p, bytes(), cudaMemcpyDeviceToHost));
    }
    void fill(int byte) const { cu(cudaMemset(p, byte, bytes())); }
};

struct Mark {
    cudaEvent_t event{};
    Mark() { cu(cudaEventCreate(&event)); }
    Mark(const Mark&) = delete;
    Mark& operator=(const Mark&) = delete;
    ~Mark() { if (event) (void)cudaEventDestroy(event); }
    void release() {
        auto mark = event;
        event = nullptr;
        cu(cudaEventDestroy(mark));
    }
    void record() const { cu(cudaEventRecord(event)); }
    double us_to(const Mark& other) const {
        float delta = 0;
        cu(cudaEventElapsedTime(&delta, event, other.event));
        check(std::isfinite(delta) && delta >= 0.f, "event interval");
        return 1000. * delta;
    }
};

struct Trial {
    const Case& data;
    Shape g;
    Buffer<float> x, means, targets;
    Buffer<unsigned> combos;
    Buffer<unsigned char> tags;
    Buffer<Axis> axes;
    Buffer<double> values;
    Buffer<Audit> audit;
    Mark begin, ready, end;
    Data p;
    Scores result;
    std::vector<Audit> readings;

    explicit Trial(const Case& input)
        : data(input), g(input.shape), x(input.x.size()), means(input.means.size()),
          targets(input.targets.size()), combos(input.combos.size()),
          tags((g.draws + g.count) * g.rows), axes(g.draws + g.count),
          values(g.draws * g.count), audit(g.draws * g.count),
          p{x.p, means.p, targets.p, combos.p, tags.p, axes.p, values.p, audit.p},
          result(values.n), readings(values.n) {
        x.put(input.x);
        means.put(input.means);
        targets.put(input.targets);
        combos.put(input.combos);
        cu(cudaDeviceSynchronize());
    }
    void close() {
        cu(cudaDeviceSynchronize());
        begin.release(); ready.release(); end.release();
        audit.release(); values.release(); axes.release(); tags.release();
        combos.release(); targets.release(); means.release(); x.release();
    }
    void invalidate(bool detail, unsigned char pattern) {
        values.fill(255);  // NaN exposes every missing write
        if (detail) audit.fill(255);
        tags.fill(pattern);
        axes.fill(pattern);
        cu(cudaDeviceSynchronize());
    }
    template<bool detail>
    void launch(unsigned arm) {
        const dim3 grid(g.count, g.draws);
        switch (arm) {
            case 0:
                for (unsigned d = 0; d < g.draws; ++d) {
                    native::mutual_info_kernel<float, double, double, 0, bins>
                        <<<g.count, threads>>>(
                            p.x, p.targets + d * g.rows, p.means, p.combos, g.rows, g.arity,
                            0, g.count, 1, 0, bins, p.scores + d * g.count);
                    cu(cudaGetLastError());
                }
                return;
            case 1: scores<false, true, detail><<<grid, threads>>>(g, p); break;
            case 2: scores<true, true, detail><<<grid, threads>>>(g, p); break;
            case 3: scores<true, false, detail><<<grid, threads>>>(g, p); break;
            default: throw std::logic_error("arm");
        }
        cu(cudaGetLastError());
    }
    void tag(unsigned arm) {
        if (arm >= 2) {
            prepare<<<g.count + g.draws, threads>>>(g, p);
            cu(cudaGetLastError());
        }
    }
    void observe(unsigned arm, bool detail, unsigned char pattern) {
        invalidate(detail, pattern);
        tag(arm);
        if (detail) launch<true>(arm);
        else launch<false>(arm);
        values.get(result);
        if (detail && arm) audit.get(readings);
    }
};

using Word = std::uint64_t;
Word bits(double value) { return std::bit_cast<Word>(value); }

void require_same(const Scores& ref, const Scores& got) {
    check(got.size() == ref.size(), "score count");
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || bits(ref[i]) != bits(got[i])) {
            throw std::runtime_error("score mismatch at row " + std::to_string(i));
        }
    }
}

std::vector<unsigned> decisions(Shape g, const Scores& s) {
    std::vector<unsigned> hits(g.count, 0);
    for (unsigned draw = 1; draw < g.draws; ++draw) {
        const auto start = s.begin() + draw * g.count;
        const double top = *std::max_element(start, start + g.count);
        for (unsigned c = 0; c < g.count; ++c) hits[c] += top >= s[c];
    }
    return hits;
}

template<class T>
void emit(const std::vector<T>& items) {
    std::cout << '[';
    const char* sep = "";
    for (const auto& row : items) {
        std::cout << sep << row;
        sep = ",";
    }
    std::cout << ']';
}

Word append(Word h, Word v) { return (h ^ v) * prime; }
Word score_hash(const Scores& scores) {
    Word h = basis;
    for (double score : scores) h = append(h, bits(score));
    return h;
}
Word input_hash(const Case& c) {
    Word h = basis;
    for (const auto* a : {&c.x, &c.means, &c.targets})
        for (float v : *a) h = append(h, std::bit_cast<unsigned>(v));
    for (unsigned v : c.combos) h = append(h, v);
    return h;
}
void header(const Case& c) {
    const Shape g = c.shape;
    std::cout << "{\"case\":\"" << c.name << "\",\"shape\":[" << g.rows << ',' << g.cols
              << ',' << g.arity << ',' << g.count << ',' << g.draws
              << "],\"input_fnv\":" << input_hash(c);
}

void gate(const Case& input) {
    const auto ref = reference(input);
    Trial t(input);
    t.observe(0, false, 255);
    const Scores expected = t.result;
    const auto hits = decisions(t.g, expected);
    if (input.name == "ties") {
        check(expected.size() == 8 && expected.front() > 0. &&
              std::all_of(expected.begin(), expected.end(), [&](double v) {
                  return bits(v) == bits(expected.front());
              }), "binary partition ties");
        check(hits == std::vector<unsigned>{3, 3}, "inclusive ties");
    }
    if (input.name == "stale_decision") {
        check(hits == std::vector<unsigned>{20} && expected[0] > 0., "inclusive repeated gather");
        check(std::all_of(expected.begin()+1, expected.end(),
                          [&](double v){ return v > expected[0]; }), "stale-range control");
    }
    std::vector<Word> words;
    std::array<unsigned, 5> routes{};
    Word hist = basis;
    double error = 0.;
    for (std::size_t j = 0; j < expected.size(); ++j) {
        const auto& obs = ref.audit.at(j);
        ++routes.at(obs.route);
        hist = append(hist, obs.joint);
        const auto diff = std::abs(expected[j] - ref.scores.at(j));
        check(std::isfinite(diff) && diff <= 2e-13, "independent normalized MI");
        error = std::max(error, diff);
        words.push_back(bits(expected[j]));
    }
    // Alternate poison values so zero-filled bins or a reused axis cannot
    // accidentally pass because an earlier use wrote the correct value.
    for (unsigned arm : {3u, 1u, 2u, 0u}) {
        for (bool detail : {true, false}) {
            if (!arm && detail) continue;
            t.observe(arm, detail, detail ? 0xa5 : 0x5a);
            require_same(expected, t.result);
            check(decisions(t.g, t.result) == hits, "inclusive maximum");
            if (!detail) continue;
            for (std::size_t j = 0; j < t.readings.size(); ++j) {
                const auto want = ref.audit.at(j);
                const auto got = t.readings[j];
                if (got.route != (arm == 1 ? unsigned(Route::Raw) : want.route) ||
                    got.paired != want.paired || got.x_active != want.x_active ||
                    got.y_active != want.y_active || got.joint != want.joint) {
                    throw std::runtime_error("route/count mismatch at " + std::to_string(j));
                }
            }
        }
    }
    const auto workspace = t.tags.bytes()+t.axes.bytes();
    t.close();
    header(input);
    std::cout << ",\"extra_bytes\":" << workspace << ",\"routes\":";
    emit(std::vector<unsigned>(routes.begin(), routes.end()));
    std::cout << ",\"max_error\":" << error << ",\"scores_fnv\":" << score_hash(expected)
              << ",\"histograms_fnv\":" << hist << ",\"score_bits\":";
    emit(words);
    std::cout << ",\"exceedances\":";
    emit(hits);
    std::cout << "}\n";
}

void measure(Trial& t, unsigned arm, const Scores& expected, bool transfer, unsigned rep) {
    // Derived inputs are rebuilt on EVERY sample. Initialization, poison,
    // audit, input generation, consumer work and decision checks are untimed.
    // Device events are always reported separately from the host interval.
    t.invalidate(false, rep & 1 ? 0x5a : 0x3c);
    const auto begin = Clock::now();
    if (transfer) {
        t.x.put(t.data.x); t.means.put(t.data.means);
        t.targets.put(t.data.targets); t.combos.put(t.data.combos);
    }
    t.begin.record();
    t.tag(arm);
    t.ready.record();
    t.launch<false>(arm);
    t.end.record();
    cu(cudaEventSynchronize(t.end.event));
    if (transfer) t.values.get(t.result);
    const auto end = Clock::now();
    if (!transfer) t.values.get(t.result);
    require_same(expected, t.result);
    const double us = std::chrono::duration<double, std::micro>(end - begin).count();
    check(us > 0. && std::isfinite(us), "elapsed time");
    const double elapsed = t.begin.us_to(t.end);
    check(elapsed > 0., "nonpositive GPU duration");
    std::cout << "[\"" << names[arm] << "\"," << us << ',' << elapsed << ','
              << t.begin.us_to(t.ready) << ',' << t.ready.us_to(t.end) << ']';
}

void bench(const Case& input, unsigned launch) {
    oracle_detail::validate(input);
    Trial t(input);
    t.observe(0, false, 255);
    const Scores baseline = t.result;
    for (unsigned i = 0; i < 2 * arms; ++i) {
        t.observe((launch+i) % arms, false, 0x3c);
        require_same(baseline, t.result);
    }
    constexpr unsigned order[] = {0, 1, 3, 2};  // balanced first-order sequences
    header(input);
    std::cout << ",\"launch\":" << launch << ",\"scores_fnv\":" << score_hash(baseline)
              << ",\"samples\":[";
    for (unsigned i = 0; i < 8; ++i) {
        for (unsigned mode = 0; mode < 2; ++mode) {
            if (mode || i) std::cout << ',';
            const bool transfer = ((mode + launch + i / arms) % 2) != 0;
            std::cout << "[\"" << (transfer ? "transfer" : "resident") << "\"";
            for (unsigned id : order) {
                std::cout << ',';
                measure(t, (id + i + launch) % arms, baseline, transfer, i);
            }
            std::cout << ']';
        }
    }
    t.close();
    std::cout << "]}\n";
}

void device() {
    int id = -1, driver = 0, runtime = 0;
    cudaDeviceProp prop{};
    cu(cudaGetDevice(&id));
    cu(cudaGetDeviceProperties(&prop, id));
    cu(cudaDriverGetVersion(&driver));
    cu(cudaRuntimeGetVersion(&runtime));
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(
        prop.major, prop.maxThreadsPerBlock);
    check(policy.threads_per_block == threads && prop.warpSize == 32 &&
          prop.maxThreadsPerBlock >= int(threads) &&
          prop.sharedMemPerBlock >= 40960 &&
          prop.maxGridSize[1] >= int(max_draws) && prop.maxGridSize[0] >= int(max_count+max_draws),
          "unsupported CUDA device");
    std::size_t available, total;
    cu(cudaMemGetInfo(&available, &total));
    check(available >= 512u * 1024u * 1024u, "insufficient free VRAM");
    std::cout << "{\"cuda\":" << std::quoted(prop.name) << ",\"device\":" << id
              << ",\"sm\":" << prop.major*10+prop.minor
              << ",\"multiprocessors\":" << prop.multiProcessorCount
              << ",\"driver\":" << driver << ",\"runtime\":" << runtime
              << ",\"toolkit\":" << CUDART_VERSION << "}\n";
}

}  // namespace
}  // namespace tag_study

int main(int argc, char** argv) {
    using namespace tag_study;
    std::string name;
    try {
        std::cout << std::setprecision(17);
        const bool audit = argc == 2 && std::string(argv[1]) == "check";
        check(audit || (argc == 4 && std::string(argv[1]) == "bench" &&
                        std::string(argv[2]).size() == 1 && argv[2][0] >= '0' && argv[2][0] <= '3'),
              "use check or bench 0..3 timed_case");
        if (audit) {
            device();
            for (bool timed : {false, true}) {
                for (const auto& key : case_names(timed)) {
                    name = key;
                    gate(make_case(key));
                }
            }
        } else {
            name = argv[3];
            const auto valid = case_names(true);
            check(std::find(valid.begin(), valid.end(), name) != valid.end(), "unknown timing fixture");
            device();
            bench(make_case(name), unsigned(argv[2][0] - '0'));
        }
        return std::cout.flush() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << name << " failed: " << e.what() << '\n';
        return 1;
    }
}
