// Private correctness check for the original default and five m78a modes.
// No timings. The CPU reference uses no CUDA-specific bin or tally helper.
#include "oracle80.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mi = gafime_cuda_v1::precision_kernel;
namespace {
using U = unsigned int;
using std::vector;
static_assert(sizeof(U) == 4 && mi::kMaxMiBins == 96 && mi::kMiWarpsPerBlock >= 8);
constexpr U poison = 0xa5a5a5a5u, prefix = 3, combos = 3, metrics = 3, slot = 1;
constexpr std::array<U, 5> modes = {0u, 2u, 6u, 8u, 9u};
constexpr U observers = U(modes.size()), launches_per_case = 1u + 2u*observers;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void cuda_ok(cudaError_t e) {
    check(e == cudaSuccess, cudaGetErrorString(e));
}
template<class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(const vector<T>& host) : n(host.size()) {
        cuda_ok(cudaMalloc(&p, n*sizeof(T)));
        try { put(host); }
        catch (...) { cudaFree(p); throw; }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void put(const vector<T>& host) {
        check(host.size() == n, "upload length");
        cuda_ok(cudaMemcpy(p, host.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    }
    vector<T> read() const {
        vector<T> host(n);
        cuda_ok(cudaMemcpy(host.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

void exact(const vector<U>& got, const vector<U>& want, U width, U mode) {
    check(got.size() == want.size(), "record length");
    for (size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "mode=%u offset=%zu stride=%u got=%u want=%u\n",
                         mode, i, width, got[i], want[i]);
            throw std::runtime_error("counter or guard mismatch");
        }
    }
}

enum Shape { OneLane, Gaps, Skew, Dense, Edges, Short, Tiny, Huge, Overflow,
             NoPairs, OnePair, FlatX, FlatY, OverflowSlot, Checkpoint };
struct Spec { const char* name; Shape shape; U bins, arity, rows; };

template<class S> struct Data {
    vector<S> x, y, means;
    vector<U> ids;
    Data(const Spec& c, U threads) : x((2+c.arity)*c.rows), y(c.rows),
            means(2+c.arity), ids(prefix, 0) {
        const S inf = std::numeric_limits<S>::infinity();
        const S nan = std::numeric_limits<S>::quiet_NaN();
        const S hi = std::numeric_limits<S>::max(), lo = std::numeric_limits<S>::min();
        // Columns 0 and 1 are tied but have distinct descriptors. Column 2
        // has its own invalid rows. Extra factors are shared and centered.
        means[0] = means[1] = S(2);
        means[2] = S(-3);
        for (U j = 0; j < combos; ++j) {
            ids.push_back(j);
            for (U f = 1; f < c.arity; ++f) ids.push_back(2+f);
        }
        for (U f = 1; f < c.arity; ++f) means[2+f] = S(f);
        for (U i = 0; i < c.rows; ++i) {
            const U lane = i % threads, step = i / threads;
            S a = S(int(i*17 % 37)-18), b = S(int(i*13 % 41)-20);
            S z = i%19 == 0 ? nan : S(int(i%11)-5);
            switch (c.shape) {
            case OneLane: {
                // Nine finite pairs. The invalid gap splits neither axis run.
                constexpr int ax[] = {0,0,0,0,1,1,1,1,0,0};
                constexpr int by[] = {0,0,0,2,2,2,1,1,0,0};
                if (lane == 31 && step != 2) { a = S(ax[step]); b = S(by[step])/S(2); }
                else { a = hi; b = nan; }
                z = a;
                break;
            }
            case Gaps:
                a = S((lane%7 + step/7)%9);
                b = S((lane%3 + step/3)%6);
                if (step%7 == 2) { a = -inf; b = hi; }
                if (step%11 == 5) { a = -hi; b = nan; }
                if (lane%13 == 0) { a = nan; b = inf; }
                if (step%13 == 9) { a = hi; b = -inf; }
                break;
            case OverflowSlot: {
                // At 17 same votes elect key zero, at 16 tie, then
                // empty and invalid-majority first rounds. Selected
                // warps repeatedly collide in lane 21. Lane 20 is missing
                // at the first drain and past the end on the last.
                const U p = lane % 32, group = (lane / 32) % 4;
                a = b = S(0);
                if (step == 0) {
                    if (group == 2 || (group == 3 && p < 20)) a = nan;
                    else if (p >= (group == 1 ? 16u : 17u)) a = b = S(3);
                } else if (step == 2 || step == 5) {
                    if (p == 20) b = nan;
                    else if (p == 21) a = S(3);
                } else if (step == 3 || step == 7) {
                    if (p == 20 || p == 21 || p == 4) b = S(3);
                } else if (step == 8 && p == 4) a = S(3);
                z = a;
                break;
            }
            case Checkpoint: {
                // One active warp with exactly 17 votes for (0,0) at
                // rounds 0 and 16, then 17 for (0,1) at round 32.
                // Lane 31 collides across renewal and fills both halves
                // before the third cold vote. Key zero is cold after 32.
                a = b = nan;
                if (step == 48) { a = S(1); b = S(0); }  // last 3 lanes
                else if (lane < 17) { a = S(0); b = S(step >= 32); }
                else if (lane == 31 && (step <= 2 || step == 15 ||
                         step == 16 || step == 31)) a = b = S(1);
                else if ((lane == 31 && step >= 32 && step <= 34) ||
                         ((lane == 30 || lane == 31) && step == 47)) a = b = S(0);
                z = a;
                break;
            }
            case Skew:
                a = i%173 == 0 ? S(9) : S(0);
                b = i%197 == 0 ? S(7) : S(0);
                if (i%181 == 0) b = nan;
                break;
            case Dense:
                a = S(i/c.bins); b = S(i%c.bins);
                break;
            case Edges: {
                const S knot = S((i/3)% (c.bins+1)) / S(c.bins);
                a = knot == 0 || knot == 1 || i%3 == 0 ? knot
                    : std::nextafter(knot, i%3 == 1 ? S(0) : S(1));
                b = i%2 == 0 ? S(1)-a : a;
                break;
            }
            case Short:
                if (i == 3) a = nan;
                if (i == 5) b = inf;
                break;
            case Tiny:
                a = i%2 ? lo : S(2)*lo; b = i%2 ? S(1) : S(0);
                break;
            case Huge:
                a = i%3 == 0 ? -hi : i%3 == 1 ? hi : S(0);
                b = (i%2 == 0 ? S(1) : S(2))*lo;
                break;
            case Overflow:
                if (i%4 == 0) { a = hi; b = -hi; }
                break;
            case NoPairs: if (i%2) b = nan; else a = z = -inf; break;
            case OnePair: if (i != 1) b = inf; break;
            case FlatX: a = S(3); break;
            case FlatY: b = S(-1); break;
            }
            x[i] = x[c.rows+i] = a;
            x[2*c.rows+i] = z;
            y[i] = b;
            for (U f = 1; f < c.arity; ++f) {
                S factor = f == 1 ? S(2) : f == 2 ? S(-0.5) : S(1);
                if (c.shape == Gaps && f == 2 && step%5 == 4) factor = nan;
                x[(2+f)*c.rows+i] = means[2+f] + factor;
            }
        }
    }
};

template<class S>
U bin(S x, S low, S high, U bins) {
    // Match pointwise rounding before truncation, including 0*Inf and Inf*0.
    const S range = high-low;
    const S scale = S(bins)/range;
    const S coordinate = (x-low)*scale;
    if (!(coordinate > S(0))) return 0;
    return U(std::min(S(bins-1), std::floor(coordinate)));
}

struct Ref { long double score = 0; U finite = 0; bool tallied = false; };
template<class S>
Ref reference(const Spec& c, const Data<S>& d, U candidate, U* out) {
    vector<std::pair<S,S>> pairs;
    const U* cols = d.ids.data() + prefix + candidate*c.arity;
    for (U i = 0; i < c.rows; ++i) {
        S x = d.x[cols[0]*c.rows+i];
        if (c.arity > 1) {
            x -= d.means[cols[0]];
            for (U f = 1; f < c.arity; ++f) {
                const S centered = d.x[cols[f]*c.rows+i] - d.means[cols[f]];
                x *= centered;
            }
        }
        if (std::isfinite(x) && std::isfinite(d.y[i])) pairs.emplace_back(x, d.y[i]);
    }
    Ref ref;
    ref.finite = U(pairs.size());
    if (ref.finite < 2) return ref;
    const auto xx = std::minmax_element(pairs.begin(), pairs.end(),
        [](auto a, auto b){return a.first < b.first;});
    const auto yy = std::minmax_element(pairs.begin(), pairs.end(),
        [](auto a, auto b){return a.second < b.second;});
    const S x0 = xx.first->first, x1 = xx.second->first;
    const S y0 = yy.first->second, y1 = yy.second->second;
    if (x0 == x1 || y0 == y1) return ref;
    ref.tallied = true;
    const U n = c.bins;
    U* hx = out+1;
    U* hy = hx+n;
    U* joint = hy+n;
    out[0] = ref.finite;
    std::fill(hx, joint+n*n, 0u);
    for (const auto& pair : pairs) {
        const U i = bin(pair.first, x0, x1, n), j = bin(pair.second, y0, y1, n);
        ++hx[i];
        ++hy[j];
        ++joint[i*n+j];
    }
    if (c.shape == OneLane) {
        check(ref.finite == 9 && hx[0] == 5 && hx[95] == 4 &&
              hy[0] == 4 && hy[48] == 2 && hy[95] == 3 &&
              joint[0] == 4 && joint[95] == 1 && joint[95*n+95] == 2 &&
              joint[95*n+48] == 2, "adversarial one-lane fixture");
    }
    if (candidate == 0 && c.shape == Dense)
        check(std::count(joint, joint+n*n, 1u) == n*n, "dense fixture");
    if (candidate == 0 && c.shape == Tiny)
        check(joint[n-1] == c.rows/2 && joint[n*(n-1)] == c.rows/2, "tiny fixture");
    if (candidate == 0 && c.shape == Huge)
        check(hx[0] == c.rows, "infinite span fixture");
    if (candidate == 0 && c.shape == Overflow)
        check(ref.finite == c.rows - (c.rows+3)/4, "overflow filtering fixture");
    if (c.shape == Checkpoint)
        check(ref.finite == 830 && hx[0] == 821 && hx[95] == 9 &&
              hy[0] == 552 && hy[95] == 278 && joint[0] == 549 &&
              joint[95] == 272 && joint[95*n] == 3 && joint[95*n+95] == 6,
              "checkpoint fixture");
    // Independent count-ratio form and long-double row-major summation.
    const U ax = n-U(std::count(hx, hx+n, 0u)), ay = n-U(std::count(hy, hy+n, 0u));
    const long double total = ref.finite;
    if (std::min(ax, ay) > 1) {
        long double sum = 0;
        for (U i = 0; i < n; ++i) for (U j = 0; j < n; ++j) {
            const long double count = joint[i*n+j];
            if (count > 0) sum += count * std::log(count*total / (1.L*hx[i]*hy[j]));
        }
        ref.score = std::max(0.L, sum - 0.5L*(ax-1)*(ay-1)) /
                    (total*std::log(1.L*std::min(ax,ay)));
    }
    return ref;
}

struct Stats {
    U cases = 0, launches = 0, observations = 0, scores = 0, tables = 0, exits = 0;
    uint64_t cells = 0;
    long double max_error = 0;
};

template<class S, class R, U Arity = 0, U Bins = 0>
void run(const Spec& c, U threads, const char* profile, Stats& stats) {
    check((!Arity || c.arity == Arity) && (!Bins || c.bins == Bins), "specialization");
    check((threads == 128 || threads == 256) && c.arity >= 1 && c.arity <= 5 &&
          c.bins >= 2 && c.bins <= 96 && c.rows && c.rows <= 71*256+3, "geometry");
    const Data<S> d(c, threads);
    const U stride = 1 + c.bins*(2+c.bins);
    const vector<U> blank(2 + (combos+1)*stride, poison);
    vector<U> expected = blank;
    const vector<R> guard(2 + (combos+1)*metrics, R(-19));
    std::array<Ref, combos> refs;
    for (U j = 0; j < combos; ++j) {
        refs[j] = reference(c, d, j, expected.data()+1+j*stride);
        const bool early = c.shape == NoPairs || c.shape == OnePair ||
                           (c.shape == FlatX && j < 2) || c.shape == FlatY;
        check(refs[j].tallied != early, "unexpected reference path");
        if (refs[j].tallied) { ++stats.tables; stats.cells += stride-1; }
        else ++stats.exits;
    }
    const size_t bytes = sizeof(S)*(d.x.size()+d.y.size()+d.means.size()) +
                         sizeof(U)*(d.ids.size()+blank.size()) + sizeof(R)*guard.size();
    check(bytes < 2u*1024u*1024u, "device buffer budget");
    Device<S> x(d.x), y(d.y), means(d.means);
    Device<U> ids(d.ids), obs(blank);
    Device<R> out(guard);
    vector<R> baseline;
    long double largest = 0;
    // One extra block must leave the extra observed and score records intact.
    constexpr U parent = 100;
    auto launch = [&](U mode, bool observed) {
        if (observed) obs.put(blank);
        out.put(guard);
#define ARGS80 x.p,y.p,means.p,ids.p,c.rows,c.arity,prefix,combos,metrics,slot,c.bins,out.p+1
#define RAW80(ID,NS) case ID: mi::NS::mutual_info_kernel<S,R,R,Arity,Bins> \
        <<<combos+1,threads>>>(ARGS80); break
#define BOTH80(M) RAW80(M,raw##M); \
        case M+10: mi::observe##M::mutual_info_kernel<S,R,R,Arity,Bins> \
        <<<combos+1,threads>>>(ARGS80,obs.p+1); break
        switch (mode + 10u*U(observed)) {
            RAW80(parent,original);
            BOTH80(0); BOTH80(2); BOTH80(6); BOTH80(8); BOTH80(9);
            default: throw std::logic_error("unexpected kernel mode");
        }
#undef BOTH80
#undef RAW80
#undef ARGS80
        cuda_ok(cudaGetLastError());
        cuda_ok(cudaDeviceSynchronize());
        ++stats.launches;
        if (observed) {
            exact(obs.read(), expected, stride, mode);
            ++stats.observations;
        }
        auto got = out.read();
        for (U i = 0; i < got.size(); ++i) {
            if (i == 0 || i > combos*metrics || (i-1)%metrics != slot) {
                check(got[i] == guard[i], "score guard overwritten");
                continue;
            }
            const Ref& ref = refs[(i-1)/metrics];
            const long double error = std::fabs(got[i] - ref.score);
            // Allow only floating-point log/reduction roundoff against the
            // independent CPU reference. All cross-mode bits must agree.
            const long double tol = sizeof(R) == 4 ? 2e-6L : 3e-13L;
            if (!(std::isfinite(got[i]) && got[i] >= 0 && error <= tol &&
                  (ref.tallied || got[i] == R(0)))) {
                std::fprintf(stderr, "mode=%u observed=%u slot=%u score=%.17g expected=%.19Lg\n",
                             mode,U(observed),i,double(got[i]),ref.score);
                throw std::runtime_error("score mismatch");
            }
            largest = std::max(largest,error);
            ++stats.scores;
        }
        check(std::memcmp(&got[1+slot], &got[1+metrics+slot], sizeof(R)) == 0, "tie");
        if (mode == parent) baseline = got;
        else if (std::memcmp(got.data(),baseline.data(),got.size()*sizeof(R)) != 0) {
            std::fprintf(stderr,"mode=%u observed=%u\n",mode,U(observed));
            throw std::runtime_error("score bits differ from parent default");
        }
    };
    launch(parent, false);
    for (U mode : modes) {
        launch(mode, false);
        launch(mode, true);
    }
    std::array<unsigned long long, combos> bits{};
    static_assert(sizeof(R) <= sizeof(bits[0]));
    for (U j = 0; j < combos; ++j)
        std::memcpy(&bits[j], &baseline[1+j*metrics+slot], sizeof(R));
    stats.max_error = std::max(stats.max_error,largest);
    ++stats.cases;
    std::printf("case,%s,%s,threads=%u,arity=%u,bins=%u,static=%u/%u,rows=%u,"
                "finite=%u/%u/%u,max_abs=%.5Lg,modes=02689,parent_bits=%016llx/%016llx/%016llx,"
                "device_bytes=%zu\n",
                profile,c.name,threads,c.arity,c.bins,Arity,Bins,c.rows,refs[0].finite,
                refs[1].finite,refs[2].finite,largest,bits[0],bits[1],bits[2],bytes);
}

template<class S, class R>
void suite(const char* profile, bool small, bool checkpoint, Stats& stats) {
    for (U t : {128u, 256u}) {
        auto test = [&](Spec c) {
            try {
                if (c.bins == 96) run<S,R,0,96>(c,t,profile,stats);
                else if constexpr (std::is_same_v<S,float> && std::is_same_v<R,double>) {
                    if (c.bins == 4) run<S,R,1,4>(c,t,profile,stats);
                    else run<S,R>(c,t,profile,stats);
                } else run<S,R>(c,t,profile,stats);
            } catch (...) {
                std::fprintf(stderr, "case=%s profile=%s threads=%u\n", c.name,profile,t);
                throw;
            }
        };
        if (checkpoint) {
            test({"checkpoint",Checkpoint,96,1,48*t+3});
            continue;
        }
        test({"one-lane",OneLane,96,1,9*t+32});
        test({"gaps",Gaps,33,5,29*t+7});
        test({"tiny",Tiny,17,1,512});
        test({"short",Short,4,1,17});
        test({"invalid",NoPairs,95,1,t+3});
        test({"slots",OverflowSlot,96,1,8*t+5});
        if (small) continue;
        test({"skew",Skew,96,2,71*t+3});
        test({"dense",Dense,96,1,96*96});
        test({"edges",Edges,95,1,3*96});
        test({"edges-small",Edges,3,1,3*4});
        test({"gaps-96",Gaps,96,3,31*t-11});
        test({"gaps-31",Gaps,31,2,37*t+19});
        test({"huge",Huge,65,1,2*t+3});
        test({"overflow",Overflow,63,2,7*t+1});
        test({"singleton",OnePair,7,1,t-1});
        test({"flat-x",FlatX,96,1,t+1});
        test({"flat-y",FlatY,5,3,t+1});
    }
}

// Seed *pending* suffixes one push below capacity. Earlier emitted counts are
// outside this helper test. Each push has a fresh destination so the joint
// UINT32_MAX split and its next increment never overflow a histogram cell.
constexpr U B = 96, cap = 1u<<25, words = B*(B+2), record = words+2;
constexpr U axis_cases = 4, probes = axis_cases+2, old_cell = 95*B+2;
__global__ void saturation(U* output) {
    __shared__ U table[words];
    const U k = blockIdx.x;
    mi::mode1::MiAxisRuns axis{};
    axis.x = ((k == 1 ? 4u : cap-1) - 1u)*128u + 95;
    axis.y = ((k == 0 || k == 3 ? 4u : cap-1) - 1u)*128u + 2;
    mi::mode3::MiJointRuns joint{};
    joint.cell = old_cell;
    joint.length = UINT32_MAX-1;
    for (U stage = 0; stage < 3; ++stage) {
        U* dest = output + (3*k+stage)*record;
        for (U i = 0; i < words; ++i) table[i] = 0;
        if (k < axis_cases) {
            const U x = stage == 2 ? 127 : (k == 3 && stage == 1 ? 0 : 95);
            const U y = stage == 2 ? 127 : (k == 3 && stage == 1 ? 95 : 2);
            axis.push(x,y,B,table,table+B,table+2*B);
            dest[0] = axis.x;
            dest[1] = axis.y;
        } else {
            const U next = stage == 2 ? 0 : (k == axis_cases+1 && stage == 1 ? 95 : old_cell);
            joint.push(next,table+2*B);
            dest[0] = joint.cell;
            dest[1] = joint.length;
        }
        for (U i = 0; i < words; ++i) dest[2+i] = table[i];
    }
}

void check_saturation() {
    vector<U> expected(probes*3*record, 0u);
    Device<U> out(vector<U>(expected.size(), poison));
    saturation<<<probes,1>>>(out.p);
    cuda_ok(cudaGetLastError());
    cuda_ok(cudaDeviceSynchronize());
    for (U k = 0; k < probes; ++k) {
        U* full = expected.data()+k*3*record;
        U* split = full+record;
        U* tail = split+record;
        if (k < axis_cases) {
            const U nx = k == 1 ? 5 : cap;
            const U ny = k == 0 || k == 3 ? 5 : cap;
            const U next_x = k == 3 ? 0 : 95;
            const U next_y = k == 3 ? 95 : 2;
            full[0] = (nx == cap ? 0xffffff80u : 512u) | 95u;
            full[1] = (ny == cap ? 0xffffff80u : 512u) | 2u;
            split[0] = next_x;
            split[1] = next_y;
            split[2+95] = nx;
            split[2+B+2] = ny;
            split[2+2*B+old_cell] = k == 2 ? cap : 5;
            tail[0] = tail[1] = 127;
            tail[2+next_x] = tail[2+B+next_y] = tail[2+2*B+next_x*B+next_y] = 1;
        } else {
            const U next_cell = k == axis_cases ? old_cell : 95;
            full[0] = old_cell;
            full[1] = UINT32_MAX;
            split[0] = next_cell;
            split[1] = 1;
            split[2+2*B+old_cell] = UINT32_MAX;
            tail[0] = 0;
            tail[1] = 1;
            tail[2+2*B+next_cell] = 1;
        }
    }
    exact(out.read(),expected,record,13);
    std::printf("saturation,axis=%u,joint=%u,pushes=%u\n",axis_cases,probes-axis_cases,3*probes);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string arg = argc == 1 ? "all" : argv[1];
        const bool all = arg == "all", small = arg == "small", checkpoint = arg == "checkpoint";
        check(argc <= 2 && (all || small || checkpoint || arg == "fp32" ||
                            arg == "mixed" || arg == "fp64"),
              "usage: oracle80 [all|fp32|mixed|fp64|small|checkpoint]");
        int device = -1, runtime = 0, driver = 0;
        cudaDeviceProp prop{};
        cuda_ok(cudaGetDevice(&device));
        cuda_ok(cudaGetDeviceProperties(&prop,device));
        cuda_ok(cudaRuntimeGetVersion(&runtime));
        cuda_ok(cudaDriverGetVersion(&driver));
        check(prop.major == 8 && prop.minor == 9 && prop.warpSize == 32 &&
              prop.maxThreadsPerBlock >= 256 && prop.sharedMemPerBlock >= 39u*1024u,
              "requires SM89, warp32, 256 threads and sufficient shared memory");
        std::printf("device,%d,%s,sm_%d%d,runtime=%d,driver=%d,parent=b9fd8b98,current=02c795fe\n",
                    device,prop.name,prop.major,prop.minor,runtime,driver);
        check_saturation();
        Stats stats;
        if (all || checkpoint || arg == "fp32") suite<float,float>("fp32",false,checkpoint,stats);
        if (all || checkpoint || arg == "mixed" || small) suite<float,double>("mixed",small,checkpoint,stats);
        if (all || checkpoint || arg == "fp64") suite<double,double>("fp64",false,checkpoint,stats);
        cuda_ok(cudaDeviceSynchronize());
        const U cases = checkpoint ? 6 : small ? 12 : all ? 102 : 34;
        const U exits = checkpoint ? 0 : small ? 6 : all ? 66 : 22;
        check(stats.cases == cases && stats.launches == launches_per_case*cases &&
              stats.scores == combos*stats.launches && stats.observations == observers*cases &&
              stats.tables+stats.exits == combos*cases && stats.exits == exits && stats.cells > 0,
              "incomplete coverage");
        cuda_ok(cudaDeviceReset());
        std::printf("PASS,%s,cases=%u,mi_launches=%u,scores=%u,observed_launches=%u,observed_tables=%u,"
                    "observed_cells=%llu,early_returns=%u,max_abs=%.6Lg\n",
                    arg.c_str(),stats.cases,stats.launches,stats.scores,stats.observations,
                    observers*stats.tables,static_cast<unsigned long long>(observers*stats.cells),
                    observers*stats.exits,stats.max_error);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL,%s\n",error.what());
        return 1;
    }
}
