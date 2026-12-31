// Untimed static-96 mixed observation of two renewing CUDA MI tally arms.
// A site is a nonempty logical update, not an instruction or a timing.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "carry78host.hpp"

__device__ __forceinline__ void log78(uint32_t& sites, uint32_t& lanes, bool active) {
    const auto n = __popc(__ballot_sync(0xffffffffu, active));
    sites += n != 0;
    lanes += n;
}

#include "carry78.cuh"

namespace mi = gafime_cuda_v1::precision_kernel;
namespace {
using U = unsigned int;
using std::vector;
static_assert(sizeof(U) == 4 && mi::kMaxMiBins == 96);
constexpr U poison = 0xa5a5a5a5u, prefix = 3, metrics = 3, slot = 1;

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
        put(host);
    }
    Device(const Device&) = delete;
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


using Log = carry78::Trace;
using Word = unsigned long long;
static_assert(std::is_trivially_copyable_v<Log> && sizeof(Log) == 23 * sizeof(U));
static_assert(prefix == carry78::prefix && mi::kMaxMiBins == carry78::bins);
struct Coverage {
    U cases{}, launches{}, tables{}, scores{}, traces{};
    long double worst{};
};
constexpr Word basis = 14695981039346656037ULL;
void feed(Word& tag, Word value) { tag = (tag ^ value) * 1099511628211ULL; }
template<class T> Word verify(const vector<T>& got, const vector<T>& expected,
                              size_t stride, U mode) {
    check(got.size() == expected.size(), "extent");
    static_assert(sizeof(T)%sizeof(U) == 0);
    Word tag = basis;
    for (size_t i=0; i<got.size(); ++i) {
        U actual[sizeof(T)/sizeof(U)], want[sizeof(T)/sizeof(U)];
        std::memcpy(actual,&got[i],sizeof(T));
        std::memcpy(want,&expected[i],sizeof(T));
        for (size_t k=0; k<std::size(want); ++k) {
            if (actual[k] != want[k]) {
                std::fprintf(stderr,"mode=%u offset=%zu stride=%zu field=%zu got=%u want=%u\n",
                             mode,i,stride,k,actual[k],want[k]);
                throw std::runtime_error("count, event or guard mismatch");
            }
            feed(tag,actual[k]);
        }
    }
    return tag;
}

// One live warp. Renew the 17-voter hot key at t=16. Cold masks
// either conflict across the boundary, fit in disjoint slots, or
// collide every round. Counts refer to nonempty logical source sites.
carry78::Fixture constructed(U threads,U variant) {
    carry78::Fixture f{};
    f.pattern="tight";
    f.order=variant==0?"overlap":variant==1?"disjoint":"fixed_lane";
    f.rows=16*threads+32;
    f.threads=threads;
    f.arity=f.count=1;
    f.means={0.0f};
    f.ids={poison,poison,poison,0u};
    f.y.assign(f.rows,std::numeric_limits<float>::quiet_NaN());
    for (U t : {0u,16u}) std::fill_n(f.y.begin()+t*threads,17,0.0f);
    for (U t=0;t<=16;++t)
        if (variant==2 || t==0 || t==16)
            f.y[t*threads+31-U(variant==1 && t==16)]=1.0f;
    f.x=f.y;
    Word tag=basis;
    for(const auto v:f.y) {
        U bits;
        std::memcpy(&bits,&v,sizeof(bits));
        feed(tag,bits);
    }
    f.input_tag=tag;
    return f;
}

void tight(const carry78::Oracle& cpu,U variant) {
    const U cold=variant==2 ? 17 : 2;
    check(cpu.table.at(0)==34+cold && cpu.table.at(193)==34 &&
          cpu.table.at(9408)==cold,"hot and cold corners");
    const auto a=carry78::totals(cpu.mode8), b=carry78::totals(cpu.mode9);
    for(const auto& e:{a,b}) {
        check(e.kept==1 && e.hot_flushes==1 && e.hot_pairs==34 &&
              e.cold_lanes==cold && e.cold_sites==cold && !e.fallback_lanes,
              "17-voter checkpoint");
    }
    check(a.drain_sites+a.tail_sites==(variant==1?1:cold) &&
          a.drain_lanes+a.tail_lanes==cold && b.spill_sites+b.low_sites+b.high_sites==cold &&
          b.spill_lanes+b.low_lanes+b.high_lanes==cold, "tight closing packet");
}

void run(const carry78::Fixture& f, bool small, U index, Coverage& all) {
    const U threads=f.threads, count=f.count, warps=threads/32;
    const U bins=carry78::bins, width=carry78::record;
    check((threads==128 || threads==256) && count && count<=276 && f.rows<=81923 &&
          f.rows && f.arity>=1 && f.arity<=5 && f.x.size()==f.means.size()*f.rows &&
          f.ids.size()==prefix+count*f.arity && f.y.size()==f.rows, "geometry");
    const auto cpu=carry78::oracle(f);
    if (small && index>=carry78::small_cases) tight(cpu,index-carry78::small_cases);
    else if (small) carry78::verify_small(index,f,cpu);
    else carry78::verify_full(index,f,cpu);
    check(cpu.table.size()==count*width && cpu.scores.size()==count &&
          cpu.mode8.size()==count*warps && cpu.mode9.size()==count*warps,"CPU sizes");
    const vector<U> blank(2+(count+1)*width,poison);
    auto expected=blank;
    std::copy(cpu.table.begin(),cpu.table.end(),expected.begin()+1);
    const vector<double> guard(2+(count+1)*metrics,-19.0);
    Log poison_log;
    std::memset(&poison_log,0xa5,sizeof(Log));
    const vector<Log> clean(2+(count+1)*warps,poison_log);
    const size_t bytes=(f.x.size()+f.y.size()+f.means.size())*sizeof(float)
                      +(f.ids.size()+blank.size())*sizeof(U)
                      +clean.size()*sizeof(Log)+guard.size()*sizeof(double);
    check(bytes<32u*1024u*1024u,"device buffer budget");
    Device<float> x(f.x), y(f.y), means(f.means);
    Device<U> ids(f.ids), obs(blank);
    Device<Log> events(clean);
    Device<double> score(guard);
    std::printf("case,%s,%s,threads=%u,rows=%u,arity=%u,candidates=%u,device_bytes=%zu,"
                "table_tag=%016llx,input_tag=%016llx\n",
                f.pattern.c_str(),f.order.c_str(),threads,f.rows,f.arity,count,bytes,
                Word(cpu.table_tag),Word(f.input_tag));
    vector<double> reference;
    Word score_tag=basis;
    long double worst=0;
    for (U mode : {0u,2u,6u,8u,9u}) {
        for (bool probe : {false,true}) {
            if (probe && mode<8) continue;
            score.put(guard);
            if (probe) { obs.put(blank); events.put(clean); }
            // Include one excess block and guard words on all sides.
#define ARGS78 x.p,y.p,means.p,ids.p,f.rows,f.arity,prefix,count,metrics,slot,bins,score.p+1
#define RAW78(M) case M: mi::raw##M::mutual_info_kernel<float,double,double,0,96> \
    <<<count+1,threads>>>(ARGS78); break
#define PROBE78(M) case M+10: mi::observe##M::mutual_info_kernel<float,double,double,0,96> \
    <<<count+1,threads>>>(ARGS78,obs.p+1,events.p+1); break
            switch (mode+10*U(probe)) {
                RAW78(0); RAW78(2); RAW78(6); RAW78(8); RAW78(9);
                PROBE78(8); PROBE78(9);
                default: throw std::logic_error("unexpected mode");
            }
#undef RAW78
#undef PROBE78
#undef ARGS78
            cuda_ok(cudaGetLastError());
            cuda_ok(cudaDeviceSynchronize());
            ++all.launches;
            auto got=score.read();
            for (U j=0;j<got.size();++j) {
                if (!j || j>count*metrics || (j-1)%metrics!=slot) {
                    check(got[j]==guard[j],"score overwrote guard or other metric");
                    continue;
                }
                const auto delta=std::fabs(got[j]-cpu.scores[(j-1)/metrics]);
                check(std::isfinite(got[j]) && got[j]>=0 && delta<=3e-13L,"long-double score");
                worst=std::max(worst,delta);
                if (!mode) {
                    Word bits;
                    std::memcpy(&bits,&got[j],sizeof(bits));
                    feed(score_tag,bits);
                }
                ++all.scores;
            }
            if (!mode) reference=got;
            else check(std::memcmp(got.data(),reference.data(),got.size()*sizeof(double))==0,
                       "score words differ from raw mode zero");
            if (!probe) continue;
            const auto& want=mode==8?cpu.mode8:cpu.mode9;
            auto trace_expected=clean;
            std::copy(want.begin(),want.end(),trace_expected.begin()+1);
            const auto table_guard_tag=verify(obs.read(),expected,width,mode);
            const auto trace_guard_tag=verify(events.read(),trace_expected,warps,mode);
            const auto e=carry78::totals(want);
            const U sites=e.hot_flushes+e.fallback_sites+e.drain_sites+e.tail_sites+
                          e.spill_sites+e.low_sites+e.high_sites;
            const U lanes=e.hot_flushes+e.fallback_lanes+e.drain_lanes+e.tail_lanes+
                          e.spill_lanes+e.low_lanes+e.high_lanes;
            std::printf("events,%s,%s,threads=%u,mode=%u,sites=%u,lanes=%u,rounds=%u,"
                        "checkpoints=%u,matches=%u,confirmations=%u,kept=%u,flushes=%u,hot_pairs=%u,"
                        "votes=%u,windows=%u,fallback=%u/%u,cold=%u/%u,drain=%u/%u,tail=%u/%u,"
                        "spill=%u/%u,low=%u/%u,high=%u/%u,table_with_guards=%016llx,trace_with_guards=%016llx\n",
                        f.pattern.c_str(),f.order.c_str(),threads,mode,sites,lanes,e.rounds,e.checkpoints,e.matches,
                        e.confirmations,e.kept,e.hot_flushes,e.hot_pairs,e.staged_votes,e.periodic_windows,
                        e.fallback_sites,e.fallback_lanes,e.cold_sites,e.cold_lanes,e.drain_sites,e.drain_lanes,
                        e.tail_sites,e.tail_lanes,e.spill_sites,e.spill_lanes,e.low_sites,e.low_lanes,e.high_sites,
                        e.high_lanes,table_guard_tag,trace_guard_tag);
            all.tables+=count;
            all.traces+=count*warps;
        }
    }
    ++all.cases;
    all.worst=std::max(all.worst,worst);
    std::printf("verified,%s,%s,threads=%u,score_tag=%016llx,max_abs=%.8Lg\n",
                f.pattern.c_str(),f.order.c_str(),threads,score_tag,worst);
}
} // namespace

int main(int argc, char** argv) try {
    const std::string arg = argc == 1 ? "all" : argv[1];
    check(argc<=2 && (arg=="all" || arg=="small"),"usage: carry78 [all|small]");
    int dev = -1, runtime = 0, driver = 0;
    cudaDeviceProp prop{};
    cuda_ok(cudaGetDevice(&dev));
    cuda_ok(cudaGetDeviceProperties(&prop,dev));
    cuda_ok(cudaRuntimeGetVersion(&runtime));
    cuda_ok(cudaDriverGetVersion(&driver));
    check(prop.major == 8 && prop.minor == 9 && prop.warpSize == 32 &&
          prop.maxThreadsPerBlock >= 256 && prop.sharedMemPerBlock >= 38000,
          "requires SM89, warp32, 256 threads and sufficient shared memory");
    std::printf("device,%d,%s,sm_%d%d,runtime=%d,driver=%d,profile=mixed,bins=96,"
                "logical_only=1,site_pairs=sites/lanes\n",dev,prop.name,prop.major,
                prop.minor,runtime,driver);
    Coverage all;
    for (U i=0; i<carry78::small_cases; ++i) run(carry78::small(i),true,i,all);
    for (U t : {128u,256u})
        for (U i=0; i<3; ++i) run(constructed(t,i),true,i+carry78::small_cases,all);
    if (arg=="all") for (U i=0; i<carry78::full_cases; ++i)
        run(carry78::full(i),false,i,all);
    check(all.launches==all.cases*7 && all.scores*2==all.tables*7, "coverage");
    std::printf("PASS,cases=%u,launches=%u,tables=%u,scores=%u,warps=%u,max_abs=%.8Lg\n",
                all.cases,all.launches,all.tables,all.scores,all.traces,all.worst);
    cuda_ok(cudaDeviceReset());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"error: %s\n",e.what());
    return 1;
}
