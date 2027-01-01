// One translation unit. Compile separately from all distributed targets.
#include "precision_kernels.cu"
#include "device.cuh"
#include "input.hpp"

#include <cfenv>
#include <memory>
#include <string_view>

#if defined(__FAST_MATH__) || (defined(__CUDA_FTZ) && __CUDA_FTZ)
#error "Use gradual underflow and strict division/sqrt."
#endif

namespace control {
namespace gpu = gafime_cuda_v1;
namespace pk = gpu::precision_kernel;
using Policy = gpu::CudaKernelLaunchPolicy;
using s104::Arm;
static_assert(pk::kThreads==256 && gpu::kSpearmanTargetRankCacheMinSamples==128 &&
              gpu::kSpearmanTargetRankCacheMaxSamples==4096);
static_assert(width>=gpu::kSpearmanTargetRankCacheMinUnaryCandidates);

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

cudaError_t cleanup=cudaSuccess;
void released(cudaError_t rc) {
    if (cleanup==cudaSuccess) cleanup=rc;
}
struct Release {
    void operator()(void* p) const noexcept { released(cudaFree(p)); }
};
struct Stream {
    cudaStream_t raw{};
    Stream() { check(cudaStreamCreateWithFlags(&raw,cudaStreamNonBlocking)); }
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
    ~Stream() { released(cudaStreamDestroy(raw)); }
};
template<class T> struct Buffer {
    const size_t length;
    std::unique_ptr<T,Release> allocation;
    T* data() const { return allocation.get(); }
    explicit Buffer(size_t n):length(n) {
        require(n>0 && n<=(1u<<18),"extent");
        T* raw=nullptr;
        check(cudaMalloc(&raw,n*sizeof(T)));
        allocation.reset(raw);
    }
    explicit Buffer(const std::vector<T>& values):Buffer(values.size()) {
        check(cudaMemcpy(data(),values.data(),length*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> result(length);
        check(cudaMemcpy(result.data(),data(),length*sizeof(T),cudaMemcpyDeviceToHost));
        return result;
    }
    void equal(const std::vector<T>& values) const {
        require(values.size()==length &&
                !std::memcmp(read().data(),values.data(),length*sizeof(T)),"input changed");
    }
    void poison(cudaStream_t stream) {
        check(cudaMemsetAsync(data(),0xff,length*sizeof(T),stream));
    }
};

template<class T> Wide word(T x) {
    return static_cast<Wide>(std::bit_cast<Bits<T>>(x));
}
Wide fingerprint(const std::vector<Rank>& values) {
    Wide h=14695981039346656037ULL;
    for (auto x:values) h=(h^x)*1099511628211ULL;
    return h;
}

template<class T>
void check_ranks(const Buffer<T>& buffer,const std::vector<Rank>& expected) {
    const auto values=buffer.read();
    require(values.size()==expected.size()+2*guard,"rank extent");
    for (size_t i=0;i<values.size();++i) {
        const T want=i<guard || i>=guard+expected.size()
            ? std::numeric_limits<T>::max() : static_cast<T>(expected[i-guard]);
        require(values[i]==want,"wrong doubled rank or damaged guard");
    }
}

template<GafimePrecisionProfile P>
void compare(U n, U target, Policy policy, cudaStream_t stream) {
    using S=pk::StorageFor<P>;
    using R=pk::ResultFor<P>;
    const auto* set=gpu::cuda_precision_kernel_set(P);
    require(set && set->storage_bytes==sizeof(S) && set->result_bytes==sizeof(R) &&
            set->accumulation_bytes==sizeof(R),"dispatch");
    const Input<S> in(n,target);
    const char* profile=P==GAFIME_PRECISION_FP32 ? "fp32" :
                        P==GAFIME_PRECISION_MIXED ? "mixed" : "fp64";
    std::printf("case,%s,%u,%u,%016llx,%016llx\n",profile,n,target,
                static_cast<unsigned long long>(fingerprint(in.xr)),
                static_cast<unsigned long long>(fingerprint(in.yr)));
    Buffer<S> x(in.x), y(in.y);
    Buffer<U> ids(in.ids);
    Buffer<Wide> yr(n+2*guard);
    Buffer<Rank> xr(n*width+2*guard);
    Buffer<R> result(width*fields+2*guard);
    check(cudaDeviceSynchronize());
    yr.poison(stream);
    Wide* cache=yr.data()+guard;
    check(set->build_target_ranks(y.data(),n,cache,policy,stream));
    check(cudaStreamSynchronize(stream));
    check_ranks(yr,in.yr);
    R* out=result.data()+guard;
    const auto stock=[&](bool cached) {
        return set->spearman(x.data(),y.data(),nullptr,cached ? cache : nullptr,
                             ids.data(),n,1,start,width,fields,lane,out,policy,stream);
    };
    const auto test=[&]<Arm A>(bool audit) {
        return s104::launch<P,A>(x.data(),cache,ids.data(),n,start,width,fields,
                                 lane,out,policy,stream,audit ? xr.data()+guard : nullptr);
    };
    std::array<Wide,width> control_words{};
    const auto score=[&](const char* name, auto launch, bool first, bool audit) {
        result.poison(stream);
        xr.poison(stream);
        check(launch());
        check(cudaStreamSynchronize(stream));
        const auto data=result.read();
        if (audit) check_ranks(xr,in.xr);
        else for (auto rank:xr.read()) require(rank==UINT16_MAX,"stray audit store");
        std::printf("scores,%s",name);
        for (U i=0;i<data.size();++i) {
            const auto bits=word(data[i]);
            if (i<guard || i>=guard+width*fields || (i-guard)%fields!=lane) {
                require(bits==std::numeric_limits<Bits<R>>::max(),"stray metric store");
                continue;
            }
            const U c=(i-guard)/fields;
            require(bits!=std::numeric_limits<Bits<R>>::max(),"missing score");
            if (first) control_words[c]=bits;
            if (control_words[c]!=bits) {
                std::fprintf(stderr,"score %s %u rows y%u %s col%u: %016llx != %016llx\n",
                             profile,n,target,name,c,static_cast<unsigned long long>(bits),
                             static_cast<unsigned long long>(control_words[c]));
                throw std::runtime_error("mismatched result");
            }
            std::printf(",%016llx",static_cast<unsigned long long>(bits));
        }
        std::puts("");
    };
    score("direct",[&]{return stock(false);},true,false);
    score("cached",[&]{return stock(true);},false,false);
    score("scan",[&]{return test.template operator()<Arm::scan>(false);},false,false);
    score("radix",[&]{return test.template operator()<Arm::radix>(false);},false,false);
    score("scanAudit",[&]{return test.template operator()<Arm::scan>(true);},false,true);
    score("radixAudit",[&]{return test.template operator()<Arm::radix>(true);},false,true);
    require(control_words.front()==control_words.back(),"duplicate descriptor");
    x.equal(in.x); y.equal(in.y); ids.equal(in.ids);
    check_ranks(yr,in.yr);
}

template<GafimePrecisionProfile P, Arm A, U I> void resources() {
    auto kernel=s104::device_detail::score<P,A,I,false>;
    cudaFuncAttributes attr{};
    int blocks=-1;
    check(cudaFuncGetAttributes(&attr,kernel));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,256,0));
    require(blocks>0 && attr.maxThreadsPerBlock>=256,"kernel cannot launch");
    std::printf("cta,%u,%s,%u,%d,%zu,%zu,%d\n",static_cast<U>(P),
                A==Arm::radix ? "radix" : "scan",I*256,attr.numRegs,
                attr.sharedSizeBytes,attr.localSizeBytes,blocks);
}
template<GafimePrecisionProfile P, U I> void list() {
    resources<P,Arm::scan,I>();
    resources<P,Arm::radix,I>();
}
template<GafimePrecisionProfile P> void list() {
    list<P,2>(); list<P,4>(); list<P,8>(); list<P,16>();
}

void panel(std::string_view mode,Policy policy) {
    Stream stream;
    for (U n:sizes) {
        if (mode=="smoke" && n!=131 && n!=513 && n!=1025 && n!=2049) continue;
        if (mode=="panel" && (n & (n-1))) continue;
        for (U y:{0u,2u,4u,7u,8u,12u,13u}) {
            if ((mode=="smoke" && y!=12) || (mode=="panel" && y!=8)) continue;
            compare<GAFIME_PRECISION_FP32>(n,y,policy,stream.raw); check(cleanup);
            compare<GAFIME_PRECISION_MIXED>(n,y,policy,stream.raw); check(cleanup);
            compare<GAFIME_PRECISION_FP64>(n,y,policy,stream.raw); check(cleanup);
        }
    }
}
}  // namespace control

int main(int argc,char** argv) try {
    using namespace control;
    const std::string_view mode=argc==2 ? argv[1] : "";
    require(mode=="smoke" || mode=="full" || mode=="panel" || mode=="resources",
            "usage: spearman104 smoke|full|panel|resources");
    require(std::fegetround()==FE_TONEAREST,"rounding mode");
    check(cudaSetDevice(0));
    cudaDeviceProp dev{};
    int driver=0,runtime=0;
    check(cudaGetDeviceProperties(&dev,0));
    check(cudaDriverGetVersion(&driver)); check(cudaRuntimeGetVersion(&runtime));
    const auto policy=gpu::cuda_kernel_launch_policy_for_device(dev.major,dev.maxThreadsPerBlock);
    require(dev.warpSize==32 && policy.threads_per_block==256,"requires native T256");
    std::printf("spearman104,1,%s,%s,%d,%d,%d,%d,%u,%d,%d\n",argv[1],dev.name,dev.major,dev.minor,
                dev.multiProcessorCount,dev.warpSize,policy.threads_per_block,driver,runtime);
    if (mode=="resources") {
        list<GAFIME_PRECISION_FP32>();
        list<GAFIME_PRECISION_MIXED>();
        list<GAFIME_PRECISION_FP64>();
    } else {
        panel(mode,policy);
    }
    check(cleanup);
    check(cudaDeviceSynchronize());
    std::puts("PASS");
    require(std::fflush(stdout)==0 && !std::ferror(stdout),"output");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
}
