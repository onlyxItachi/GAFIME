// Standalone, untimed. Include the production TU exactly once, as in
// tests/gpu/experiments/cuda_signed_counts.cu. No additional kernel object.
#include "precision_kernels.cu"
#include "control.hpp"
#include <cfenv>
#include <memory>
#include <string_view>

#if defined(__FAST_MATH__)
#error "requires strict host arithmetic"
#endif

namespace p98 {
namespace gpu = gafime_cuda_v1;
namespace pk = gpu::precision_kernel;
using XStats = pk::UnaryFeatureStatsDevice<double>;
using YStats = pk::TargetStatsDevice<double>;
using Policy = gpu::CudaKernelLaunchPolicy;
static_assert(threads==pk::kThreads && sizeof(double)==8 && sizeof(U)==4);

// One block covers one descriptor and K null targets. Each active cell
// retains the production lane sequence, cached means, FP64 tree and finalizer.
template<class S, U K>
__global__ void batched(const S* x, const S* bank, const XStats* xs, const YStats* ys,
                        const U* ids, uint64_t n, U draws, U pitch, double* scores) {
    static_assert(K==1 || K==2 || K==4);
    const U c=blockIdx.x, first=blockIdx.y*K, t=threadIdx.x;
    const U column=ids[offset+c];
    const uint64_t base=uint64_t(column)*n;
    const double mx=xs[column].mean_x, my=ys->mean_y;
    double local[K]{};
    for (uint64_t row=t;row<n;row+=blockDim.x) {
        const double dx=static_cast<double>(x[base+row])-mx;
#pragma unroll
        for (U k=0;k<K;++k) if (first+k<draws) {
            const double dy=static_cast<double>(bank[(first+k)*n+row])-my;
            local[k]+=dx*dy;
        }
    }
    __shared__ double sums[K][threads];
#pragma unroll
    for (U k=0;k<K;++k) sums[k][t]=local[k];
    __syncthreads();
    for (U stride=blockDim.x/2;stride;stride>>=1) {
        if (t<stride) {
#pragma unroll
            for (U k=0;k<K;++k) sums[k][t]+=sums[k][t+stride];
        }
        __syncthreads();
    }
    if (!t) {
#pragma unroll
        for (U k=0;k<K;++k) if (first+k<draws) {
            scores[(first+k)*pitch+c]=pk::finalize_correlation<double,double>(
                xs[column].sxx,ys->syy,sums[k][0]);
        }
    }
}

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
cudaError_t release_error=cudaSuccess;
struct Release {
    void operator()(void* p) const noexcept {
        const auto rc=cudaFree(p);
        if (release_error==cudaSuccess) release_error=rc;
    }
};
template<class T> struct Device {
    size_t size;
    std::unique_ptr<T,Release> allocation;
    T* ptr() const { return allocation.get(); }
    explicit Device(size_t count) : size(count) {
        need(size>0 && size<=(1u<<22),"buffer cap");
        T* raw=nullptr;
        check(cudaMalloc(&raw,size*sizeof(T)));
        allocation.reset(raw);
        check(cudaMemset(raw,0xff,size*sizeof(T)));
    }
    explicit Device(const std::vector<T>& in) : Device(in.size()) {
        check(cudaMemcpy(ptr(),in.data(),size*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> v(size);
        check(cudaMemcpy(v.data(),ptr(),size*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
    void unchanged(const std::vector<T>& v) const {
        need(v.size()==size && !std::memcmp(read().data(),v.data(),size*sizeof(T)),"modified input");
    }
};

void output(const char* name,const double* values,U count) {
    std::printf("%s",name);
    for (U i=0;i<count;++i) std::printf(",%016llx",bits(values[i]));
    std::puts("");
}

template<class S> void run(Case a,Policy policy) {
    constexpr bool mixed=std::is_same_v<S,float>;
    const auto* set=gpu::cuda_precision_kernel_set(mixed ? GAFIME_PRECISION_MIXED : GAFIME_PRECISION_FP64);
    need(set && set->target_stats_bytes==sizeof(YStats) && set->feature_stats_bytes==sizeof(XStats)
         && set->storage_bytes==sizeof(S) && set->accumulation_bytes==8 && set->result_bytes==8,
         "profile dispatch");
    const U n=a.n,w=a.w,d=a.draws,r=a.kind==Hidden ? 1u : w,pitch=w+2;
    const Inputs<S> in(a);
    std::printf("case,%s,%s,%u,%u,%u,%u,%zu,%zu\n",mixed?"mixed":"fp64",a.name,n,w,d,r,
                in.z.size()*sizeof(S),size_t(pitch)*d*sizeof(double));
    Device<S> x(in.x),y(in.y),z(in.z);
    Device<U> ids(in.ids),metric(Words{GAFIME_METRIC_PEARSON});
    Device<XStats> xs(w);
    Device<YStats> ys(1);
    check(set->feature_stats(x.ptr(),n,w,xs.ptr(),policy,nullptr));
    check(set->target_stats(y.ptr(),n,ys.ptr(),policy,nullptr));
    const auto fs=xs.read();
    const auto ts=ys.read();
    const Moment my=moment(in.y.data(),n);
    need(ts[0].finite && ts[0].finite_count==n,"target population");
    equal(ts[0].mean_y,my.mean,"target mean"); equal(ts[0].syy,my.ss,"target ss");
    std::vector<Moment> mx;
    for (U c=0;c<w;++c) {
        mx.push_back(moment(in.x.data()+c*n,n));
        need(fs[c].finite && fs[c].finite_count==n,"feature population");
        equal(fs[c].mean_x,mx[c].mean,"feature mean"); equal(fs[c].sxx,mx[c].ss,"feature ss");
    }
    const auto native=[&](const S* target,double* out) {
        check(set->continuous_unary(x.ptr(),target,ys.ptr(),xs.ptr(),ids.ptr(),n,
                                    offset,w,metric.ptr(),1,out,policy,nullptr));
    };
    const auto model=[&](const S* target,U c) {
        const U col=in.ids[offset+c];
        return pearson(in.x.data()+col*n,target,n,mx[col],my);
    };
    Device<double> observation(w);
    native(y.ptr(),observation.ptr());
    const auto obs=observation.read();
    for (U c=0;c<w;++c) equal(obs[c],model(in.y.data(),c),"observed");
    output("observed",obs.data(),w);

    // Re-poison every arm. K=0 calls the actual native kernel separately
    // per draw. K=1 isolates the bank launch from K=2/4 feature reuse.
    Scores baseline;
    for (const U k : {0u,1u,2u,4u}) {
        Device<double> scores(d*pitch),maxima(d);
        Device<U> counts(r),prefix(d*r);
        check(cudaMemset(counts.ptr(),0,r*sizeof(U)));
        if (k) {
            const dim3 blocks(w,(d+k-1)/k);
            const auto submit=[&]<U K>() {
                batched<S,K><<<blocks,policy.threads_per_block>>>(
                    x.ptr(),z.ptr(),xs.ptr(),ys.ptr(),ids.ptr(),n,d,pitch,scores.ptr()+1);
                check(cudaGetLastError());
            };
            if (k==1) submit.template operator()<1>();
            if (k==2) submit.template operator()<2>();
            if (k==4) submit.template operator()<4>();
        }
        for (U j=0;j<d;++j) {
            double* row=scores.ptr()+j*pitch+1;
            if (!k) native(z.ptr()+j*n,row);
            check(set->selected_metric_max(row,w,metric.ptr(),1,maxima.ptr()+j,policy,nullptr));
            check(set->accumulate_exceedances(maxima.ptr()+j,metric.ptr(),1,observation.ptr(),
                                              r,counts.ptr(),policy,nullptr));
            check(cudaMemcpyAsync(prefix.ptr()+j*r,counts.ptr(),r*sizeof(U),cudaMemcpyDeviceToDevice));
        }
        check(cudaDeviceSynchronize());
        const auto table=scores.read(),maximum=maxima.read();
        const auto steps=prefix.read();
        Words hits(r);
        for (U j=0;j<d;++j) {
            const U start=j*pitch+1;
            need(bits(table[start-1])==UINT64_MAX && bits(table[start+w])==UINT64_MAX,"output guard");
            double best=0;
            for (U c=0;c<w;++c) {
                const double v=table[start+c];
                const double expected=k ? baseline[start+c] : model(in.z.data()+j*n,c);
                if (bits(v)!=bits(expected))
                    std::fprintf(stderr,"%s K=%u draw=%u candidate=%u\n",a.name,k,j,c);
                equal(v,expected,"null score");
                best=std::max(best,std::abs(v));
            }
            equal(maximum[j],best,"maxT");
            for (U c=0;c<r;++c) {
                hits[c]+=best>=std::abs(obs[c]);
                need(steps[j*r+c]==hits[c],"inclusive prefix");
            }
            if (!k) {
                std::printf("draw,%u,%016llx",j,bits(best));
                output("",table.data()+start,w);
                std::printf("prefix,%u",j);
                for (U h:hits) std::printf(",%u",h);
                std::puts("");
            }
        }
        need(counts.read()==hits,"final hits");
        if (!k) {
            baseline=table;
            witnesses(a,obs,baseline,hits);
            if (a.kind==Hot) {
                U ideal=0;
                for (U j=0;j<d;++j) ideal+=in.z[j*n]==S(1);
                std::printf("hot,%u,%u\n",ideal,hits[1]);
            }
        }
        std::printf("arm,%u,%u,%u",k,k ? 1u : d,w*(k ? (d+k-1)/k : d));
        for (U h:hits) {
            const double p=abi::permutation_pvalue<double>(h,d);
            equal(p,double(h+1)/double(d+1),"corrected p");
            std::printf(",%016llx",bits(p));
        }
        std::puts("");
    }
    x.unchanged(in.x); y.unchanged(in.y); z.unchanged(in.z); ids.unchanged(in.ids);
    xs.unchanged(fs); ys.unchanged(ts); observation.unchanged(obs);
    metric.unchanged(Words{GAFIME_METRIC_PEARSON});
}

void both(Case a, Policy policy) {
    run<float>(a,policy); check(release_error);
    run<double>(a,policy); check(release_error);
}
} // namespace p98

int main(int argc,char** argv) try {
    using namespace p98;
    const std::string_view mode=argc==2 ? argv[1] : "";
    need(mode=="check" || mode=="bank" || mode=="all","usage: pearson98 check|bank|all");
    need(std::fegetround()==FE_TONEAREST,"rounding mode");
    check_schedule();
    check(cudaSetDevice(0));
    cudaDeviceProp dev{};
    int driver=0,runtime=0;
    check(cudaGetDeviceProperties(&dev,0));
    check(cudaDriverGetVersion(&driver)); check(cudaRuntimeGetVersion(&runtime));
    const auto policy=gpu::cuda_kernel_launch_policy_for_device(dev.major,dev.maxThreadsPerBlock);
    need(dev.warpSize==32 && policy.threads_per_block==threads,"requires native T256");
    std::printf("pearson98,1,%s,0,%s,sm_%d%d,%d,%d,%u,%d,%d\n",argv[1],dev.name,dev.major,dev.minor,
                dev.multiProcessorCount,dev.warpSize,policy.threads_per_block,driver,runtime);
    if (mode!="bank") for (const auto& a:controls) both(a,policy);
    if (mode!="check") for (const auto& a:banks) both(a,policy);
    check(cudaDeviceSynchronize());
    std::puts("PASS");
    need(std::fflush(stdout)==0 && !std::ferror(stdout),"output");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
}
