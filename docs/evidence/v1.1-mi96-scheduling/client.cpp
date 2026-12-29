// MI96 experiment. Follow the event+wall convention of cuda_streamed_fixed_mi.cu.
// Calls the existing payload kernel table with a deterministic resident chunk.
#include "precision_kernels.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <vector>
#include <array>
#include <string>
#include <utility>
#include <numeric>

namespace {
using namespace gafime_cuda_v1;
using T = std::chrono::steady_clock;
using U = uint64_t;
using I = uint32_t;
template<typename S> using Vec = std::vector<S>;
constexpr unsigned arms = 6, slots = 4, active = 1, offset = 3, guard = 2;
constexpr unsigned widths[] = {8, 48, 240};
constexpr const char* labels[arms]={"native","skip","y","y_skip","joint","joint_skip"};
void need(bool ok,const char* label){ if(!ok) throw std::runtime_error(label); }
void cuda(cudaError_t e){
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Library {
    // Loaded through process exit, CUDA owns registered fatbins.
    using Getter=const CudaPrecisionKernelSet* (*)(unsigned);
    Getter get = nullptr;
    void open(const char* p){
        void* h=dlopen(p,RTLD_NOW|RTLD_LOCAL); if(!h)throw std::runtime_error(dlerror());
        get=reinterpret_cast<Getter>(dlsym(h,"dense_kernel_set")); need(get,"kernel set");
        Dl_info where{};
        need(dladdr(reinterpret_cast<void*>(get),&where) && std::strcmp(where.dli_fname,p)==0,"DSO identity");
    }
};
Library lib[arms];
struct Stream {
    cudaStream_t s{};
    Stream(){cuda(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){(void)cudaStreamSynchronize(s);(void)cudaStreamDestroy(s);}
};
struct Event {
    cudaEvent_t e{};
    Event(){cuda(cudaEventCreate(&e));}
    ~Event(){(void)cudaEventDestroy(e);}
};
template<class S>struct Device {
    S* data=nullptr;
    size_t n;
    explicit Device(const Vec<S>& a): n(a.size()){
        need(n&&n<=(1u<<27),"device size");
        cuda(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(S)));
        cuda(cudaMemcpy(data,a.data(),n*sizeof(S),cudaMemcpyHostToDevice));
    }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void send(const Vec<S>& a){
        need(a.size()==n,"shape change");
        cuda(cudaMemcpy(data,a.data(),n*sizeof(S),cudaMemcpyHostToDevice));
    }
    Vec<S> read()const{
        Vec<S> v(n);cuda(cudaMemcpy(v.data(),data,n*sizeof(S),cudaMemcpyDeviceToHost));return v;
    }
    ~Device(){ (void)cudaFree(data); }
};
// Integer-generated inputs reproducible without implementation-specific distributions.
U next(U& s){
    s+=0x9e3779b97f4a7c15ULL;U x=s;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
template<class S> U hash(const Vec<S>& v){
    U h=14695981039346656037ULL;
    auto bytes=reinterpret_cast<const unsigned char*>(v.data());
    for(size_t i=0;i<v.size()*sizeof(S);++i){ h^=bytes[i];h*=1099511628211ULL; }
    return h;
}
enum Kind{balanced,sparse,unequal,many,interior,hot,aligned,boundary,invalid,empty,overflow,span,collapse,rare,small_span,single};
struct Case {
    Kind kind; I rows,width,arity=1,bins=96,threads=256;
};
template<class S> struct Inputs {
    Case c;
    I cols;
    Vec<S> x,y,means;
    Vec<I> ids;
    Inputs(Case item,U seed):c(item),cols(c.arity==1?c.width:std::min(I(32),c.width+4)),
        x(size_t(c.rows)*cols),y(c.rows),means(cols),ids(offset+c.arity*c.width,UINT32_MAX){
        U rng=seed;
        const S inf=std::numeric_limits<S>::infinity(),hi=std::numeric_limits<S>::max();
        for (I i=0;i<c.rows;++i){
            U z=next(rng);
            y[i]=S(z>>63);
            switch(c.kind){
            case sparse:y[i]=S(i%251==0);break;
            case unequal:y[i]=S(i%16!=0);break;
            case many:y[i]=S(z%65536)/65536;break;
            case interior:y[i]=S(i%3)/2;break;
            case aligned:y[i]=S(i&1);break;
            case invalid: if(i%11==0)y[i]=inf;break;
            case empty:y[i]=std::numeric_limits<S>::quiet_NaN();break;
            case span:y[i]=i%2?hi:-hi;break;
            case collapse:y[i]=S(!i);break;
            case small_span:y[i]=i%3?S{0}:std::numeric_limits<S>::denorm_min(); break;
            case rare:y[i]=i==1?S(.5):y[i];break;
            case single:y[i]=S(1);break;
            default:break;
            }
            if(y[i]==S(0) && (i&1)) y[i]=-S(0);
        }
        for (I j=0;j<cols;++j){
            long double sum=0;size_t valid=0;
            for (I i=0;i<c.rows;++i){
                S z=S(int(next(rng)%65536)-32768)/32768;
                if(c.kind==hot&&i%256)z=S(0);
                if(c.kind==aligned)z=y[i];
                if(c.kind==invalid&&i%(4+j%3)==0)z=-inf;
                if(c.kind==boundary){
                    I b=(i+j)%97;
                    z=S(b);
                    if(b>0&&b<96&&i%3)z=std::nextafter(z,i%3==1?inf:-inf);
                }
                if(c.kind==overflow && i%17==0)z=(i%34==0?hi:-hi);
                if(c.kind==collapse&&j%2&&!i)z=std::numeric_limits<S>::quiet_NaN();
                if(c.kind==rare&&i==1&&j%2)z=inf;
                x[size_t(j)*c.rows+i]=z;
                if (std::isfinite(z)){sum+=z;++valid;}
            }
            // One fixed externally supplied center per feature, shared across arms.
            means[j]=valid?S(sum/valid):S(0);
        }
        for(I d=0;d<c.width;++d){
            for(I k=0;k<c.arity;++k)ids[offset+d*c.arity+k]=(d+k*(1+(d/cols)%4))%cols;
        }
        if(c.width>3&&c.rows<2048)
            std::copy_n(ids.begin()+offset,c.arity,ids.begin()+offset+(c.width-1)*c.arity);
    }
    S xval(I i,I d)const{
        const auto* a=ids.data()+offset+d*c.arity;
        if(c.arity==1)return x[size_t(a[0])*c.rows+i];
        S v=1;
        for (I k=0;k<c.arity;++k)v*=x[size_t(a[k])*c.rows+i]-means[a[k]];
        return v;
    }
    // Independent count/ratio oracle for explicitly sampled mixed cases.
    std::pair<double,bool> oracle(I d)const{
        S xlo=INFINITY,ylo=INFINITY,xhi=-INFINITY,yhi=-INFINITY;
        I n=0;
        for(I i=0;i<c.rows;++i){
            S a=xval(i,d),b=y[i];
            if(!std::isfinite(a)||!std::isfinite(b))continue;
            xlo=std::min(a,xlo);xhi=std::max(a,xhi);ylo=std::min(b,ylo);yhi=std::max(b,yhi);++n;
        }
        if(n<2||xlo==xhi||ylo==yhi)return {0.,false};
        auto bin=[&](S v,S lo,S hi){
            const S coord=(v-lo)*(S(c.bins)/(hi-lo));
            if(!(coord>S(0)))return I(0);
            return coord>=S(c.bins-1)?c.bins-1:I(coord);
        };
        Vec<I> table(c.bins*c.bins),nx(c.bins),ny(c.bins);
        for(I i=0;i<c.rows;++i){
            S a=xval(i,d),b=y[i];
            if(std::isfinite(a)&&std::isfinite(b)){
                I r=bin(a,xlo,xhi),s=bin(b,ylo,yhi);
                ++table[r*c.bins+s];++nx[r];++ny[s];
            }
        }
        auto sum=[](const Vec<I>& z){return std::accumulate(z.begin(),z.end(),U(0));};
        need(sum(table)==n&&sum(nx)==n&&sum(ny)==n,"mass");
        bool endpoints=ny.front()&&ny.back()&&U(ny.front())+ny.back()==n;
        auto used=[](const Vec<I>& z){return z.size()-std::count(z.begin(),z.end(),I(0));};
        auto ax=used(nx),ay=used(ny);
        if(ax<2||ay<2)return {0.,endpoints};
        long double mi=0;
        for(I r=0;r<c.bins;++r)for(I s=0;s<c.bins;++s){
            const auto h=table[r*c.bins+s];
            if(h)mi+=h*std::log((static_cast<long double>(h)*n)/(U(nx[r])*ny[s]));
        }
        mi=std::max(0.L,mi-(ax-1)*(ay-1)/2.L)/n;
        return {double(mi/std::log(static_cast<long double>(std::min(ax,ay)))),endpoints};
    }
};

template<class S>bool same(const Vec<S>& a,const Vec<S>& b){
    return a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size()*sizeof(S))==0;
}
struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exe{};
    ~Graph(){if(exe)(void)cudaGraphExecDestroy(exe);if(g)(void)cudaGraphDestroy(g);}
};
template<class S,class R>
struct Runner {
    Case c;
    Inputs<S> data;
    Vec<R> poison;
    Device<S> x,y,means;
    Device<I> ids;
    Device<R> out;
    Stream stream;
    Event start,stop;
    CudaKernelLaunchPolicy policy{};
    unsigned profile;
    Runner(Case item,U seed,unsigned mode): c(item),data(c,seed),poison(c.width*slots+guard*2,R(-171)),
        x(data.x),y(data.y),means(data.means),ids(data.ids),out(poison),profile(mode) {
        policy=cuda_kernel_launch_policy_for_device(c.threads==256 ? 8:7,1024);
        need(policy.threads_per_block==c.threads,"launch shape");
    }
    void launch(I arm,unsigned slot=active){
        const auto* kernels=lib[arm].get(profile);
        need(kernels && kernels->mutual_info,"kernel table");
        cuda(kernels->mutual_info(x.data,y.data,means.data,ids.data,c.rows,c.arity,offset,
            c.width,slots,slot,c.bins,out.data+guard,policy,stream.s));
    }
    void fences(const Vec<R>& v,bool dual)const{
        need(v.size()==poison.size(),"output extent");
        for(size_t i=0;i<v.size();++i){
            I slot=I((i+slots-guard)%slots);
            if(i<guard||i>=v.size()-guard||(slot!=active&&(!dual||slot!=3))){
                need(v[i]==poison[i],"output fence");
            }else{
                need(std::isfinite(v[i])&&!std::signbit(v[i]),"MI must be finite and nonnegative");
                if(slot==3)need(v[i]==v[i-2],"duplicate metric");
            }
        }
    }
    Vec<R> execute(I arm,bool graph,bool dual){
        out.send(poison);
        cuda(cudaStreamSynchronize(nullptr));
        Graph g;
        if(graph)cuda(cudaStreamBeginCapture(stream.s,cudaStreamCaptureModeThreadLocal));
        launch(arm);if(dual)launch(arm,3);
        if(graph){
            cuda(cudaStreamEndCapture(stream.s,&g.g));
            cuda(cudaGraphInstantiate(&g.exe,g.g,0));
            cuda(cudaGraphLaunch(g.exe,stream.s));
        }
        cuda(cudaStreamSynchronize(stream.s));
        auto v=out.read();
        fences(v,dual);
        return v;
    }
    void check_all(){
        const bool dual=true;
        auto ref=execute(0,false,dual);
        unsigned inspected=0,endpoint=0;
        double worst=0;
        if(profile==GAFIME_PRECISION_MIXED){
            for(I col=0;col<c.width;++col){
                if(c.rows>4096 && col>1 && col+1<c.width)continue;
                auto [expected,binary]=data.oracle(col);
                const double delta=std::abs(ref[guard+col*slots+active]-expected);
                need(std::isfinite(delta) && delta<=2e-13,"host oracle");
                worst=std::max(worst,delta);++inspected; endpoint+=binary;
            }
        }
        for(I arm=0;arm<arms;++arm){
            need(same(ref,execute(arm,false,dual)),"eager mismatch");
            need(same(ref,execute(arm,true,dual)),"graph mismatch");
        }
        // Reuse each captured kernel for an update from an endpoint distribution to
        // a three-class one and back without changing graphs or descriptor buffers.
        if(c.kind==balanced&&profile==GAFIME_PRECISION_MIXED&&c.bins==96&&c.threads==256){
            Vec<S> alt(data.y);
            for(I i=0;i<c.rows;i+=3)alt[i]=S(.5);
            y.send(alt);auto altRef=execute(0,false,dual);y.send(data.y);
            need(!same(altRef,ref),"ineffective update control");
            for(I arm=0;arm<arms;++arm){
                Graph g;
                cuda(cudaStreamBeginCapture(stream.s,cudaStreamCaptureModeThreadLocal));
                launch(arm);launch(arm,3);
                cuda(cudaStreamEndCapture(stream.s,&g.g));
                cuda(cudaGraphInstantiate(&g.exe,g.g,0));
                for(I i=0;i<3;++i){
                    y.send(i==1?alt:data.y);out.send(poison);
                    cuda(cudaStreamSynchronize(nullptr));
                    cuda(cudaGraphLaunch(g.exe,stream.s));
                    cuda(cudaStreamSynchronize(stream.s));
                    need(same(i==1?altRef:ref,out.read()),"graph retained old eligibility");
                }
            }
        }
        need(same(x.read(),data.x)&&same(y.read(),data.y)&&same(ids.read(),data.ids)&&same(means.read(),data.means),"input mutation");
        std::printf("gate %u %u %u %u %u %u %u %u %u %.17g %016llx\n",profile,c.rows,c.width,c.arity,c.bins,c.threads,I(c.kind),inspected,endpoint,worst,(unsigned long long)hash(ref));
    }
    void bench(I launch_id){
        constexpr unsigned order[arms]={0,1,5,2,4,3};
        const unsigned reps=(c.rows>=500000||c.width>=192)?3:8;
        auto ref=execute(0,false,false);
        for(I a=0;a<arms;++a){
            need(same(ref,execute(a,false,false)),"fixture mismatch");
            for(I i=0;i<3;++i)launch(a);
            cuda(cudaStreamSynchronize(stream.s));
        }
        std::printf("case %u %u %u %u %u %u %u %016llx %016llx %016llx %016llx %016llx\n",
            launch_id,c.rows,c.width,c.arity,c.bins,I(c.kind),reps,
            (unsigned long long)hash(data.x),(unsigned long long)hash(data.y),
            (unsigned long long)hash(data.ids),(unsigned long long)hash(data.means),(unsigned long long)hash(ref));
        for(I turn=0;turn<arms;++turn){
            for(I pos=0;pos<arms;++pos){
                const I a=(turn+order[(launch_id&1)?arms-1-pos:pos]+launch_id)%arms;
                out.send(poison);
                cuda(cudaStreamSynchronize(nullptr));
                auto t=T::now();
                cuda(cudaEventRecord(start.e,stream.s));
                for(I j=0;j<reps;++j)launch(a);
                cuda(cudaEventRecord(stop.e,stream.s));
                cuda(cudaEventSynchronize(stop.e));
                auto delta=std::chrono::duration_cast<std::chrono::nanoseconds>(T::now()-t).count();
                float ms=0;cuda(cudaEventElapsedTime(&ms,start.e,stop.e));
                need(ms>0&&std::isfinite(ms)&&delta>0&&same(ref,out.read()),"measurement parity");
                std::printf("s %u %u %u %.9g %lld\n",turn,pos,a,ms,(long long)delta);
            }
        }
    }
};
constexpr I p1=GAFIME_PRECISION_FP32,pm=GAFIME_PRECISION_MIXED,p2=GAFIME_PRECISION_FP64;

void controls(){
    for(I a=0;a<=I(single);++a)
        for(I arity:{1u,2u,5u})
            Runner<float,double>({Kind(a),1019,7,arity},201,pm).check_all();
    for (I n:{2u,3u,31u,32u,33u,127u,128u,129u,255u,256u,257u,65536u,73727u,73728u,73729u,131083u})
        Runner<float,double>({aligned,n,1},201,pm).check_all();
    for(I b:{2u,4u,12u,31u,48u,64u,96u}){
        Runner<float,double>({sparse,73727,8,1,b},201,pm).check_all();
        Runner<float,double>({unequal,81923,3,2,b,128},201,pm).check_all();
    }
    for(Kind k:{balanced,unequal,interior,rare,invalid,overflow}){
        Runner<float,float>({k,8193,13,2},201,p1).check_all();
        Runner<double,double>({k,8193,13,2},201,p2).check_all();
    }
    for(Kind k:{balanced,hot,interior,sparse,many,rare,invalid,overflow,span}){
        Runner<float,double>({k,73728,48,1},201,pm).check_all();
        Runner<float,double>({k,131083,37,5},201,pm).check_all();
    }
}
void timing(I group,I launch){
    Vec<Case> cases;
    if(group==0){
        for(I w:widths)for(auto k:{balanced,many})cases.push_back({k,81923,w});
        for(I w:{1u,24u})cases.push_back({balanced,73728,w});
    }else if(group==1){
        for(auto k:{sparse,unequal,hot,interior,rare,invalid,aligned,boundary})
            cases.push_back({k,131083,48});
    }else if(group==2){
        for(I a:{2u,5u})for(auto k:{balanced,many,overflow,sparse})
            cases.push_back({k,131083,240,a});
    }else{
        for(I w:{8u,48u})for(auto k:{balanced,many,hot,sparse})
            cases.push_back({k,1048583,w});
    }
    if(launch%2)std::reverse(cases.begin(),cases.end());
    for(auto c:cases)Runner<float,double>(c,201,pm).bench(launch);
}
}
int main(int argc,char** argv)try{
    need(argc==10,"args");
    cuda(cudaSetDevice(0));cudaDeviceProp p{};cuda(cudaGetDeviceProperties(&p,0));
    int driver=0,rt=0;cuda(cudaDriverGetVersion(&driver));cuda(cudaRuntimeGetVersion(&rt));
    need(p.major==8&&p.minor==9&&p.warpSize==32&&p.maxThreadsPerBlock>=256&&rt==13050,"device");
    std::printf("device %d %d %d %d %d %d %d\n",driver,rt,p.major*10+p.minor,p.multiProcessorCount,p.regsPerMultiprocessor,int(p.sharedMemPerMultiprocessor),p.maxThreadsPerMultiProcessor);
    for(I i=0;i<arms;++i){
        lib[i].open(argv[4+i]);
        for(I j=0;j<i;++j)need(lib[i].get!=lib[j].get,"duplicate handle");
        std::printf("arm %u %s\n",i,labels[i]);
    }
    if(!std::strcmp(argv[1],"check"))controls();
    else{
        need(!std::strcmp(argv[1],"time"),"mode");
        auto index=[](const char* s){ need(*s>='0'&&*s<='3'&&!s[1],"batch");return unsigned(*s-'0'); };
        timing(index(argv[2]),index(argv[3]));
    }
    cuda(cudaDeviceSynchronize());std::puts("finished");
    return 0;
}catch(const std::exception& e){ std::fprintf(stderr,"failed: %s\n",e.what());return 1; }
