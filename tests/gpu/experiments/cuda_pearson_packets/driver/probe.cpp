// Linux, one public CUDA DSO per process. No CUDA includes or private symbols.
#include "gafime_gpu_abi.hpp"
#include "model.hpp"
#include <cfenv>
#include <cstring>
#include <dlfcn.h>
#include <string>

#if defined(__FAST_MATH__)
#error "requires strict host floating point"
#endif

namespace p99 {
constexpr I version=GAFIME_PRECISION_ABI_VERSION;
constexpr I immutable=GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
constexpr I host=GAFIME_BUFFER_FLAG_HOST|GAFIME_BUFFER_FLAG_CONTIGUOUS;
static_assert(version==0x10001 && sizeof(double)==8 && sizeof(float)==4);

void ok(int code,const char* op) {
    if (code) throw std::runtime_error(std::string(op)+" status "+std::to_string(code));
}

void dump(const char* kind,const char* tag,I detail,const D& values) {
    std::printf("%s,%s,%u",kind,tag,detail);
    for (double v:values) std::printf(",%016llx",std::bit_cast<unsigned long long>(v));
    std::puts("");
}

void same(const D& a,const D& b,const char* msg) {
    if (a.size()!=b.size() || std::memcmp(a.data(),b.data(),a.size()*sizeof(double))) {
        dump("expected",msg,0,b);
        dump("actual",msg,0,a);
        throw std::runtime_error(msg);
    }
}

struct Api {
    void* handle;
    const char* path;
    template<class T> T load(const char* key) {
        void* p=dlsym(handle,key);
        Dl_info info{};
        need(p && dladdr(p,&info) && info.dli_fname && !std::strcmp(info.dli_fname,path),key);
        return reinterpret_cast<T>(p);
    }
#define BIND(key) decltype(&gafime_gpu_##key) key=load<decltype(&gafime_gpu_##key)>("gafime_gpu_" #key)
    BIND(device_info);
    BIND(graph_capability);
    BIND(numeric_routes_v2);
    BIND(matrix_alloc_v2);
    BIND(matrix_upload_v2);
    BIND(matrix_update_target_v2);
    BIND(execution_memory_peak_v2);
    BIND(permutation_memory_peak_v2);
    BIND(execute_v2);
    BIND(permutation_pvalues_v2);
    BIND(matrix_free_v2);
#undef BIND

    void setup() const {
        GafimeGpuDeviceInfo dev{};
        GafimeGpuGraphCapability cap{};
        ok(device_info(0,&dev),"device");
        ok(graph_capability(0,&cap),"graph");
        need(dev.abi_version==GAFIME_ABI_VERSION && dev.device_id==0 &&
             dev.backend_kind==GAFIME_BACKEND_CUDA && dev.compute_major==8 &&
             dev.compute_minor==9 && dev.warp_size==32 &&
             cap.abi_version==dev.abi_version && cap.backend_kind==dev.backend_kind &&
             cap.graph_mode==GAFIME_GRAPH_STREAM_CAPTURE,"requires sm89 CUDA graph device");
        std::printf("probe99,1,%s,%u,%u,%u,%u,%u\n",dev.name,dev.compute_major,
                    dev.compute_minor,dev.multiprocessor_count,dev.driver_version,dev.runtime_version);
    }
    GafimeNumericRoute route(I profile) const {
        I n=0;
        ok(numeric_routes_v2(0,version,sizeof(GafimeNumericRoute),nullptr,0,&n),"route count");
        need(n==3,"route inventory");
        V<GafimeNumericRoute> routes(n);
        ok(numeric_routes_v2(0,version,sizeof(GafimeNumericRoute),routes.data(),n,&n),"routes");
        const I st=profile==GAFIME_PRECISION_MIXED ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64;
        for (auto q:routes) if (q.profile==profile) {
            need(q.abi_version==version && q.struct_size==sizeof(q) && q.route_id==profile &&
                 q.storage_dtype==st && q.pointwise_dtype==st && q.reduction_dtype==GAFIME_DTYPE_F64 &&
                 q.result_dtype==GAFIME_DTYPE_F64 && q.overflow_policy==GAFIME_OVERFLOW_IEEE,"route");
            return q;
        }
        throw std::runtime_error("missing profile");
    }
};

template<class T> auto input(const T* p,U n) {
    GafimeConstBufferView v{};
    v.abi_version=version; v.struct_size=sizeof(v); v.flags=host;
    v.dtype=sizeof(T)==4 ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64;
    v.data=p; v.element_count=n; v.byte_length=n*sizeof(T); v.byte_stride=sizeof(T);
    return v;
}
auto output(double* p,U n) {
    GafimeMutableBufferView v{};
    v.abi_version=version; v.struct_size=sizeof(v); v.flags=host; v.dtype=GAFIME_DTYPE_F64;
    v.data=p; v.element_capacity=n; v.byte_length=n*8; v.byte_stride=8;
    return v;
}

enum Bad { valid, zero_draws, bad_id, bad_offset };

template<class S> struct Trial {
    const Api& api;
    const Case& c;
    const I k;
    Model<S> m;
    GafimeGpuMatrix matrix=nullptr;
    GafimeLaunchProtocol base{};
    GafimeNumericLaunchProtocol launch{};
    std::array<GafimeArityChunk,2> chunks{};
    I metric=GAFIME_METRIC_PEARSON;
    U plain=0,permanent=0;
    D observed;

    Trial(const Api& a,const Case& shape,I width) : api(a),c(shape),k(width),m(c) {}
    ~Trial() { if (matrix) api.matrix_free_v2(matrix); }

    void open() {
        launch.abi_version=version; launch.struct_size=sizeof(launch); launch.base=&base;
        launch.route=api.route(std::is_same_v<S,float> ? GAFIME_PRECISION_MIXED : GAFIME_PRECISION_FP64);
        base.abi_version=GAFIME_ABI_VERSION; base.backend_kind=GAFIME_BACKEND_CUDA;
        base.max_arity=base.family_count=1; base.n_samples=c.n; base.n_features=c.w;
        base.combo_indices={m.columns.data(),c.w}; base.metric_ids={&metric,1};
        base.flags=immutable; base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT]=1;
        base.chunks=chunks.data(); base.chunk_count=(c.w>1 && c.name!="hot15") ? 2 : 1;
        for (I j=0;j<base.chunk_count;++j) {
            auto& part=chunks[j];
            part.arity=1; part.local_chunk_id=j; part.family=GAFIME_FAMILY_CONTINUOUS;
            part.combo_row_offset=part.descriptor_offset=j;
            part.combo_count=part.descriptor_count=(base.chunk_count==1 || j) ? c.w-j : 1;
        }
        std::printf("case,%u,%s,%u,%u,%u,%u",launch.route.profile,c.name.data(),c.n,c.w,c.d,base.chunk_count);
        for (U id:c.reports) std::printf(",%u",I(id));
        std::puts("");
        GafimeNumericMatrixDesc desc{};
        desc.abi_version=version; desc.struct_size=sizeof(desc); desc.route=launch.route;
        desc.rows=c.n; desc.cols=desc.row_stride=c.w; desc.layout=GAFIME_MATRIX_ROW_MAJOR;
        desc.bytes=m.x.size()*sizeof(S);
        ok(api.matrix_alloc_v2(0,&desc,&matrix),"alloc");
        auto x=input(m.x.data(),m.x.size()), y=input(m.y.data(),m.y.size());
        ok(api.matrix_upload_v2(matrix,&launch.route,&x,&y,c.n,c.w),"upload");
        ok(api.execution_memory_peak_v2(matrix,&launch,&plain),"cold execution peak");
        // Raw byte counts from the incumbent tracker. Small matrices may
        // also own the optional rank cache, even when scoring only Pearson.
        U minimum=(U(c.n)*(c.w+1)+c.w)*sizeof(S)+32*(c.w+1)+12*c.w+4;
        need(plain==minimum || (c.n<=4096 && plain==minimum+8*c.n),"initial forecast");
        permanent=plain+12*c.reports.size()+8;
    }

    void schedule(I d,const V<U>& rows,bool graph) {
        base.flags=immutable | (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        base.permutations={};
        base.permutations.permutation_count=d; base.permutations.seed=201;
        if (!rows.empty()) base.permutations.target_offsets={rows.data(),rows.size()};
    }

    void forecast(const char* tag,U expected_execution) const {
        U exec=0,peak=0;
        auto& plan=base.permutations;
        const U scratch=k*(U(c.n)*sizeof(S)+8*c.w);
        const U extra=plan.target_offsets.len || (base.flags&GAFIME_LAUNCH_FLAG_GRAPH)
            || c.name=="nonfinite" || scratch>(16ull<<20) ? 0 : scratch;
        for (I i=0;i<2;++i) {
            ok(api.execution_memory_peak_v2(matrix,&launch,&exec),"execution peak");
            ok(api.permutation_memory_peak_v2(matrix,&launch,c.reports.size(),&peak),"permutation peak");
            need(exec==expected_execution && peak==permanent+extra,"forecast disagreement");
        }
        std::printf("peak,%s,%u,%llu,%llu,%llu\n",tag,plan.permutation_count,
                    (unsigned long long)exec,(unsigned long long)peak,(unsigned long long)extra);
    }

    void resident(const char* tag,bool graph=false,bool refresh=false) {
        base.flags=immutable | (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        base.permutations={};
        D values(c.w,-2.);
        V<U> ids(c.w,UINT64_MAX);
        V<I> cols(c.w,UINT32_MAX),ranks=cols,family=cols,flags=cols;
        GafimeNumericResultTable t{};
        t.abi_version=version; t.struct_size=sizeof(t); t.max_arity=t.metric_count=1;
        t.capacity=c.w; t.combo_indices=cols.data(); t.candidate_ids=ids.data();
        t.ranks=ranks.data(); t.families=family.data(); t.row_flags=flags.data();
        t.metric_values=output(values.data(),c.w);
        ok(api.execute_v2(matrix,&launch,&t),"resident execution");
        need(t.row_count==c.w && cols==m.columns &&
             t.flags==(graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u),"shape or graph result");
        for (I i=0;i<c.w;++i)
            need(ids[i]==i && ranks[i]==i && family[i]==GAFIME_FAMILY_CONTINUOUS && !flags[i],"metadata");
        if (refresh) {
            D reference=m.original_score();
            if (c.name=="overflow") {
                for (I i=0;i<c.w;++i) need(std::isnan(reference[i]) && std::isnan(values[i]),"NaN control");
            } else same(values,reference,"original score");
            observed=values;
        } else same(values,observed,"resident score");
        dump("score",tag,t.flags,values);
    }

    void test(const char* tag,I d,const D& peaks,const V<U>& rows={},bool graph=false,
              bool overlap=false,D thresholds={},Bad bad=valid) {
        schedule(d,rows,graph);
        auto ids=c.reports;
        if (thresholds.empty()) for (U id:ids) thresholds.push_back(observed.at(id));
        const U r=ids.size();
        need(thresholds.size()==r && peaks.size()>=d,"test shape");
        // Shift by one double in the alias case so the first store lands
        // on the next observation. Every non-output byte must survive.
        D buf(2*r+2,-9.);
        std::copy(thresholds.begin(),thresholds.end(),buf.begin()+1);
        const U dst=overlap ? 2 : r+1;
        D wanted=buf;
        if (bad==bad_id) ids.back()=c.w;
        GafimeNumericSignificanceTable t{};
        t.abi_version=version; t.struct_size=sizeof(t); t.metric_count=1; t.row_count=r;
        t.candidate_ids=ids.data(); t.observed_metric_values=input(buf.data()+1,r);
        t.p_values=output(buf.data()+dst,r);
        V<I> hits(r);
        if (bad==valid) {
            for (U j=0;j<r;++j) {
                double q=std::isfinite(thresholds[j]) ? std::abs(thresholds[j]) : -INFINITY;
                for (I i=0;i<d;++i) hits[j]+=peaks[i]>=q;
                wanted[dst+j]=(double(hits[j])+1.)/(double(d)+1.);
            }
        }
        int status=api.permutation_pvalues_v2(matrix,&launch,&t);
        if (bad==valid) ok(status,tag);
        else need(status==GAFIME_STATUS_INVALID_ARGUMENT,"missing rejection");
        same(buf,wanted,tag);
        if (std::string_view(tag)=="cut" || std::string_view(tag)=="ladder") {
            std::printf("counts,%u,%d",d,status);
            for (U j=0;j<r;++j) {
                const double recovered=std::round(buf[dst+j]*(double(d)+1.)-1.);
                need(recovered==double(hits[j]),"threshold hit count");
                std::printf(",%u",I(recovered));
            }
            std::puts("");
        }
        if (bad==valid) dump("p",tag,d,D(buf.begin()+dst,buf.begin()+dst+r));
        else std::printf("reject,%s,%d\n",tag,status);
        resident(tag);
    }

    D start() {
        open();
        schedule(c.d,{},false);
        forecast("cold",plain);
        resident("initial",false,true);
        D peaks=m.maxima(m.permutation);
        dump("model-max","implicit",c.d,peaks);
        return peaks;
    }

    void close() {
        const int status=api.matrix_free_v2(matrix);
        matrix=nullptr;
        ok(status,"free");
    }

    // The difference in inclusive counts at m and nextafter(m,+inf)
    // recovers its multiplicity. These are observations of separate calls.
    void distribution(bool boundary) {
        const D peaks=start();
        const I r=I(c.reports.size());
        need(c.d>=1 && c.d<=25 && r>=1 && r<=4,"census bounds");
        I requests=0,real=0;
        for (I d=1;d<=c.d;++d) {
            D distinct(peaks.begin(),peaks.begin()+d);
            for (double v:distinct) need(v>=0 && v<=1,"invalid model maximum");
            std::sort(distinct.begin(),distinct.end());
            distinct.erase(std::unique(distinct.begin(),distinct.end()),distinct.end());
            D cuts;
            for (double v:distinct) {
                cuts.push_back(v);
                cuts.push_back(std::nextafter(v,INFINITY));
            }
            const I total=I(cuts.size());
            for (I begin=0;begin<total;begin+=r) {
                const I end=std::min(total,begin+r);
                D q(cuts.begin()+begin,cuts.begin()+end);
                q.resize(r,cuts.back());
                std::printf("cut,%u,%u,%u,%u",d,begin,end,total);
                for (double t:q) std::printf(",%016llx",std::bit_cast<unsigned long long>(t));
                std::puts("");
                test("cut",d,peaks,{},false,false,q);
                ++requests;
                real+=end-begin;
            }
        }
        std::printf("coverage,%u,%u,%u,%u\n",c.d,requests,real,r*requests-real);
        schedule(c.d,{},false);
        forecast("warm",permanent);
        if (boundary) {
            need(c.d==1 && r==1,"cap controls");
            schedule(c.d,m.permutation,false);
            forecast("explicit",permanent);
            test("explicit",1,peaks,m.permutation,false,false,{peaks.front()});
        }
        close();
    }

    // Keep every report live, especially the last lane and the first
    // report past a 256-thread block. Supply alternating signed pairs of
    // exact and adjacent thresholds rather than padding these controls.
    void width_edge() {
        const D peaks=start();
        need(c.reports.size()==c.w && c.d==5,"width boundary");
        test("implicit",c.d,peaks);
        D q(c.w);
        for (I j=0;j<c.w;++j) {
            double v=peaks[(j/2)%c.d];
            if (j%2) v=std::nextafter(v,INFINITY);
            q[j]=(j&2) ? -v : v;
        }
        dump("threshold","ladder",c.d,q);
        test("ladder",c.d,peaks,{},false,false,q);
        schedule(c.d,{},false);
        forecast("warm",permanent);
        schedule(c.d,m.permutation,false);
        forecast("explicit",permanent);
        test("explicit",c.d,peaks,m.permutation);
        close();
    }

    void run() {
        D peaks=start();
        const D original=observed;
        if (c.name=="hot517") {
            need(observed[1]==0x1.fec09d5a5bfc6p-5 &&
                 *std::max_element(peaks.begin(),peaks.end())<observed[1],"archived 0/25");
        } else if (c.name=="hot15") {
            need(observed[1]==0x1.83091e6a7f7e8p-2 &&
                 peaks[6]==std::nextafter(observed[1],0.),"original norm witness");
            test("norm-prefix",7,peaks);
        } else if (c.name=="hidden") {
            need(peaks==D{1.,.125} && observed==D{1.,-.125},"hidden max");
            test("equal",c.d,peaks,{},false,false,{-.125});
            test("adjacent",c.d,peaks,{},false,false,{-std::nextafter(.125,1.)});
        } else if (c.name=="tie" || c.name=="miss") {
            need(observed[0]==1. && (peaks[6]==1.)==(c.name=="tie"),"rounded tie control");
        } else if (c.name=="overflow") {
            need(peaks==D(c.d,-INFINITY),"all-invalid max");
            test("supplied-zero",c.d,peaks,{},false,false,{0.,observed[0]});
        } else if (c.name=="tail") {
            // Leave a graph containing a target copy before eager bank growth.
            schedule(c.d,{},true);
            forecast("first-graph",plain);
            test("first-graph",c.d,peaks,{},true);
        }

        test("implicit",c.d,peaks);
        schedule(c.d,{},false);
        forecast("warm",permanent);
        schedule(c.d,m.permutation,false);
        forecast("explicit",permanent);
        test("explicit",c.d,peaks,m.permutation);
        if (c.name=="tail" || c.name=="hot15") {
            test("alias",c.d,peaks,{},false,true);
            V<U> repeats=m.permutation;
            for (I j=0;j<c.d;j+=2) std::fill_n(repeats.begin()+j*c.n,c.n,0);
            const D repeated=m.maxima(repeats,true);
            dump("model-max","repeated",c.d,repeated);
            test("repeat-then-permute",c.d,repeated,repeats);
            test("after-repeat",c.d,peaks);
        }
        if (c.name=="tail") {
            for (I d:{1u,2u,3u,4u,5u,7u,8u}) test("prefix",d,peaks);
            schedule(c.d,{},true);
            forecast("graph",permanent);
            test("graph",c.d,peaks,{},true);
            resident("capture",true);
            resident("replay",true);
            U invalid=0;
            schedule(c.d,{},false);
            need(api.permutation_memory_peak_v2(matrix,&launch,c.w+1,&invalid)==
                 GAFIME_STATUS_INVALID_ARGUMENT,"forecast report bound");
            test("zero-draws",0,peaks,{},false,false,{},zero_draws);
            test("bad-id",c.d,peaks,{},false,false,{},bad_id);
            V<U> broken=m.permutation;
            broken.back()=c.n;
            test("bad-last-offset",c.d,peaks,broken,false,false,{},bad_offset);
            test("recovered",c.d,peaks);
            const auto saved=m.y;
            std::reverse(m.y.begin(),m.y.end());
            m.y[3]+=S(.5);
            for (const char* label:{"replacement","restored"}) {
                const auto next=input(m.y.data(),m.y.size());
                ok(api.matrix_update_target_v2(matrix,&launch.route,&next,c.n),"update target");
                resident(label,false,true);
                if (m.y==saved) same(observed,original,"target round trip");
                else need(observed!=original,"target did not change scores");
                const D next_peak=m.maxima(m.permutation);
                dump("model-max",label,c.d,next_peak);
                test(label,c.d,next_peak);
                m.y=saved;
            }
        }
        close();
    }
};
} // namespace p99

int main(int argc,char** argv) try {
    using namespace p99;
    need(argc==4 && argv[1][0]=='/',"usage: probe100 /absolute/payload.so check|all|census|cap 0|1|2|4");
    std::string_view mode=argv[2],k=argv[3];
    need((mode=="check" || mode=="all" || mode=="census" || mode=="cap") &&
         (k=="0" || k=="1" || k=="2" || k=="4"),"invalid mode or K");
    need(std::fegetround()==FE_TONEAREST,"rounding mode");
    const I width=I(k[0]-'0');
    void* handle=dlopen(argv[1],RTLD_LOCAL|RTLD_NOW);
    if (!handle) throw std::runtime_error(dlerror());
    const Api api{handle,argv[1]};
    api.setup();
    V<Case> cases{
        {"hidden",9,2,2,{0}}, {"hot15",15,3,15,{2,0}}, {"hot517",517,3,25,{2,1}},
        {"tie",4,1,7,{0}}, {"miss",4,1,7,{0}}, {"tail",521,7,9,{5,0,4,2}}
    };
    if (mode=="census" || mode=="cap") std::printf("scope,100,%s\n",argv[2]);
    if (mode=="cap") {
        // All payloads see the same fixtures, including stock. FP64 W=1
        // requires 8*K*(n+1) scratch bytes even for a single draw.
        for (I edge:{1u,2u,4u}) {
            I n=(1u<<21)/edge;
            Trial<double>(api,Case{"cap-at",n-1,1,1,{0}},width).distribution(true);
            Trial<double>(api,Case{"cap-over",n,1,1,{0}},width).distribution(true);
        }
        Case pair{"nonfinite",3,1,1,{0}};
        Trial<float>(api,pair,width).distribution(true);
        Trial<double>(api,pair,width).distribution(true);
        for (I w:{256u,257u}) {
            Case edge{"width",263,w,5,V<U>(w)};
            std::iota(edge.reports.rbegin(),edge.reports.rend(),U{0});
            Trial<float>(api,edge,width).width_edge();
            Trial<double>(api,edge,width).width_edge();
        }
    } else {
        if (mode!="check") cases.push_back({"wide",4099,32,9,{30,0,29,2}});
        for (const Case& c:cases) {
            if (mode=="census") {
                Trial<float>(api,c,width).distribution(false);
                Trial<double>(api,c,width).distribution(false);
            } else {
                Trial<float>(api,c,width).run();
                Trial<double>(api,c,width).run();
            }
        }
        Trial<double>(api,Case{"overflow",2,2,5,{1,0}},width).run();
    }
    need(dlclose(handle)==0,"dlclose");
    std::puts("PASS");
    need(!std::fflush(stdout) && !std::ferror(stdout),"output");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr,"FAIL: %s\n",ex.what());
    return 1;
}
