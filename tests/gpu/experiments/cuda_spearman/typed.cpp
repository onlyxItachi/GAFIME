// S105, Linux C++20. One public CUDA DSO per process. No CUDA link or internal API.
#include "gafime_gpu_abi.hpp"
#include "abi_consumers/abi_dynamic_load.h"
#include "experiments/cuda_pearson_packets/driver/model.hpp"  // p99::order, seed 201
#include "input.hpp"  // S104 finite values and descriptor order
#include <cfenv>
#include <cinttypes>
#include <memory>
#include <string>
#include <utility>

#ifdef __FAST_MATH__
#error "The rank oracle requires strict host arithmetic"
#endif

namespace {
using I = uint32_t;
using U = uint64_t;
template<class T> using V = std::vector<T>;
using F = V<float>;
using control::require;
constexpr I version=GAFIME_PRECISION_ABI_VERSION, cols=18;
constexpr I host=GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;
constexpr I S=GAFIME_METRIC_SPEARMAN, P=GAFIME_METRIC_PEARSON;
static_assert(version==0x10001 && sizeof(float)==4 && sizeof(double)==8);
const char* stage="init";

void ok(int status,const char* op) {
    if (status) throw std::runtime_error(std::string(op)+" status "+std::to_string(status));
}
U bits(double x) { return std::bit_cast<U>(x); }

struct Api {
    void* handle;
    const char* path;
    template<class T> T symbol(const char* name) const {
        void* p=gafime_test_library_symbol(handle,name);
        Dl_info owner{};
        require(p && dladdr(p,&owner) && owner.dli_fname && !std::strcmp(owner.dli_fname,path),name);
        return reinterpret_cast<T>(p);
    }
#define BIND(k) decltype(&gafime_gpu_##k) k=symbol<decltype(&gafime_gpu_##k)>("gafime_gpu_" #k)
    BIND(device_info);
    BIND(graph_capability);
    BIND(numeric_routes_v2);
    BIND(matrix_alloc_v2);
    BIND(matrix_upload_v2);
    BIND(matrix_update_target_v2);
    BIND(execute_v2);
    BIND(execution_memory_peak_v2);
    BIND(permutation_memory_peak_v2);
    BIND(permutation_pvalues_v2);
    BIND(interaction_diagnostics_v2);
    BIND(matrix_free_v2);
#undef BIND

    GafimeNumericRoute negotiate() const {
        GafimeGpuDeviceInfo d{};
        GafimeGpuGraphCapability g{};
        ok(device_info(0,&d),"device");
        ok(graph_capability(0,&g),"graph");
        require(d.abi_version==GAFIME_ABI_VERSION && d.device_id==0 && d.backend_kind==GAFIME_BACKEND_CUDA &&
                d.compute_major==8 && d.compute_minor==9 && d.warp_size==32 && d.reserved[7]>=256 &&
                (d.flags&GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) &&
                g.abi_version==d.abi_version && g.backend_kind==d.backend_kind && g.supports_device_ranking &&
                g.graph_mode==GAFIME_GRAPH_STREAM_CAPTURE,"requires sm89 CUDA graphs and ranked execution");
        I count=0;
        GafimeNumericRoute routes[3]{};
        ok(numeric_routes_v2(0,version,sizeof(routes[0]),nullptr,0,&count),"count");
        require(count==3,"route count");
        ok(numeric_routes_v2(0,version,sizeof(routes[0]),routes,3,&count),"routes");
        require(count==3,"route table");
        std::printf("s105,1,sm89,%u,%u,%u\n",d.multiprocessor_count,d.driver_version,d.runtime_version);
        for (auto r:routes) if (r.profile==GAFIME_PRECISION_MIXED) {
            require(r.route_id==GAFIME_NUMERIC_ROUTE_MIXED && r.abi_version==version && r.struct_size==sizeof(r) &&
                    r.storage_dtype==GAFIME_DTYPE_F32 && r.pointwise_dtype==GAFIME_DTYPE_F32 &&
                    r.result_dtype==GAFIME_DTYPE_F64 && r.reduction_dtype==GAFIME_DTYPE_F64 &&
                    r.overflow_policy==GAFIME_OVERFLOW_IEEE,"mixed domains");
            return r;
        }
        throw std::runtime_error("missing mixed route");
    }
    GafimeNumericRoute route=negotiate();
};

template<class T> GafimeConstBufferView input(const T* p,U n) {
    return {version,sizeof(GafimeConstBufferView),sizeof(T)==4 ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64,
            host,p,n,n*sizeof(T),sizeof(T),{}};
}
GafimeMutableBufferView output(double* p,U n) {
    return {version,sizeof(GafimeMutableBufferView),GAFIME_DTYPE_F64,host,p,n,n*8,8,{}};
}
template<class T> struct Buffer {
    static constexpr T marker=T(0x75aa55);
    V<T> data;
    explicit Buffer(U n) : data(n+4,marker) {}
    T* ptr() { return data.data()+2; }
    T& operator[](U i) { return data.at(i+2); }
    bool intact(bool all=false) const {
        for (U i=0;i<data.size();++i)
            if ((all || i<2 || i+2>=data.size()) && data[i]!=marker) return false;
        return true;
    }
};

// Stable numeric ties, after pairwise filtering. As centered doubled ranks
// their moments are exact integers. Multiplying by m gives four times the
// raw CUDA moments, so scaling through the final sqrt/divide is exact too.
double spearman(const F& x,const F& y) {
    V<I> rows;
    for (I i=0;i<y.size();++i)
        if (std::isfinite(x[i]) && std::isfinite(y[i])) rows.push_back(i);
    const I m=I(rows.size());
    if (m<2) return 0.;
    auto centered=[&](const F& data) {
        std::sort(rows.begin(),rows.end(),[&](I a,I b){return data[a]<data[b];});
        V<int64_t> v(y.size());
        for (I i=0,j=0;i<m;i=j) {
            do ++j; while (j<m && data[rows[j]]==data[rows[i]]);
            for (I k=i;k<j;++k) v[rows[k]]=int64_t(i)+j-m;
        }
        return v;
    };
    const auto a=centered(x),b=centered(y);
    int64_t aa=0,bb=0,ab=0;
    for (I i:rows) { aa+=a[i]*a[i]; bb+=b[i]*b[i]; ab+=a[i]*b[i]; }
    if (!aa || !bb) return 0.;
    return std::clamp(double(m*ab)/std::sqrt(double(m*aa)*double(m*bb)),-1.,1.);
}

struct Column { I x,y=UINT32_MAX; };
struct Plan {
    U generation;
    V<Column> features;
    V<I> metrics={S};
};
enum Schedule { off, marker, seeded, repeated, bad_last };
struct Options { bool graph=false; Schedule schedule=off; int top=0; bool reject=false; };

struct Trial {
    const Api& api;
    const I n;
    F x,y;
    GafimeGpuMatrix matrix=nullptr;
    bool cold=true;

    Trial(const Api& a,I rows) : api(a),n(rows),x(n*cols),y(n) {
        require(n>=127 && n<=4097,"oracle range");
        for (I i=0;i<n;++i) {
            float* p=x.data()+i*cols;
            for (I c=0;c<15;++c) p[c]=control::value<float>(n,c,i);
            // Adjacent opposite terms guarantee both binary means are exactly zero.
            // Only the first pair of products overflows in mixed storage.
            float v=i<2 ? 0x1p70f : float(1+(i/2)%7);
            p[15]=p[16]=((n&1) && i==n-1) ? 0.f : (i&1 ? -v : v);
            p[17]=-p[6];
            y[i]=p[6];
        }
        GafimeNumericMatrixDesc d{};
        d.abi_version=version; d.struct_size=sizeof(d); d.route=api.route;
        d.rows=n; d.cols=d.row_stride=cols; d.layout=GAFIME_MATRIX_ROW_MAJOR;
        d.bytes=x.size()*sizeof(float);
        ok(api.matrix_alloc_v2(0,&d,&matrix),"allocate");
        require(matrix,"null matrix");
    }
    Trial(const Trial&)=delete;
    ~Trial() { if (matrix) api.matrix_free_v2(matrix); }
    void close() { ok(api.matrix_free_v2(std::exchange(matrix,nullptr)),"free"); }
    void upload(bool target_only=false) {
        auto a=input(x.data(),x.size()),b=input(y.data(),n);
        if (target_only) ok(api.matrix_update_target_v2(matrix,&api.route,&b,n),"replace");
        else ok(api.matrix_upload_v2(matrix,&api.route,&a,&b,n,cols),"upload");
    }
    F column(Column c) const {
        F v(n);
        const bool pair=c.y!=UINT32_MAX;
        require(!pair || (c.x==15 && c.y==16),"binary model");
        for (I i=0;i<n;++i) {
            v[i]=x[i*cols+c.x];
            if (pair) v[i]*=x[i*cols+c.y];
        }
        return v;
    }

    void diagnostics() const {
        const I list[]={7,UINT32_MAX,15,16};
        Buffer<U> counts(2);
        Buffer<I> flags(2);
        GafimeNumericInteractionDiagnosticBatch d{};
        d.abi_version=version; d.struct_size=sizeof(d); d.route=api.route; d.max_arity=2;
        d.row_count=2; d.combo_indices=list; d.combo_index_count=4;
        d.overflow_row_counts=counts.ptr(); d.row_flags=flags.ptr();
        ok(api.interaction_diagnostics_v2(matrix,&d),"diagnostics");
        require(counts.intact() && flags.intact() && !counts[0] && counts[1]==2 &&
                !flags[0] && !flags[1],"overflow or source flags");
        std::printf("diagnostics,%u,0,2,0,0\n",n);
    }

    void significance(const Plan& p,const GafimeNumericLaunchProtocol& launch,Schedule mode,
                      const V<U>& offsets,const double* observed) const {
        // Use only a subset for reporting. The draw maximum spans every descriptor.
        const U ids[]={1,2,7};
        const double cuts[]={observed[1],observed[2],observed[7]};
        Buffer<double> result(3);
        GafimeNumericSignificanceTable t{};
        t.abi_version=version; t.struct_size=sizeof(t); t.metric_count=1; t.row_count=3;
        t.candidate_ids=ids; t.observed_metric_values=input(cuts,3); t.p_values=output(result.ptr(),3);
        U peak=0,again=0;
        ok(api.permutation_memory_peak_v2(matrix,&launch,3,&peak),"permutation peak");
        ok(api.permutation_memory_peak_v2(matrix,&launch,3,&again),"repeat peak");
        require(peak && peak==again,"unstable permutation peak");
        int status=api.permutation_pvalues_v2(matrix,&launch,&t);
        std::printf("p,%s,%d,%" PRIu64,stage,status,peak);
        if (mode==bad_last) {
            require(status==GAFIME_STATUS_INVALID_ARGUMENT && result.intact(true),"invalid last offset");
        } else {
            ok(status,"permutations");
            require(result.intact(),"p-value guard");
            I hits[3]{};
            F z(n);
            for (I draw=0;draw<3;++draw) {
                for (I i=0;i<n;++i) z[i]=y.at(offsets.at(draw*n+i));
                double maximum=0.;
                for (I id=0;id<p.features.size();++id) {
                    double score=std::abs(spearman(column(p.features[id]),z));
                    // Only the unreported shifted column can tie the signed
                    // observation of -1 on this draw.
                    if (mode==repeated && draw==2) require((id==4)==(score==1.),"hidden maximum");
                    maximum=std::max(maximum,score);
                }
                for (I k=0;k<3;++k) hits[k]+=maximum>=std::abs(cuts[k]);
            }
            if (mode==repeated) require(cuts[0]==-1. && hits[0]==2,"null tie witness");
            for (I k=0;k<3;++k) {
                require(bits(result[k])==bits((hits[k]+1.)/4.),"inclusive maxT");
                std::printf(",%u:%016" PRIx64,hits[k],bits(result[k]));
            }
        }
        std::puts("");
    }

    void run(const char* tag,const Plan& p,Options opt={}) {
        stage=tag;
        const I width=I(p.features.size()),slots=I(p.metrics.size());
        V<GafimeArityChunk> chunks;
        V<I> words;
        I arity=1;
        for (I j=0;j<width;++j) {
            const auto c=p.features[j];
            const I k=c.y==UINT32_MAX ? 1u : 2u;
            arity=std::max(arity,k);
            if (chunks.empty() || chunks.back().arity!=k) {
                GafimeArityChunk q{};
                q.arity=k; q.family=GAFIME_FAMILY_CONTINUOUS; q.local_chunk_id=I(chunks.size());
                q.descriptor_offset=words.size(); q.combo_row_offset=j;
                chunks.push_back(q);
            }
            ++chunks.back().combo_count;
            ++chunks.back().descriptor_count;
            words.push_back(c.x);
            if (k==2) words.push_back(c.y);
        }
        GafimeLaunchProtocol base{};
        base.abi_version=GAFIME_ABI_VERSION; base.backend_kind=GAFIME_BACKEND_CUDA;
        base.n_samples=n; base.n_features=cols; base.max_arity=arity; base.family_count=1;
        base.flags=GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL | (opt.graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT]=p.generation;
        base.combo_indices={words.data(),words.size()}; base.metric_ids={p.metrics.data(),slots};
        base.chunks=chunks.data(); base.chunk_count=I(chunks.size());
        if (opt.reject) ++chunks.back().descriptor_offset;
        if (opt.top) {
            base.rank.top_k=I(std::abs(opt.top)); base.rank.descending=opt.top>0;
            base.rank.primary_metric=S;
        }
        V<U> offsets;
        if (opt.schedule!=off) base.permutations.permutation_count=3;
        if (opt.schedule>=seeded) {
            require(slots==1 && !opt.top && width>7,"significance shape");
            base.permutations.seed=201;
            offsets=p99::order(n,3);
            if (opt.schedule!=seeded) {
                std::iota(offsets.begin(),offsets.begin()+n,U{0});
                std::fill_n(offsets.begin()+n,n,U{0});
                for (I i=0;i<n;++i) offsets[2*n+i]=(i+1)%n;
                if (opt.schedule==bad_last) offsets.back()=n;
                base.permutations.target_offsets={offsets.data(),offsets.size()};
            }
        }
        GafimeNumericLaunchProtocol launch{version,sizeof(GafimeNumericLaunchProtocol),api.route,&base,{}};
        const I out=opt.top ? base.rank.top_k : width;
        Buffer<I> combo(out*arity),ranks(out),family(out),flags(out);
        Buffer<U> ids(out);
        Buffer<double> scores(out*slots);
        GafimeNumericResultTable t{};
        t.abi_version=version; t.struct_size=sizeof(t); t.max_arity=arity; t.metric_count=slots;
        t.capacity=out; t.combo_indices=combo.ptr(); t.metric_values=output(scores.ptr(),out*slots);
        t.ranks=ranks.ptr(); t.families=family.ptr(); t.candidate_ids=ids.ptr(); t.row_flags=flags.ptr();
        auto forecast=[&] {
            U expected=0;
            for (int i=0;i<2;++i) {
                U current=UINT64_MAX;
                int status=api.execution_memory_peak_v2(matrix,&launch,&current);
                if (opt.reject) require(status==GAFIME_STATUS_INVALID_ARGUMENT && !current,"bad descriptor peak");
                else { ok(status,"forecast"); require(current!=0,"empty peak"); }
                if (i) require(expected==current,"unstable peak");
                expected=current;
            }
            return expected;
        };
        const U before=forecast();
        if (cold) {
            // Unranked first launch. Require the optional allocation even below
            // the 128-row use threshold, and no such reservation above 4096.
            const U resident=4*(U(n)*(cols+1)+cols)+32*(cols+1)+(n<=4096 ? 8*n : 0u);
            require(!opt.top && before==resident+4*(words.size()+slots)+8*width*slots,"cold rank allocation");
            cold=false;
        }
        int status=api.execute_v2(matrix,&launch,&t);
        require(combo.intact(opt.reject) && ranks.intact(opt.reject) && family.intact(opt.reject) &&
                ids.intact(opt.reject) && flags.intact(opt.reject) && scores.intact(opt.reject),"output guard");
        if (opt.reject) {
            require(status==GAFIME_STATUS_INVALID_ARGUMENT && !t.row_count && !t.flags,"bad descriptor");
            std::printf("reject,%s,%d\n",tag,status);
            return;
        }
        ok(status,"execute");
        U after=forecast();
        require(after<=before,"peak growth after execution");
        require(t.row_count==out && t.flags==((opt.graph && !opt.top) ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u),
                "count or graph flag");
        V<double> ref;
        for (auto c:p.features) ref.push_back(spearman(column(c),y));
        V<I> source(width);
        std::iota(source.begin(),source.end(),0u);
        if (opt.top) std::stable_sort(source.begin(),source.end(),[&](I a,I b) {
            return opt.top>0 ? ref[a]>ref[b] : ref[a]<ref[b];
        });
        std::printf("exec,%s,%u,%u,%u,%d,%u,%" PRIu64 ",%" PRIu64 ",%u",
                    tag,n,width,base.permutations.permutation_count,opt.top,t.flags,before,after,out);
        for (I r=0;r<out;++r) {
            const I id=source[r];
            const auto c=p.features[id];
            require(ids[r]==id && ranks[r]==r && family[r]==GAFIME_FAMILY_CONTINUOUS && flags[r]==0 &&
                    combo[r*arity]==c.x && (arity==1 || combo[r*arity+1]==c.y),"selection or metadata");
            std::printf(",%" PRIu64 ":%u:%u:%u:%u:%u",ids[r],ranks[r],family[r],flags[r],c.x,c.y);
            for (I j=0;j<slots;++j) {
                double v=scores[r*slots+j];
                std::printf(":%u=%016" PRIx64,p.metrics[j],bits(v));
                if (p.metrics[j]==S) {
                    if (bits(v)!=bits(ref[id])) {
                        std::fprintf(stderr,"row %u slot %u actual %a expected %a\n",r,j,v,ref[id]);
                        throw std::runtime_error("Spearman word");
                    }
                } else require(p.metrics[j]==P && std::isfinite(v) && std::abs(v)<=1.,"Pearson slot");
            }
        }
        std::puts("");
        if (opt.schedule>=seeded) significance(p,launch,opt.schedule,offsets,scores.ptr());
    }
};

void lifecycle(const Api& api,bool brief) {
    Trial t(api,1537);
    // The third explicit draw gathers the original Y in this order.
    for (I i=0;i<t.n;++i) t.x[i*cols+3]=t.y[(i+1)%t.n];
    t.upload();
    const Plan dup{2,{{7},{7}}},split{3,{{7},{15,16},{7}},{S,P,S}};
    const Plan reordered{4,split.features,{P,S,S}};
    const Plan signs{5,{{6},{17},{7},{2},{3},{6},{17},{0},{12}}};
    constexpr Options graph{.graph=true};
    t.run("single",{1,{{7}}});
    t.run("duplicate",dup);
    t.run("warm",dup);
    t.run("capture",dup,graph);
    t.run("replay",dup,graph);
    t.run("marker-on",dup,{.graph=true,.schedule=marker});
    t.run("marker-off",dup,graph);
    const auto original=t.y;
    for (I i=0;i<t.n;++i) t.y[i]=t.x[i*cols+7];
    t.upload(true); t.run("replace",dup,graph);
    t.y=original; t.upload(true); t.run("restore",dup,graph);
    t.run("split",split,graph);
    t.run("slots",reordered,graph);
    t.run("high",signs,{.graph=true,.top=1});
    t.run("low",signs,{.graph=true,.top=-1});
    if (!brief) {
        t.diagnostics();
        t.run("invalid",split,{.reject=true});
        t.run("gather-high",signs,{.top=4});
        t.run("gather-low",signs,{.top=-4});
        t.run("seed",signs,{.graph=true,.schedule=seeded});
        t.run("after-seed",signs,graph);
        t.run("repeat",signs,{.schedule=repeated});
        t.run("after-repeat",signs);
        t.run("bad-last",signs,{.graph=true,.schedule=bad_last});
        t.run("after-error",signs,graph);
        t.y[9]=INFINITY; t.y[337]=NAN;
        t.upload(true); t.run("mask-y",signs,graph);
        std::fill(t.y.begin(),t.y.end(),-0.f);
        t.upload(true); t.run("constant-y",signs);
        t.y=original; t.x[14]=NAN;
        t.upload(); t.run("unused-x",signs,graph);
        t.x[14]=control::value<float>(t.n,14,0);
        for (I i=0;i<t.n;++i) t.x[i*cols+7]=t.x[i*cols+17];
        t.upload(); t.run("new-x",dup,graph);
    }
    t.close();
}

void boundaries(const Api& api) {
    Plan wide{2,{}};
    for (auto c:control::order) wide.features.push_back({c});
    const Plan edge{1,{{7},{10}}};
    for (I rows:{127u,128u,1024u,1025u,2047u,2048u,2049u,4096u,4097u}) {
        Trial t(api,rows);
        t.upload();
        t.run("edge",edge);
        if (rows==1025 || rows==2047 || rows==2048) t.run("wide",wide);
        if (rows==2048) {
            constexpr float a[]={1,2,3,NAN},b[]={1,3,4,2};
            for (I i=0;i<rows;++i) { t.x[i*cols+7]=a[i%4]; t.y[i]=b[i%4]; }
            t.upload(); t.run("paired-x",edge);
            for (I i=3;i<rows;i+=4) t.x[i*cols+7]=4.f;
            t.upload(); t.run("finite-again",edge);
        }
        t.close();
    }
}
} // namespace

int main(int argc,char** argv) try {
    require((argc==2 || (argc==3 && std::string_view(argv[2])=="--short")) && argv[1][0]=='/',
            "usage: typed /absolute/payload.so [--short]");
    require(std::fegetround()==FE_TONEAREST && std::numeric_limits<float>::denorm_min()>0.f,"host arithmetic");
    std::unique_ptr<void,decltype(&gafime_test_library_close)> lib(
        gafime_test_library_open(argv[1]),gafime_test_library_close);
    if (!lib) throw std::runtime_error(gafime_test_library_error());
    const Api api{lib.get(),argv[1]};
    lifecycle(api,argc==3);
    if (argc==2) boundaries(api);
    lib.reset();
    std::puts("PASS");
    require(!std::fflush(stdout) && !std::ferror(stdout),"stdout");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s: %s\n",stage,e.what());
    return 1;
}
