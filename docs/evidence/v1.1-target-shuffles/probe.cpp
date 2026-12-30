// Single-DSO ABI 1.1 client. Controlled by driver.py, replies one line per command.
// Never resolve private implementation symbols or share native handles across processes.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <time.h>
#include <type_traits>
#include <vector>
#include "precision_abi_smoke_adapter.hpp"

namespace {
namespace smoke = gafime_precision_smoke;
using U = uint64_t;
using I = uint32_t;
template<class T> using V = std::vector<T>;
constexpr I cuda = GAFIME_BACKEND_CUDA, rocm = GAFIME_BACKEND_ROCM;
constexpr I fp32 = GAFIME_PRECISION_FP32, mixed = GAFIME_PRECISION_MIXED, fp64 = GAFIME_PRECISION_FP64;
constexpr I pearson = GAFIME_METRIC_PEARSON, r2 = GAFIME_METRIC_R2, mi = GAFIME_METRIC_MUTUAL_INFO;
constexpr I immutable = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
constexpr auto v11 = GAFIME_PRECISION_ABI_VERSION;
static_assert(fp32 == 1 && mixed == 2 && fp64 == 3 && cuda == 2 && rocm == 3);
static_assert(std::endian::native == std::endian::little && sizeof(size_t) == 8);

void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}

void abi(int status, const char* label) {
    if (status != GAFIME_STATUS_OK) throw std::runtime_error(std::string(label) + " status=" + std::to_string(status));
}

U stamp(clockid_t id) {
    timespec t{};
    check(clock_gettime(id, &t) == 0, "clock");
    return U(t.tv_sec) * 1000000000 + U(t.tv_nsec);
}

struct Api {
    void *handle;
    const char *path;
    template<class T> T load(const char *symbol) const {
        void *func = dlsym(handle, symbol);
        Dl_info info{};
        check(func && dladdr(func, &info) && info.dli_fname && !std::strcmp(info.dli_fname,path), symbol);
        return reinterpret_cast<T>(func);
    }
#define BIND(name) decltype(&gafime_gpu_##name) name = load<decltype(&gafime_gpu_##name)>("gafime_gpu_" #name)
    BIND(device_info);
    BIND(graph_capability);
    BIND(numeric_routes_v2);
    BIND(matrix_alloc_v2);
    BIND(matrix_upload_v2);
    BIND(matrix_update_target_v2);
    BIND(execute_v2);
    BIND(permutation_pvalues_v2);
    BIND(execution_memory_peak_v2);
    BIND(permutation_memory_peak_v2);
    BIND(interaction_diagnostics_v2);
    BIND(matrix_free_v2);
#undef BIND

    I setup() const {
        GafimeGpuDeviceInfo d{};
        GafimeGpuGraphCapability graph{};
        abi(device_info(0,&d), "device");
        abi(graph_capability(0,&graph), "graph query");
        check(d.abi_version == GAFIME_ABI_VERSION && d.device_id == 0 &&
              graph.backend_kind == d.backend_kind && graph.abi_version == d.abi_version, "device route");
        check((d.backend_kind == cuda && d.compute_major == 8 && d.compute_minor == 9) ||
              (d.backend_kind == rocm && d.reserved[1] == 1150), "wrong device");
        I count = 0;
        abi(numeric_routes_v2(0,v11,sizeof(GafimeNumericRoute),nullptr,0,&count),"route count");
        check(count >= 3 && count <= 32, "routes");
        V<GafimeNumericRoute> routes(count);
        abi(numeric_routes_v2(0,v11,sizeof(GafimeNumericRoute),routes.data(),count,&count),"routes");
        check(routes.size() == count, "route count mismatch");
        for (I p : {fp32,mixed,fp64}) {
            const auto q = smoke::route_for_profile(p);
            check(std::count_if(routes.begin(), routes.end(), [&](const auto& r) {
                return r.abi_version == q.abi_version && r.struct_size >= sizeof(q) &&
                    r.profile == p && r.route_id == q.route_id && r.storage_dtype == q.storage_dtype &&
                    r.pointwise_dtype == q.pointwise_dtype && r.reduction_dtype == q.reduction_dtype &&
                    r.result_dtype == q.result_dtype && r.overflow_policy == q.overflow_policy;
            }) == 1, "numeric route");
        }
        std::cout << "{\"device\":" << std::quoted(d.name) << ",\"backend\":" << d.backend_kind
                  << ",\"units\":" << d.multiprocessor_count << ",\"warp\":" << d.warp_size
                  << ",\"arch\":" << (d.backend_kind == cuda ? d.compute_major * 10 + d.compute_minor : d.reserved[1])
                  << ",\"driver\":" << d.driver_version << ",\"runtime\":" << d.runtime_version
                  << ",\"graph_mode\":" << graph.graph_mode << ",\"routes\":" << count << "}" << std::endl;
        return d.backend_kind;
    }
};

U next(U& state) {
    U x = (state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Conventional independent reference: shuffle source row identities then gather.
// The optimized launcher does not see these offsets on implicit calls.
V<U> schedule(I rows, I draws, U seed) {
    V<U> ids(U(rows) * draws);
    for (I d=0; d<draws; ++d) {
        U state = seed ^ (U(d)*0xd1b54a32d192ed03ULL) ^ 0xa5a5a5a59e3779b9ULL;
        auto* draw = ids.data() + U(d)*rows;
        std::iota(draw,draw+rows,U{0});
        for (U n=rows; n>1; --n) std::swap(draw[n-1],draw[next(state)%n]);
    }
    return ids;
}

// Non-cryptographic reproducibility fingerprints. File provenance uses SHA-256 externally.
template<class T> U fingerprint(const V<T>& values) {
    U hash = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (size_t i=0; i<values.size()*sizeof(T); ++i) hash = (hash ^ bytes[i])*1099511628211ULL;
    return hash;
}

template<class T> U bits(T v) {
    if constexpr (sizeof(T) == 4) return std::bit_cast<I>(v);
    else return std::bit_cast<U>(v);
}

template<class T> void same(const V<T>& left, const V<T>& right, const char* reason) {
    check(left.size() == right.size(), "shape mismatch");
    for (size_t i=0; i<left.size(); ++i) {
        if (bits(left[i]) != bits(right[i])) {
            std::cerr << reason << " slot=" << i << " observed=" << std::setprecision(17) << left[i] <<
                " expected=" << right[i] << " bits=" << bits(left[i]) << "/" << bits(right[i]) << '\n';
            throw std::runtime_error(reason);
        }
    }
}

template<class T> void dump(const V<T>& values) {
    std::cout << '[';
    for (size_t i=0; i<values.size(); ++i) std::cout << (i ? "," : "") << bits(values[i]);
    std::cout << ']';
}

enum Work : I { narrow, hidden_tie, pipeline, nonfinite, one, skew };
enum Op : I { implicit, gather, observe_then_implicit };
struct Case {
    I profile, n, width, draws, graph, work, op;
    U seed;
    void read(I backend) {
        check(bool(std::cin >> profile >> n >> width >> draws >> graph >> work >> op >> seed), "case");
        check(profile >= 1 && profile <= 3 && n > 0 && n <= 131077 && width >= 2 && width <= 8 &&
            draws >= 1 && draws <= 9 && graph <= 1 && (!graph || backend == cuda) &&
            work <= skew && op <= observe_then_implicit, "case bounds");
        if (work == hidden_tie) check(width == 3 && n == 256 && draws == 3, "tie shape");
        if (work == nonfinite) check(n >= 9, "nonfinite shape");
        if (work == one) check(n == 1, "one shape");
    }
};

template<class S, class R>
struct Study {
    const Api& api;
    const Case c;
    GafimeLaunchProtocol base{};
    GafimeNumericLaunchProtocol launch{};
    GafimeGpuMatrix handle{};
    GafimeArityChunk chunks[2]{};
    GafimeNumericResultTable result{};
    GafimeNumericSignificanceTable significance{};
    V<U> order, ids, selected;
    V<I> descriptors, padded, metric, combo, families, ranks, flags;
    V<S> x,y;
    V<R> values, original, observed, p, expected;
    size_t m=0, k=0, sel=0;
    I request_flags() const { return immutable | (c.graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u); }

    void data() {
        U rand = c.seed ^ 0xbadc41a7ebb4d32bULL;
        const I w = c.width;
        order = schedule(c.n,c.draws,c.seed);
        x.resize(U(c.n)*w);
        y.resize(c.n);
        // Zero exact sum, small integer sum of squares even through all large
        // fp32 fixtures. This keeps reordered covariance controls meaningful.
        for(I i=0; i<c.n; ++i) {
            S a = S(1 + i/2%3);
            y[i] = i%2 ? -a : a;
            if(i+1 == c.n && c.n%2) y[i] = -S{0};
            if(c.work == hidden_tie) y[i] = i%2 ? S{1} : -S{0};
            if(c.work == nonfinite) {
                if (i == 0) y[i] = std::numeric_limits<S>::quiet_NaN();
                if (i == 3) y[i] = std::numeric_limits<S>::infinity();
                if (i == 5) y[i] = -std::numeric_limits<S>::infinity();
            }
            if(c.work == skew) y[i] = (i+1 == c.n) ? S{1} :
                (i % 2 ? S{0} : -S{0});
        }
        for(I i=0; i<c.n; ++i) {
            S* row = x.data()+U(i)*w;
            for (I j=0; j<w; ++j) row[j] = S(int(next(rand)%31)-15);
            if(c.work == hidden_tie) {
                row[0] = y[i];
                row[1] = S{0};
                row[2] = y[order[i]];
            } else if(c.work == pipeline) {
                row[0] = y[i];
                row[1] = S{0};
            } else if (c.work == narrow && w >= 3) {
                row[2] = -y[i];
            } else if (c.work == skew) {
                row[0] = y[i];
                row[1] = y[order[i]];
            }
        }
        if (c.work == narrow) metric={pearson};
        else if(c.work == pipeline) metric={pearson,r2,mi};
        else metric={mi};
        m=metric.size();
        const bool both = c.work == pipeline;
        for(I j=0; j<w; ++j) {
            descriptors.push_back(j);
            padded.push_back(j);
            if (both) padded.push_back(UINT32_MAX);
        }
        chunks[0].arity=1;
        chunks[0].combo_count=chunks[0].descriptor_count=w;
        chunks[0].family=GAFIME_FAMILY_CONTINUOUS;
        k=w;
        if (both) {
            auto& chunk=chunks[1];
            chunk.local_chunk_id=1;
            chunk.arity=2;
            chunk.combo_row_offset=chunk.descriptor_offset=w;
            chunk.family=GAFIME_FAMILY_CONTINUOUS;
            for(I i=0; i<w; ++i) {
                for(I j=i+1; j<w; ++j) {
                    descriptors.insert(descriptors.end(),{i,j});
                    padded.insert(padded.end(),{i,j});
                    ++k;
                }
            }
            chunk.combo_count=chunk.descriptor_count=k-w;
        }
        sel=c.work==hidden_tie ? 2 : k;
    }

    Study(const Api& symbols, Case s, I backend) : api(symbols), c(s) {
        data();
        base.abi_version=GAFIME_ABI_VERSION;
        base.backend_kind=backend;
        base.max_arity=base.chunk_count=c.work==pipeline ? 2 : 1;
        base.family_count=1;
        base.n_samples=c.n;
        base.n_features=c.width;
        base.chunks=chunks;
        base.metric_ids={metric.data(),m};
        base.combo_indices={descriptors.data(),descriptors.size()};
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT]=1;
        launch.abi_version=v11;
        launch.struct_size=sizeof(launch);
        launch.route=smoke::route_for_profile(c.profile);
        launch.base=&base;
        const auto st=launch.route.storage_dtype;
        const auto rt=launch.route.result_dtype;
        check((st==GAFIME_DTYPE_F32)==(sizeof(S)==4) &&
            (rt==GAFIME_DTYPE_F32)==(sizeof(R)==4), "profile specialization");

        ids.resize(k); combo.resize(padded.size()); families.resize(k);
        ranks.resize(k); flags.resize(k); values.resize(k*m); selected.resize(sel);
        observed.resize(sel*m); p.resize(sel*m);
        std::iota(selected.begin(),selected.end(),U{0});
        result.abi_version=v11;
        result.struct_size=sizeof(result);
        result.max_arity=base.max_arity;
        result.metric_count=I(m);
        result.capacity=k;
        result.combo_indices=combo.data();
        result.ranks=ranks.data();
        result.families=families.data();
        result.candidate_ids=ids.data();
        result.row_flags=flags.data();
        result.metric_values=smoke::mutable_view(rt,values.data(),values.size());
        significance.abi_version=v11;
        significance.struct_size=sizeof(significance);
        significance.metric_count=I(m);
        significance.row_count=sel;
        significance.candidate_ids=selected.data();
        significance.observed_metric_values=smoke::const_view(rt,observed.data(),observed.size());
        significance.p_values=smoke::mutable_view(rt,p.data(),p.size());

        GafimeNumericMatrixDesc desc{};
        desc.abi_version=v11;
        desc.struct_size=sizeof(desc);
        desc.route=launch.route;
        desc.layout=GAFIME_MATRIX_ROW_MAJOR;
        desc.rows=c.n;
        desc.cols=desc.row_stride=c.width;
        desc.bytes=x.size()*sizeof(S);
        abi(api.matrix_alloc_v2(0,&desc,&handle),"matrix alloc");
        const auto features = smoke::const_view(st,x.data(),x.size());
        const auto target = smoke::const_view(st,y.data(),y.size());
        abi(api.matrix_upload_v2(handle,&launch.route,&features,&target,c.n,c.width),"upload");
    }

    void update(const V<S>& target) {
        const auto view=smoke::const_view(launch.route.storage_dtype,target.data(),target.size());
        abi(api.matrix_update_target_v2(handle,&launch.route,&view,c.n),"target update");
    }

    // Host output checks always outside clock. Poison destination to detect missing writes.
    void poison() {
        std::fill(values.begin(),values.end(),std::numeric_limits<R>::infinity());
        std::fill(ids.begin(),ids.end(),UINT64_MAX);
        std::fill(combo.begin(),combo.end(),UINT32_MAX-1);
        for(auto* v:{&ranks,&families,&flags}) std::fill(v->begin(),v->end(),UINT32_MAX);
        result.flags=0; result.row_count=0;
    }

    int observe(I flags_arg) {
        base.permutations={};
        base.flags=flags_arg;
        return api.execute_v2(handle,&launch,&result);
    }

    void verify() const {
        check(result.row_count==k && combo==padded,"metadata");
        for(size_t j=0;j<k;++j)
            check(ids[j]==j && ranks[j]==j && families[j]==GAFIME_FAMILY_CONTINUOUS &&
                  !flags[j], "candidate order or flags");
        for(R v:values) check(std::isfinite(v),"nonfinite score");
    }

    void execute(I flags_arg=immutable) {
        poison();
        abi(observe(flags_arg),"execute");
        verify();
    }

    void restored() {
        execute();
        same(values,original,"restored resident scores");
    }

    int perm(I draws,const U* offsets) {
        base.flags=request_flags();
        base.permutations={};
        base.permutations.seed=c.seed;
        base.permutations.permutation_count=draws;
        if(offsets) base.permutations.target_offsets={offsets,U(draws)*c.n};
        return api.permutation_pvalues_v2(handle,&launch,&significance);
    }

    V<R> maxima(const V<U>& offsets) {
        V<S> target(c.n);
        V<R> peak(c.draws*m,-std::numeric_limits<R>::infinity());
        for(I d=0;d<c.draws;++d) {
            for(I i=0;i<c.n;++i) target[i]=y.at(offsets.at(U(d)*c.n+i));
            update(target);
            execute();
            for(size_t i=0;i<values.size();++i) {
                R& top=peak[d*m+i%m];
                top=std::max(top, metric[i%m]==pearson ? std::fabs(values[i]) : values[i]);
            }
        }
        update(y);
        restored();
        return peak;
    }

    V<R> adjusted(const V<R>& peak,I n) const {
        V<R> answer(observed.size());
        for(size_t i=0;i<observed.size();++i) {
            const R threshold=metric[i%m]==pearson ? std::fabs(observed[i]) : observed[i];
            I count=0;
            for (I d=0;d<n;++d) count+=peak.at(d*m+i%m)>=threshold;
            answer[i]=R(count+1)/R(n+1);
        }
        return answer;
    }

    void check_call(I draws,const U* offsets,const V<R>& goal) {
        std::fill(p.begin(),p.end(),R{-2});
        abi(perm(draws,offsets),"significance");
        same(p,goal,offsets ? "explicit p" : "implicit p");
        restored();
    }

    void prove(bool gate) {
        execute();
        original=values;
        std::copy_n(values.begin(),sel*m,observed.begin());
        if(c.graph) {
            execute(request_flags());
            same(values,original,"captured observations");
            execute(request_flags());
            same(values,original,"replayed observations");
            check(result.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED,"observation graph replay");
        }
        const V<R> peak=maxima(order);
        expected=adjusted(peak,c.draws);
        for(I d=gate ? 1 : c.draws; d<=c.draws; ++d) {
            const auto want=adjusted(peak,d);
            check_call(d,nullptr,want);
            check_call(d,order.data(),want);
        }
        V<R> repeated_peak, repeated_p;
        if(c.work==hidden_tie || c.work==pipeline) {
            V<U> repeated(order.size(),0);
            // Alternate degenerate gathers and bijections, stressing restoration
            // of the original covariance statistics after repeated rows.
            if (c.work==pipeline) {
                for(I d=1; d<c.draws; d+=2) {
                    std::copy_n(order.data()+U(d)*c.n,c.n,repeated.data()+U(d)*c.n);
                }
            }
            repeated_peak=maxima(repeated);
            repeated_p=adjusted(repeated_peak,c.draws);
            check_call(c.draws,repeated.data(),repeated_p);
            check_call(c.draws,nullptr,expected);
        }
        if(c.work==hidden_tie) {
            check(original[0]>0 && original[1]==0 && peak[0]==original[0] &&
                  peak[1]<original[0] && peak[2]<original[0], "hidden tied maximum");
            check(expected[0]==R{0.5} && expected[1]==R{1} &&
                  repeated_p[0]==R{0.25} && repeated_p[1]==R{1},"hidden tie or repeated witness");
        }
        if(c.work==one) {
            for(auto v:expected) check(v==R{1},"one-row p");
        }
        if(gate) {
            check(perm(0,nullptr)==GAFIME_STATUS_INVALID_ARGUMENT,"zero draws");
            restored();
            V<U> invalid(order);
            invalid.back()=c.n;
            check(perm(c.draws,invalid.data())==GAFIME_STATUS_INVALID_ARGUMENT,"invalid final offset");
            restored();
            check_call(c.draws,nullptr,expected);
        }
        // Warm precisely the sequence used in this cell. A graph request in a
        // permutation has no ABI replay indicator; only execute() exposes one.
        for(int i=0;i<2;++i) sample(false);
        std::cout << "{\"input\":[" << fingerprint(x) << ',' << fingerprint(y) <<
            ',' << fingerprint(order) << "],\"rows\":" << k << ",\"selected\":" << sel <<
            ",\"metrics\":";
        dump(metric);
        std::cout << ",\"obs\":"; dump(original);
        std::cout << ",\"max\":"; dump(peak);
        std::cout << ",\"p\":"; dump(expected);
        std::cout << ",\"other_max\":"; dump(repeated_peak);
        std::cout << ",\"other_p\":"; dump(repeated_p);
        std::cout << ",\"prefixes\":" << (gate ? c.draws : 1)
                  << ",\"rejections\":" << (gate ? 2 : 0)
                  << ",\"obs_replay\":" << c.graph << "}" << std::endl;
    }

    void sample(bool report) {
        const bool combined=c.op==observe_then_implicit;
        if(combined) {
            check(sel==k,"combined selection");
            poison();
            significance.observed_metric_values=smoke::const_view(launch.route.result_dtype,
                values.data(),values.size());
        }
        std::fill(p.begin(),p.end(),R{-2});
        const U* offsets=c.op==gather ? order.data() : nullptr;
        const U cpu=stamp(CLOCK_THREAD_CPUTIME_ID);
        const U start=stamp(CLOCK_MONOTONIC_RAW);
        const int obs_status=combined ? observe(request_flags()) : GAFIME_STATUS_OK;
        const int status=obs_status==GAFIME_STATUS_OK ? perm(c.draws,offsets) : obs_status;
        const U end=stamp(CLOCK_MONOTONIC_RAW);
        const U cpu_end=stamp(CLOCK_THREAD_CPUTIME_ID);
        abi(obs_status,"sample observation"); abi(status,"sample significance");
        if(combined) {
            verify();
            same(values,original,"observed timing");
        }
        same(p,expected,"timed significance");
        if(report) std::cout << '[' << (end-start) << ',' << (cpu_end-cpu) << ']';
    }

    void run(bool gate) {
        prove(gate);
        std::string command;
        while(std::cin >> command) {
            if(command=="end") {
                restored();
                abi(api.matrix_free_v2(handle),"free");
                handle=nullptr;
                std::cout << "true" << std::endl;
                return;
            }
            I reps=0;
            check(!gate && command=="time" && (std::cin>>reps) && reps>=1 && reps<=64,"timing request");
            std::cout << '[';
            for(I it=0;it<reps;++it) {
                if(it) std::cout << ',';
                sample(true);
            }
            std::cout << ']' << std::endl;
        }
        throw std::runtime_error("missing end command");
    }
};
}  // namespace

int main(int argc,char** argv) {
    std::string command;
    Case c{};
    try {
        check(argc==2 && argv[1][0]=='/',"absolute payload path required");
        void *handle=dlopen(argv[1],RTLD_LOCAL | RTLD_NOW);
        if(!handle) throw std::runtime_error(dlerror());
        const Api api{handle,argv[1]};
        const I backend=api.setup();
        while(std::cin>>command) {
            if(command=="quit") return 0;
            check(command=="gate" || command=="warm","session command");
            const bool gate=command=="gate";
            c.read(backend);
            if(c.profile==fp32) Study<float,float>(api,c,backend).run(gate);
            if(c.profile==mixed) Study<float,double>(api,c,backend).run(gate);
            if(c.profile==fp64) Study<double,double>(api,c,backend).run(gate);
        }
        throw std::runtime_error("missing quit command");
    } catch (const std::exception& e) {
        std::cerr << "case profile=" << c.profile << " shape=" << c.n << 'x' << c.width
            << " draws=" << c.draws << " graph=" << c.graph << " work=" << c.work
            << " op=" << c.op << " seed=" << c.seed << " failed: " << e.what() << '\n';
        return 1;
    }
}
