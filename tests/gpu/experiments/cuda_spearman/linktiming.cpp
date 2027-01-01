// Experimental Linux consumer. Build with the matching S105 harness and S104 input.hpp.
#define main s105_original_consumer_main
#include "typed.cpp"
#undef main
#include <time.h>

namespace {
constexpr I warm=2, epochs=8, hot=3;
struct Shape {
    I rows;
    const char* panel;
    V<I> descriptors;
    bool graph;
    const char* mode() const { return graph ? "graph" : "eager"; }
};

V<Shape> select_cases(int argc,char** argv) {
    constexpr auto usage="usage: linktiming /absolute/lib.so forward|reverse|trace "
                         "[1025|1537|2048 dup2|uniq2|uniq15|s104 [eager|graph]]";
    require((argc==3 || argc==5 || argc==6) && argv[1][0]=='/' &&
            std::string_view(argv[1]).find_first_of(",\"\r\n")==std::string_view::npos,usage);
    const std::string_view order=argv[2];
    require(order=="forward" || order=="reverse" || order=="trace",usage);
    const bool compact=order=="trace" && argc==3;
    V<Shape> selected;
    for (I n:{1025u,1537u,2048u}) {
        if ((argc>=5 && std::to_string(n)!=argv[3]) || (compact && n!=1537)) continue;
        auto add=[&](const char* panel,V<I> columns) {
            if ((argc>=5 && std::string_view(panel)!=argv[4]) ||
                (compact && std::string_view(panel)!="s104")) return;
            for (bool graph:{false,true}) {
                Shape s{n,panel,columns,graph};
                if ((argc==6 && std::string_view(s.mode())!=argv[5]) || (compact && !graph)) continue;
                selected.push_back(std::move(s));
            }
        };
        add("dup2",{7,7});
        add("uniq2",{7,13});
        add("uniq15",V<I>(control::order.begin(),control::order.end()-1));
        add("s104",V<I>(control::order.begin(),control::order.end()));
    }
    require(!selected.empty(),usage);
    if (order=="reverse") std::reverse(selected.begin(),selected.end());
    return selected;
}

U raw_ns() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC_RAW,&t)==0,"CLOCK_MONOTONIC_RAW");
    return U(t.tv_sec)*1000000000u+U(t.tv_nsec);
}

// A reproducibility check on actual row-major storage bytes, independent of the DSO.
U fingerprint(const F& data) {
    U h=14695981039346656037ULL;
    for (float x:data) {
        I word=std::bit_cast<I>(x);
        for (I byte=0;byte<4;++byte) {
            h=(h^(word&255u))*1099511628211ULL;
            word>>=8;
        }
    }
    return h;
}

struct Call { const char* phase; I epoch,target,step,flags; U elapsed; };
struct Record {
    U x,y6,y7,before=0,after=0;
    V<U> expected[2];
    V<Call> calls;
};

Record measure(const Api& api,const Shape& s,bool trace) {
    stage=s.panel;
    Trial t(api,s.rows);
    const F targets[]={t.y,t.column({7})};
    const I width=I(s.descriptors.size());
    Record rec{};
    rec.x=fingerprint(t.x);
    rec.y6=fingerprint(targets[0]);
    rec.y7=fingerprint(targets[1]);
    rec.calls.reserve(1+(warm+epochs)*(hot+1));
    for (I y=0;y<2;++y)
        for (I c:s.descriptors)
            rec.expected[y].push_back(bits(spearman(t.column({c}),targets[y])));
    require(rec.expected[0]!=rec.expected[1],"indistinguishable target scores");

    GafimeArityChunk chunk{};
    chunk.family=GAFIME_FAMILY_CONTINUOUS;
    chunk.arity=1;
    chunk.descriptor_count=chunk.combo_count=width;
    GafimeLaunchProtocol base{};
    base.abi_version=GAFIME_ABI_VERSION;
    base.backend_kind=GAFIME_BACKEND_CUDA;
    base.n_samples=s.rows;
    base.n_features=cols;
    base.max_arity=base.family_count=base.chunk_count=1;
    base.chunks=&chunk;
    base.combo_indices={s.descriptors.data(),width};
    base.metric_ids={&S,1};
    base.flags=GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL | (s.graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT]=1;
    const GafimeNumericLaunchProtocol launch{version,sizeof(GafimeNumericLaunchProtocol),api.route,&base,{}};
    Buffer<I> combo(width),rank(width),family(width),flags(width);
    Buffer<U> ids(width);
    Buffer<double> scores(width);
    GafimeNumericResultTable output_template{};
    output_template.abi_version=version;
    output_template.struct_size=sizeof(output_template);
    output_template.max_arity=output_template.metric_count=1;
    output_template.capacity=width;
    output_template.combo_indices=combo.ptr();
    output_template.metric_values=output(scores.ptr(),width);
    output_template.ranks=rank.ptr();
    output_template.families=family.ptr();
    output_template.candidate_ids=ids.ptr();
    output_template.row_flags=flags.ptr();

    t.upload();
    ok(api.execution_memory_peak_v2(t.matrix,&launch,&rec.before),"initial forecast");
    // Require the optional target-rank allocation in this pinned mixed profile.
    const U resident=4*(U(s.rows)*(cols+1)+cols)+32*(cols+1)+8*s.rows;
    require(rec.before==resident+4*(width+1)+8*width,"cold allocation model");
    const auto execute=api.execute_v2;
    const auto matrix=t.matrix;
    auto call=[&](const char* phase,I epoch,I y,I step) {
        // Poison every output anew so stale success cannot hide an omitted write.
        auto poison=[&](auto& buf){ std::fill_n(buf.ptr(),width,buf.marker); };
        poison(combo); poison(rank); poison(family); poison(flags); poison(ids); poison(scores);
        auto out=output_template;
        const U start=trace ? 0 : raw_ns();
        const int status=execute(matrix,&launch,&out);
        const U finish=trace ? 0 : raw_ns();
        ok(status,"report");
        require(trace || finish>start,"clock interval");
        require(out.row_count==width && out.flags==(s.graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u),
                "count or graph flag");
        require(combo.intact() && rank.intact() && family.intact() && flags.intact() &&
                ids.intact() && scores.intact(),"output guard");
        for (I i=0;i<width;++i) {
            require(combo[i]==s.descriptors[i] && rank[i]==i && ids[i]==i &&
                    family[i]==GAFIME_FAMILY_CONTINUOUS && flags[i]==0,"row identity");
            if (bits(scores[i])!=rec.expected[y][i]) {
                std::fprintf(stderr,"%u %s %s epoch %u step %u Y%u slot %u got %016" PRIx64
                             " expected %016" PRIx64 "\n",s.rows,s.mode(),phase,epoch,step,6+y,i,
                             bits(scores[i]),rec.expected[y][i]);
                throw std::runtime_error("Spearman word");
            }
        }
        rec.calls.push_back({phase,epoch,6+y,step,out.flags,finish-start});
    };

    call("initial",0,0,0);
    auto cycle=[&](const char* phase,I count) {
        for (I epoch=1;epoch<=count;++epoch) {
            const I y=epoch%2;
            t.y=targets[y];
            t.upload(true); // invalidates graph, ranks and descriptor residency before step 0
            for (I step=0;step<=hot;++step) call(phase,epoch,y,step);
        }
    };
    static_assert(warm%2==0 && epochs%2==0);
    if (trace) cycle("trace",2);
    else { cycle("warm",warm); cycle("sample",epochs); }
    ok(api.execution_memory_peak_v2(t.matrix,&launch,&rec.after),"final forecast");
    require(rec.after==rec.before,"changed allocation model");
    require(rec.x==fingerprint(t.x) && rec.y6==fingerprint(t.y),"input mutation");
    t.close();
    return rec;
}

void emit(I id,const Shape& s,const Record& r) {
    std::printf("case,%u,%u,%s,%s,%u,%zu,1,%u,%" PRIu64 ",%" PRIu64 ",%016" PRIx64
                ",%016" PRIx64 ",%016" PRIx64 "\n",id,s.rows,s.panel,s.mode(),cols,
                s.descriptors.size(),S,r.before,r.after,r.x,r.y6,r.y7);
    for (I i=0;i<s.descriptors.size();++i)
        std::printf("word,%u,%u,%u,%016" PRIx64 ",%016" PRIx64 "\n",
                    id,i,s.descriptors[i],r.expected[0][i],r.expected[1][i]);
    for (const auto& c:r.calls)
        std::printf("call,%u,%u,%s,%s,%s,%u,%u,%u,%u,%" PRIu64 "\n",id,s.rows,s.panel,
                    s.mode(),c.phase,c.epoch,c.target,c.step,c.flags,c.elapsed);
}
} // namespace

int main(int argc,char** argv) try {
    const auto cases=select_cases(argc,argv);
    const bool trace=std::string_view(argv[2])=="trace";
    require(std::fegetround()==FE_TONEAREST && std::numeric_limits<float>::denorm_min()>0.f,"host arithmetic");
    std::unique_ptr<void,decltype(&gafime_test_library_close)> lib(
        gafime_test_library_open(argv[1]),gafime_test_library_close);
    if (!lib) throw std::runtime_error(gafime_test_library_error());
    const Api api{lib.get(),argv[1]};
    V<Record> records;
    records.reserve(cases.size());
    for (const auto& s:cases) records.push_back(measure(api,s,trace));
    lib.reset();
    stage="write";
    std::printf("linked,1,%s,%s,%zu,%u,%u,%u\n",argv[1],argv[2],cases.size(),
                trace ? 0u : warm,trace ? 2u : epochs,hot);
    for (I i=0;i<cases.size();++i) emit(i,cases[i],records[i]);
    std::puts("PASS");
    require(!std::fflush(stdout) && !std::ferror(stdout),"stdout");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s: %s\n",stage,e.what());
    return 1;
}
