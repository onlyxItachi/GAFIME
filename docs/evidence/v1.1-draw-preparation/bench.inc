// Included within namespace lab. All correctness gates precede any timed work.
inline void barrier() { asm volatile("" : : : "memory"); }

std::array<U,3> prepare(Frame& a) {
    std::array<U,3> result{};
    for (auto& t:result) {
        barrier();
        const U begin=now(CLOCK_MONOTONIC_RAW);
        fill_table(a.table,a.g.rows);
        barrier();
        t=now(CLOCK_MONOTONIC_RAW)-begin;
    }
    for (unsigned n=2;n<=a.g.rows;++n) require(a.table[n]==UINT64_MAX/n,"table");
    return result;
}

constexpr Word sentinel=0xcafef00du;

void poison(Frame& a) {
    std::fill(a.initial.begin(),a.initial.end(),Byte{0xe7});
    std::fill(a.scratch.begin(),a.scratch.end(),Byte{0xe7});
    std::fill(a.bits.storage.begin(),a.bits.storage.end(),Byte{0xe7});
    std::fill(a.host.storage.begin(),a.host.storage.end(),-99.f);
    std::fill(a.masks.storage.begin(),a.masks.storage.end(),sentinel);
    std::fill(a.ids.storage.begin(),a.ids.storage.end(),sentinel);
    std::fill(a.cold.begin(),a.cold.end(),0);
}

template<class T>
void exact(const Vec<T>& expected,const T* output,const char* why) {
    require(!expected.empty() &&
        std::memcmp(expected.data(),output,expected.size()*sizeof(T))==0,why);
}

void validate(Method method,const Frame& a,const Reference& ref,bool full) {
    const auto g=a.g;
    require(a.ids.storage.back()==sentinel,"address canary");
    switch (method) {
        case Method::Native: exact(ref.host,a.host.data,"native signed float bits"); break;
        case Method::ByteSwap: exact(ref.bits,a.bits.data,"byte swaps"); break;
        case Method::Gather:
        case Method::Spill:
        case Method::Early:
        case Method::Rows4:
            exact(ref.ids,a.ids.data,"descending minority addresses");
            if (full) {
                const unsigned extra=method==Method::Rows4?g.draws:method==Method::Spill?1:0;
                require(a.ids.data[g.addresses()+extra]==sentinel,"spill extent");
            }
            break;
        default:
            exact(ref.masks,a.masks.data,"target words including tail");
            if (full && (method==Method::Cold4 || method==Method::Cold8))
                require(a.table==a.cold,"table rebuilt");
            break;
    }
}

template<size_t N>
std::array<unsigned,N> order(U& seed) {
    std::array<unsigned,N> result{};
    std::iota(result.begin(),result.end(),0u);
    for (unsigned n=N;n>1;--n) std::swap(result[n-1],result[bounded_random(&seed,n)]);
    return result;
}

constexpr U schedule_seed=0x239bd143563f1c23ull;
template<class Range>
void numbers(const Range& data) {
    std::printf("[");
    bool first=true;
    for (auto n:data) {
        std::printf("%s%" PRIu64,first?"":",",static_cast<U>(n));
        first=false;
    }
    std::printf("]");
}

struct Timing { U wall, cpu; };

Timing time_one(Method method,Frame& a) {
    barrier();
    const auto cpu_start=now(CLOCK_THREAD_CPUTIME_ID);
    const auto start=now(CLOCK_MONOTONIC_RAW);
    barrier();
    run<false>(method,a,nullptr);
    barrier();
    const U wall=now(CLOCK_MONOTONIC_RAW)-start;
    const U cpu=now(CLOCK_THREAD_CPUTIME_ID)-cpu_start;
    require(wall && cpu,"timer underflow");
    return {wall,cpu};
}

void study(Shape shape,int launch,unsigned ordinal) {
    const auto g=shape.g;
    std::fprintf(stderr,"shape=%s n=%u draws=%u ones=%u\n",shape.name,g.rows,g.draws,g.ones);
    Source source(shape);
    Reference ref(source,g);
    Frame a(source,g);
    const auto prepack=prepare(a);
    U seed=schedule_seed^(U(launch+1)<<32)^ordinal;
    const auto arms=order<count>(seed);
    const auto rounds=order<count>(seed);
    for (auto id:arms) {
        const auto method=Method(id);
        poison(a);
        run<true>(method,a,&ref);
        validate(method,a,ref,true);
        // Also exercise the actual release-mode specialization with index
        // instrumentation removed. This is the untimed warmup for each arm.
        poison(a);
        run<false>(method,a,nullptr);
        validate(method,a,ref,true);
    }

    std::array<Timing,count*count> samples{};
    struct rusage before{},after{};
    require(getrusage(RUSAGE_THREAD,&before)==0,"usage start");
    if (launch>=0) {
        for (unsigned r=0;r<count;++r) {
            for (unsigned col=0;col<count;++col) {
                const unsigned k=launch%2?count-1-col:col;
                const unsigned off=k&1u?(k+1)/2:count-k/2;
                const Method method=Method(arms[(rounds[r]+off)%count]);
                samples[count*r+col]=time_one(method,a);
                validate(method,a,ref,false);
            }
        }
    }
    require(getrusage(RUSAGE_THREAD,&after)==0,"usage end");
    std::printf("{\"name\":\"%s\",\"n\":%u,\"w\":%u,\"d\":%u,\"ones\":%u,"
        "\"seed\":%" PRIu64 ",\"skipped\":%" PRIu64 ",\"fnv\":["
        "\"%016" PRIx64 "\",\"%016" PRIx64 "\",\"%016" PRIx64 "\","
        "\"%016" PRIx64 "\",\"%016" PRIx64 "\",\"%016" PRIx64 "\"],"
        "\"usage\":[%ld,%ld,%ld,%ld],\"prepare\":",
        shape.name,g.rows,g.width,g.draws,g.ones,shape.seed,ref.skipped,
        fnv(source.target_host_f32),fnv(ref.host),fnv(ref.masks),fnv(ref.ids),
        fnv(ref.index),fnv(ref.final_state),after.ru_nvcsw-before.ru_nvcsw,
        after.ru_nivcsw-before.ru_nivcsw,after.ru_minflt-before.ru_minflt,
        after.ru_majflt-before.ru_majflt);
    numbers(prepack);
    std::printf(",\"arms\":");
    numbers(arms);
    std::printf(",\"rounds\":");
    numbers(rounds);
    std::printf(",\"ns\":[");
    if (launch>=0) {
        for (unsigned i=0;i<samples.size();++i)
            std::printf("%s[%" PRIu64 ",%" PRIu64 "]",i?",":"",samples[i].wall,samples[i].cpu);
    }
    std::printf("]}\n");
    require(std::fflush(stdout)==0,"output");
}

void campaign(int launch) {
    Proof proof;
    if (launch<0) proof.run();
    std::printf("{\"launch\":%d,\"proof\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],"
        "\"methods\":[",launch,proof.checked,proof.corrected,proof.wide);
    for (unsigned i=0;i<count;++i) std::printf("%s\"%s\"",i?",":"",names[i]);
    std::printf("]}\n");
    unsigned id=0;
    if (launch<0) {
        for (auto shape:control) study(shape,launch,id++);
        constexpr unsigned widths[]={
            2,3,7,8,15,16,17,31,32,33,63,64,65,95,96,97,127,128,129,255,256,257,
            1023,1024,1025,8191,8192,8193,65535,65536,65537,131071,131072,131073,262147
        };
        constexpr U seeds[]={0,UINT64_MAX,1,0x8000000000000000ull,UINT64_MAX-1,201};
        unsigned i=0;
        for (unsigned n:widths) {
            const unsigned ones=i%3==0?1u:i%3==1?n-1:n/2;
            const unsigned draws=1+(7*i)%15;
            study({"bound",{n,3,draws,ones},seeds[i%std::size(seeds)]},launch,id++);
            ++i;
        }
        for (auto shape:workload) study(shape,launch,id++);
    } else {
        U s=schedule_seed^U(launch+1);
        const auto shapes=order<std::size(workload)>(s);
        for (unsigned i:shapes) study(workload[i],launch,id++);
    }
    std::printf("{\"complete\":true,\"cases\":%u}\n",id);
}
