// Optional host-only smoke and receipt replay. Does not include CUDA code.
#include "carry78host.hpp"
#include <iomanip>
#include <iostream>

namespace {
using namespace carry78;
constexpr U poison=0xa5a5a5a5u;

template<class T>
Wide observed(const std::vector<T>& records,U extra) {
    static_assert(sizeof(T)%sizeof(U)==0 && std::is_trivially_copyable_v<T>);
    std::array<U,sizeof(T)/sizeof(U)> words{};
    Wide tag=basis;
    for (U i=0;i<words.size();++i) feed(tag,poison);
    for (const T& entry:records) {
        std::memcpy(words.data(),&entry,sizeof(T));
        for (U word:words) feed(tag,word);
    }
    for (U i=0;i<(extra+1)*words.size();++i) feed(tag,poison);
    return tag;
}

void replay(bool large,U i) {
    const Fixture f=large ? full(i) : small(i);
    const Oracle a=oracle(f);
    if (large) verify_full(i,f,a);
    else verify_small(i,f,a);
    const Trace s=totals(a.mode8), p=totals(a.mode9);
    const Costs z=costs(s,p);
    std::cout<<f.pattern<<','<<f.order<<','<<f.threads<<','<<f.rows<<','<<f.count<<','
             <<a.mode8.size()<<','<<s.rounds<<','<<s.hot_flushes<<','<<s.hot_pairs;
    for (U v:z) std::cout<<','<<v;
    for (Wide tag:{a.table_tag,f.input_tag,observed(a.table,record),
                   observed(a.mode8,f.threads/32),observed(a.mode9,f.threads/32)})
        std::cout<<','<<std::hex<<std::setfill('0')<<std::setw(16)<<tag<<std::dec;
    std::cout<<'\n';
}

void exits() {
    Fixture f=small(0);
    std::fill(f.y.begin(),f.y.end(),-0.f);
    for (U n:{23u,1u,0u}) {
        for (U r=n;r<f.rows;++r) f.y[r]=std::numeric_limits<float>::quiet_NaN();
        const auto a=oracle(f);
        const Trace zero{}, s=totals(a.mode8), p=totals(a.mode9);
        require(a.table[0]==n && !std::memcmp(&s,&zero,sizeof(s)) &&
                !std::memcmp(&p,&zero,sizeof(p)),"carry78 early exit table");
        for (U c=0;c<f.count;++c) require(!a.active[c] && a.scores[c]==0.L &&
                !std::signbit(a.scores[c]),"carry78 early exit score");
    }
}
}

int main(int argc,char** argv) try {
    const std::string mode=argc==1 ? "all" : argv[1];
    require(argc<=2 && (mode=="small" || mode=="full" || mode=="all"),
            "usage carry78case [small|full|all]");
    std::cout<<"pattern,input,threads,rows,candidates,warp_records,rounds,hot_flushes,hot_pairs,"
               "direct_sites,direct_lanes,staged_sites,staged_lanes,periodic_sites,periodic_lanes,"
               "table_tag,input_tag,table_with_guards,mode8_trace_with_guards,mode9_trace_with_guards\n";
    if (mode!="full") {
        exits();
        for (U i=0;i<small_cases;++i) replay(false,i);
    }
    if (mode!="small") for (U i=0;i<full_cases;++i) replay(true,i);
    std::cout.flush();
    require(bool(std::cout),"carry78 receipt write");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
