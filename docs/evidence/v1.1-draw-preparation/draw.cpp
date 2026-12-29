// Private CPU-only maxT shuffle preparation follow-up. No GPU API or product route.
#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <time.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace lab {
using U = uint64_t;
using Word = uint32_t;
using Byte = uint8_t;
template<class T> using Vec = std::vector<T>;
static_assert(sizeof(unsigned)==sizeof(Word) && sizeof(float)==4);
static_assert(std::endian::native == std::endian::little);

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Unmodified splitmix64_next, bounded_random and mix_permutation_seed.
#include "rng.inc"

constexpr U increment = 0x9e3779b97f4a7c15ull;
struct Geometry {
    unsigned rows, width, draws, ones;
    unsigned minority() const { return std::min(ones,rows-ones); }
    unsigned side() const { return ones > rows/2 ? 0 : 1; }
    unsigned words() const { return (rows+31)/32; }
    auto population() const { return size_t(rows)*draws; }
    auto addresses() const { return size_t(minority())*draws; }
    auto masks() const { return size_t(words())*draws; }
    void validate() const {
        require(rows>=2 && rows<=262147 && width>=1 && width<=48 &&
                draws>=1 && draws<=15 && ones>=1 && ones<rows, "shape");
    }
};

struct Shape { const char* name; Geometry g; U seed=201; };
// Width is context only. Host target preparation never reads X.
constexpr Shape workload[] = {
    {"short",    {81923,8,3,40961}},   {"narrow",  {131077,8,15,65538}},
    {"wide",     {131077,48,3,65538}}, {"balanced",{81923,48,15,40961}},
    {"sparse",   {81923,48,15,320}},   {"skew",    {81923,48,15,76803}},
    {"word8",    {65536,8,8,32768},UINT64_MAX},
    {"one8",     {65537,8,8,1},UINT64_MAX},
};
constexpr Shape control[] = {
    {"tie",{8192,3,3,4096}}, {"edge",{8193,8,3,4097},0x100000000c9ull},
    {"one",{73729,4,3,1}}, {"inverse",{73729,4,3,73728}}
};

enum class Arm {Native, Labels, Mask, Gather};
constexpr bool compact(Arm a) { return a!=Arm::Native; }
constexpr bool gather(Arm a) { return a==Arm::Gather; }

struct Source {
    Vec<float> target_host_f32;
    struct { struct { U seed; } permutations; } base;
    const Source& matrix() const { return *this; }
    explicit Source(Shape s) : base{{s.seed}} {
        const auto g=s.g;
        g.validate();
        unsigned acc=0;
        for (unsigned i=0;i<g.rows;++i) {
            acc+=g.ones;
            target_host_f32.push_back(acc>=g.rows?1.f:((i>>1)&1u?-0.f:0.f));
            if (acc>=g.rows) acc-=g.rows;
        }
        require(std::count(target_host_f32.begin(),target_host_f32.end(),1.f)==g.ones,
                "input minority");
    }
};

template<class T> struct Storage {
    Vec<T> storage;
    T* const data;
    explicit Storage(size_t n):storage(n),data(storage.data()) {}
    Storage(const Storage&)=delete;
    Storage& operator=(const Storage&)=delete;
};

struct Frame {
    const Source& r;
    Geometry g;
    Vec<Byte> initial,scratch;
    Storage<float> host;
    Storage<Byte> bits;
    Storage<Word> masks,ids;
    Vec<U> table,cold;
    Frame(const Source& source, Geometry size)
        : r(source),g(size),initial(g.rows),scratch(size_t(8)*g.rows),
          host(g.population()),bits(g.population()),masks(g.masks()),
          ids(g.addresses()+g.draws+1),table(g.rows+1),cold(g.rows+1) {}
    // Exact old make_bank body. The pinned GPU test buffers become normal heap
    // allocations here. No pinning or transfer time can be inferred.
#include "host.inc"
    void convert() {
        const auto& x=r.target_host_f32;
        for (unsigned i=0;i<g.rows;++i) initial[i]=(x[i]==1.f);
    }
};

U now(clockid_t clock) {
    timespec t{};
    require(clock_gettime(clock,&t)==0,"clock");
    return U(t.tv_sec)*1000000000ull+U(t.tv_nsec);
}

template<class T>
U fnv(const Vec<T>& values) {
    U h=14695981039346656037ull;
    const auto* bytes=reinterpret_cast<const unsigned char*>(values.data());
    for (size_t i=0;i<values.size()*sizeof(T);++i) h=(h^bytes[i])*1099511628211ull;
    return h;
}

// Explicit original u64 index swaps and a second independent terminal
// mask and address reconstruction on the completed float bank.
struct Reference {
    Vec<Word> index,masks,ids;
    Vec<Byte> bits;
    Vec<float> host;
    Vec<U> final_state;
    U skipped=0;
    Reference(const Source& source,Geometry g)
        : index(g.population()),masks(g.masks()),bits(g.population()),
          host(g.population()),final_state(g.draws) {
        Vec<U> order(g.rows);
        for (unsigned d=0;d<g.draws;++d) {
            U state=mix_permutation_seed(source.base.permutations.seed,d,false);
            const U initial=state;
            const size_t off=size_t(d)*g.rows;
            std::iota(order.begin(),order.end(),U{0});
            for (unsigned n=g.rows;n>1;--n) {
                const auto j=bounded_random(&state,n);
                require(j<n,"original bound");
                index[off+n-1]=static_cast<Word>(j);
                std::swap(order[n-1],order[j]);
            }
            U saved=state;
            require(bounded_random(&state,1)==0 && state==saved &&
                    state==initial+increment*(g.rows-1),"terminal n=1 drew RNG");
            final_state[d]=state;
            for (unsigned end=g.rows;end;--end) {
                const unsigned i=end-1;
                const float y=source.target_host_f32[order[i]];
                host[off+i]=y;
                bits[off+i]=(y==1.f);
                if (y==1.f) masks[size_t(d)*g.words()+i/32]|=1u<<(i%32);
                if (y==float(g.side())) ids.push_back(i);
            }
            require(ids.size()==size_t(d+1)*g.minority(),"reference mass");
            if (ids.back()>1) skipped+=ids.back()-1;
        }
    }
};

// For B = 2^64, m=floor((B-1)/n), 1<=B-nm<=n. Hence
// floor(x*m/B) is floor(x/n) or one less. q*n<=x; r<2*n.
// Keep r in u64 until after correction, even when the result fits u32.
inline U high(U a,U b) { return U((static_cast<__uint128_t>(a)*b)>>64); }
inline U reduce(U x,U n,U m) {
    const U r=x-high(x,m)*n;
    return r>=n?r-n:r;
}

struct Proof {
    U checked=0,corrected=0,wide=0;
    void test(U x,U n) {
        const U m=UINT64_MAX/n;
        const U q=high(x,m);
        const U r=x-q*n;
        require(q<=x/n && x/n-q<=1 && r<2*n && reduce(x,n,m)==x%n,
                "reciprocal quotient or remainder");
        ++checked;
        corrected+=(r>=n);
        wide+=(r>UINT32_MAX);
    }
    void denominator(U n,U& state) {
        require(n>=2 && n<=uint64_t{1}<<32,"proof bounds");
        const U last=(UINT64_MAX/n)*n;
        for (U x:std::array<U,13>{0,1,n-1,n,n+1,2*n-1,2*n,last-1,last,
                UINT64_MAX-1,UINT64_MAX,splitmix64_next(&state),splitmix64_next(&state)}) test(x,n);
        if (last<UINT64_MAX) test(last+1,n);
    }
    void run() {
        U state=UINT64_MAX;
        for (U n=2;n<=262147;++n) denominator(n,state);
        for (unsigned e=19;e<=32;++e) {
            const U power=U{1}<<e;
            denominator(power-1,state);
            denominator(power,state);
            if (e<32) denominator(power+1,state);
        }
        for (unsigned i=0;i<65536;++i)
            denominator(2+(splitmix64_next(&state)%UINT32_MAX),state);
        require(corrected && wide,"missing reciprocal boundaries");
    }
};

inline void fill_table(Vec<U>& table,unsigned n) {
    for (unsigned i=n;i>1;--i) table[i]=UINT64_MAX/i;
}

enum class Arithmetic { Modulo, Inverse, Table };

template<unsigned L,class F> [[gnu::always_inline]] inline void lanes(F&& f) {
    static_assert(L==1 || L==2 || L==4 || L==8);
    [&]<size_t... I>(std::index_sequence<I...>){ (f(std::integral_constant<unsigned,I>{}),...); }
        (std::make_index_sequence<L>{});
}

template<bool Audit>
inline void check_j(const Reference* ref, Geometry g, unsigned d, unsigned n, U j) {
    if constexpr (Audit) require(j<n && ref->index[size_t(d)*g.rows+n-1]==j,
                                 "shuffle index mismatch");
}

template<bool Audit>
inline void check_state(const Reference* ref, unsigned d, U state) {
    if constexpr (Audit) require(ref->final_state[d]==state,"RNG state mismatch");
}

template<bool Audit>
void swapped(Frame& a,const Reference* ref) {
    const auto g=a.g;
    a.convert();
    for (unsigned d=0;d<g.draws;++d) {
        std::copy(a.initial.begin(),a.initial.end(),a.scratch.begin());
        U state=mix_permutation_seed(a.r.base.permutations.seed,d,false);
        for (unsigned n=g.rows;n>1;--n) {
            const auto j=bounded_random(&state,n);
            check_j<Audit>(ref,g,d,n,j);
            std::swap(a.scratch[n-1],a.scratch[j]);
        }
        check_state<Audit>(ref,d,state);
        for (unsigned w=0;w<g.words();++w) {
            Word word=0;
            for (unsigned i=w*32;i<std::min(g.rows,w*32+32);++i)
                word|=unsigned(a.scratch[i])<<(i%32);
            a.masks.data[d*g.words()+w]=word;
        }
    }
}

template<bool Audit,bool Early>
void compact_ids(Frame& a,const Reference* ref) {
    const auto g=a.g;
    a.convert();
    for (unsigned d=0;d<g.draws;++d) {
        U state=mix_permutation_seed(a.r.base.permutations.seed,d,false);
        std::copy(a.initial.begin(),a.initial.end(),a.scratch.begin());
        Word* output=a.ids.data+size_t(d)*g.minority();
        unsigned emitted=0;
        for (unsigned n=g.rows;n;--n) {
            const auto j=bounded_random(&state,n);
            check_j<Audit>(ref,g,d,n,j);
            // Writes the next draw's FIRST slot only before that draw begins.
            // The last draw owns one extra nonsemantic word.
            output[emitted]=n-1;
            emitted+=a.scratch[j]==g.side();
            a.scratch[j]=a.scratch[n-1];
            if constexpr (Early) {
                if (emitted==g.minority()) {
                    // Remaining positions contain only majorities. Jump the
                    // unneeded stream suffix to its exact original final state.
                    U advanced=state+increment*(n>2?n-2:0);
                    if constexpr (Audit) {
                        for (unsigned k=n-1;k>1;--k) {
                            const auto p=bounded_random(&state,k);
                            check_j<true>(ref,g,d,k,p);
                        }
                        require(state==advanced,"advance mismatch");
                    }
                    state=advanced;
                    asm volatile("" : : "r"(state));
                    break;
                }
            }
        }
        require(emitted==g.minority(),"emission capacity");
        check_state<Audit>(ref,d,state);
    }
}

// L independent streams, one terminal-position step per lane and common n.
// A remaining 7 draws run 4+2+1, and 3 draws run 2+1. No dummy shuffles.
template<unsigned L, Arithmetic Mode, bool Audit, bool Addresses>
void group(Frame& a,unsigned first,const U* table,const Reference* ref) {
    const auto g=a.g;
    std::array<U,L> state{};
    std::array<unsigned,L> emitted{};
    std::array<Byte*,L> prefix{};
    std::array<Word*,L> output{};
    lanes<L>([&](auto l) {
        const unsigned d=first+l;
        state[l]=mix_permutation_seed(a.r.base.permutations.seed,d,false);
        prefix[l]=a.scratch.data()+size_t(l)*g.rows;
        std::copy(a.initial.begin(),a.initial.end(),prefix[l]);
        output[l]=a.masks.data+size_t(d)*g.words();
    });
    for (unsigned n=g.rows;n>0;) {
        const unsigned word=(n-1)/32;
        std::array<Word,L> packed{};
        do {
            const unsigned pos=n-1;
            U multiplier=0;
            if constexpr (Mode==Arithmetic::Inverse) multiplier=n>1?UINT64_MAX/n:0;
            if constexpr (Mode==Arithmetic::Table) multiplier=table[n];
            lanes<L>([&](auto l) {
                const unsigned d=first+l;
                U j=0;
                if (n>1) {
                    const U x=splitmix64_next(&state[l]);
                    if constexpr (Mode==Arithmetic::Modulo) j=x%n;
                    else j=reduce(x,n,multiplier);
                }
                check_j<Audit>(ref,g,d,n,j);
                auto* scratch=prefix[l];
                const unsigned val=scratch[j];
                if constexpr (Addresses) {
                    // Disjoint spill word per lane, compact after the full group.
                    a.ids.data[size_t(d)*(g.minority()+1)+emitted[l]]=pos;
                    emitted[l]+=val==g.side();
                } else packed[l]|=val<<(pos%32);
                scratch[j]=scratch[pos];
            });
            --n;
        } while(n%32);
        if constexpr (!Addresses) lanes<L>([&](auto l){output[l][word]=packed[l];});
    }
    lanes<L>([&](auto l) {
        if constexpr (Addresses) require(emitted[l]==g.minority(),"group minority mass");
        check_state<Audit>(ref,first+l,state[l]);
    });
}

template<unsigned L, Arithmetic Mode, bool Audit, bool Addresses=false>
inline void groups(Frame& a,unsigned& d,const U* table,const Reference* ref) {
    while (a.g.draws-d>=L) {
        group<L,Mode,Audit,Addresses>(a,d,table,ref);
        d+=L;
    }
    if constexpr (L>1) groups<L/2,Mode,Audit,Addresses>(a,d,table,ref);
}

template<unsigned L, Arithmetic Mode, bool Audit, bool Cold=false, bool Addresses=false>
void blocked(Frame& a,const Reference* ref) {
    a.convert();
    if constexpr (Cold) fill_table(a.cold,a.g.rows);
    unsigned d=0;
    groups<L,Mode,Audit,Addresses>(a,d,Cold?a.cold.data():a.table.data(),ref);
    if constexpr (Addresses) {
        for (unsigned i=1;i<a.g.draws;++i) {
            auto* dst=a.ids.data+size_t(i)*a.g.minority();
            std::memmove(dst,dst+i,a.g.minority()*sizeof(Word));
        }
    }
}

enum class Method { Native,ByteSwap,Mask,Gather,Post,Mod1,Mod2,Mod4,Mod8,
    Inv1,Inv2,Inv4,Inv8,Spill,Early,Rows4,Cold4,Warm4,Cold8,Warm8 };
constexpr std::array names{
    "native","byte","mask","gather","post","mod1","mod2","mod4","mod8",
    "inv1","inv2","inv4","inv8","spill","early","rows4","cold4","warm4","cold8","warm8"};
constexpr unsigned count=names.size();
static_assert(count==20);

template<bool Audit>
[[gnu::noinline]] void run(Method method,Frame& a,const Reference* ref) {
    switch(method) {
        case Method::Native: return a.make_bank(Arm::Native);
        case Method::ByteSwap: return a.make_bank(Arm::Labels);
        case Method::Mask: return a.make_bank(Arm::Mask);
        case Method::Gather: return a.make_bank(Arm::Gather);
        case Method::Post: return swapped<Audit>(a,ref);
        case Method::Mod1: return blocked<1,Arithmetic::Modulo,Audit>(a,ref);
        case Method::Mod2: return blocked<2,Arithmetic::Modulo,Audit>(a,ref);
        case Method::Mod4: return blocked<4,Arithmetic::Modulo,Audit>(a,ref);
        case Method::Mod8: return blocked<8,Arithmetic::Modulo,Audit>(a,ref);
        case Method::Inv1: return blocked<1,Arithmetic::Inverse,Audit>(a,ref);
        case Method::Inv2: return blocked<2,Arithmetic::Inverse,Audit>(a,ref);
        case Method::Inv4: return blocked<4,Arithmetic::Inverse,Audit>(a,ref);
        case Method::Inv8: return blocked<8,Arithmetic::Inverse,Audit>(a,ref);
        case Method::Spill: return compact_ids<Audit,false>(a,ref);
        case Method::Early: return compact_ids<Audit,true>(a,ref);
        case Method::Rows4: return blocked<4,Arithmetic::Inverse,Audit,false,true>(a,ref);
        case Method::Cold4: return blocked<4,Arithmetic::Table,Audit,true>(a,ref);
        case Method::Warm4: return blocked<4,Arithmetic::Table,Audit>(a,ref);
        case Method::Cold8: return blocked<8,Arithmetic::Table,Audit,true>(a,ref);
        case Method::Warm8: return blocked<8,Arithmetic::Table,Audit>(a,ref);
    }
    throw std::runtime_error("bad method");
}

#include "bench.inc"
} // namespace lab

int main(int argc,char** argv) try {
    const bool gate=argc==2 && std::string_view(argv[1])=="check";
    const bool bench=argc==3 && std::string_view(argv[1])=="bench";
    lab::require(gate || bench,"usage: draw check | draw bench <0..3>");
    int launch=-1;
    if (bench) {
        lab::require(argv[2][0]>='0' && argv[2][0]<='3' && !argv[2][1],"bad launch");
        launch=argv[2][0]-'0';
    }
    lab::campaign(launch);
    return std::fflush(stdout)==0?0:1;
} catch (const std::exception& error) {
    std::fprintf(stderr,"failed: %s\n",error.what());
    return 1;
}
