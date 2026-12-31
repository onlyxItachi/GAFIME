#pragma once
// Host controls for the finite, unscaled, T=256 unary experiment.
#include "gpu_abi_impl.hpp"
#include "covariance_policy.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace p98 {
namespace abi = gafime_gpu_abi;
using U = std::uint32_t;
constexpr U threads = 256, offset = 2;
using Scores = std::vector<double>;
using Words = std::vector<U>;

void need(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
auto bits(double v) { return std::bit_cast<unsigned long long>(v); }
void equal(double got, double expected, const char* what) {
    if (bits(got)!=bits(expected) || !std::isfinite(got)) {
        std::fprintf(stderr,"%s got %016llx expected %016llx\n",what,bits(got),bits(expected));
        throw std::runtime_error(what);
    }
}

enum Kind { Hot, Hidden, Tie, Miss, Flat, General };
struct Case {
    const char* name;
    U n, w, draws;
    Kind kind;
    U hits=0;
    double observed=0;
};
// The hot rows pin original-target decisions in v1.1-pearson-ties/main-cuda.json.
constexpr Case controls[]{
    {"hot15",15,3,15,Hot,3,0x1.83091e6a7f7e8p-2},
    {"hot255",255,3,15,Hot,4,0x1.6b7612ec892f6p-4},
    {"hot257",257,3,15,Hot,2,0x1.6c297e58b967ep-4},
    {"hot513",513,3,15,Hot,6,0x1.ffffffffffffap-5},
    {"hot517",517,3,25,Hot,0,0x1.fec09d5a5bfc6p-5},
    {"hot1023",1023,3,15,Hot,6,0x1.6a648ae0a5e91p-5},
    {"hot1025",1025,3,15,Hot,3,0x1.6a91b29fe3cc9p-5},
    {"hidden",9,2,2,Hidden}, {"tie",4,1,7,Tie}, {"miss",4,1,7,Miss},
    {"constant",257,3,3,Flat}, {"single",257,1,1,General}, {"tail",521,7,5,General}
};
constexpr Case banks[]{
    {"narrow",65539,1,1,General}, {"many",65539,32,15,General},
    {"aligned",4099,64,16,General}
};

template<class S> void shuffle(S* dst, const S* y, U n, U draw) {
    abi::shuffle_permutation_target(dst,y,n,abi::precision_permutation_seed(201,draw));
}
void check_schedule() {
    const std::array<double,7> y{0,1,2,3,4,5,6};
    std::array<double,7> out{};
    shuffle(out.data(),y.data(),7,0);
    need(out==std::array<double,7>{3,1,2,5,6,4,0},"first permutation");
    shuffle(out.data(),y.data(),7,1);
    need(out==std::array<double,7>{6,5,2,4,0,1,3},"second permutation");
}

template<class S> struct Inputs {
    std::vector<S> x,y,z;
    Words ids;
    explicit Inputs(Case a) {
        const U n=a.n,w=a.w;
        need(n>=4 && n<=65539 && w && w<=64 && a.draws && a.draws<=25 &&
             uint64_t(n)*w*a.draws <= (1ull<<25),"fixture budget");
        x.resize(w*n); y.resize(n); z.resize(n*a.draws); ids.resize(offset+w,w-1);
        std::iota(ids.begin()+offset,ids.end(),0u);
        std::mt19937 gen(201);
        const auto draw=[&] { return (int(gen()%257)-128)/127.; };
        if (a.kind==Hot) {
            for (U i=0;i<n;++i) {
                x[i]=5; x[n+i]=S(i==0); x[2*n+i]=-x[n+i]; y[i]=S(i<n/3);
            }
        } else if (a.kind==Hidden) {
            x[0]=x[n+7]=y[0]=1;
        } else if (a.kind==Tie || a.kind==Miss) {
            const S d=a.kind==Tie ? S(0x1p-28) : S(0x1p-22);
            x={d,S(1),-d,S(-1)}; y=x;
        } else {
            for (S& value:x) value=S(draw());
            for (U i=0;i<n;++i) {
                if (w>=4) {
                    x[i]=5; x[2*n+i]=-x[n+i];
                    y[i]=S(draw() - 0.1*double(x[n+i]) + 0.011*double(x[3*n+i]));
                } else y[i]=a.kind==Flat ? S(0.1) : S(draw());
            }
            if (w>=4) std::rotate(ids.begin()+offset,ids.begin()+offset+3,ids.end());
        }
        const auto target=abi::finite_magnitude(y.data(),n);
        need(target.all_finite,"nonfinite target");
        for (U c=0;c<w;++c) {
            const auto col=abi::finite_magnitude(x.data()+c*n,n);
            need(col.all_finite && !abi::covariance_requires_scaled_path(n,col.exponent(),target.exponent()),
                 "requires complete finite unscaled unary data");
        }
        for (U d=0;d<a.draws;++d) shuffle(z.data()+n*d,y.data(),n,d);
    }
};

// An independent reproduction of the *rounded* native statistic. Raw order
// within each lane, explicit FMA and the fixed binary tree all matter.
template<class F> double fold(U n,F update) {
    std::array<double,threads> v{};
    for (U i=0;i<n;++i) v[i%threads]=update(i,v[i%threads]);
    for (U step=threads/2;step;step/=2) for (U t=0;t<step;++t) v[t]+=v[t+step];
    return v.front();
}
struct Moment { double mean, ss; };
template<class S> Moment moment(const S* a, U n) {
    const double mean=fold(n,[&](U i,double v){ return v+double(a[i]); })/n;
    const bool same=std::all_of(a,a+n,[&](S value){ return value==a[0]; });
    return {mean,same ? 0. : fold(n,[&](U i,double v){
        const double delta=double(a[i])-mean;
        return std::fma(delta,delta,v);
    })};
}
template<class S> double pearson(const S* x,const S* y,U n,Moment a,Moment b) {
    if (!a.ss || !b.ss) return 0.;
    const auto cov=fold(n,[&](U i,double v){
        return std::fma(double(x[i])-a.mean,double(y[i])-b.mean,v);
    });
    const double result=cov/std::sqrt(a.ss*b.ss);
    need(std::isfinite(result),"nonfinite reference quotient");
    return std::clamp(result,-1.,1.);
}

void witnesses(Case a,const Scores& obs,const Scores& nulls,const Words& hits) {
    const U pitch=a.w+2;
    const auto score=[&](U d,U c){ return nulls[d*pitch+1+c]; };
    if (a.kind==Hot) {
        equal(obs[1],a.observed,"archived observation");
        need(hits==Words{a.draws,a.hits,a.hits},"archived hit counts");
        if (a.n==15) equal(score(6,1),std::nextafter(obs[1],0.),"cached target norm");
    } else if (a.kind==Hidden) {
        need(hits==Words{1} && std::abs(score(0,0))<std::abs(obs[0]) &&
             std::abs(score(0,1))>=std::abs(obs[0]),"hidden winner");
        equal(score(1,0),-0x1.fffffffffffffp-4,"lower neighbor");
        equal(score(1,1),-0x1p-3,"inclusive equality");
    } else if (a.kind==Tie || a.kind==Miss) {
        equal(obs[0],1.,"self correlation");
        need((score(6,0)==1.)==(a.kind==Tie) && 1.-score(6,0)<2e-12,"rounded tie vs strict miss");
    } else if (a.kind==Flat) {
        need(hits==Words(a.w,a.draws),"constant-target hits");
    }
}
} // namespace p98
