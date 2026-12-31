#pragma once
// Finite, column-major examples. No random engine or host fast math.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace control {
using U = uint32_t;
using Wide = uint64_t;
using Rank = uint16_t;
constexpr U width=16, start=3, fields=5, lane=2, guard=23;
constexpr std::array<U, width> order = {7,3,10,1,0,5,2,6,9,8,4,11,12,13,14,7};
constexpr U sizes[] = {128,129,131,255,256,257,511,512,513,997,1023,1024,1025,
                       1537,2047,2048,2049,3073,4093,4095,4096};
static_assert(sizeof(Rank)==2 && 2*4096 < UINT16_MAX);
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class S>
using Bits = std::conditional_t<sizeof(S)==4, U, Wide>;

// The SplitMix64 integer mapping is deliberately reproducible
// in a verifier that does not execute this source.
Wide mix(Wide x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
template<class S> S value(U n, U col, U i) {
    const U j=n-i-1;
    const Wide r=mix(Wide(n)*65537 + (Wide(col)<<32) + i);
    const S tiny=std::numeric_limits<S>::denorm_min();
    switch (col) {
        case 0: return i%2 ? S(-0.) : S(0.);
        case 1: return S(0.1);
        case 2: return static_cast<S>(i);
        case 3: return static_cast<S>(j);
        case 4: return static_cast<S>(i!=0);
        case 5: return static_cast<S>(j==0);
        case 6: return static_cast<S>(int(r%7)-3);
        case 7: return static_cast<S>(int(r%65537)-32768);
        case 8: {
            const S m=std::numeric_limits<S>::max();
            const S a[]={-m,-tiny,-S(0),S(0),tiny,m,S(1),S(-1)};
            return a[r%8];
        }
        case 9: return static_cast<S>(1.0 + (int(i%3)-1)*0x1p-29);
        case 10: return i<n/2 ? -tiny : tiny;
        case 11: return i%2 ? -std::numeric_limits<S>::max() : S(0);
        case 12: return n==131 ? S(i>=2) : static_cast<S>(int((i/31)%11)-4);
        case 13: return std::bit_cast<S>(static_cast<Bits<S>>(r & (
            sizeof(S)==4 ? 0xff7fffffULL : 0xffefffffffffffffULL)));
        case 14: return std::bit_cast<S>(static_cast<Bits<S>>(std::bit_cast<Bits<S>>(S(1)) + i));
        default: throw std::runtime_error("column");
    }
}

// Stable host order, with the original positions scattered by equality
// groups. All input finiteness checks precede ordering.
template<class S> std::vector<Rank> ranks(const S* v, U n) {
    require(n>=128 && n<=4096,"length");
    for (U i=0;i<n;++i) require(std::isfinite(v[i]),"nonfinite");
    std::vector<U> index(n);
    std::iota(index.begin(),index.end(),0u);
    std::stable_sort(index.begin(),index.end(),[v](U a,U b){return v[a]<v[b];});
    std::vector<Rank> out(n);
    for (U i=0,j=0;i<n;i=j) {
        do ++j; while (j<n && v[index[j]]==v[index[i]]);
        for (U k=i;k<j;++k) out[index[k]]=static_cast<Rank>(i+j-1);
    }
    return out;
}

template<class S> struct Input {
    std::vector<S> x, y;
    std::vector<U> ids;
    std::vector<Rank> xr, yr;
    Input(U n, U target): x(n*(width-1)),y(n),ids(start+width+2,UINT32_MAX) {
        require(target<width-1 && n>=128 && n<=4096,"shape");
        for (U c=0;c<width-1;++c)
            for (U i=0;i<n;++i) x[c*n+i]=value<S>(n,c,i);
        std::copy_n(x.begin()+target*n,n,y.begin());
        yr=ranks(y.data(),n);
        for (U c=0;c<width;++c) {
            ids[start+c]=order[c];
            const auto r=ranks(x.data()+order[c]*n,n);
            xr.insert(xr.end(),r.begin(),r.end());
        }
    }
};
}  // namespace control
