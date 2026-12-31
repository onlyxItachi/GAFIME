#pragma once
// Reference for the bounded T256 unary inputs only. No backend headers.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace p99 {
using I = uint32_t;
using U = uint64_t;
template<class T> using V = std::vector<T>;
using D = V<double>;
void need(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

struct Case {
    std::string_view name;
    I n,w,d;
    V<U> reports;
};

// Independent shuffle of row identities. Always gather from the original y.
V<U> order(I n, I d) {
    V<U> rows(U(n)*d);
    for (I j=0;j<d;++j) {
        U state=201ull ^ (U(j)*0xd1b54a32d192ed03ull) ^ 0xa5a5a5a59e3779b9ull;
        U* q=rows.data()+U(n)*j;
        std::iota(q,q+n,U{0});
        for (I m=n;m>1;--m) {
            U v=(state+=0x9e3779b97f4a7c15ull);
            v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
            v=(v^(v>>27))*0x94d049bb133111ebull;
            std::swap(q[m-1],q[(v^(v>>31))%m]);
        }
    }
    return rows;
}

template<class F> double fold(I n,F update) {
    std::array<double,256> lane{};
    for (I t=0;t<256;++t)
        for (I i=t;i<n;i+=256) lane[t]=update(i,lane[t]);
    for (I s=128;s;s/=2)
        for (I t=0;t<s;++t) lane[t]+=lane[t+s];
    return lane[0];
}

struct Axis {
    double mean,ss;
    template<class T> Axis(const T* data,I n,I stride=1) {
        auto a=[&](I i){return double(data[i*stride]);};
        mean=fold(n,[&](I i,double v){return v+a(i);})/n;
        bool varying=false;
        ss=fold(n,[&](I i,double v){
            varying|=a(i)!=a(0);
            const double delta=a(i)-mean;
            return std::fma(delta,delta,v);
        });
        if (!varying && std::isfinite(ss)) ss=0.;
    }
};

template<class S> struct Model {
    Case c;
    V<S> x,y;
    V<I> columns;
    V<U> permutation;
    V<Axis> features;
    explicit Model(Case shape) : c(shape),x(U(c.n)*c.w),y(c.n),columns(c.w),permutation(order(c.n,c.d)) {
        std::iota(columns.begin(),columns.end(),0u);
        if (c.name.starts_with("cap")) {
            need(c.w==1 && c.d==1 && c.n<=(1u<<21),"boundary shape");
            for (I i=0;i<c.n;++i) {
                x[i]=S((int(i%17)-8)/8.);
                y[i]=S((int((37*i+5)%23)-11)/8.);
            }
        } else if (c.name=="nonfinite") {
            need(c.n==3 && c.w==1 && c.d==1,"finite pair shape");
            x={0,1,2};
            y={std::numeric_limits<S>::quiet_NaN(),1,0};
        } else if (c.name=="hidden") {
            x[0]=x[7*c.w+1]=y[0]=1;
        } else if (c.name=="tie" || c.name=="miss") {
            const S q=c.name=="tie" ? S(0x1p-28) : S(0x1p-22);
            x={q,S(1),-q,S(-1)};
            y=x;
        } else if (c.name=="overflow") {
            const S hi=std::numeric_limits<S>::max();
            x={hi,-hi,-hi,hi};
        } else if (c.name.starts_with("hot")) {
            for (I i=0;i<c.n;++i) {
                x[3*i]=5;
                x[3*i+1]=S(i==0);
                x[3*i+2]=-x[3*i+1];
                y[i]=S(i<c.n/3);
            }
        } else {
            std::rotate(columns.begin(),columns.begin()+3,columns.end());
            for (I i=0;i<c.n;++i) {
                S* row=x.data()+i*c.w;
                for (I j=0;j<c.w;++j)
                    row[j]=S((int(((j+7)*i*29+17*j+j*i*i)%257)-128)/127.);
                row[0]=5;
                row[2]=-row[1];
                y[i]=S((int((i*43+11)%131)-65)/61. - .08*row[1] + .03*row[4]);
            }
        }
        for (I col:columns) features.emplace_back(x.data()+col,c.n,c.w);
    }

    D score(const V<S>& z,const Axis& target) const {
        D out;
        for (I j=0;j<c.w;++j) {
            auto [mean,ss]=features[j];
            const double cov=fold(c.n,[&](I i,double v){
                return std::fma(double(x[i*c.w+columns[j]])-mean,double(z[i])-target.mean,v);
            });
            if (!std::isfinite(ss) || !std::isfinite(target.ss) || !std::isfinite(cov)) {
                need(c.name=="overflow" && std::isinf(ss) && target.ss==0,"unexpected nonfinite");
                out.push_back(std::numeric_limits<double>::quiet_NaN());
            } else if (!ss || !target.ss) out.push_back(0.);
            else out.push_back(std::clamp(cov/std::sqrt(ss*target.ss),-1.,1.));
        }
        return out;
    }

    // One NaN and two distinct small integers against three distinct
    // small integers. Any bijection leaves two finite pairs. Their means,
    // centered products and denominator are exact, giving signed unit r.
    double pair(const V<S>& z) const {
        I a=c.n,b=c.n;
        for (I i=0;i<c.n;++i) if (std::isfinite(z[i])) {
            if (a==c.n) a=i;
            else { need(b==c.n,"excess finite pairs"); b=i; }
        }
        need(b<c.n && x[a]!=x[b] && z[a]!=z[b],"missing finite pair");
        return (x[a]<x[b])==(z[a]<z[b]) ? 1. : -1.;
    }

    D original_score() const {
        if (c.name=="nonfinite") return {pair(y)};
        return score(y,Axis(y.data(),c.n));
    }

    // Only repeated-index draws recompute moments. Bijections immediately
    // after those draws must return to the original cached target moments.
    D maxima(const V<U>& rows,bool repeated_even=false) const {
        if (c.name=="nonfinite") {
            V<S> z;
            for (U i:rows) z.push_back(y.at(i));
            return {std::abs(pair(z))};
        }
        Axis original(y.data(),c.n);
        V<S> z(c.n);
        D peak(c.d,-INFINITY);
        for (I j=0;j<c.d;++j) {
            for (I i=0;i<c.n;++i) z[i]=y.at(rows.at(j*c.n+i));
            auto values=score(z,repeated_even && !(j%2) ? Axis(z.data(),c.n) : original);
            for (double v:values) if (std::isfinite(v)) peak[j]=std::max(peak[j],std::abs(v));
        }
        return peak;
    }
};
} // namespace p99
