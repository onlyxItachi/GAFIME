#ifndef GAFIME_PRIVATE_CARRY78HOST_HPP
#define GAFIME_PRIVATE_CARRY78HOST_HPP
// Standalone scalar C++17 test oracle. No CUDA or file dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace carry78 {
using U = std::uint32_t;
using Wide = std::uint64_t;
constexpr U bins=96, prefix=3, record=1+bins*(bins+2), full_cases=17, small_cases=10;
constexpr U missing=UINT32_MAX;
constexpr Wide basis=14695981039346656037ULL;
static_assert(record==9409 && sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

struct Trace {
    U rounds, checkpoints, matches, confirmations, kept, hot_flushes, hot_pairs;
    U staged_votes, periodic_windows;
    U fallback_sites, fallback_lanes, cold_sites, cold_lanes;
    U drain_sites, drain_lanes, tail_sites, tail_lanes;
    U spill_sites, spill_lanes, low_sites, low_lanes, high_sites, high_lanes;
};
static_assert(std::is_standard_layout_v<Trace> && std::is_trivially_copyable_v<Trace> &&
              sizeof(Trace)==23*sizeof(U));

struct Fixture {
    std::string pattern, order;
    U rows=0, threads=0, arity=0, count=0;
    std::vector<float> x, y, means;
    std::vector<U> ids;
    Wide input_tag=basis;
};

struct Oracle {
    std::vector<U> table;
    std::vector<long double> scores;
    std::vector<Trace> mode8, mode9;
    Wide table_tag=basis;
    std::vector<U> active;
};

inline void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline void feed(Wide& tag,U v) { tag=(tag^v)*1099511628211ULL; }

inline Trace totals(const std::vector<Trace>& events) {
    std::array<U,23> sum{}, row{};
    for (const auto& event : events) {
        std::memcpy(row.data(),&event,sizeof(event));
        for (U k=0;k<23;++k) {
            require(row[k] <= UINT32_MAX-sum[k],"carry78 grid counter overflow");
            sum[k]+=row[k];
        }
    }
    Trace result{};
    std::memcpy(&result,sum.data(),sizeof(result));
    return result;
}

// Generate the original 32 raw feature columns for a 24-column shortlist.
// Order is applied after binary32 target formation, to all columns and y.
inline Fixture full(U index) {
    require(index<full_cases,"carry78 full index");
    constexpr U n=81923, columns=32, used=24;
    constexpr const char* patterns[]={"uniform","zero90","zero98","rotating24","lag32"};
    constexpr const char* orders[]={"original","negative_first","trap_middle","trap_warp8","trap_stripe8"};
    const U g=index<15 ? index/5 : index-12, o=index<15 ? index%5 : 0;
    const float threshold=g==0 ? 0.f : g==1 ? 0.90f : 0.98f;
    Fixture f;
    f.pattern=patterns[g]; f.order=orders[o];
    f.rows=n; f.threads=256; f.arity=2; f.count=276;
    f.ids.assign(prefix,columns-1);
    for (U i=0;i<used;++i) for (U j=i+1;j<used;++j) {
        f.ids.push_back(i); f.ids.push_back(j);
    }
    std::vector<float> raw(n*columns), target(n);
    U seed=201;
    for (U col=0;col<columns;++col) {
        double sum=0;
        for (U r=0;r<n;++r) {
            seed=seed*1664525u+1013904223u;
            const float v=float(seed>>8)/16777216.f;
            raw[col*n+r]=v<threshold ? 0.f : v;
            sum+=raw[col*n+r];
        }
        f.means.push_back(float(sum/n));
    }
    for (U r=0;r<n;++r) {
        if (g<3) {
            const U j=1+(r%11==0);
            target[r]=(raw[r]-f.means[0])*(raw[j*n+r]-f.means[j]);
        } else {
            const U t=r/256, w=(r%256)/32;
            const U phase=g==3 ? (t+3*w)/24 : (t+31)/32;
            target[r]=r%53==0 ? 0.5f : float(phase&1u);
        }
    }
    std::vector<U> rows(n);
    std::iota(rows.begin(),rows.end(),0u);
    if (o) std::stable_partition(rows.begin(),rows.end(),[&](U r){return target[r]<0;});
    if (o>=2) for (U t=0;t<256;++t) {
        const U other=o==2 ? 160 : o==3 ? 20+40*(t/32) : 40+80*((t%32)/8);
        std::swap(rows[t],rows[other*256+t]);
    }
    f.x.resize(raw.size());
    f.y.resize(n);
    for (U r=0;r<n;++r) {
        feed(f.input_tag,rows[r]);
        f.y[r]=target[rows[r]];
    }
    for (U col=0;col<columns;++col)
        for (U r=0;r<n;++r) f.x[col*n+r]=raw[col*n+rows[r]];
    return f;
}

// Five fixtures at each CTA size. Columns 0 and 1 are exact ties. A third
// distinct descriptor lets the partial-grid probe check guard placement.
inline Fixture small(U index) {
    require(index<small_cases,"carry78 small index");
    const U kind=index%5, t=index<5 ? 128 : 256;
    const U sizes[]={23,32*t+5,49*t+7,65*t+3,16*t+19};
    constexpr const char* names[]={"tiny23","carry_tail","election_loss","lag32_short","invalid_cut"};
    const float nan=std::numeric_limits<float>::quiet_NaN();
    const float huge=std::numeric_limits<float>::max();
    const float tiny=std::numeric_limits<float>::denorm_min();
    Fixture f;
    f.pattern=names[kind]; f.order="natural";
    f.threads=t; f.rows=sizes[kind]; f.count=3; f.arity=kind>=3 ? 2 : 1;
    f.means.assign(f.arity==2 ? 4 : 3,0.f);
    if (kind==3) f.means={2.f,2.f,2.f,1.f};
    f.ids.assign(prefix,2);
    for (U c=0;c<3;++c) {
        f.ids.push_back(c);
        if (f.arity==2) f.ids.push_back(3);
    }
    f.x.resize(f.means.size()*f.rows);
    f.y.resize(f.rows);
    for (U r=0;r<f.rows;++r) {
        const U step=r/t, lane=r%32, w=(r%t)/32;
        const float zero=(r&1) ? -0.f : 0.f;
        float a=zero, y=zero, z=zero, factor=1.f;
        if (kind==0) {
            if (lane>=19) a=y=1.f;
            z=lane<3 ? nan : a;
        } else if (kind==1) {
            if (!step) {
                if (w%4==2 || (w%4==3 && lane<20)) a=nan;
                else if (lane>=(w%4==1 ? 16u : 17u)) a=y=3.f;
            } else if (step<=3 || step==16) {
                if ((step==2 || step==16) && lane==20) y=nan;
                if (lane==21) a=3.f;
            } else if ((step==15 || step==31) && (lane==4 || lane==20 || lane==21)) y=3.f;
            else if (step==32 && lane==4) a=3.f;
            z=a;
        } else if (kind==2) {
            if ((step==16 && lane>=16) || (step>16 && step<32) ||
                (step==32 && lane<17) || step==49) a=y=1.f;
            z=a;
        } else if (kind==3) {
            a=lane==31 ? 3.f : 2.f;
            z=lane==0 ? 3.f : 2.f;
            factor=2.f;
            y=r%53==0 ? 0.5f : float(((step+31)/32)&1u);
        } else {
            a=lane<18 ? zero : tiny;
            z=(lane&1) ? huge : -huge;
            y=lane<18 ? zero : 1.f;
            if (r==0) { a=z=nan; y=huge; }
            if (r==1) { a=z=huge; y=-std::numeric_limits<float>::infinity(); }
            if (r==2) factor=nan;
            if (r==4*t+3) factor=2.f; // Only the third pair overflows.
        }
        f.x[r]=f.x[f.rows+r]=a;
        f.x[2*f.rows+r]=z;
        if (f.arity==2) f.x[3*f.rows+r]=factor;
        f.y[r]=y;
        feed(f.input_tag,r);
    }
    return f;
}

namespace detail {
using Tile=std::array<U,32>;
using Joint=std::vector<U>;

inline void charge(U& sites,U& lanes,U width) {
    sites+=width!=0;
    lanes+=width;
}

// Mode 8. Candidate elimination on a padded tile followed by exact support.
// A repeated missing marker can never become a key. Pending slots survive a
// successful confirmation, even in lanes that no longer have any input.
inline Trace staged(const Joint& keys,U offset,U stride,Joint& out) {
    Trace e{};
    U elected=missing, mass=0;
    Tile slots{};
    slots.fill(missing);
    auto drain=[&](U& sites,U& lanes) {
        U width=0;
        for (U& k : slots) if (k!=missing) {
            ++out[k]; ++width; k=missing;
        }
        charge(sites,lanes,width);
    };
    auto flush=[&]() {
        if (elected==missing) return;
        require(mass>=17,"carry78 staged hot mass");
        drain(e.tail_sites,e.tail_lanes);
        ++e.hot_flushes;
        e.hot_pairs+=mass;
        out[elected]+=mass;
        mass=0;
        elected=missing;
    };
    for (Wide base=offset;base<keys.size();base+=stride) {
        Tile tile{};
        tile.fill(missing);
        std::copy_n(keys.data()+base,std::min<Wide>(32,keys.size()-base),tile.begin());
        bool fresh=false;
        if ((e.rounds%16)==0) {
            ++e.checkpoints;
            if (elected!=missing) {
                ++e.confirmations;
                if (std::count(tile.begin(),tile.end(),elected)>16) ++e.kept;
                else flush();
            }
            if (elected==missing) {
                ++e.matches;
                U candidate=missing, votes=0;
                for (U k : tile) {
                    if (!votes) candidate=k;
                    if (k==candidate) ++votes;
                    else --votes;
                }
                if (candidate!=missing && std::count(tile.begin(),tile.end(),candidate)>16) {
                    elected=candidate;
                    fresh=true;
                }
            }
        }
        ++e.rounds;
        if (elected==missing) {
            U enabled=0;
            for (U k : tile) if (k!=missing) { ++out[k]; ++enabled; }
            charge(e.fallback_sites,e.fallback_lanes,enabled);
            continue;
        }
        e.staged_votes+=!fresh;
        bool clash=false;
        U demand=0;
        for (U lane=0;lane<32;++lane) {
            const U k=tile[lane];
            if (k==missing) continue;
            if (k==elected) ++mass;
            else { ++demand; clash|=slots[lane]!=missing; }
        }
        charge(e.cold_sites,e.cold_lanes,demand);
        if (clash) drain(e.drain_sites,e.drain_lanes);
        for (U lane=0;lane<32;++lane)
            if (tile[lane]!=missing && tile[lane]!=elected) slots[lane]=tile[lane];
    }
    flush();
    return e;
}

// Mode 9. Enumerate support independently at each 16-round boundary.
// The unique strict majority must equal the old key iff it was confirmed.
// For each lane, emit the third and later cold keys immediately. Enumerate
// the first two again as newest (low) and older (high) at a packet end.
inline Trace packed(const Joint& keys,U offset,U stride,Joint& out) {
    Trace e{};
    if (offset>=keys.size()) return e;
    const U rounds=1+U((keys.size()-1-offset)/stride);
    U elected=missing, mass=0;
    auto emit=[&]() {
        if (elected==missing) return;
        require(mass>=17,"carry78 packed hot mass");
        out[elected]+=mass;
        e.hot_pairs+=mass;
        ++e.hot_flushes;
        mass=0;
    };
    for (U start=0;start<rounds;start+=16) {
        ++e.checkpoints;
        const Wide first=offset+Wide(start)*stride;
        const U width=U(std::min<Wide>(32,keys.size()-first));
        U winner=missing;
        for (U lane=0;lane+16<width;++lane) {
            const U k=keys[first+lane];
            if (k!=missing && std::count(keys.data()+first+lane,keys.data()+first+width,k)>16) {
                winner=k;
                break;
            }
        }
        e.confirmations+=elected!=missing;
        if (winner!=missing && winner==elected) ++e.kept;
        else { ++e.matches; emit(); elected=winner; }
        const U stop=std::min(start+16,rounds);
        for (U p=start;p<stop;p+=8) {
            Tile first_key{}, second_key{};
            first_key.fill(missing); second_key.fill(missing);
            for (U r=p;r<std::min(p+8,stop);++r) {
                ++e.rounds;
                U valid=0, cold=0, spill=0;
                const Wide base=offset+Wide(r)*stride;
                for (U lane=0;lane<32 && base+lane<keys.size();++lane) {
                    const U k=keys[base+lane];
                    if (k==missing) continue;
                    ++valid;
                    if (elected==missing) { ++out[k]; continue; }
                    if (k==elected) { ++mass; continue; }
                    ++cold;
                    if (first_key[lane]==missing) first_key[lane]=k;
                    else if (second_key[lane]==missing) second_key[lane]=k;
                    else { ++out[k]; ++spill; }
                }
                if (elected==missing) charge(e.fallback_sites,e.fallback_lanes,valid);
                else {
                    charge(e.cold_sites,e.cold_lanes,cold);
                    charge(e.spill_sites,e.spill_lanes,spill);
                }
            }
            if (elected==missing) continue;
            ++e.periodic_windows;
            U low=0, high=0;
            for (U lane=0;lane<32;++lane) {
                const U newer=second_key[lane], older=first_key[lane];
                if (older==missing) continue;
                ++out[newer==missing ? older : newer]; ++low;
                if (newer!=missing) { ++out[older]; ++high; }
            }
            charge(e.low_sites,e.low_lanes,low);
            charge(e.high_sites,e.high_lanes,high);
        }
    }
    emit();
    return e;
}

inline U bucket(float v,float lo,float scale) {
    const float q=(v-lo)*scale;
    if (!(q>0.f)) return 0;
    if (q>=float(bins-1)) return bins-1;
    return U(q);
}

inline long double score(const U* table,const Joint& staged_hist,const Joint& packed_hist) {
    const U *hx=table+1, *hy=hx+bins, *joint=hy+bins;
    const long double total=table[0];
    long double sum=0;
    U ax=0, ay=0, nx=0, ny=0;
    std::array<U,bins> mx{},my{},px{},py{};
    for (U i=0;i<bins;++i) {
        ax+=hx[i]!=0;
        ay+=hy[i]!=0;
        nx+=hx[i]; ny+=hy[i];
        for (U j=0;j<bins;++j) {
            const U k=i*bins+j;
            require(staged_hist[k]==joint[k] && packed_hist[k]==joint[k],"carry78 joint");
            mx[i]+=staged_hist[k];
            my[j]+=staged_hist[k];
            px[i]+=packed_hist[k];
            py[j]+=packed_hist[k];
            const long double count=joint[k];
            if (count) sum+=count*std::log(count*total/(1.L*hx[i]*hy[j]));
        }
    }
    require(std::equal(mx.begin(),mx.end(),hx) && std::equal(my.begin(),my.end(),hy) &&
            mx==px && my==py && nx==table[0] && ny==table[0],"carry78 marginal");
    if (std::min(ax,ay)<=1) return 0.L;
    return std::max(0.L,sum-0.5L*(ax-1)*(ay-1))/(total*std::log(1.L*std::min(ax,ay)));
}

inline void agree(const Trace& a,const Trace& b) {
    require(a.rounds==b.rounds && a.checkpoints==b.checkpoints &&
            a.matches==b.matches && a.confirmations==b.confirmations &&
            a.kept==b.kept && a.hot_flushes==b.hot_flushes && a.hot_pairs==b.hot_pairs &&
            a.fallback_sites==b.fallback_sites && a.fallback_lanes==b.fallback_lanes &&
            a.cold_sites==b.cold_sites && a.cold_lanes==b.cold_lanes,"carry78 warp agreement");
    require(a.matches+a.kept==a.checkpoints && a.kept<=a.confirmations &&
            a.hot_flushes<=a.matches && a.hot_pairs>=17*a.hot_flushes &&
            a.drain_lanes+a.tail_lanes==a.cold_lanes &&
            b.spill_lanes+b.low_lanes+b.high_lanes==b.cold_lanes &&
            b.low_sites<=b.periodic_windows && b.high_lanes<=b.low_lanes,
            "carry78 warp conservation");
}
} // namespace detail

// Compute tables and event streams without consulting any archived values.
// Mode traces include one zero record per wholly past-end warp.
inline Oracle oracle(const Fixture& f) {
    require((f.threads==128 || f.threads==256) && f.arity>=1 && f.arity<=5 &&
            f.rows && f.count && f.y.size()==f.rows && f.x.size()==f.means.size()*f.rows &&
            f.ids.size()==prefix+Wide(f.count)*f.arity,"carry78 fixture shape");
    const U warps=f.threads/32;
    Oracle result;
    result.table.resize(Wide(record)*f.count);
    result.scores.resize(f.count);
    result.active.resize(f.count);
    result.mode8.resize(Wide(warps)*f.count);
    result.mode9.resize(Wide(warps)*f.count);
    std::vector<float> values(f.rows);
    for (U c=0;c<f.count;++c) {
        const U* cols=f.ids.data()+prefix+Wide(c)*f.arity;
        for (U j=0;j<f.arity;++j) require(cols[j]<f.means.size(),"carry78 column");
        U* table=result.table.data()+Wide(c)*record;
        float xmin=std::numeric_limits<float>::infinity(), xmax=-xmin;
        float ymin=xmin, ymax=xmax;
        for (U r=0;r<f.rows;++r) {
            float v=f.x[Wide(cols[0])*f.rows+r];
            if (f.arity>1) {
                v-=f.means[cols[0]];
                for (U j=1;j<f.arity;++j)
                    v*=f.x[Wide(cols[j])*f.rows+r]-f.means[cols[j]];
            }
            values[r]=v;
            if (!std::isfinite(v) || !std::isfinite(f.y[r])) continue;
            ++table[0];
            xmin=std::min(xmin,v); xmax=std::max(xmax,v);
            ymin=std::min(ymin,f.y[r]); ymax=std::max(ymax,f.y[r]);
        }
        U *hx=table+1, *hy=hx+bins, *joint=hy+bins;
        if (table[0]>1 && xmax>xmin && ymax>ymin) {
            result.active[c]=1;
            const float sx=float(bins)/(xmax-xmin), sy=float(bins)/(ymax-ymin);
            detail::Joint keys(f.rows,missing), s(bins*bins), p(bins*bins);
            for (U r=0;r<f.rows;++r) {
                if (!std::isfinite(values[r]) || !std::isfinite(f.y[r])) continue;
                const U i=detail::bucket(values[r],xmin,sx), j=detail::bucket(f.y[r],ymin,sy);
                keys[r]=i*bins+j;
                ++hx[i]; ++hy[j]; ++joint[keys[r]];
            }
            U population=0;
            for (U w=0;w<warps;++w) {
                const Wide index=Wide(c)*warps+w;
                const auto a=result.mode8[index]=detail::staged(keys,32*w,f.threads,s);
                const auto b=result.mode9[index]=detail::packed(keys,32*w,f.threads,p);
                detail::agree(a,b);
                population+=a.hot_pairs+a.cold_lanes+a.fallback_lanes;
            }
            require(population==table[0],"carry78 candidate population");
            result.scores[c]=detail::score(table,s,p);
            require(std::isfinite(result.scores[c]),"carry78 score");
        }
        feed(result.table_tag,table[0]);
        for (U k=0;k<bins*bins;++k) feed(result.table_tag,joint[k]);
    }
    return result;
}

using Costs=std::array<U,6>;
// Pairs of (nonempty sites, enabled lanes) for direct cold, mode 8, mode 9.
inline Costs costs(const Trace& a,const Trace& b) {
    const U sites=a.fallback_sites+a.hot_flushes, lanes=a.fallback_lanes+a.hot_flushes;
    return {sites+a.cold_sites,lanes+a.cold_lanes,
            sites+a.drain_sites+a.tail_sites,lanes+a.drain_lanes+a.tail_lanes,
            sites+b.spill_sites+b.low_sites+b.high_sites,
            lanes+b.spill_lanes+b.low_lanes+b.high_lanes};
}

inline void verify_shape(const Fixture& f,const Oracle& a) {
    require(a.table.size()==Wide(record)*f.count && a.active.size()==f.count &&
            a.scores.size()==f.count && a.mode8.size()==Wide(f.threads/32)*f.count &&
            a.mode9.size()==a.mode8.size() &&
            U(std::count(a.active.begin(),a.active.end(),1u))==f.count,"carry78 oracle shape");
}

// Exact ep77a/results.csv carry16 subset. The fractional field is encoded
// in units of 1e-8. All 42 numeric fields retain their original CSV order.
inline void verify_full(U index,const Fixture& f,const Oracle& a) {
    struct Receipt {
        const char *pattern, *order;
        Wide table_tag,input_tag;
        std::array<U,42> metrics;
    };
    static constexpr Receipt expected[]={
        {"uniform","original",0xe0c78ce25856d6c3ULL,0x0f99923f1924c928ULL,
         {2208,706836,44436,44436,0,0,0,0,0,0,44436,0,0,0,706836,22610748,706836,22610748,706836,22610748,706836,22610748,
          706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0,321,10243,321,10243,321,10243}},
        {"uniform","negative_first",0xe0c78ce25856d6c3ULL,0x725370f3c790db46ULL,
         {2208,706836,44436,44436,0,0,0,0,0,0,44436,0,0,0,706836,22610748,706836,22610748,706836,22610748,706836,22610748,
          706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0,321,10243,321,10243,321,10243}},
        {"uniform","trap_middle",0xe0c78ce25856d6c3ULL,0xe187b828c326b3baULL,
         {2208,706836,44436,44436,0,0,0,0,0,0,44436,0,0,0,706836,22610748,706836,22610748,706836,22610748,706836,22610748,
          706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0,321,10243,321,10243,321,10243}},
        {"uniform","trap_warp8",0xe0c78ce25856d6c3ULL,0xce671dd70c9faa76ULL,
         {2208,706836,44436,44436,0,0,0,0,0,0,44436,0,0,0,706836,22610748,706836,22610748,706836,22610748,706836,22610748,
          706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0,321,10243,321,10243,321,10243}},
        {"uniform","trap_stripe8",0xe0c78ce25856d6c3ULL,0x2f3cee65894aa16eULL,
         {2208,706836,44436,44436,0,0,0,0,0,0,44436,0,0,0,706836,22610748,706836,22610748,706836,22610748,706836,22610748,
          706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0,321,10243,321,10243,321,10243}},
        {"zero90","original",0x0b17d43ceeb01febULL,0x0f99923f1924c928ULL,
         {2208,706836,44436,5917,40474,38519,42353,3834,14525872,64243217,46391,19170,673814,84706,706836,22610748,710669,8088710,692319,8088710,676295,8088710,
          29188,926012,677647,7158864,655463,7116170,3834,42694,473861,2405193,84706,2595823,84706,2157848,325,4947,324,4947,320,4947}},
        {"zero90","negative_first",0x0b17d43ceeb01febULL,0xdab3813c74e8a138ULL,
         {2208,706836,44436,6823,40195,37613,42127,4514,16752752,74091985,47018,22570,669518,84254,706836,22610748,708104,5862510,558879,5862510,540181,5862510,
          32804,1041724,670786,4816272,517047,4738770,4514,77502,334532,1205666,84254,2219836,84077,1390770,325,3449,282,3449,275,3449}},
        {"zero90","trap_middle",0x0b17d43ceeb01febULL,0x7a4a8f10dc934454ULL,
         {2208,706836,44436,12824,40195,31612,42127,10515,15346296,67871687,53019,52575,663517,84254,706836,22610748,714293,7274967,575281,7274967,557552,7274967,
          32804,1041724,670974,6222728,521447,6004058,10515,218670,345893,2481734,84254,2253826,84086,1487168,328,3888,289,3888,283,3888}},
        {"zero90","trap_warp8",0x0b17d43ceeb01febULL,0xd9a592897e46dae0ULL,
         {2208,706836,44436,8182,40614,36254,42546,6292,16273669,71973156,48796,31460,674444,85092,706836,22610748,709879,6343371,561630,6343371,543613,6343371,
          26100,827196,677487,5509883,522946,5372305,6292,137578,341209,1801362,85092,2260195,84920,1448326,325,3474,282,3474,278,3474}},
        {"zero90","trap_stripe8",0x0b17d43ceeb01febULL,0x3b88cba3a15061a8ULL,
         {2208,706836,44436,8409,40433,36027,42365,6338,16176570,71543719,48842,31690,671502,84730,706836,22610748,709956,6440516,563473,6440516,546991,6440516,
          28996,919868,674622,5514310,521801,5374806,6338,139504,342367,1826801,84730,2249549,84560,1437960,326,3520,284,3520,280,3520}},
        {"zero98","original",0x66ec5b49da737985ULL,0x0f99923f1924c928ULL,
         {2208,706836,44436,2484,42228,41952,44160,2208,20948344,92647727,44712,11040,704352,88320,706836,22610748,650221,1664612,239704,1664612,226337,1664612,
          276,828,647737,1661576,235012,1649233,2208,12343,49647,53302,88320,1291989,85886,316285,313,866,133,866,121,866}},
        {"zero98","negative_first",0x66ec5b49da737985ULL,0x9d066e1352142b1eULL,
         {2208,706836,44436,4692,42199,39744,44131,4387,21449250,94863071,46891,21935,701709,88262,706836,22610748,497247,1165885,139033,1165885,169164,1165885,
          740,15676,492120,1145822,129519,1064818,4387,81004,17517,184865,88038,786684,58482,174273,260,755,84,755,92,755}},
        {"zero98","trap_middle",0x66ec5b49da737985ULL,0x48a6bd6ffe7d412aULL,
         {2208,706836,44436,6900,42199,37536,44131,6595,19988664,88403373,49099,32975,699501,88262,706836,22610748,512854,2628679,181037,2628679,212257,2628679,
          740,15676,505519,2606408,167107,2513186,6595,93222,56198,1303580,88047,934682,60677,368146,267,1274,102,1274,113,1274}},
        {"zero98","trap_warp8",0x66ec5b49da737985ULL,0x4d99feac3647f8a6ULL,
         {2208,706836,44436,2484,42228,41952,44160,2208,20948344,92647727,44712,11040,704352,88320,706836,22610748,498567,1664612,149326,1664612,182650,1664612,
          276,828,496083,1661576,144634,1650306,2208,11270,32098,530807,88100,884043,59968,246726,263,843,89,843,99,843}},
        {"zero98","trap_stripe8",0x66ec5b49da737985ULL,0xad8b381bfa6dec22ULL,
         {2208,706836,44436,2484,42228,41952,44160,2208,20948344,92647727,44712,11040,704352,88320,706836,22610748,500936,1664612,154009,1664612,184804,1664612,
          276,828,498452,1661576,149317,1650287,2208,11289,32748,531911,88117,882869,61455,246796,264,843,95,843,99,843}},
        {"rotating24","original",0x5270f49d9febd743ULL,0x0f99923f1924c928ULL,
         {2208,706836,44436,30360,42228,14076,44160,30084,14691083,64973892,72588,150420,676476,88320,706836,22610748,683599,7949749,385824,7949749,389068,7949749,
          276,828,653239,7918837,325380,7021710,30084,897127,186333,4719557,88320,1878831,84055,1320449,326,4825,214,4825,217,4825}},
        {"lag32","original",0xc6a467dfaabf50b5ULL,0x0f99923f1924c928ULL,
         {2208,706836,44436,24564,42228,19872,44160,24288,11319572,50062793,66792,121440,682272,88320,706836,22610748,691017,11315464,461689,11315464,469737,11315464,
          276,828,666453,11290348,412837,10571672,24288,718676,272597,7824091,88320,1956278,84256,1509979,326,5182,222,5182,223,5182}},
    };
    static_assert(sizeof(expected)/sizeof(expected[0])==full_cases);
    require(index<full_cases && f.rows==81923 && f.threads==256 && f.arity==2 &&
            f.count==276 && f.means.size()==32,"carry78 full shape");
    verify_shape(f,a);
    const auto& want=expected[index];
    require(f.pattern==want.pattern && f.order==want.order && a.table_tag==want.table_tag &&
            f.input_tag==want.input_tag,"carry78 ep77a identity");
    for (U c=0;c<f.count;++c)
        require(a.table[c*record]==f.rows,"carry78 full paired population");
    const Trace s=totals(a.mode8), p=totals(a.mode9);
    const Costs z=costs(s,p);
    Costs peak{};
    for (U j=0;j<a.mode8.size();++j) {
        const Costs t=costs(a.mode8[j],a.mode9[j]);
        for (U k=0;k<t.size();++k) peak[k]=std::max(peak[k],t[k]);
    }
    const U finite=f.count*f.rows;
    const U fraction=U((Wide(s.hot_pairs)*100000000u+finite/2)/finite);
    const std::array<U,42> have={
        U(a.mode8.size()),s.rounds,s.checkpoints,s.matches,s.confirmations,s.kept,
        s.hot_flushes+s.kept,s.hot_flushes,s.hot_pairs,fraction,
        s.matches+s.confirmations,5*s.hot_flushes,s.staged_votes,p.periodic_windows,
        s.rounds,finite,z[0],z[1],z[2],z[3],z[4],z[5],
        s.fallback_sites,s.fallback_lanes,s.cold_sites,s.cold_lanes,
        s.drain_sites,s.drain_lanes,s.tail_sites,s.tail_lanes,
        p.spill_sites,p.spill_lanes,p.low_sites,p.low_lanes,p.high_sites,p.high_lanes,
        peak[0],peak[1],peak[2],peak[3],peak[4],peak[5]
    };
    for (U j=0;j<have.size();++j) if (have[j]!=want.metrics[j])
        throw std::runtime_error(f.pattern+"/"+f.order+" ep77a column "+std::to_string(j+6)+
            " got "+std::to_string(have[j])+" expected "+std::to_string(want.metrics[j]));
}

inline void verify_small(U index,const Fixture& f,const Oracle& a) {
    require(index<small_cases && f.threads==(index<5 ? 128u : 256u) && f.count==3 &&
            f.arity==(index%5>=3 ? 2u : 1u),"carry78 small shape");
    verify_shape(f,a);
    const U warps=f.threads/32;
    require(std::equal(a.table.begin(),a.table.begin()+record,a.table.begin()+record) &&
            a.scores[0]==a.scores[1] &&
            !std::memcmp(a.mode8.data(),a.mode8.data()+warps,warps*sizeof(Trace)) &&
            !std::memcmp(a.mode9.data(),a.mode9.data()+warps,warps*sizeof(Trace)),
            "carry78 tied descriptors");
    const Trace& s=a.mode8.front();
    const Trace& p=a.mode9.front();
    switch (index%5) {
    case 0: {
        const Trace zero{};
        for (U i=0;i<a.mode8.size();++i) if (i%warps!=0)
            require(!std::memcmp(&a.mode8[i],&zero,sizeof(Trace)) &&
                    !std::memcmp(&a.mode9[i],&zero,sizeof(Trace)),"carry78 inactive warp");
        require(a.table[0]==23 && a.table[2*record]==20 && s.rounds==1 &&
                s.hot_flushes==1 && s.hot_pairs==19 && s.tail_lanes==4 &&
                p.low_lanes==4 && p.periodic_windows==1 &&
                a.mode8[2*warps].fallback_lanes==20,"carry78 tiny23");
        break;
    }
    case 1:
        require(s.rounds==33 && s.checkpoints==3 && s.matches==2 && s.confirmations==2 &&
                s.kept==1 && s.hot_flushes==1 && s.fallback_lanes==5 && s.drain_sites==6 &&
                s.tail_lanes==3 && p.spill_lanes==2 && p.periodic_windows==4 &&
                a.mode8[1].fallback_lanes==512-1 && a.mode8[2].fallback_sites==15,
                "carry78 carry/partial tail");
        break;
    case 2:
        require(s.rounds==50 && s.confirmations==2 && s.matches==4 && !s.kept &&
                s.hot_flushes==3 && s.fallback_lanes==512 && s.hot_pairs==561 &&
                s.tail_lanes==39 && p.periodic_windows==5,"carry78 stale key");
        break;
    case 3:
        require(s.rounds==66 && s.kept==2 && s.matches==3 && s.confirmations==4 &&
                s.hot_flushes==3 && p.periodic_windows==9,"carry78 lag32");
        break;
    case 4:
        require(a.table[0]==f.rows-3 && a.table[2*record]==f.rows-4 &&
                a.table[2*record+1]==f.rows-4 && a.table[1+95]>0 && a.scores[0]>0 &&
                a.scores[2]==0.L && !std::signbit(a.scores[2]),"carry78 invalid or span");
        break;
    }
}

} // namespace carry78
#endif
