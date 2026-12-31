// Host-only logical events. The second stream reports worst input orders.
#include "epoch77_model.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace epoch77 {
using Rows = std::vector<U>;
constexpr U n = 81923, block = 256, bins = 96, cols = 24, grid = 276;
constexpr Count basis = 14695981039346656037ULL;
static_assert(n == 320*block+3 && bins*bins < (1u<<16));
void feed(Count& tag, U v) { tag = (tag^v)*1099511628211ULL; }

enum Policy : U { once, epoch16, epoch32, carry16 };
constexpr const char* policies[] = {"once","epoch16","epoch32","carry16"};
constexpr const char* arms[] = {"direct","staged","periodic"};
constexpr const char* orders[] = {"original","negative_first","trap_middle","trap_warp8","trap_stripe8"};
using Costs = std::array<Cost,3>;

struct Stats {
    Count warps=0, rounds=0, finite=0, checks=0, matches=0, confirmations=0, kept=0;
    Count selected=0, hot=0, any=0, drains8=0;
    Cost control{}, fallback{}, cold{}, drain{}, tail{}, spill{}, lo{}, hi{};
    Costs worst{};
    Costs totals() const {
        const Cost base = fallback + Cost{selected,selected};
        return {{base+cold, base+drain+tail, base+spill+lo+hi}};
    }
};

// Replay direct cold increments, single-slot conflict drains and fixed
// two-slot drains side by side. The CUDA implementation would choose one.
// Round base is uniform across all 32 lanes. A missing pair never issues
// an event, but its lane can hold a pending key and still participates.
void tally(const Rows& keys, const Table& ref, Policy p, Stats& s) {
    Table direct(bins), staged(bins), periodic(bins);
    for (U w=0; w<block && w<keys.size(); w+=32) {
        const Costs before = s.totals();
        ++s.warps;
        Tile counts{}, pending{}, packed{};
        pending.fill(invalid);
        U elected = invalid, round = 0;
        auto drain = [&](Cost& c) {
            U lanes=0;
            for (U& k : pending) if (k != invalid) {
                ++staged.joint[k];
                ++lanes;
                k = invalid;
            }
            c.charge(lanes);
        };
        auto close = [&]() {
            if (elected == invalid) return;
            drain(s.tail);
            const U mass = checked_hot_sum(counts);
            check_that(mass >= 17, "lost majority");
            direct.joint[elected] += mass;
            staged.joint[elected] += mass;
            periodic.joint[elected] += mass;
            s.hot += mass;
            counts.fill(0);
        };
        for (Count base=w; base<keys.size(); base+=block,++round) {
            ++s.rounds;
            Tile tile{};
            tile.fill(invalid);
            const U width = U(std::min<Count>(32,keys.size()-base));
            std::copy_n(keys.data()+base,width,tile.begin());
            bool opened = false;
            const bool renew = !round || (p != once && !(round & (p==epoch32 ? 31u : 15u)));
            if (renew) {
                ++s.checks;
                bool keep = false;
                if (p == carry16 && elected != invalid) {
                    ++s.confirmations;
                    keep = std::count(tile.begin(),tile.end(),elected) > 16;
                }
                if (keep) ++s.kept;
                else {
                    close();
                    ++s.matches;
                    elected = elect(tile);
                    opened = elected != invalid;
                    s.selected += opened;
                }
            }
            U valid = 0;
            if (elected == invalid) {
                for (U k : tile) if (k != invalid) {
                    ++direct.joint[k]; ++staged.joint[k]; ++periodic.joint[k];
                    ++valid;
                }
                s.fallback.charge(valid);
            } else {
                U cold = 0, spill = 0;
                bool conflict = false;
                for (U q=0; q<32; ++q) {
                    const U k = tile[q];
                    if (k == invalid) continue;
                    ++valid;
                    if (k == elected) {
                        ++counts[q];
                        tile[q] = invalid;
                        continue;
                    }
                    ++cold;
                    ++direct.joint[k];
                    conflict |= pending[q] != invalid;
                    if (packed[q] >> 16) { ++periodic.joint[k]; ++spill; }
                    else packed[q] = (packed[q]<<16) | (k+1);
                }
                s.cold.charge(cold);
                s.spill.charge(spill);
                // A kept key has live pending slots even at a checkpoint.
                s.any += !opened;
                if (conflict) drain(s.drain);
                for (U q=0; q<32; ++q) if (tile[q] != invalid) pending[q] = tile[q];
                // Epoch boundaries are multiples of eight. The final tile
                // drains both slots even when the lane itself is past end.
                if ((round & 7u)==7u || base+block >= keys.size()) {
                    ++s.drains8;
                    U low=0, high=0;
                    for (U& v : packed) {
                        const U a=v&65535u, d=v>>16;
                        if (a) { ++periodic.joint[a-1]; ++low; }
                        if (d) { ++periodic.joint[d-1]; ++high; }
                        v=0;
                    }
                    s.lo.charge(low);
                    s.hi.charge(high);
                }
            }
            s.finite += valid;
            s.control.charge(valid);
        }
        close();
        const Costs after = s.totals();
        for (U a=0; a<3; ++a) {
            s.worst[a].sites = std::max(s.worst[a].sites,after[a].sites-before[a].sites);
            s.worst[a].lanes = std::max(s.worst[a].lanes,after[a].lanes-before[a].lanes);
        }
    }
    direct.recover(bins); staged.recover(bins); periodic.recover(bins);
    check_that(direct == ref && staged == ref && periodic == ref, "joint or marginal mismatch");
    check_that(s.matches+s.kept == s.checks && s.kept <= s.confirmations &&
               s.selected <= s.matches && s.hot+s.fallback.lanes+s.cold.lanes == s.finite,
               "election or pair conservation");
    for (Cost c : s.totals()) {
        check_that(c.lanes == s.finite-s.hot+s.selected && c.lanes+16*s.selected <= s.finite &&
                   c.sites <= s.control.sites+s.selected, "site or lane bound");
    }
}

void compare(const std::array<Stats,4>& a) {
    const Stats& f=a[epoch16];
    const Stats& c=a[carry16];
    // A retained candidate already has the unique strict majority. Both
    // policies must recognize the same support, even on the final tile.
    check_that(c.hot==f.hot && c.selected+c.kept==f.selected && c.checks==f.checks &&
               c.any==f.any+c.kept && c.cold.sites==f.cold.sites &&
               c.fallback.lanes==f.fallback.lanes && c.drains8==f.drains8 &&
               c.totals()[0].sites+c.kept==f.totals()[0].sites &&
               c.totals()[2].sites+c.kept==f.totals()[2].sites,
               "confirmation changed support or packed cadence");
}

void boundary() {
    // A lane's cold key survives a 16-round boundary and collides.
    // The next checkpoint contains only three valid tail positions.
    Rows keys(32*block+3,invalid);
    for (U base : {0u,16*block}) {
        for (U q=0; q<17; ++q) keys[base+q] = 0;
        keys[base+31] = bins*bins-1;
    }
    for (U i=0; i<3; ++i) keys[32*block+i] = 1;
    Table ref(bins);
    for (U k : keys) if (k!=invalid) {
        ++ref.joint[k]; ++ref.x[k/bins]; ++ref.y[k%bins];
    }
    std::array<Stats,4> s{};
    for (Policy p : {once,epoch16,epoch32,carry16}) tally(keys,ref,p,s[p]);
    compare(s);
    check_that(s[carry16].kept==1 && s[carry16].selected==1 && s[carry16].hot==34 &&
               s[carry16].drain.sites==1 && s[carry16].tail.sites==1 &&
               s[carry16].fallback.lanes==3 && s[epoch16].selected==2 &&
               s[epoch16].drain.sites==0 && s[epoch16].tail.sites==2, "boundary witness");
}

// Historical first-round controls for the 15 nonrotating "once" rows in epochs.csv.
// Fields are checked after replay, never read during election.
constexpr Count pinned[15][23] = {
    {0xe0c78ce25856d6c3ULL,0x0f99923f1924c928ULL,0,0,0,706836,706836,706836,22610748,706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0}, // uniform original
    {0xe0c78ce25856d6c3ULL,0x725370f3c790db46ULL,0,0,0,706836,706836,706836,22610748,706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0}, // uniform negative_first
    {0xe0c78ce25856d6c3ULL,0xe187b828c326b3baULL,0,0,0,706836,706836,706836,22610748,706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0}, // uniform trap_middle
    {0xe0c78ce25856d6c3ULL,0xce671dd70c9faa76ULL,0,0,0,706836,706836,706836,22610748,706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0}, // uniform trap_warp8
    {0xe0c78ce25856d6c3ULL,0x2f3cee65894aa16eULL,0,0,0,706836,706836,706836,22610748,706836,22610748,0,0,0,0,0,0,0,0,0,0,0,0}, // uniform trap_stripe8
    {0x0b17d43ceeb01febULL,0x0f99923f1924c928ULL,2197,15049426,701116,709032,690082,673880,7563519,3523,112649,703312,7448673,682165,7424266,2197,24407,492127,2510461,88153,2694866,87880,2243346}, // zero90 original
    {0x0b17d43ceeb01febULL,0xdab3813c74e8a138ULL,1776,2078923,566773,708612,707436,705491,20533601,138287,4423821,568549,16108004,565597,16057813,1776,50191,423119,11630498,71269,2263048,71040,2214458}, // zero90 negative_first
    {0x0b17d43ceeb01febULL,0x7a4a8f10dc934454ULL,2208,15123413,704628,705496,554672,543792,7489543,0,0,703288,7487335,550256,7471420,2208,15915,365051,3518054,88386,2376075,88147,1593206}, // zero90 trap_middle
    {0x0b17d43ceeb01febULL,0xd9a592897e46dae0ULL,2195,13537429,700468,706055,573379,561526,9075514,4173,133159,699687,8940160,564816,8925222,2195,14938,379451,4810195,88063,2411570,87644,1718395}, // zero90 trap_warp8
    {0x0b17d43ceeb01febULL,0x3b88cba3a15061a8ULL,2014,13815093,642739,705372,567014,556200,8797669,62083,1986569,641275,6809086,500903,6794534,2014,14552,331090,3211426,80623,2157132,80390,1440528}, // zero90 trap_stripe8
    {0x66ec5b49da737985ULL,0x0f99923f1924c928ULL,2208,20949149,704628,649968,239428,226084,1663807,0,0,647760,1661599,235012,1649233,2208,12366,49647,53302,88343,1292012,85886,316285}, // zero98 original
    {0x66ec5b49da737985ULL,0x9d066e1352142b1eULL,2179,758561,695368,703098,691724,692373,21854366,9289,296987,691630,21555200,678077,21493215,2179,61985,506835,16075281,87427,2747846,86643,2732073}, // zero98 negative_first
    {0x66ec5b49da737985ULL,0x48a6bd6ffe7d412aULL,2208,20949149,704628,498314,149031,182492,1663807,0,0,496106,1661599,144615,1650312,2208,11287,32344,531514,88125,883397,59815,246688}, // zero98 trap_middle
    {0x66ec5b49da737985ULL,0x4d99feac3647f8a6ULL,2208,20949149,704628,498314,149053,182397,1663807,0,0,496106,1661599,144637,1650322,2208,11277,32098,530807,88123,884066,59968,246726}, // zero98 trap_warp8
    {0x66ec5b49da737985ULL,0xad8b381bfa6dec22ULL,2208,20949149,704628,500683,153736,184551,1663807,0,0,498475,1661599,149320,1650303,2208,11296,32748,531911,88140,882892,61455,246796}, // zero98 trap_stripe8
};
void match_control(const Stats& s, U index, Count table_tag, Count order_tag) {
    const auto z=s.totals();
    const Count observed[] = {
        table_tag,order_tag,s.selected,s.hot,s.any,z[0].sites,z[1].sites,z[2].sites,z[0].lanes,
        s.fallback.sites,s.fallback.lanes,s.cold.sites,s.cold.lanes,s.drain.sites,s.drain.lanes,
        s.tail.sites,s.tail.lanes,s.spill.sites,s.spill.lanes,s.lo.sites,s.lo.lanes,s.hi.sites,s.hi.lanes
    };
    static_assert(sizeof(observed)==sizeof(pinned[0]));
    check_that(std::equal(observed,observed+23,pinned[index]), "first-round control drift");
}

struct Worst {
    Costs peak{};
    std::string site_order[3], lane_order[3];
    void include(Costs z, const std::string& label) {
        for (U a=0; a<3; ++a) {
            if (z[a].sites > peak[a].sites) { peak[a].sites=z[a].sites; site_order[a]=label; }
            if (z[a].lanes > peak[a].lanes) { peak[a].lanes=z[a].lanes; lane_order[a]=label; }
        }
    }
    void print(const char* group, Policy p) const {
        std::cerr << "worst," << group << ',' << policies[p];
        for (U a=0; a<3; ++a)
            std::cerr << ',' << arms[a] << "_sites=" << peak[a].sites << '@' << site_order[a]
                      << ',' << arms[a] << "_lanes=" << peak[a].lanes << '@' << lane_order[a];
        std::cerr << '\n';
    }
};

void emit(const char* name, const char* order, Policy p, const Stats& s, Count tag, Count input) {
    const Count required = p==once ? 2208 : p==epoch32 ? 22356 : 44436;
    check_that(s.warps==2208 && s.rounds==706836 && s.finite==Count(n)*grid &&
               s.control.sites==s.rounds && s.checks==required, "incomplete warp scan");
    std::cout << name << ',' << order << ',' << policies[p] << ',' << std::hex
              << std::setfill('0') << std::setw(16) << tag << ',' << std::setw(16) << input
              << std::dec << ',' << s.warps << ',' << s.rounds << ',' << s.checks
              << ',' << s.matches << ',' << s.confirmations << ',' << s.kept
              << ',' << s.selected+s.kept << ',' << s.selected << ',' << s.hot
              << ',' << std::fixed << std::setprecision(8) << double(s.hot)/s.finite
              << ',' << s.matches+s.confirmations << ',' << 5*s.selected
              << ',' << s.any << ',' << s.drains8;
    auto cost = [](Cost c){ std::cout << ',' << c.sites << ',' << c.lanes; };
    cost(s.control);
    for (auto c : s.totals()) cost(c);
    for (auto c : {s.fallback,s.cold,s.drain,s.tail,s.spill,s.lo,s.hi}) cost(c);
    for (auto c : s.worst) cost(c);
    std::cout << '\n';
}

constexpr const char* groups[] = {"uniform","zero90","zero98","rotating24","lag32"};
void suite(U g) {
    const bool rotation = g>=3;
    const float cut = g==0 ? 0.f : g==1 ? 0.90f : 0.98f;
    U seed = 201;
    std::vector<std::vector<float>> x(cols,std::vector<float>(n));
    for (auto& col : x) {
        double sum = 0;
        for (float& v : col) {
            seed = seed*1664525u + 1013904223u;
            const float raw = float(seed>>8)/16777216.f;
            v = raw < cut ? 0.f : raw;
            sum += v;
        }
        for (float& v : col) v -= float(sum/n);
    }
    std::vector<float> target(n);
    Rows identity(n);
    std::iota(identity.begin(),identity.end(),0u);
    for (U r=0; r<n; ++r) {
        if (rotation) {
            const U t = r/block, w = (r%block)/32;
            const U phase = g==3 ? (t+3*w)/24 : (t+31)/32;
            target[r] = (r%53==0) ? 0.5f : float(phase & 1u);
        } else target[r] = x[0][r]*x[1+(r%11==0)][r];
    }
    // Input permutations only. No online pivoting or cross-candidate samples.
    std::vector<Rows> maps{identity};
    if (!rotation) {
        Rows neg = identity;
        std::stable_partition(neg.begin(),neg.end(),[&](U r){ return target[r]<0; });
        maps.push_back(neg);
        for (U policy=0; policy<3; ++policy) {
            Rows trap=neg;
            for (U t=0; t<block; ++t) {
                const U other = policy==0 ? 160 : policy==1 ? 20+40*(t/32) : 40+80*((t%32)/8);
                std::swap(trap[t],trap[other*block+t]);
            }
            maps.push_back(trap);
        }
    }
    std::vector<std::array<Stats,4>> stats(maps.size());
    const auto yr = std::minmax_element(target.begin(),target.end());
    const float low = *yr.first, high = *yr.second, sy = float(bins)/(high-low);
    check_that(high>low && std::isfinite(sy), "target range");
    Count tag = basis;
    Rows keys(n), rearranged(n);
    std::vector<float> xpair(n);
    for (U i=0; i<cols; ++i) for (U j=i+1; j<cols; ++j) {
        float xmin=INFINITY, xmax=-INFINITY;
        for (U r=0; r<n; ++r) {
            const float v = xpair[r] = x[i][r]*x[j][r];
            check_that(std::isfinite(v) && std::isfinite(target[r]), "unexpected nonfinite");
            xmin=std::min(xmin,v); xmax=std::max(xmax,v);
        }
        check_that(xmax>xmin, "pair range");
        const float sx = float(bins)/(xmax-xmin);
        Table ref(bins);
        for (U r=0; r<n; ++r) {
            const U a=bin(xpair[r],xmin,sx,bins), b=bin(target[r],low,sy,bins);
            const U k=keys[r]=a*bins+b;
            ++ref.x[a]; ++ref.y[b]; ++ref.joint[k];
        }
        feed(tag,n);
        for (U cell : ref.joint) feed(tag,cell);
        for (U o=0; o<maps.size(); ++o) {
            for (U r=0; r<n; ++r) rearranged[r]=keys[maps[o][r]];
            for (Policy p : {once,epoch16,epoch32,carry16})
                tally(rearranged,ref,p,stats[o][p]);
            compare(stats[o]);
        }
    }
    std::array<Worst,4> worst{};
    for (U o=0; o<maps.size(); ++o) {
        Count order_tag=basis;
        for (U row : maps[o]) feed(order_tag,row);
        if (!rotation) match_control(stats[o][once],5*g+o,tag,order_tag);
        for (Policy p : {once,epoch16,epoch32,carry16}) {
            emit(groups[g],orders[o],p,stats[o][p],tag,order_tag);
            worst[p].include(stats[o][p].totals(),orders[o]);
        }
    }
    for (Policy p : {once,epoch16,epoch32,carry16}) worst[p].print(groups[g],p);
}
} // namespace epoch77

int main(int argc, char** argv) try {
    const std::string_view arg = argc==1 ? "all" : argv[1];
    epoch77::check_that(argc<=2 && (arg=="all" || arg=="uniform" || arg=="zero90" ||
               arg=="zero98" || arg=="rotate"), "usage: epoch77 [all|uniform|zero90|zero98|rotate]");
    epoch77::unit_checks();
    epoch77::boundary();
    std::cout << "pattern,input,policy,table_tag,input_tag,warps,rounds,checkpoints,matches,"
                 "confirmations,kept,selected_windows,hot_flushes,hot_pairs,hot_fraction,"
                 "election_ballots,reduce_shuffles,staged_votes,periodic_windows,"
                 "mode2_sites,mode2_lanes,direct_sites,direct_lanes,staged_sites,staged_lanes,"
                 "periodic_sites,periodic_lanes,fallback_sites,fallback_lanes,cold_sites,cold_lanes,"
                 "drain_sites,drain_lanes,tail_sites,tail_lanes,spill_sites,spill_lanes,"
                 "low_sites,low_lanes,high_sites,high_lanes,max_warp_direct_sites,max_warp_direct_lanes,"
                 "max_warp_staged_sites,max_warp_staged_lanes,max_warp_periodic_sites,max_warp_periodic_lanes\n";
    for (epoch77::U g=0; g<5; ++g)
        if (arg=="all" || (g<3 ? arg==epoch77::groups[g] : arg=="rotate")) epoch77::suite(g);
    return std::cout.flush() && std::cerr.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "epoch77 failed: " << e.what() << '\n';
    return 1;
}
