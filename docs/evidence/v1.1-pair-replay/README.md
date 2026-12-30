# Reusing directed pair orders in installed Core analysis

**Warm public analysis favored B on all seven workloads with modeled
opportunities to skip product construction.** For the mixed Spearman
and adaptive mutual information case, median wall time fell from 8.634
to 7.294 ms. The paired A/B ratio was 1.1825. Adding Pearson made that
shortcut ineligible. On this three-metric workload B took longer in all
eight first analyses and five of eight warm analyses.

[All validations, both clocks and worker totals](RESULTS.md) ·
[Replay, provenance and reproduction](REPRODUCE.md)

## What changed

This comparison uses A `d1238961f149` and B `211055ac5c4e`. Arm letters
are local to this study. Earlier full-table and bounded-prefix trials
compared different revisions. A already retained directed pair orders
during permutations.
For an eligible repeated descriptor B can read a complete, published
order for the same matrix and skip rebuilding its centered product.
The current draw still needs a compatible target order and fresh
reductions. A missing order or a requirement for raw values takes the
ordinary route. Pearson, R² and fixed-width mutual information require
the raw signal. B also moves key checking and factors the adaptive
mutual information reduction into a shared function. The comparison
covers the whole change. It cannot isolate the cost of one branch.

## Primary comparison

The frozen endpoint was warm `analyze()` on a compiled CPU handle with
the input matrix retained. The table covers all 14 timed cases. Each
A/B value is the median of eight within-pair ratios of worker medians.
Above one favors B. The times in milliseconds are separate arm medians.
Wins count strictly faster B wall results. Usable repeats are modeled
opportunities per permutation phase, assuming successful reservations.
The installed run had no counter for actual product skips.

| Case | Usable repeats | A wall ms | B wall ms | Wall A/B | CPU A/B | B wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rank | 345 | 6.069 | 5.234 | 1.1586 | 1.1585 | 8/8 |
| mi | 345 | 8.242 | 6.698 | 1.2247 | 1.2247 | 7/8 |
| joint | 345 | 8.634 | 7.294 | 1.1825 | 1.1844 | 7/8 |
| fallback | 0 | 9.570 | 9.746 | 0.9806 | 0.9810 | 3/8 |
| fixed | 0 | 10.669 | 10.635 | 1.0050 | 1.0051 | 6/8 |
| pearson | 0 | 1.505 | 1.504 | 1.0022 | 1.0022 | 6/8 |
| joint-fp32 | 345 | 8.336 | 6.621 | 1.2399 | 1.2399 | 7/8 |
| joint-fp64 | 345 | 9.119 | 7.164 | 1.2765 | 1.2762 | 8/8 |
| draw0 | 0 | 1.248 | 1.263 | 0.9861 | 0.9860 | 1/8 |
| draw1 | 0 | 3.050 | 3.073 | 0.9934 | 0.9933 | 1/8 |
| unary | 0 | 2.133 | 2.145 | 0.9955 | 0.9955 | 2/8 |
| screen33 | 168 | 3.657 | 3.332 | 1.0952 | 1.0952 | 7/8 |
| prefix | 120 | 1.535 | 1.404 | 1.0956 | 1.0954 | 8/8 |
| outside | 0 | 2.520 | 2.529 | 0.9933 | 0.9934 | 3/8 |

Dense cases used 4,099 observations, six unary features, all 15 pairs,
25 draws and mixed precision unless indicated. `rank` is Spearman, `mi`
is adaptive mutual information, and `joint` uses both. `fallback` adds
Pearson to `joint`. `fixed` combines Spearman and fixed-width mutual
information. `pearson` uses Pearson alone. The other dense controls change
the joint precision or draw count. `unary` excludes pairs. `screen33`
screens four of six features on 2,049 observations across 33 draws.

The matched `prefix` and `outside` cases used the same 1,025 × 128 input.
The six active feature values appear at columns 0–5 and again at
38, 42, 47, 68, 87, 125. Limiting eligibility to the first six or sampling
six from all columns changed which physical keys fit the 1,650 modeled
slots. Ordered descriptors matched after remapping IDs, as did input
digests, projected scores, shuffle traces, maxima, hits, p-value digests
and decisions. The median within-pair ratio of prefix A/B to outside A/B
was 1.0985 for warm wall time, above one in 7/8 pairs. Physical IDs,
eligibility and planning still differ.

## Trade-offs and controls

The six recorded boundaries were compile, first analysis, warm analysis,
target update to a contiguous reversal, next analysis and close after
restoration. Warm used three calls after one discarded warmup. Compile
includes numeric input acquisition. Engine construction, fixture generation,
process launch, report traversal, verification and target restoration are
outside these clocks. The wrapper can retire its previous report during a
call. A worker's external report reference is released between timed calls.

Cold and replacement sums below add compile plus first, and update plus
next, respectively, **inside each worker**. They omit intervening work.
These sums, the prefix contrast, single-pair omissions and phase 10 review
are exploratory. Every sample remains in the main comparison.

- All seven opportunity cases favored B on first, warm, next and both sums
  in both execution orders on both clocks. Each of their warm medians
  remained above one when omitting any single pair.
- **Three-metric fallback cost.** First analysis had paired wall and CPU
  ratios of 0.9787 and 0.9790. The median paired wall penalty was 210 µs.
  Cold summed to 0.9794 and 0.9797, with B slower in 7/8. Warm and next
  each favored A in 5/8, with wall penalties of 189 and 120 µs. Next was
  0.9875 on both clocks and differed in direction by order. First and
  warm remained below one in both orders and all single-pair omissions.
- **Short controls.** Zero draws lost 7/8 warm and 8/8 next, with next
  at 0.9907 wall and 0.9906 CPU. One draw lost 7/8 warm and 6/8 first.
  Zero draws cannot exercise pair replay. Unary and outside showed small
  adverse warm medians. Near-unit fixed and Pearson ratios do not establish
  equivalence.
- **Setup and update.** Prefix compile and update each lost 7/8. The
  wall ratios were 0.9460 and 0.9438, CPU 0.9460 and 0.9435. The prefix
  cold and replacement sums still favored B at 1.0386 and 1.0923 wall.
  Joint compile lost 7/8, fixed compile 6/8. Screen33 update lost 6/8,
  at 0.9311 wall and 0.9308 CPU, with opposite directions by order.

## Variability and resources

The 24 serial workers included four validation processes. The timed phases
ran AB, BA, XY, BA, AB, BA, AB, YX, AB, BA. Each of four case rotations
occurred in opposite A/B orders. Both X and Y used wheel A. X/Y wall
ratios were below one in 12/14 warm cells in each control order, with
case medians 0.9882 and 0.9855. Cases sharing workers are correlated.
Two same-wheel pairs cannot define a noise threshold. Repeated calls
within a worker do not add independent pairs.

Keep the slow **10-B** worker in view. Its last six cases, from `mi`
through `joint-fp32` in that rotation, took 1.316–1.471 times the
respective other seven B workers' warm wall medians. Its fallback first
A/B ratio was 0.522. Its sampled wall intervals totaled 442.1 ms against
360.9–367.2 ms for the other B workers. Process CPU timing surrounds
wall timing and includes more clock overhead. Across 2,240 timed calls
CPU minus wall ranged from −67.708 to +11.380 µs, median +0.791 µs.
The clocks cover the same calls. Frequency, cache behavior, sibling
activity and background contention were unobserved.

Timed B peak RSS exceeded A in 7/8 pairs, with medians of 82,100 and
80,458 KiB respectively. X and Y medians were 82,204 and 82,150 KiB.
These process high-water marks include imports and all cases through
their checks. They cannot isolate an allocation change per case.

This evidence covers the specified installed Linux Core wheels, fixtures
and single-thread conditions. It establishes neither a general speedup
nor a causal explanation for the adverse controls. File ingestion,
accelerators, multithreading, statistical significance and release
qualification are outside the study.
