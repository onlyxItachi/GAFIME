# Reusing finite pair membership in installed Core analysis

**The mixed fallback ran faster on B in all eight warm process pairs.**
The median within-pair A/B wall ratio was **1.1753**, ranging from 1.1602
to 1.2236. Separate arm medians were 9.809 and 8.220 ms. The primary
workload combines Spearman, adaptive mutual information (MI) and Pearson
on 4,099 rows, six features, 21 candidates and 25 permutation draws.

[All cases, both clocks and worker totals](RESULTS.md) ·
[Offline verification and provenance](REPRODUCE.md)

## What changed

Study `pb30a` compares A `211055ac5c4e` with its direct child B
`d0ebc67f65bd`. In the previous `pair30a` study, the current A was the
candidate. That earlier comparison started at `d1238961f149`. Its
three-metric fallback favored the candidate in 3/8 warm pairs, with
a median A/B ratio of 0.9806. The wheel binding and fallback proof
join at `211055ac5c4e`. These are separate experiments with different
controls and timings. There is no direct comparison between the oldest
and newest revisions here.

Both arms already retain orders for complete directed pairs within a
permutation run. When only ranks or adaptive labels are needed, both can
skip rebuilding a product. Adding Pearson, R² or fixed-width MI requires
the typed product on every draw. In B a previously published order for
that same product certifies that finite filtering preserved every row.
Adaptive MI can use the existing slices, avoiding two temporary vectors.
Standalone Spearman can skip scanning both slices for finite values.
Constancy tests and reductions remain. No score is cached for reuse on
another target.

## Warm compiled analysis

Each worker discarded one warmup after the first analysis and recorded
three more calls. Each time below is the median of eight worker medians
in milliseconds. Each A/B is the median of the eight within-pair ratios.
Values above one favor B. Wins count strictly shorter B wall times.
The cap counts repeated directed keys on schedules requiring values,
assuming successful reservations and publication. It bounds eligible
descriptors per original permutation run. Runtime hits were unmeasured.

| Case | Membership cap | A wall ms | B wall ms | Wall A/B | CPU A/B | B wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rank | 0 | 5.250 | 5.235 | 1.0069 | 1.0069 | 6/8 |
| mi | 0 | 6.728 | 6.643 | 1.0149 | 1.0151 | 6/8 |
| joint | 0 | 7.321 | 7.142 | 1.0209 | 1.0207 | 6/8 |
| fallback | 345 | 9.809 | 8.220 | 1.1753 | 1.1751 | 8/8 |
| fixed | 345 | 10.841 | 10.196 | 1.0654 | 1.0653 | 8/8 |
| pearson | 0 | 1.526 | 1.512 | 1.0055 | 1.0055 | 5/8 |
| rank-value | 345 | 6.977 | 6.373 | 1.0962 | 1.0962 | 8/8 |
| mi-value | 345 | 9.313 | 7.698 | 1.2049 | 1.2049 | 8/8 |
| fallback-fp32 | 345 | 8.742 | 7.201 | 1.2154 | 1.2157 | 8/8 |
| fallback-fp64 | 345 | 9.892 | 8.239 | 1.1979 | 1.1979 | 8/8 |
| draw0 | 0 | 1.293 | 1.282 | 1.0064 | 1.0063 | 6/8 |
| draw1 | 0 | 3.183 | 3.137 | 1.0190 | 1.0190 | 6/8 |
| unary | 0 | 2.394 | 2.360 | 1.0148 | 1.0150 | 7/8 |
| screen33 | 168 | 4.060 | 3.664 | 1.1099 | 1.1099 | 8/8 |
| prefix | 120 | 1.685 | 1.538 | 1.0977 | 1.0979 | 7/8 |
| outside | 0 | 2.672 | 2.674 | 0.9993 | 0.9994 | 4/8 |

- `rank` measures Spearman, `mi` adaptive MI and `joint` both. Their
  345 repeated keys each could use the earlier product bypass in both
  arms. `pearson` has no order payload. These controls help interpret
  small changes where the new shortcut offers no expected savings.
- `fallback` adds Pearson to `joint`. `fixed` combines Spearman and
  fixed-width MI. Only its Spearman step can avoid scanning. `rank-value`
  combines Spearman and R², `mi-value` adaptive MI and Pearson.
  The remaining timed cases use the fallback metrics.
- Dense cases use the primary shape and mixed precision unless a suffix
  changes precision or draw count. `unary` excludes all pairs. `screen33`
  selects four of six features for pairs on 2,049 rows and 33 draws.
  Across the draws the model admits 198 occurrences of 30 directed
  keys, versus 375 of 30 on dense cases with order payloads and 25 draws.

## Matched sparse control

`prefix` and `outside` used the same 1,025 × 128 matrix. Six active
columns appear at IDs 0–5 and again at 38, 42, 47, 68, 87, 125.
Changing feature eligibility moves all 150 selected pair occurrences
inside or outside 1,650 reserved keys. Normalized draw schedules,
input hashes, projected scores, shuffle traces, maxima, hits, p-value
digests and decisions matched. Both schedules visited 13 subsets.

The within-pair ratio of prefix A/B to outside A/B for warm wall time
had median 1.0788, above one in 6/8 pairs. This exploratory contrast
retains differences in physical IDs, screening and planning. Outside
warm results split by order at 1.0192 and 0.9828. Outside **next**
analysis favored B in 3/8 pairs at 0.9896 and update plus next in
2/8 at 0.9977. These controls cannot establish equivalence.

## Other endpoints and adverse results

The six public calls were compile, first analysis, warm analysis,
update to a contiguous reversed target, next analysis and close after
restoration. The planned cold and replacement sums add compile plus
first and update plus next within each worker, omitting intervening
work. Compile includes numeric input acquisition. Fixture generation,
engine construction, launch, report verification and restoration are
outside these clocks. The compiled handle retains its matrix and may
retire its prior report during a call. The timing loop releases the
external reference before the next call.

- Primary first and next wall ratios were 1.1948 and 1.2077. Cold and
  replacement sums were 1.1773 and 1.1952. All four favored B in 8/8
  pairs. The primary median paired B minus A warm difference was
  −1.458 ms. Run-order ratios were 1.1673 (AB) and 1.1966 (BA).
  Omitting any single pair gave 1.1729–1.1777.
- All eight cases with a positive cap favored B on first, warm, next
  and both sums in both execution orders on both clocks by the paired
  medians. Individual pairs varied. Prefix first and its cold sum
  each favored B in 5/8. Prefix compile, update and close wall ratios
  were 0.9804, 0.9546 and 0.9252, with B faster in 4, 2 and 3 pairs.
- Pearson update was 0.8103, a paired penalty of 15.3 µs, and update
  plus next 0.9962. Unary compile was 0.9278, first 0.9995 and cold
  0.9984. One-draw cold was 0.9951 and fixed close 0.9515.
  On very short calls clock overhead can be material.

## Variability and scope

The timed sequence was AB, BA, XY, BA, AB, BA, AB, YX, AB, BA.
Each of four case rotations occurred in both A/B orders. X and Y used
wheel A. Their primary warm X/Y wall ratios were 1.0067 and 0.9992.
Across cases the two same-wheel pairs ranged from 0.9683 to 1.0340
and from 0.9710 to 1.0716. Eight adjacent process pairs share one
host and time window. Cases within workers are correlated. Two
same-wheel pairs cannot set a noise threshold. Every sample remains
in the comparison, including warm ratios as high as 1.3632 for fixed
and 1.3190 for outside.

Process CPU timing surrounded the wall interval on each of 2,560 calls.
CPU minus wall ranged from −26.922 to +8.989 µs, median +0.859 µs.
CPU time was shorter on 89 calls. The clocks measure the same executions.
Frequency, sibling activity and ambient contention were uncontrolled.
Median timed process peak RSS was 82,226 KiB on A and 82,202 KiB on B.
B was higher in 3/8 pairs. X and Y medians were 82,140 and 82,108 KiB.
These high-water marks include imports and all cases. They cannot
measure a change in transient allocations on one call.

This is evidence for the two installed Linux Core wheels, these fixtures
and single-thread conditions. It does not isolate one instruction or
establish a general speedup, a significance level for timing, performance
on other platforms or release qualification.
