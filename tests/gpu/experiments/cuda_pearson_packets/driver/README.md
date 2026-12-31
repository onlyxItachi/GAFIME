# CUDA Pearson conformance driver

Linux sm_89, one absolute CUDA DSO path per process, API 1.1. The process
uses only declarations from `src/common/gafime_gpu_abi.hpp` and confirms
each symbol's origin with `dladdr`. The stock reference is
`3fa430e4574f223c90c76cd2130e3f2a8de59937`. There is no timing or ABI
extension. Keep compiler, payload, source and run hashes externally.

From the pinned checkout, with absolute paths to the driver folder and
a private output folder, build once under the workstation guard.

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -I src/common "$kit/probe.cpp" -ldl -o "$out/probe100"
```

For each guarded run use a fresh process and output files. Set `k` to
0 for stock or 1, 2, 4 for the corresponding private overlay. The argument
selects the expected device memory forecast only. The DSO determines the
algorithm. Set `mode` to `check`, `all`, `census` or `cap`. Enable the overlay
trace to check actual packet admission and fallback.

```bash
GAFIME_PACKET99_TRACE=1 "$out/probe100" "$dso" "$mode" "$k" \
  > "$out/$mode-$k.csv" 2> "$out/$mode-$k.trace"
```

Require exit 0, complete rows, and final PASS for every payload. Compare
the outputs excluding only the `peak,` records, which carry each payload's
different forecast. For example, in Bash after successful runs,

```bash
for k in 1 2 4; do
  cmp <(grep -v '^peak,' "$out/$mode-0.csv") \
      <(grep -v '^peak,' "$out/$mode-$k.csv") || exit 1
done
```

## Distribution census

`check` and `all` use the same record format. Both new modes keep the
same device header and follow it with `scope,100,MODE`. Double words use 16
lowercase hexadecimal digits representing the binary64 bits.

`census` tests 148 prefixes across 14 finite matrices, both profiles of
hidden, hot15, hot517, tie, miss, tail and wide. The FP64 overflow control
then runs separately using its original thresholds. For each prefix length
D from 1 through the fixture limit, sort the distinct host maxima of those
D draws numerically. Emit each value m followed by its next representable
neighbor toward positive infinity, even at m=1. Retain both entries where
one pair's upper threshold equals the next pair's lower threshold.

Each group of R thresholds uses the candidate IDs in the enclosing `case`
row, in that exact order. Four consecutive records describe one call.

1. `cut,D,begin,end,total,q...` gives a zero-based half-open interval into
   the ordered list of `total` thresholds for D and R raw words. Intervals
   partition [0,total) in order. The last group repeats the final threshold
   to fill any unused slots.
2. `counts,D,status,h...` gives the ABI status and R hit counts decoded
   from the returned p-values. The driver first checks the exact bits of
   `(double(h)+1)/(double(D)+1)` against the host count for every slot,
   including padding. It then checks `round(p*(D+1)-1)` against h.
3. `p,cut,D,p...` records all R returned p-value words.
4. `score,cut,flags,v...` records all W resident score words after the call.
   The driver also rechecks candidate IDs, ranks, columns and flags.

Each `coverage,maxD,calls,real_slots,padded_slots` summarizes one fixture.
Let B be the sum of its `calls` field across all 14 rows. The expected
stdout line count is 99 + 4B. There are B + 3 significance calls, of which
B + 2 qualify for packets, and 62 successful forecast queries including
60 eligible queries. Even if every maximum differs, B is at most 1,226.

For offline replay, use the first D values of `model-max,implicit`. Count
values at least as large as each q, then compare every raw p-value and
decoded count. Subtracting the counts at m and its successor recovers
the multiplicity of m. These multiplicities must sum to D. The calls test
the inclusive distribution for each prefix. They do not establish the
order of draws within one call or expose individual device null scores.

## Capacity and reduction boundaries

`cap` uses the same 12 matrices on every payload, including stock.

* For each reference width b in 1, 2, 4 the `cap-at` FP64 matrix uses
  n = 2²¹/b − 1 and `cap-over` uses the next n. Both have W=R=D=1.
  Inputs at zero-based row i are `((i % 17)-8)/8` and
  `(((37*i+5) % 23)-11)/8` in floating arithmetic. On a payload with
  K=b, the reservation 8K(n+1) equals exactly 16 MiB for the first
  matrix and exceeds it by 8K bytes for the second. Apply the actual K
  to every size. The full K is reserved even for one active draw.
* `nonfinite` uses X=(0,1,2), Y=(NaN,1,0) in mixed and FP64. Every
  bijection leaves exactly two distinct finite pairs. Their centered
  arithmetic is exact and absolute correlation is 1. These requests
  must fall back. For these and the six capacity cases the driver tests
  the sole maximum and its successor separately with the census format.
  The explicit bijection control uses the exact maximum as threshold.
* `width` uses n=263, D=5 and R=W=256 or 257 in both profiles. Candidate
  IDs run from W−1 to zero. Original thresholds are checked on implicit
  and explicit calls. A second implicit call supplies a full-width
  `threshold,ladder,5,q...` vector with no padding. Slot j uses maximum
  number floor(j/2) modulo 5, moved one step higher on odd j, negated
  when bit 1 of j is set. The following counts, p and score rows have
  the same meanings as in the census. Both widths keep K-bank scratch.
  A fused single-block postprocess limited to 256 reports must use its
  ordinary postprocess at W=257. Verify this distinction in route traces.

Expect 195 stdout lines including 36 successful calls, 48 resident checks
and 36 forecast rows. For K=1,2,4 respectively, 18,14,10 calls and
36,28,20 of the 72 successful forecast queries qualify for packets.
All explicit controls, nonfinite targets and over-budget requests have
zero extra device bytes. Check that the trace agrees with these decisions.

## Original controls and common records

* `all` expects 15 matrices and 270 lines including 73 successful p-value
  calls, 6 rejected calls, 102 score checks, 23 host maximum vectors and
  49 forecast rows. Of the 73 successes, 50 qualify for packets, 15 use
  explicit bijections, four alternate repeated rows with bijections, and
  four request graphs. `check` omits both 4099×32 matrices and expects
  250 lines, 69 successes and 48 eligible calls.
* `case` gives profile, fixture, n, w, total draws, chunk count and reported
  candidate IDs in caller order. Descriptors are rotated left by three in
  the tail, wide and width cases. Two-chunk plans put the first descriptor in its
  own chunk. `score` gives phase, public graph flag and all signed score words.
  `p` gives phase, draws and corrected p-value words. Rejections include
  status. Every significance call also checks resident scores, including
  after a bad final offset. Observation and p-value spans overlap by all
  but one slot in the alias tests. The original resident target is replaced
  and restored through the API on the same handle.
* `model-max` contains **host** maxima. The model explicitly replays the
  T256 lane order, FMA, tree and original cached moments. Only repeated
  gathers refresh moments. Every reported threshold uses the absolute
  maximum across the full family, including unreported candidates. The
  n=9 case also supplies adjacent cutoffs, n=15 pins the cached norm and
  n=517 pins zero hits in 25 draws. At n=2, opposite finite FP64 extrema
  give infinite variance against a zero target. The native finalizer gives
  NaN before its constant-axis branch. All null scores map to minus infinity,
  so supplied zero and NaN thresholds yield 1/6 and 1. The host checks the
  NaN class. Payload comparisons and resident rechecks preserve raw words.
* `peak` gives phase, draws, execution forecast, permutation forecast and
  expected packet scratch in bytes. Each query repeats. Fixed report sizes
  avoid growth transitions beyond the initial allocation. Stock permutation
  storage adds 12 bytes per report and 8 bytes for the maximum. Eligible
  overlays add K·(n·storage_bytes + 8w) transient bytes. The execution query
  after significance must exclude these temporaries. These are device
  forecasts only. Pinned host staging and runtime resources are outside them.
* The public API exposes no per-draw null scores or route indicator for
  significance. A passing run checks final decisions and state. Consult
  the separately retained overlay trace to establish which calls ran packets.
  The execute graph flag confirms a graph launch and can include first capture.
