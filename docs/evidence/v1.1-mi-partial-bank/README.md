# Adaptive MI with one active bank

**Keep J3.** A guarded FP32 shortcut saved 5.39% at the labels boundary
on ten reserved dense inputs. In installed Core analysis, none of the three
designated cases cleared the two-window criterion. Their paired warm savings
ranged from 1.02% to 1.92%. The shortcut remains an experiment. The archive
contains the tested change for inspection and leaves the runtime unchanged.

## Installed decision

The trial required **at least two** designated cases to meet all four conditions.
Each case needed more than 2% median warm wall savings in **each** window,
positive warm process CPU savings in each window, a positive pooled median
for each wheel start order, and at least six wins across eight quartets.
These diagnostic thresholds were set before timing. Only one of the six
individual wall medians exceeded 2%.

| FP32 with seven draws | Warm wall, first | Warm wall, second | CPU, first | CPU, second | Warm wins | Eligible observed | Eligible null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rank96 | +0.59% | +1.83% | +0.60% | +1.83% | 6/8 | 14/24 | 168/168 |
| cat96 | +1.13% | +2.38% | +1.10% | +2.38% | 6/8 | 14/24 | 168/168 |
| cat64 | +1.02% | +1.24% | +1.02% | +1.23% | 7/8 | 20/24 | 168/168 |

Eligibility uses an off-clock reconstruction of the initial target and each
shuffled target, counting each seed once. The two 96-bin inputs share every
adaptive joint table. One uses unique ranks and the other uses their exact
96-category coarsening. They exercise different input processing costs.
All three cases admitted every modeled null table. Poor reach in the null
loop therefore seems unlikely to explain the small installed differences.

The one-extra-row control improved by 1.11% despite missing the shortcut
entirely. FP64, which kept J3, improved by 2.62%. Mixed lost 1.77% overall
and changed sign by starting wheel. These controls limit attribution.
The strongest consistent positive result came from a constructed 16-bin
tie, with eight wins and a 2.05% median saving. It was specified as a
decision check and is outside the three-case performance rule.

## From the first pilot to the wheel

J3 reuses a term within an ordered pair of exact integer marginal counts.
Adaptive tables with 16 through 96 occupied bins per axis and at most two
positive populations on each axis have at most four such pairs. Each
pair has 64 slots. Every lookup checks the full count. Both J3 and the
experiment add one term per positive cell in the original row-major order.
They preserve direct integer casts, the correction and the zero clamp.

**Pilot A** repeated the [87 earlier tables](../v1.1-mi-terms/README.md).
It compared the J2 scalar arm A, the J3 arm J, four precomputed marginal
products P, a folded slot index X, a one-bank shortcut B and an observed
small-count prefix E. Ratios below are J time divided by candidate time.
Each cell is the median across fixtures of four process medians, each
from six matched rounds.

| Pilot A, 15 dense uniform inputs | J/P | J/X | J/B | J/E |
| --- | ---: | ---: | ---: | ---: |
| Joint FP32 | 1.0940 | 0.9961 | 1.3249 | 0.8536 |
| Labels FP32 | 1.0287 | 0.9994 | 1.0931 | 0.9358 |
| Joint binary64 | 0.8610 | 0.9247 | 1.2324 | 0.7788 |
| Labels binary64 | 0.9483 | 0.9766 | 1.0760 | 0.9216 |

The joint boundary begins with a completed table. Labels includes creating
and filling that table. Both include scoring. Neither includes sorting,
target management, resampling or the public API. On the stride-64 collision
case, X reduced 256 term evaluations to 16, yet J/X fell from 2.0017
at the FP32 joint boundary to 1.0133 with labels. The dense advantage of
B also coexisted with a loss on ten sparse FP32 label cases, J/B 0.9713.
On the partially shuffled 96-bin input 80, J/B was 0.87315.

**Pilot B1** kept A, J and B, isolated the shortcut in a separate helper
with a bounded iterator T or the exact active slice S, and tested G.
G reuses the two uniformity flags from classification. With one positive
population on each axis it evaluates a single marginal product and uses
one 64-slot cache. FP32 additionally samples four eight-cell strips at
offsets ⌊i × (cells − 8) / 3⌋ for i from 0 through 3. Every strip
needs at least seven occupied cells. A failed sample returns to J3.
The sample is a cost heuristic. Uniform integer populations establish
that the product is common. The separate helper can add stack usage
while the caller remains live.

B1 repeated the 87 inputs and reserved 26 more. Ten dense rectangles and
squares yielded J/G of **1.05702** in FP32 labels with 222/240 wins and
**1.03568** in binary64 with 220/240 wins. The corresponding joint ratios
were 1.26464 and 1.17312. In this pilot binary64 used the unguarded shortcut.
Four reserved binary64 cases took over 2% longer in every process.

| B1 ID | Shape | J/G labels | G slower | G wins / 24 |
| --- | --- | ---: | ---: | ---: |
| 102 | 64-bin permutation layers | 0.96647 | 3.47% | 2 |
| 104 | 24-bin diagonal | 0.95222 | 5.02% | 2 |
| 105 | 48-bin diagonal | 0.95608 | 4.59% | 0 |
| 106 | 96-bin diagonal | 0.97140 | 2.94% | 4 |

The three diagonals have new label orders but reproduce the joint tables
of 38, 56 and 74. Only 23 reserved joint tables were new. Binary64 also
crossed that adverse limit on repeats 23, 56 and 74. No FP32 labels
case crossed it. FP32 lost on reserved cases 96 and 104 at 0.99233
and 0.99751. Both bypassed the shortcut. The unchanged B source on
input 80 now gave 1.01899. Surrounding implementations, binary layout,
time and panel changed together. The reversal prevents a causal claim
about the guard or an individual instruction.

The installed experiment therefore retained J3 in mixed and FP64 and
tested just the guarded FP32 path. Fixed normalized MI bypasses it.

## All installed cases

Each quartet uses four consecutive fresh processes. A and a denote the
same J3 wheel, B and b the same G wheel. Every four-quartet window uses
ABba, BAab, abBA and baAB. Each seed sees both starting wheels. Each
process ran on logical CPU 2 with one Rayon worker. The comparison uses
the median warm time per process, the mean of the two processes for each
wheel within a quartet, then the median paired percentage
100 × (1 − G/J3). Positive favors G. J3 and G milliseconds are separate
medians, so the paired percentage can have a different sign.

| Case | J3 → G warm ms | Warm % | Wins | First % | After target change % | Eager % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rank96 | 22.409 → 22.189 | +1.18 | 6/8 | +0.89 | +1.32 | +0.55 |
| cat96 | 9.002 → 8.904 | +1.92 | 6/8 | +1.18 | −0.06 | +0.17 |
| plus1 | 22.561 → 22.432 | +1.11 | 6/8 | +1.47 | +0.28 | +0.64 |
| cat64 | 3.888 → 3.808 | +1.02 | 7/8 | +1.74 | +1.55 | −0.75 |
| tie16 | 0.276 → 0.269 | +2.05 | 8/8 | +2.70 | +2.07 | +2.73 |
| mixed | 23.926 → 23.830 | −1.77 | 2/4 | −5.83 | +2.15 | +0.10 |
| fp64 | 24.174 → 23.056 | +2.62 | 4/4 | −0.48 | +1.31 | −2.01 |
| fixed | 4.092 → 4.100 | −0.57 | 1/4 | −2.38 | +3.86 | −7.63 |
| rect | 2.233 → 2.227 | +0.15 | 2/4 | +3.79 | +1.09 | −2.88 |
| plus33 | 9.303 → 9.400 | +0.74 | 3/4 | +1.41 | +1.81 | +7.85 |
| holes16 | 0.427 → 0.422 | +1.44 | 4/4 | +0.26 | +0.40 | +3.11 |
| thirdy | 4.012 → 4.006 | +0.07 | 2/4 | −0.23 | −0.01 | −3.98 |
| diag96 | 2.562 → 2.528 | +0.96 | 2/4 | −2.50 | −0.54 | −4.65 |
| partial96 | 2.592 → 2.577 | +0.72 | 3/4 | −3.41 | +0.26 | −8.35 |
| layers64 | 1.061 → 1.070 | −1.31 | 1/4 | −6.33 | +3.75 | −0.15 |
| trap64 | 1.061 → 1.067 | −0.59 | 2/4 | +3.16 | −1.16 | −3.73 |
| gap64 | 1.067 → 1.062 | +0.49 | 2/4 | −3.61 | +1.82 | +0.85 |
| rounded | 1.249 → 1.252 | −0.02 | 2/4 | +0.76 | −0.74 | +0.85 |
| alias24 | 0.138 → 0.137 | +0.76 | 3/4 | +1.79 | +0.36 | −2.78 |

G won 66/96 warm quartets, 49/96 first calls, 62/96 analyses after
replacement and 49/96 eager calls. No case lost more than 2% on the warm
median for both starting wheels. The rounded control ranged from −33.98%
to +22.12% across quartets. The sparse trap passed the sample with 960 of
4,096 cells occupied and lost 0.59%. Its complement rejected with 3,136
occupied cells and gained 0.49%. Keep both outcomes and every outlier.
These synthetic cases carry no deployment weights.

## Correctness and scope

The pilot gates compared raw sums before the clamp and final score words,
including 308 shared counter challenges plus 44 and 52 additional checks
respectively. Both u32 and u64 counts were checked. Only u32 was timed.
Each pilot used four processes and six rotated rounds per job. The 8,352
and 10,848 matched rounds retain the first call and the complete subsequent
batch for all six arms. The first B extraction stopped on a checkout pin
before compilation. B1 verified the newer evidence commit and extracted
the same implementation blobs. The initial wheel candidate's Clippy run
rejected two test iterators. The follow-up changed only those iterators.
The recorded CPU suite then passed 299 tests with 11 ignored, and Clippy passed.

The installed gate used two processes, one per wheel, and 64 case/seed pairs.
For each target it checked standalone MI, exact score words and order,
candidate identities, counters, public report digests, restoration and
eager agreement. For draw cases it replayed all shuffled targets on a
separate handle with significance disabled. Per wheel this yields 392
null families. The adaptive census covers 2,928 observed and replayed
tables per wheel, including the optional control inputs. The gate retained
the full score vectors and compared them with a separate ordered calculation
using integer midpoint labels and the same system math library.

The 2,048-row tie has equal marginals. Counts 68 and 4 map to the same
slot. A second feature reproduces the first feature's observed table in
the first null draw, including cell order. All four seeds had zero strictly
larger maxima and one equality. The inclusive p-value 2/8 missed the 1/8
threshold. Replacing the target with that shuffle gave the second feature
zero inclusive hits and a passing decision at 1/8.

The 384 fresh timing processes used six unary candidates, explicit Core,
one repeat without bootstrap and no resident cache. Each measured seven
warm analyses with draws or eleven without, after a first call and one
warm-up. The first eight cases in the table use seven draws. The others
use zero. The 96- and 64-bin main cases have 73,728 and 32,768 complete
pairs. The 73,729- and 73,761-row offsets cannot have uniform 96-bin
marginals. The [earlier installed result](../v1.1-mi-terms-installed/README.md)
at 73,761 rows compared J3 with J2 in mixed precision. It cannot establish
the benefit of this FP32 shortcut. The eight optional extra controls
passed preflight and received no timing window.

Each timed worker matched the gate on both targets. Timers stop at public
return, excluding imports, input generation, validation and lazy traversal.
Internal branch counts and private maxT scores were not instrumented.
The saved raw sums come from the independent installed reference or the
pilot checks. The replay can check correction and clamp from those sums
and reconstruct maxT from public replay scores. It does not repeat the
engine execution, reconstruct installed inputs from hashes, or independently
certify the math library. All performance evidence comes from one Linux
x86-64 host with an AMD Ryzen AI 9 HX 370, Rust 1.100.1 and LLVM 23.1.5.
The installed workers used CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0.

## Source and replay

| Role | Development revision |
| --- | --- |
| Scalar J2 | `33bca97818923b6eeef213357bcf24612301e52c` |
| J3 pilot source | `7b6eda36f5001e3bce23cbe03cf7c81e0baae710` |
| J3 installed reference | `0e8e9d4beac2d8f0e9939c612f4c517a2da3e17b` |
| J3 patch base | `b31d3ede6f93861a3c39b1a9d8f9dce916723078` |
| G before test cleanup | `67cf6ff79646dfcc2fdba228d5d6909ae9b77a6e` |
| G installed trial | `f9265a68da1d9b1ed595c63835161fb015faf03c` |

The reference wheel is the one in the earlier 400-worker study. Between
its source and the patch base only test code differs under the relevant
implementation paths. The trial changed one Rust module. The archive
includes the exact base module, a one-file patch, the pilot Rust inputs,
the installed worker, protocol text, build identities, raw observations
and receipt hashes. Inspect the candidate without applying it. Replay
uses Python 3.10 or later with only the standard library. From the repository
root run

```bash
study=docs/evidence/v1.1-mi-partial-bank
python3 -IB "$study/replay.py" --siblings docs/evidence
python3 -IB tests/release_measure/test_mi_partial_bank.py
python3 -IB "$study/replay.py" --list
python3 -IB "$study/replay.py" --emit fp32.patch
python3 -IB "$study/replay.py" --emit installed.md
python3 -IB "$study/replay.py" --json
```

Omit `--siblings docs/evidence` to replay the packet alone. That option
also checks all 87 shared joint payloads and the J3 wheel identity against
the two preceding archives. The reader rebuilds the trial module in memory
and verifies the three shared helper bodies against B1. It validates
pilot receipt chains, raw timing order, call counts, tag collisions,
classification, installed score words, strict hits, equalities, inclusive
p-values, decisions, clock summaries and the predeclared outcome.

[records.json.xz](records.json.xz) contains canonical JSON under XZ.
Its SHA-256 is `4019a0597313a3c2fd09ea7623cf286ee5392024e82a63c7b9415d130b01e4ea`.
Repeated pilot joints and matching installed results are stored once.
The public projection replaces process IDs with ordinals and expresses
worker start and finish relative to the guard's opening UTC second.
The original output hashes and separate projection hashes are retained.
The archive omits wheels, executables, assembly, private paths, full host
logs and derived summary CSVs. Hashes bind this capture and allow comparison
with originals. They cannot authenticate a new run or establish portability
of the timing results.
