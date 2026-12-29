# Compact column ranks in installed Core analysis

The archive covers 240 workers in 30 comparisons. Every comparison has four complete pairs.

| Arm | Exact development source | Column policy |
|---|---|---|
| C | `6c0c11837700bbb753cc9c8e59475f8ccb6d050d` | Compact, expand before use |
| PH | `51529db7509b4986687c4bc6e70589b04a15a4b4` | Typed |
| D | `5884a7b621b497990ef4325939469c7072ec5a5f` | Short direct, long expansion |
| E | `43d8dd1a3607aeadd1e7c8f9024afd67e90d3340` | Ordered direct candidate |

PH uses the [known midrank mean](../v1.1-midrank-installed/README.md).
C stores selected spill columns as doubled zero-based u32 ranks in mixed
and FP64. Targets retain their original profile. A full source rank slot
can follow complete column coverage. D reads codes directly through
300,079 rows and uses a fresh binary64 expansion above that limit.
The independent PH/E comparison uses the ordered direct candidate. Its
raw launcher label D is disambiguated by source and wheel in this panel.
See the [ordered leaf study](../v1.1-midrank-pairs/README.md) for the
separate component experiment.

E used a fresh Git archive and Cargo workspace on tmpfs. Its recorded
source tar SHA-256 is
`db7dbe8ab287d898b1947b065de942f095e032679f767f4c86df1fb9dd8bbc9f`.
Compilation excerpts show the same logical `$WORK/run/clean/wheel-…/project`
prefix for all four arms. E's ephemeral checkout path and other local
prefixes are redacted. Original log digests refer to the unmodified logs.

## Paired installed timings

Warm ms are medians of four fresh-process medians of three public compiled
calls following first use and one additional warm-up. Each ratio is the
median of four within-pair base/trial ratios. Above one favors trial. Wins
count strictly shorter trial warm calls. Eager and after-update ratios
use independent API boundaries in those same processes. No cross-panel
ratios are inferred. The replay also returns each warm pair, ratios by
first arm, compilation, first call, target update alone and process clocks.
Each process's maximum RSS includes the off-clock oracle.

| Base/trial | Case | Rows | Base ms | Trial ms | Warm ratio | Wins | Eager | After update |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PH/C | seed-in | 233,008 | 90.265 | 93.005 | 1.0047 | 2/4 | 1.0072 | 0.9538 |
| PH/C | seed-out | 233,009 | 149.680 | 91.391 | 1.6224 | 4/4 | 1.5013 | 1.6515 |
| PH/C | axis-in | 233,009 | 99.726 | 90.617 | 1.0343 | 4/4 | 1.0068 | 0.9576 |
| PH/C | axis-out | 233,010 | 170.660 | 90.335 | 1.9124 | 4/4 | 1.7326 | 1.9626 |
| PH/C | mean-in | 300,079 | 386.425 | 136.604 | 2.8289 | 4/4 | 2.8222 | 2.8496 |
| PH/C | mean-out | 300,080 | 406.896 | 143.553 | 2.8233 | 4/4 | 2.7388 | 3.0207 |
| PH/C | last-source | 349,513 | 461.244 | 188.136 | 2.4480 | 4/4 | 2.4740 | 2.5861 |
| PH/C | no-source | 349,514 | 488.063 | 270.949 | 1.7937 | 4/4 | 1.7722 | 1.8549 |
| PH/C | partial | 350,115 | 654.641 | 501.628 | 1.3295 | 4/4 | 1.2734 | 1.2988 |
| PH/C | fp32 | 233,010 | 85.660 | 86.839 | 0.9880 | 2/4 | 1.0128 | 0.9373 |
| PH/C | wide-rank | 233,000 | 95.269 | 49.725 | 1.9184 | 4/4 | 1.7251 | 2.0022 |
| PH/C | wide-joint | 215,075 | 146.457 | 66.283 | 2.1516 | 4/4 | 1.6364 | 2.2313 |
| C/D | wide-rank | 233,000 | 53.592 | 45.947 | 1.1327 | 4/4 | 1.1124 | 1.1423 |
| C/D | wide-joint | 215,075 | 70.812 | 59.419 | 1.2120 | 4/4 | 1.0973 | 1.1164 |
| C/D | mean-in | 300,079 | 145.248 | 135.099 | 1.0195 | 2/4 | 1.0344 | 1.1159 |
| C/D | mean-out | 300,080 | 141.457 | 137.544 | 1.0353 | 3/4 | 1.0113 | 1.0052 |
| PH/D | prefix | 256,000 | 37.244 | 31.268 | 1.1312 | 4/4 | 1.1279 | 1.2163 |
| PH/D | tail | 256,000 | 83.090 | 32.008 | 2.5857 | 4/4 | 1.9372 | 2.6406 |
| PH/E | seed-in | 233,008 | 90.613 | 94.030 | 0.9786 | 2/4 | 1.0003 | 1.0051 |
| PH/E | seed-out | 233,009 | 157.582 | 97.170 | 1.6071 | 4/4 | 1.5035 | 1.5590 |
| PH/E | axis-in | 233,009 | 98.487 | 93.780 | 1.0578 | 4/4 | 1.0881 | 1.0444 |
| PH/E | axis-out | 233,010 | 183.048 | 86.935 | 2.0411 | 4/4 | 1.8544 | 1.9743 |
| PH/E | mean-in | 300,079 | 395.282 | 138.928 | 2.8558 | 4/4 | 2.6328 | 2.7710 |
| PH/E | mean-out | 300,080 | 460.815 | 129.535 | 3.3426 | 4/4 | 2.8269 | 2.9675 |
| PH/E | last-source | 349,513 | 480.116 | 180.932 | 2.7176 | 4/4 | 2.5016 | 3.1062 |
| PH/E | no-source | 349,514 | 479.509 | 265.864 | 1.8016 | 4/4 | 1.7323 | 1.8827 |
| PH/E | partial | 350,115 | 670.818 | 507.068 | 1.3413 | 4/4 | 1.2865 | 1.2968 |
| PH/E | fp32 | 233,010 | 82.274 | 81.807 | 0.9891 | 1/4 | 1.0087 | 1.0389 |
| PH/E | wide-rank | 233,000 | 99.177 | 45.169 | 2.1957 | 4/4 | 1.7721 | 2.2964 |
| PH/E | wide-joint | 215,075 | 136.966 | 56.964 | 2.3552 | 4/4 | 2.0252 | 2.4210 |

Warm paired ratios at or below one occurred in PH-C fp32, PH-E seed-in, PH-E fp32.

These local Linux x86-64 wheels retain a development package version of
1.0.0. Source, tree, wheel and loaded binary hashes distinguish them from
published artifacts. The shared host, four pairs per cell, changing
frequency and scheduling noise limit interpretation. Timing cannot
identify a cache hit or establish a universal threshold.

## Workloads and controls

All use a unary family, Spearman, seed 201 and 25 permutations with two
Rayon workers unless stated. MI uses 96 configured bins. Inputs use
NumPy 2.5.5, CPython 3.15.3 and Polars 2.2.0. The build receipts record
rustc 1.100.1. PH/C compares storage policies, C/D isolates the direct
candidate in four cells and PH/D checks sparse selection.

* Six-column inputs are Gaussian with a noisy two-column product target.
  Mixed seed-in/out bracket capacity for source ranks. Axis-in/out add
  adaptive MI and bracket coverage of the sixth column. FP64 mean-in/out
  straddle the exact regrouping bound. Mixed last-source/no-source add
  fixed MI. Partial uses mixed with adaptive MI, one infinite and one NaN
  feature entry in different columns, one worker and nine draws. The
  FP32 joint case is a negative control for binary64 changes.
* Wide-rank uses mixed, wide-joint uses FP64 with adaptive MI. Both
  score twelve tied integer columns. The target includes both signs of
  zero. Two sparse mixed controls mirror columns 0,1,2,3 into 8,7,11,9.
  Prefix limits the candidate input to four. Tail shuffles all twelve
  before selecting four. Both score the same vectors in the same order.
  Extra header slots can consume planned capacity even when the unscored
  columns never allocate rank vectors. See the archived plan's
  `capacity` function for its assumed 24-byte table and 80-byte slots.
* Each pair runs trial first in rounds one and four, base first in rounds
  two and three, within one workstation guard. Workers use logical CPUs
  2 and 3 and a one-entry analysis cache. The driver compares eager and
  compiled returns, reversed-target replacement against fresh analysis
  and restoration of the original target. An off-clock handle with
  significance disabled independently shuffles and reanalyzes every draw,
  checking inclusive maxT p-values by candidate and metric. This uses
  the same engine. No bootstrap stability or independent arithmetic
  implementation was measured.

## Replay

From the repository root, Python 3.11+ and the standard library suffice.

```sh
python3 -IB docs/evidence/v1.1-compact-installed/replay.py
python3 -IB tests/release_measure/test_compact_installed.py
```

Use `--inputs` with NumPy 2.5.5 to regenerate seed-201 fixture hashes.
[workers.json.xz](workers.json.xz) has SHA-256 `9b123da2be8e52873d4a561c33f39ab58ed8a4366006af338d4cca1a81e9fc27`.
The [verifier](replay.py) checks out-of-band digest pins for existing
measurement helpers, plans against each arm and its driver fingerprint,
normalized build receipts, guard windows, process uniqueness and timing
bounds. It requires exact input, score, report, warning and oracle agreement
across every repeat of a case, including across panels. Mirrored cells also
match on numeric scores, reversed scores, inputs, draw maxima and counts.
Their IDs and warnings can differ.

The packet retains the launchers and drivers as inert text under `scripts`,
plans under `sweeps`, original and projected worker digests, timers and
selected guard fields. Local roots were normalized and process and machine
identities replaced by digests. This replay checks archived evidence. It
does not execute packed code, rerun the wheel, reconstruct individual scores
from hashes or authenticate the original machine independently.
