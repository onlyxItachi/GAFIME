# A single missing pair at the Core Spearman cutoff

All six installed Core workers gave the same decisions for two unary
predictors. The first used **300,080** pairs. A NaN in the second left
**300,079**. Reusing full-population ranks after dropping the missing pair
would change the first target's nominal Spearman decision.

| Compiled target | Absolute top | Signed Spearman top | Draws reaching the cutoff | Inclusive p | Signal at 0.05 |
|---|---:|---:|---|---:|---|
| A | 0 | 0 | draw 0 only | 2/34 | no |
| B | 1 | 0 | none | 1/34 | yes |
| A restored | 0 | 0 | draw 0 only | 2/34 | no |

Each worker tested Spearman alone and together with fixed-width two-bin
MI. Both metrics gave the hit sets above. Each test shortlisted one
candidate but computed each draw's absolute maximum over **both**. The
workers checked eager A against compiled A and restored A before emitting
the A and B reports. There is no separately stored third report.
Independent analyses with permutations disabled scored each observation
and all 33 draws per target. Seventeen draws per target had positive
maximum MI after bias correction.

| Arm | Installed wheel source | Relevant difference |
|---|---|---|
| Q | `a1865700e3764b4a909a60dc12b3c063e67747c7` | Two target orders reserved per worker |
| P | `902d7aae39db61e7bac5b13df8a4f98618dc6206` | One per worker and optional request-local source ranks |
| PH | `51529db7509b4986687c4bc6e70589b04a15a4b4` | P policy with a bounded known mean for binary64 midranks |

Each arm ran mixed and fp64 on Linux x86-64 with two Rayon workers.
PH can use the known mean when the bound on squared doubled centered
ranks, `n(n²−1)/3`, fits in 2⁵³. The filtered pairs meet this bound, the
complete population exceeds it. Agreement here cannot establish actual
dispatch, cache hits, speed, or correctness for every larger population.
The [larger rank-choice counterexample](../v1.1-rank-choice/README.md)
remains separate.

## Why draw zero matters

A has paired ties including both signs of zero. B is A's seed-7 draw
zero. Predictor 0 is increasing. Predictor 1 negates B, swaps two
entries 360 doubled rank units apart and drops one member of a tie.
Its large **negative** correlation drives A's only null hit. This is a
constructed sensitivity test. It cannot estimate a false-positive rate.

Let `X` be the complete untied sum of squares above and `Y = X − 300080`
the tied sum. A's observed squared Spearman is `Y/X`. For draw zero, let
`s` be full doubled centered target ranks with the missing row deleted
and `q` the correctly reranked vector. The deleted rank was +2, so
`sum(s) = −2` and `s·s = Y − 4`. Only its surviving twin stays fixed.
All other rows shift by one, hence `||s−q||² = 300078`. The replay
derives `s·q` from these lengths and accounts for the swap below the
hole. Even after recentering, the stale squared correlation falls below
`Y/X`, while the reranked one exceeds it. Using stale ranks would miss
the hit and yield **1/34** for A in the rank-only test.

## Check offline

From the repository root with Python 3.11+ and the standard library:

```sh
python3 -IB docs/evidence/v1.1-rank-cutoff/replay.py
python3 -IB tests/release_measure/test_rank_cutoff.py
```

`workers.json.xz` contains each canonical JSON worker string, comparison
output, selected build and guard fields, original receipt digests and the
inert probe and launcher text. Replay pins the archive, checks all six
worker hashes against the recorded comparison, compares profiles after
excluding float-buffer digests, and checks integer moments, rank score
bits, fixed MI from joint counts (absolute error below 5e−15), maxima,
rational rank comparisons and public decisions. It uses recorded summaries
for the draws and independently derives the critical stale control above.
It executes no archived code. Optional `--source CHECKOUT` checks the two
helper files against their measured hashes at the fixture revision.
