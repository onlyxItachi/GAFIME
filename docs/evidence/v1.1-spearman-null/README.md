# A hidden Spearman competitor can decide maxT

**The public signal differs from the exact-score prediction by one
hidden tie.** Core, CUDA and ROCm all reported **1/21** for Wide on
the direct main-push wheels at
`643df649080eee62635798d4a78779ce35b0520c`. Counting the mathematical
tie on the modeled draws gives **2/21**. The threshold is 0.05.
Both mixed and fp64 show this difference. In the Narrow control a
candidate absent from the significance table supplies the only hit.
Here “hidden” refers to that table. Both scores are visible in the
full interaction report.

These are seed-designed numerical examples. Their scope is the
measured binaries and inputs. No prevalence, regression attribution,
release qualification or policy change follows.

## Check offline

From the repository root with Python 3.11+ and the standard library, run

```sh
python3 -IB docs/evidence/v1.1-spearman-null/replay.py
python3 -IB tests/release_measure/test_spearman_null.py
```

Replay checks both archive digests. It reconstructs the three direct-push
outputs and 44 earlier worker outputs byte for byte, then checks scores,
decisions and 1,586 separate reference words. No archived code executes.
Success preserves **28 historical predicted disagreements** (worker exit 3)
and 16 historical matches (worker exit 0). The direct-push workers all
exited 0, meaning their separate score replays explain the public answers.

All installed captures use seed 201, threshold 0.05, one repeat, binary
unary features and Spearman alone. Both mixed and fp64 reduce and
report in binary64. Draws and candidate IDs start at zero. Reported
p-values use (1 + hits) / (1 + draws). A hit occurs when the largest
magnitude over the full family reaches the observed magnitude.
The tables use 20 sampled draws. No epsilon enters the comparison.

## Sixteen rows

Specify each column by its zero rows, with ones elsewhere. The target Y
has lows {0,1,2,3}. Candidate B (ID 0) has lows {0,…,6} and A (ID 1)
has lows {0,2}. For n rows, a feature lows, b target lows and h joint
lows, doubled centered midranks give the integer moments

```text
C = n(nh − ab)     X = na(n − a)     Y₂ = nb(n − b)
ρ² = C² / (X Y₂)   sign(ρ) = sign(C)
```

For B these moments are (576,1008,768). For A they are (384,448,768).
Both squares equal **3/7**. Here even the raw final moments are exact.
A binary64 square root followed by division gives B
`0x1.4f2ec413cb52ap-1` and A `0x1.4f2ec413cb52bp-1`. One rounding of
the exact correlation gives the latter for both. Centering alone leaves
the split. On an exact tie ID 0 precedes ID 1.

| Historical implementation | First | p for A | p for B | Signal |
|---|---|---|---|---|
| Raw, centered or two-level ranks | A | 1/21 | 2/21 | yes |
| Experimental single rounding | B | 2/21 | 2/21 | no |

The table gives the two-row public report. The earlier GPU workers also
requested just one row and got the same first candidate and decision.
In the separate explicit-target replay, B alone reaches the exact
cutoff on CUDA draw 13 or ROCm draw 12. Its split magnitude falls
short of A. A never reaches its own cutoff.

**Hidden control.** Move A's second low from 2 to 9. Only B gets a p-value.
All arms returned **3/21**. The replay credits B's original draw plus
draw 14 from A alone. With the split, A strictly exceeds B there. With
single rounding, A ties B. Both count. Restricting the null maximum to
the reported candidate would yield 2/21.

## Direct main-push test at 16 rows

Keep A at {0,2} and request one significance row. Only B changes.
A is always ID 1 (`interaction:1`), B is ID 0 (`interaction:0`).
Each measured row below covers all six backend/profile combinations.
The final column compares exact squared strengths over the same modeled
draws. Core and ROCm use the Rust schedule hypothesis.

| B lows | Sole exact hit, CUDA / Rust | Public p for A | Public signal | p from exact scores |
|---|---|---|---|---|
| Wide {0,1,3,4,5,6,7} | 8 / 12 | 1/21 | yes | 2/21 |
| Miss {0,1,3,4,5,7,8} | none | 1/21 | yes | 1/21 |
| Narrow {0,9} | 14 / 14 | 2/21 | no | 2/21 |

On each backend and profile, 20 separate public prefix requests for
each row give zero count increments for Wide and Miss. Narrow's only
increment occurs on the fifteenth request, draw 14. At 19 draws, Wide
and Miss already trigger at **1/20 = 0.05**. The original pair also
returns A first at 1/21, B second at 2/21. The original hidden control
reports only B at 3/21. Those last two checks use 20 draws directly.

Wide and Miss have identical observed scores and the same low counts.
In Wide, B has observed strength squared 25/189 and A has 3/7.
B reaches 3/7 only on the indicated draw. Its replay score there falls
one ULP below A's observed score. In Miss, swapping rows 6 and 8 of B
prevents the exact hit. Narrow supplies a tie under both models. Across all three,
A has the same score on every corresponding draw and never supplies a
hit. This isolates the hidden competitor's contribution.

The 1,820 placements of four lows provide a seed-independent check.
For the original pair, A reaches its cutoff on C(14,2) = 91 placements.
B reaches it on C(7,4) = 35. Exactly C(5,2) = 10 intersect, so the exact
union has 116 placements. The split counts just 91 for A. In Wide and
Miss B lacks low row 2, so the two events are disjoint. Each has 126
exact hits versus 91 split hits for A. These exhaustive totals include
the observation and are separate from the 20 sampled draws.

## Earlier GPU experiment at 13,778 rows

One feature has a single low at row zero. The balanced target starts
low on even rows. Raise the 20 even sources read at destination zero
across the two modeled schedules and replace them with the first 20
odd rows. The observation has h = 1 and all modeled draws have h = 0.
The sign reverses. Every possible permutation has squared strength
1/13,777, hence exact inclusive p = 1.

Let K = n(n−1)/2 = 94,909,753. Each product n Σrᵢrⱼ in the raw moment
formula is exactly representable here, while K² = 9,007,861,214,521,009
rounds down by one. Subtracting that rounded square adds one to each
final moment. The positive and negative magnitudes differ by 30,043
ULPs. Raw and two-level workers gave **1/21 and a signal**. Centered
and single-rounded workers gave **1 and no signal**. No change in the
inclusion rule is necessary to explain either result.

The direct-push probe covers 16 rows only. It supplies no observation at
13,778 rows or for the earlier experimental finalizers.

## Direct push provenance

The [main push workflow](https://github.com/onlyxItachi/GAFIME/actions/runs/52395064098)
built the following CPython 3.15 Linux x86-64 wheels from source tree
`345d2fa4f4c4688616d6884bc308f4b400e2cc16`. They carry development
version 1.0.0. They came from individual build artifacts before final
bundle qualification. No release or publication claim is made.

| Component | Build artifact | Artifact ID | Wheel SHA-256 prefix |
|---|---|---:|---|
| Core | `cibw-wheels-linux-x86_64` | 18091857933 | `158e66478e0fd74d` |
| CUDA | `cibw-cuda-linux-wheels` | 18093747340 | `eff2ddeda9f9bbd5` |
| ROCm | `cibw-rocm-linux-wheels` | 18096675200 | `fb07843d65bed61c` |

The retrieval matched repository, branch, event, workflow, source, run,
artifact IDs, ZIP sizes and SHA-256 before choosing one wheel per archive.
The three wheels went into a fresh offline environment with CPython 3.15.3,
NumPy 2.5.5 and Polars 2.2.0. Three separate processes ran on CPUs 2 and 3
from 23:24:46 to 23:24:49 UTC on 2026-12-28, with one Rayon thread.
GPU capability probes identified a GeForce RTX 4060 Laptop GPU and
Radeon 890M Graphics. No CPU ISA was observed.

`push-52395064098.json.xz` retains the complete worker reports, wheel
selection, archive and executable hashes, and selected install and guard
fields. Capture rechecked the retained wheel and executable bytes and
matched all three stdout hashes to the launcher logs. Offline replay
rebuilds both selection receipts, the retrieval digest list and the first
audit digest. It verifies 372 public reports and 600 separate explicit
target analyses, plus observations and restorations. Original ZIPs, wheels
and private logs are external. Offline replay cannot reauthenticate the
remote workflow or rerun the devices.

## Statistical interpretation

The [precision contract](../../precision-contract.md) specifies typed
midranks, binary64 normalization for these profiles and plus-one
p-values. On the measured source, the Core, CUDA and HIP finalizers take
the square root of the product and then divide. See
`crates/gafime-cpu/src/simd/covariance_common.rs` lines 61–65,
`src/cuda/precision_kernels.cu` lines 170–174 and
`src/rocm/kernels.hip` lines 771–775 at `643df649`.
The Core, CUDA and Rust replay counters use inclusive comparisons in
`crates/gafime-cpu/src/significance.rs` line 4447, the CUDA kernel file
line 1486 and `crates/gafime-py/src/continuous.rs` line 2056.

In Wide, the inclusive comparison misses B's best draw under the
recorded score model. Narrow gives the hidden competitor the same
reported strength as A on draw 14 and the hit returns. The evidence
supports the full-family comparison over reported scores. It does
not establish a selected-only bug, a change
introduced by the push, a violated scalar tolerance or a requirement
to round the exact correlation once. A tolerance for SIMD regrouping
does not define a tie band for maxT. Changing normalization or using
unreported strength to order candidates needs its own contract review.

## Earlier GPU provenance

The original Linux workers ran on 2026-12-27 UTC with CPython 3.15.3,
NumPy 2.5.5, a GeForce RTX 4060 Laptop GPU or Radeon 890M Graphics.
The installed Core wheel came from `e1d712fe0156b28891c3ec46bd08e4421da6ecf7`.
The workers used explicit shared libraries. These were development builds.

| Library or generator revision | Rows | Block labels |
|---|---|---|
| Raw `cb35a4593dfba0ddaa675ad978e592696478d2ed` | both | OFF |
| Raw block experiment `b166ebc13c2010e1e3f6ad794d9b60d42dc2142f` | 13,778 | OFF and ON |
| Centering generator `7a4f0f87ab5a14044f31d7141d4ef5e1481ba199` on the block experiment | both | OFF, also ON at 13,778 |
| Two-level `f0821f6e158ef0a80287de12ff87666920db4826` | both | OFF |
| Single-rounding generator `a3968272d3de3372f9c4ce1b416b852595594bb9` on `ecef9e236926137c593ba131a123a4c2bce5e226` | both | OFF |

Only the block and centering builds explicitly set the block option.
The labels do not identify a launched kernel. The two-level workers used
the raw predictor. The 13,778-row single-rounding worker used the centered
predictor. Payload digests distinguish these builds. Neither experimental
generator supplies a production migration or a solution for all row counts.

The archive preserves the probes from `fa291ed7570f579bd2b3aa19f5f5ae28ef17d4dd`
and `b69bb3c9be6ce0bc792e60d872bd5b8913211005` as inert text. It includes
the original JSON, return codes, build and guard projections, Git tree IDs,
derived inventories and receipt hashes. Capture checked the wheel, libraries,
probe bytes and worker summaries against their records. Replay checks
the retained projections. Original private files and binaries stay external.

The separate integer finalizer at `d90c22cfced2d58358b6911373675555a22e7077`
used the corpus from `75b93da70a075d3d1ba13f31d11b4f05356ccda5`.
The host, split-limb host, CUDA and HIP summaries each recorded 1,586
cases and eight guards with zero errors. The CUDA memcheck summary also
recorded zero errors. Replay checks each reference word by integer square
root and exact midpoint comparison, and links the header digest to the
derived library. That test recorded only aggregate device results.

## Repeat on another installation

The [standalone probe](../../../tests/gpu/experiments/check_hidden_spearman.py)
uses ordinary installed Linux wheels. In each fresh process leave library
overrides unset. Supply trusted archives matching the installation and a
full source commit label from its build record. For CUDA or ROCm add
`--payload-wheel "$gpu_wheel"` and replace `core` with the selected backend.

```sh
p=tests/gpu/experiments/check_hidden_spearman.py
python3 -IB "$p" core --source "$sha" --wheel "$core_wheel" > core.json
python3 -IB docs/evidence/v1.1-spearman-null/replay.py --source "$sha" --fresh core.json
```

The probe compares Python and executable bytes with the wheels and checks
Linux executable mappings. It prints one JSON document for both profiles.
For Wide, Miss and Narrow it records every public prefix from one through
20 draws. For the two original controls it records the 20-draw report.
All five have separate compiled, zero-permutation explicit-target replays
with restoration. Exit 0 means those scores explain the public decisions.
Exit 2 indicates disagreement. Keep the build record alongside the output.
The source label alone cannot attest the installation.

The offline checker accepts repeated `--fresh` inputs. It tests each profile
against both modeled score patterns, including every prefix and restoration.
Agreement supports a numerical explanation. Neither explicit replays nor
prefix counts reveal the internal draw scores or actual dispatch.
