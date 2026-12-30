# CUDA MI count probabilities on Ada

The [corrected quotient experiment](../../../tests/gpu/experiments/mi_count_ratio.md)
preserved the sampled bit patterns for count probabilities and the
tested downstream decisions. A plain reciprocal multiply and a correction
with a separately rounded residual both failed. Keep the experiment
disabled by default. No timing was accepted for this comparison.

## Physical arithmetic test

The [device check](../../../tests/gpu/experiments/cuda_mi_count_ratio.cu)
compared binary64 results to integer long division on a GeForce RTX 4060
Laptop GPU (sm_89). Ordinary execution and Compute Sanitizer memcheck
produced identical counters. Memcheck reported zero errors for this
standalone probe.

| Computation | Disagreements in 791,511 checks |
| --- | ---: |
| Division | 0 |
| Corrected reciprocal with two explicit round-to-nearest FMAs | 0 |
| Bare reciprocal multiply | 204,813 |
| Split residual control | 84,553 |

These checks include repeated ratios, exhaustive small denominators,
near-midpoint cases and an odd-denominator random sample. They give
counterexamples to two shortcuts. Their frequencies describe this test
set alone. See [device.json](device.json) for compiler versions, command,
input hashes and raw outputs. The linked proof covers positive integer
counts through their population in the typed 32-bit population domain.
It does not extend to arbitrary division, a new reduction tree, a
different logarithm or the legacy FP32 path.

## Comparison through installed Python

The measured [source](https://github.com/onlyxItachi/GAFIME/commit/3cee39fc1296963c113774c8704e0c2b18bddf9d)
has tree `2d4b1617458932b7aa0a0cd922bdad6b6eb522fe`. The subsequent
evidence files are outside the build. One installed default Linux wheel
ran against two local libraries built from that source. CPython 3.15.3,
NumPy 2.5.5, CUDA 13.5.37 and GCC 15.2.0 were used. The experiment
and standard builds used Release, Ninja, `89-real`, RT off and
`GAFIME_CUDA_BUILD_TESTS=ON`. Only the experiment build set
`GAFIME_CUDA_LOCAL_MI_COUNT_RATIO=ON`. The runner checked the selected
library and extension mappings before and after each batch.

| Artifact | SHA-256 |
| --- | --- |
| Installed wheel archive | `99103ec8ec236265e7d932045c3cdf67379630fe0eb6c075556adef7579d5c3f` |
| Extension | `1c05cef879f616c66996cc5a2b06d48bd62d8572618a4882036fa2ad8e194d39` |
| Standard library | `265453d8d75c7b9f02436e541fc22216e16bf6a37b514b4783e4ae9781d237fc` |
| Experimental library | `face2c3171806431f97239a53540b11c584ced8a166f1235156c41b96ac5d6c6` |

Each arm ran the same compiled continuous analyses in FP32, mixed and
FP64. Mixed retained FP32 bin placement. FP32 and small serial-bin
scorers were controls. Each configuration exercised a repeated analysis,
a target change, another repeat and restoration of the original target.
Two distinct target reports per configuration are retained. The two
arms agreed on score bytes, IDs, diagnostics, ordering, warnings and
tested decisions. The comparison also matched graph-on and graph-off
reports after accounting for their different graph markers.

| Per library | Observations |
| --- | ---: |
| Configurations, including 69 with graphs | 138 |
| Retained target reports | 276 |
| Scores across all metrics | 2,676 |
| MI scores | 2,268 |
| Unary reference scores, including 756 boundary checks | 1,704 |
| Higher-order balanced-sign checks | 264 |
| Null draws across tested reports | 144 |
| Tested metric p-values | 216 |
| Equalities in observed versus null-maximum comparisons | 66 |

The ten bin ceilings ran at 73,741 rows. Other cases covered skew,
masked pairs, constants, balanced interactions through arity five,
multi-metric ranking and screening. Boundary fixtures use 16 rows and
the immediate neighbors of 73,728 and 131,072 as well as those two
populations. A cap of `max(8, width)` applies per arity. Cap warnings
remain part of the comparison.

The unary reference rebuilt paired histograms and summed terms on the
host. Maximum absolute differences were 1.18e−7 in FP32, 2.81e−16 in
mixed and 2.78e−16 in FP64, rounded up. The comparison between libraries
still required identical scores. The maxT check counts null maxima
greater than or equal to each tested strength, uses the plus-one rule
with three draws and applies a 0.25 decision threshold. Null maxima came
from direct CUDA rescoring on the corresponding library. The offline
verifier recomputes decisions from those maxima. It rebuilds only the
dyadic boundary tables and checks the other retained references. This
narrow experiment does not resolve permutation ties under alternative
FP64 reductions.

## Static code and resource bounds

[functions.csv](functions.csv) compares 93 functions, including 33 MI
specializations. The normalized disassembly changed for 18 MI functions
and no other function. Each changed function had 40 fewer parsed opcode
lines, including two fewer `RCP64H` and ten fewer `DFMA` sites. The
reported register, shared, local and stack counts stayed equal. The
exported names and types also matched. These are static counts. A
thread can compute the reciprocal even if none of its cells are occupied.
Density, divergent execution and compiler choices can change the balance
of dynamic work.

The SHA-256 columns hash stripped `cuobjdump --dump-sass` lines
containing a block comment, with a newline per line and separate state
per function. Counts use address-prefixed opcode lines, allowing a
predicate. The two opcode-specific counts were recorded for MI only.
Shared, local and stack sizes are in bytes. The code comparison is
specific to the linked payloads and compiler.

## Offline audit

From this directory, use Python 3.11 or later with the standard library.

```sh
python3 -IBS verify.py --manifest-sha256 a80db690e30fdcd696315b9af3ee4dbb822f35ed10b8820974ff508a413e2af8
python3 -IBS checks.py -v
python3 -IBS static_check.py
```

The [compressed data](installed.jsonl.xz) contain the original 18
newline-terminated receipts in filename order. SHA-256 is
`786677ccc27f4dfe8dc38b0ff6470cbe293acf9f30c7503f1f2299952e6c47f3` for
the XZ stream and
`9add614b14d28d0a20ff9938e9d5fcbafc17cd120331c53c6bd956583aff1b3e` for
the uncompressed bytes. The manifest argument hashes the original
ordered checksum listing, including filenames. [pack.py](pack.py)
documents its derivation. The offline tests require no device and do
not execute a new analysis. The experimental option adds no public API, capability bit or
distributed payload selection.
