# Signed Pearson decisions at the FP64 tie boundary

This experiment checks whether exact integer summaries can safely decide
some permutation hits while **retaining the native FP64 decision** for
everything ambiguous. It concerns finite signed bytes, complete unscaled
unary Pearson families and verified permutations. It adds no supported
route, release artifact or dispatch. The previous warp and FP64 MMA
reductions remain unsuitable for significance.

## Which answer governs?

Counts below are hits per nonconstant column in 15 draws. The
[old experiments](../v1.1-cuda-permutation-ties.csv) compare two
reductions to ideal arithmetic. The [archived CUDA
ABI](../v1.1-pearson-ties/main-cuda.json) also records the production
reduction's actual decisions. We retain both references. The classifier
must agree with the native column including inclusive ties.

| Rows | Ideal | Warp | FP64 MMA | Native 256-thread CUDA | Filter plus native fallback |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 255 | 5 | 4 | 5 | 4 | 4 |
| 257 | 5 | 3 | 5 | 2 | 2 |
| 513 | 6 | 6 | 0 | 6 | 6 |
| 1,023 | 6 | 6 | 0 | 6 | 6 |

In particular, replacing the native reduction with the old MMA result
at 513 rows changes a corrected p-value from 7/16 to 1/16. In a separate
517-row, 25-draw control, native hits were zero and ideal hits eight.
An exact covariance numerator alone cannot determine an FP64 hit.
A nine-row case even has two competitors at equal integer magnitude
on different sides of one threshold. Dropping the hidden competitor
changes the decision. See the [error bounds and counterexamples](../../../tests/gpu/experiments/signed-pearson.md).

## Physical checks

GeForce RTX 4060 Laptop GPU, sm_89, Linux x86-64, NVIDIA driver
620.70.10, CUDA compiler 13.5.37 and runtime 13.5. Unscaled native
Pearson used 256 threads and fused lane updates. The signed-count
[driver and arithmetic](../../../tests/gpu/experiments/signed-counts.md)
and probes were exercised at `fac64027609aeba554593f2081170e8f731e0c0c`.
Their governing source and the separately built default numeric library
come from `7b556406f06b8905f00d3582d712fdaa54910050`. The integration adds
Core work that leaves the tested CUDA and experiment sources unchanged.
The original model and archive commits are identified separately in the
receipts.

### Standalone test

The [GPU receipt](results.jsonl) compares packed scalar, DP4A, sparse
gather, pruned sparse gather and, when both axes permit it, binary
intersection counts. It checks full signed null words and the subset
replay against the ordinary native reduction and CPU oracle.
The [summary](summary.json) separates two different forms of work.

| Family | Cases | Draws | Full null cells | Signed dots needed after all-draw test | Native fallback scores | Draws requiring fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| At most two levels per axis | 22 | 118 | 339 | 247 | 119 | 51 |
| More levels | 8 | 20 | 42 | 34 | 4 | 3 |
| Total | 30 | 138 | 381 | 281 | 123 | 54 |

The pruned arm omitted 100 integer dots. Six fixtures needed no live
column. The per-draw filter requested 123 native scores for the remaining
ambiguities. These counts **must not be added as savings**. The harness
also evaluated every full-work control. The corpus deliberately overrepresents
ties and includes total fallback. It cannot predict a production hit rate.
[Memcheck](memcheck.txt), [initcheck](initcheck.txt) and
[synccheck](synccheck.txt) from [Compute Sanitizer](sanitizer.txt)
each ran the complete standalone panel and reported zero errors. Their
JSONL outputs matched the unsanitized transcript byte for byte.

### Numeric ABI

The [ABI receipt](records.jsonl) uses the ordinary, unmodified shared
library. Per mode (eager and graph requested) 13 cases checked 95 explicit
prefixes, 87 seeded prefixes, two one-row selection prefixes and 269
threshold pairs. The latter test each predicted magnitude and its next
larger representable value. They bracket magnitudes without exposing
the signed null words. The collector asserts restoration of the family
and a sentinel at entry and after each prefix, giving 108 checkpoints per
mode by control flow. Restored scores are not independently recorded.
Graph requests do not establish capture or replay counts. This test
validates the reference behavior. The experimental filter runs only
in the standalone driver.

### Host arithmetic

A [CPU driver](../../../tests/gpu/experiments/signed_cuts.cpp) runs the
same C++ histogram, bound and threshold code used on the host by the
GPU experiment. The [Python checker](../../../tests/gpu/experiments/check_signed_cuts.py)
compared all 230 histogram pairs and 11,751 threshold decisions against
a separate arithmetic implementation. That includes the maximum
262,144 rows, all three certificate types and thresholds adjacent to
decision boundaries. There were 3,082 universal hits, 3,643 universal
misses and 5,026 unresolved cases. These are **synthetic denominators**
and test the classification logic in isolation.

[GCC 15.2.0](cuts-gcc.json), [Clang 22.1.6](cuts-clang.json) and
[GCC 15.2.0 with UBSan](cuts-ubsan.json) yielded identical input
and output digests on Linux x86-64 with CPython 3.15.3. Each receipt
identifies its own executable. To repeat in a fresh absolute directory
`$out`, set `CXX` to the tested compiler. Add
`-fsanitize=undefined -fno-sanitize-recover=all` for the UBSan arm.

```sh
p=tests/gpu/experiments
"$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  "$p/signed_cuts.cpp" -o "$out/cuts"
sha=$(sha256sum "$out/cuts" | cut -c1-64)
python3 -EsB "$p/check_signed_cuts.py" --binary "$out/cuts" --sha256 "$sha"
```

## Reproduce

The replay pins the original CUDA sources, including the full launcher
and precision kernel files. For example, the later
[signed replay experiment](../v1.1-signed-maxima/README.md) changes
the launcher. To reproduce the historical control after such changes,
start in the repository root with an empty scratch directory and run
the commands below inside the extracted tree.

```sh
original=3d625d7b34857f22c3af2a111a2b5a3e4b725aa0
scratch=$(mktemp -d)
git archive "$original" | tar -xf - -C "$scratch"
cd "$scratch"
```

From a trusted checkout, run the following on a CPU. The offline
reader verifies the original file hashes and source identities,
regenerates the fixtures and decisions, and checks the ABI prefixes.
No recorded executable is loaded. Python 3.13 or newer supplies native
FMA. Earlier supported versions use a slower exact-rational fallback.

```sh
d=docs/evidence/v1.1-signed-permutation
p=tests/gpu/experiments
python3 -IB "$d/replay_signed.py" > replay.json
cmp "$d/summary.json" replay.json
python3 -B "$p/signed_envelope.py" > envelope.json
cmp "$d/envelope.json" envelope.json
python3 -B "$p/check_signed_pearson.py" --wide --trace > cpu.jsonl
```

The [small histogram and symbolic checks](envelope.json) cover
325 histogram pairs, 19,020 draw comparisons, the hidden winner, and a
case where both extreme magnitudes hit but an intermediate one still
requires replay. Use the checkout that supplied the recorded inputs
if later revisions change the source pins.

For physical reproduction use a fresh directory, an independently
verified toolkit and a matching device. With `out` absolute and writable
the tested standalone build and runner are

```sh
nvcc --threads 1 -std=c++20 -O3 -DNDEBUG --ftz=false --fmad=true \
  --prec-div=true --prec-sqrt=true --split-compile 1 \
  -I src/common -I src/cuda -arch=sm_89 -Xptxas=-v -Werror=all-warnings \
  -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off \
  "$p/cuda_signed_counts.cu" -o "$out/probe"
python3 -B "$p/check_signed_counts.py" --binary "$out/probe" \
  --sha256 "$probe_sha256" --threads 256 > "$out/results.jsonl"
```

For the separate library use the ordinary CMake Ninja release build
of `src/cuda` with `GAFIME_CUDA_ARCHITECTURES=89-real` and
`GAFIME_CUDA_RT_BUILD_MODE=off`. Supply the two SHA-256 values from
trusted build records. A rebuild may change the executable hashes.
The runner checks the supplied bytes before use.

```sh
python3 -EsB "$p/check_signed_pearson_device.py" --backend cuda \
  --library "$library" --sha256 "$library_sha256" > "$out/records.jsonl"
```

No timing claim follows. A deployment comparison would have to include
the preparation and verification of permutations, moments, packing,
resident buffers, threshold construction, transfers, scheduling,
synchronization and fallback. In particular a block per draw can leave
much of the GPU idle. Bootstrap samples, pairwise deletion, general FP64
inputs, higher arities and other devices need separate arguments.
