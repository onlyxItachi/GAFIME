# Scoring products with an exactly centered zero factor on Core

Warm compiled analysis took **0.7444 ms in A and 0.3717 ms in B** for
the primary mixed Pearson and R² request. All eight matched process pairs
favored B. Their median A/B ratio was **2.003**, with individual ratios
from 1.899 to 2.031. Two of the five columns became exactly zero after
centering. With the original dense columns the median ratio was 0.996.

This is an installed-wheel study on one Linux CPU. The primary case
has 4,096 rows, 25 candidates and nine permutations. The result applies
to this synthetic workload and these development builds. It provides no
estimate of how frequently the shortcut applies to user data or of
performance on another revision, machine, backend or metric schedule.

## The numerical distinction

The [Core scorer](../../../crates/gafime-cpu/src/kernels/precision.rs)
uses the stored maximum absolute centered value. An exact zero at both
finite endpoints proves that every centered value is zero in the product
lane. A column containing a nonfinite value has an infinite bound.
A subnormal bound still counts as nonzero. Ten stored copies of 0.1
illustrate the importance of rounding the mean in the correct profile.
With an alternating sign column and matching target, the product has
Spearman score −1 in FP32, 0 in mixed and +1 in FP64.

A product can overflow before reaching the zero factor. The proof
only says that **every surviving pair has a zero-valued signal**. It
does not determine row membership. For up to 2²¹ rows, both MI
estimators and Spearman score such a signal as positive zero. Mixed
Pearson and R² also return zero because the finite binary32 target
moments fit in binary64. FP32 and FP64 raw moments can overflow on the
target side even with a zero signal. Requests containing those metrics
retain ordinary scoring unless the earlier empty-population proof applies.

[Permutation scoring](../../../crates/gafime-cpu/src/kernels/precision/draw.rs)
preserves admitted directed Spearman pair slots. Diagnostics and bootstrap
still use their separate paths. See the [precision contract](../../precision-contract.md)
and the [Rust regressions](../../../crates/gafime-cpu/src/kernels/precision/draw/tests/pairs/zero.rs)
for partial slots, opposite-axis overflow and filtered products.

## Matched warm results

A and B are wall medians in milliseconds. Each fresh worker contributes
the median of three warm calls per case. Ratios are medians of matched
process ratios. Above one favors B. Wins count lower B wall times.
CPU is the ratio using process CPU times. AB and BA split the same
eight pairs by launch order, four per stratum. X and Y both use A.
The last two columns give the two individual **X/Y** wall ratios in
chronological order, including when Y ran first.

| Case | A ms | B ms | A/B | B wins | CPU | AB | BA | XY | YX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw-mixed | 0.7444 | 0.3717 | 2.003 | 8/8 | 2.001 | 2.010 | 2.001 | 1.006 | 0.990 |
| raw-dense | 0.7439 | 0.7443 | 0.996 | 3/8 | 0.996 | 1.003 | 0.988 | 0.989 | 0.794 |
| raw-fp32 | 1.9101 | 1.8944 | 1.007 | 6/8 | 1.007 | 0.987 | 1.013 | 1.004 | 1.007 |
| joint | 3.3417 | 2.0785 | 1.601 | 8/8 | 1.601 | 1.592 | 1.616 | 0.991 | 0.745 |
| joint-dense | 12.2300 | 12.0089 | 1.013 | 5/8 | 1.013 | 1.004 | 1.027 | 0.967 | 0.771 |
| rank-fp32 | 8.5115 | 4.7369 | 1.769 | 8/8 | 1.769 | 1.770 | 1.718 | 0.995 | 0.719 |
| tiny | 11.2744 | 11.2507 | 0.996 | 3/8 | 0.996 | 0.999 | 0.995 | 0.999 | 1.006 |
| fixed-stripe | 2.7126 | 1.3449 | 1.972 | 8/8 | 1.971 | 1.986 | 1.882 | 0.978 | 0.991 |

The second same-build pair varied considerably, especially for FP32
Spearman. Its process CPU ratio was also 0.719. Both controls remain
in the record. Two same-build pairs cannot establish a noise floor.
The dense raw and FP32 raw controls even changed direction by launch
order. These observations do not rule out regressions on ordinary inputs.

The primary first-call ratio was 1.936. Combining compile and first
analysis gave 1.654. Combining target replacement and the next analysis
gave 1.873. Some isolated operations cost more in B. Median paired B−A
was +34.5 µs for fixed-stripe compilation, +16.4 µs for joint target
replacement and +0.975 µs for raw-fp32 close. The corresponding A/B
ratios were 0.906, 0.936 and 0.903. The JSON report preserves these
boundaries for every case and both clocks, including absolute times,
pair differences, signs, ranges and individual ratios.

## Work and controls

The [worker](worker.py) uses a seeded integer matrix and a noisy product
target. It constructs the target before replacing the last two columns
by 3 and signed zeros. All timed cases retain five unaries, ten pairs
and ten triples. The per-arity cap is 11 and the inference shortlist
covers the whole family. Every draw re-screens the unaries and can change
descriptor order. The [protocol](protocol.py) fixes both the case data
and the order of execution.

* **raw-mixed** and **raw-fp32** share input bytes and request Pearson
  and R². Only mixed permits the zero-factor proof for these metrics.
  **raw-dense** leaves the original five columns in place.
* **joint** uses mixed Spearman and adaptive MI. **joint-dense** uses
  the untouched columns. **tiny** starts with dense data and replaces
  just the last column by alternating minimum binary32 subnormals.
* **rank-fp32** uses 8,192 rows and seven draws. Repeated addition of
  the tied rank rounds in binary32. **fixed-stripe** uses mixed fixed MI
  at 16,386 rows and five draws, crossing the 16,384-row stripe threshold.
  The remaining timed cases have 4,096 rows and nine draws.

The model counts 16 eligible products per screen and draw for raw-mixed
and fixed-stripe. For joint and rank-fp32, seven zero pairs have protected
slots on the modeled complete table, leaving nine eligible triples per
draw. These counts assume successful allocation. The logical cache counters
cannot establish actual hits, allocations, saved bytes or branch costs.

### Correctness before timing

Two untimed phases compared both arms on all eight timed fixtures and
16 additional cases. These include masked targets, missing features,
overflowing prefixes, a nonzero tied product, duplicate metrics, one or
zero permutations, three precision profiles and a combined metric request.
The worker checks the native metric bytes, public scores, descriptors,
candidate IDs, ordering, overflow counts, source flags and inference
results. For eligible products it checks positive zero bits. A retained
report survives target replacement, restoration and close. Original and
reversed targets must match fresh eager calls. Every timed analysis
must match the corresponding recorded fingerprint.

For each arm the worker independently generated **253 shuffled targets**
and checked **931 p-value lanes**, including duplicates, for the original
targets. It ran the full search without inference on each shuffle, sharing
the Core score kernels. It compared inclusive maxT hits with a plus-one
correction, using absolute correlations and one-sided MI and R². For the
eight-row seed-381 fixture it also reconstructed all four conditional
bootstrap draws per candidate, resampled paired rows on the original
materialized signal and checked means and population standard deviations.

Only the first two columns' product reaches absolute rank one on the last
of 33 null draws. Thus the leading unary has p = 2/34, exactly at the
fixture threshold. A strict comparison would produce 1/34. Constant
products have p = 1. The other permutation fixtures use the smallest
attainable p-value as their threshold. All 24 original decisions were
positive and 14 reversed decisions were negative. Reversed reports have
fresh-call and cross-arm checks only. These engineered thresholds exercise
decision logic and carry no inference about real data or statistical
significance of the timing ratios.

### Measurement boundary

The historical run spanned 2026-12-30 03:29:05–03:34:56 UTC on an AMD
Ryzen AI 9 HX 370, Linux 7.0.0-56-generic. CPU affinity was [2], nice
at least 12, one requested thread per library, and `keep_in_vram=False`.
The shared workstation guard serialized each pair. The recorded global
swap-out count stayed equal at the sampled boundaries. Swap-ins and
other sources of interference remain possible. Worker peak RSS ranged
from 80,964 to 82,696 KiB across all 24 processes. This cumulative
high-water mark includes setup, checks and preceding cases.

Ten timed phases ran AB, BA, XY, BA, AB, BA, AB, YX, AB, BA. The
corresponding rotations of the eight table rows were 0, 2, 0, 4, 6, 0,
2, 4, 4, 6 places to the left. Each worker used a new handle per case.
Compile follows input preparation and engine construction. After first
analysis and one discarded warmup, three calls supply the warm samples.
Update replaces the target with its reverse. Next analyzes that target.
An untimed restore and analysis precede close. Wall clocks stop at public
return, with process CPU clocks bracketing them. Checks and lazy traversal
fall outside these intervals. Combined intervals sum the two call times.
First analysis is per handle and may use an already warm process.

## Offline replay

From the repository root, use Python 3.11 or newer with the standard
library and LZMA support. No installed engine, GPU, Git history or
measurement environment is needed.

```sh
packet=docs/evidence/v1.1-zero-product
python3 -IB "$packet/replay.py"
python3 -IB "$packet/replay.py" --json | sha256sum
python3 -IB -m unittest discover -s tests/release_measure -p test_zero_product_receipt.py
```

[records.json.xz](records.json.xz) has SHA-256
`017ca1bb5bafda56bc18187c6390c81a82a5dac5221b21993ebf1111a51d723b`.
The compact JSON contains the original two-arm manifest in `spec`,
12 guard summaries and all **24 original worker records** in `rows`.
Each row includes launch metadata and the original process ID. To recover
the bytes of a row, use insertion-order JSON with separators `(",", ":")`
and a trailing LF. The archive stores no wheels, host logs or source trees.

[replay.py](replay.py) checks the worker, protocol, arms, order,
environment, coverage, hit counts, masks, cross-arm equality and all
timed fingerprints. It reconstructs the seed-381 witness with bit masks
and the decimal signs with explicit rounding. It regenerates the historical
row hashes, aggregate clocks, order splits and original summary. The
`--json` output must hash to
`cc886cc6d12f25eb6c44217ef67f430b8175e07b000ed2f2c87c0d75ca36dfa3`.
The guard, build and controller hashes identify historical inputs for
their custodians. Offline replay cannot authenticate omitted logs, rebuild
a wheel or re-evaluate the captured score and bootstrap digests.

## Source and fresh runs

| Arm | Development commit | Wheel SHA-256 |
|---|---|---|
| A | `2f8f3411a12847236b61e3aac1fff905d30d445f` | `22e1875699f930e18ed58c242df3776a0aea6654b14f2605fc33b1e207f2d4d6` |
| B | `cb544891ae1bfaf7d58a66c5f6ea318ba4128c1b` | `f79505eebe085e499d2670948db72311c5e18f7c65609690dcea38522ab4f4b5` |

The full Git trees are `1c02085d0814786924f0fc2a5131e7dcbba37c70`
and `7037eb80dc5877af7e5665c4e3ad4e52dc0969f4`. The native extension
SHA-256 values are
`7905ad24e7b91c144efad6299483f790b85693af58bb30cb703d95cd15247e2b`
and `77573307f6e85e031cafa81a9c8a26c1ba0c3b3acfda19802833aa212229095f`.
The archive retains Git archive digests, common Python content hashes,
build receipts by digest, recorded tools and changed paths in `spec`.
Both builds used default Core features. Their filenames coincide.
Keep the two environments, wheels and source records separate.

For each available source use a fresh Git archive, an empty Cargo target
directory, `CARGO_INCREMENTAL=0`, Rust 1.100.1, LLVM 23.1.5 and Maturin
1.16.0. Set `arm` to an absolute directory with `dist` under it. In the
extracted source use
`maturin build --locked --offline --release --interpreter "$python" --out "$arm/dist"`.
Install the resulting wheel in `$arm/env` with CPython 3.15.3, NumPy
2.5.5 and Polars 2.2.0. Verify build provenance independently. Rebuilt
wheel bytes can differ. If using different sources, record those identities
and describe the result as a new comparison.

[prepare.py](prepare.py) copies the original worker and the hash-checked
[draw](../../../tests/release_measure/time_draw_axes.py) and
[statistics](../../../tests/release_measure/time_core_statistics.py) helpers
to a new external directory. It keeps only the two wheel and mapping
checks from the historical install helper, alongside their imports. The
staged protocol changes just that helper's SHA-256. Fixture generation,
scoring checks, schedule and timing code remain unchanged. The worker
checks packaged Python sources and extension bytes against the supplied
wheel and checks Linux executable mappings before and after the cases.

Use a clean environment with no backend or loader overrides. Coordinate
machine access and admission checks before each pair. The example runs
the first untimed phase for one arm, with `source` set to that build's
full commit and `work` an existing empty absolute directory outside the
repository. Run preparation once per study from the repository root.

```sh
packet=docs/evidence/v1.1-zero-product
python3 -IB "$packet/prepare.py" "$work/worker"
(
  set -euC
  cd "$arm"
  unset GAFIME_V1_BOUNDARY_MODULE LD_PRELOAD LD_AUDIT
  export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export POLARS_MAX_THREADS=1 MKL_NUM_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1
  nice -n 12 taskset -c 2 env/bin/python -IB "$work/worker/worker.py" \
    0 A "$source" "$arm"/dist/*.whl > "$work/00-A.json"
)
```

Use phase 0 in AB order and phase 1 in BA order. Require exact agreement
of the two `cases` arrays per phase before starting phases 2 through 11.
Pass the phase number and role as separate arguments. Use A's build for
both X and Y. Change the output filename every time. For each timed case
compare `proof` to the corresponding phase-0 entry by name before using
its `ns` samples. Each sample is a pair of wall and process CPU nanoseconds.
Preserve separate process receipts, machine conditions and any failed
attempts. The historical controller limited each worker to 36 seconds and
each pair to 85 seconds, checked shared machine budgets and rejected
swap-out changes. The standalone worker leaves these controls to the
operator. Keep new measurements separate from the sealed archive.
