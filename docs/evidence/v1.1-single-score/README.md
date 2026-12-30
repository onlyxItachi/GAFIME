# Returning one selected score row on CUDA and ROCm

When device ranking leaves one winner, its complete score row already
occupies contiguous memory. Reading it directly eliminated one gather
launch. Among the resident ABI calls below, the new path took **12.2% to
19.0% less wall time** at the median of matched pairs in each of 12
one-winner cells. It won 94 of 96 such comparisons. Median savings were
positive in both launch orders in each cell. The unchanged three-winner
control ranged from −0.3% to +3.0%.

**Public results were less consistent.** Warm compiled adaptive maxT
analysis got faster in 147 of 192 comparisons. Two cell medians were
adverse, CUDA fp32 `mi_cov` (−0.6%) and ROCm fp32 `single` (−1.0%).
Several effects were small or order-sensitive. Even an identical-payload
control had a median first/second ratio of 1.091. These are descriptive
measurements on one shared laptop, with correlated workloads and visible
noise. They do not establish a general end-to-end speedup.

## Measurements

**A** is [47491853](https://github.com/onlyxItachi/GAFIME/commit/4749185335e6c4c42d72e940a3028f11a61ddccd).
**B** is [e10da829](https://github.com/onlyxItachi/GAFIME/commit/e10da829c3a5b246286ac478e70c65730e72709c).
Only the payload changes between arms. The [manifest](identities.json)
records full commits, trees, source tar digests, both shared objects per
architecture, wheel, installed extension, helper and driver SHA-256s.

Both tables report per-call **wall time in microseconds**. Take the median
within each fresh process, then the median of eight process medians in
each arm. Compute `100 × (1 − B/A)` within each pair before taking its
median. Positive values favor B. Separately aggregated medians may move
the other way, particularly in CUDA fp64 `all` and `single`. Every pair
is retained. Wins count strictly faster B runs.

1. **Direct ABI 1.1** times a synchronous call through ctypes, including
   descriptor submission, resident scoring, ranking, device synchronization,
   readback and host writes. It excludes matrix allocation, upload,
   forecasting, controls and validation. Each worker used a 65 × 32
   matrix, 32 unary candidates and Pearson descending with winner ID 31.
   One column means Pearson. Four columns are the deliberately repeated
   `[R², Pearson, Pearson, R²]`. Per cell the worker checks the result,
   warms up eight calls and times 11 blocks of 43 calls. Divide each block
   by 43. The repeat ratio is the median first/second wall time across
   two A/A and two B/B pairs, excluded from the A/B medians and win counts.
2. **Installed workflow** times synchronous `handle.analyze()` return on
   an already compiled handle. Three calls follow one first analysis per
   case. This includes adaptive screening and five permutation draws for
   eight tested interactions. It excludes compilation, explicit target updates,
   subsequent traversal of lazy results and the separate oracle. A and B
   use exactly the same installed Core wheel from A. Both payloads are
   local Release builds, separate from the wheel. This is a development
   comparison even though the local package metadata still reads 1.0.0.

| GPU | Profile | Columns | k | A µs | B µs | Paired saving | B wins | Repeat ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cuda | fp32 | 1 | 1 | 34.42 | 30.14 | +13.2% | 7/8 | 1.040 |
| cuda | fp32 | 4 | 1 | 35.14 | 30.34 | +13.7% | 8/8 | 1.091 |
| cuda | fp32 | 1 | 3 | 37.88 | 37.88 | +0.2% | 5/8 | 1.015 |
| cuda | mixed | 1 | 1 | 36.07 | 31.57 | +12.5% | 8/8 | 1.025 |
| cuda | mixed | 4 | 1 | 36.42 | 31.98 | +12.6% | 8/8 | 1.044 |
| cuda | mixed | 1 | 3 | 41.26 | 41.13 | +0.1% | 4/8 | 1.007 |
| cuda | fp64 | 1 | 1 | 36.13 | 31.81 | +12.6% | 8/8 | 1.004 |
| cuda | fp64 | 4 | 1 | 36.48 | 31.81 | +12.5% | 8/8 | 1.013 |
| cuda | fp64 | 1 | 3 | 41.53 | 41.72 | -0.3% | 3/8 | 1.009 |
| rocm | fp32 | 1 | 1 | 41.79 | 33.43 | +19.0% | 8/8 | 0.995 |
| rocm | fp32 | 4 | 1 | 41.57 | 34.79 | +17.0% | 8/8 | 1.049 |
| rocm | fp32 | 1 | 3 | 45.28 | 45.94 | -0.1% | 4/8 | 1.037 |
| rocm | mixed | 1 | 1 | 58.83 | 51.12 | +13.0% | 8/8 | 1.025 |
| rocm | mixed | 4 | 1 | 58.92 | 51.22 | +13.2% | 8/8 | 1.018 |
| rocm | mixed | 1 | 3 | 62.74 | 62.75 | -0.2% | 2/8 | 0.990 |
| rocm | fp64 | 1 | 1 | 60.40 | 53.43 | +12.7% | 8/8 | 1.053 |
| rocm | fp64 | 4 | 1 | 62.78 | 55.29 | +12.2% | 7/8 | 1.024 |
| rocm | fp64 | 1 | 3 | 66.85 | 64.79 | +3.0% | 6/8 | 1.026 |

| GPU | Profile | Case | Phase | A µs | B µs | Paired saving | B wins |
|---|---|---|---|---:|---:|---:|---:|
| cuda | fp32 | tiny_ties | warm | 2192.95 | 2109.10 | +5.3% | 7/8 |
| cuda | fp32 | all | warm | 5028.10 | 4855.24 | +3.5% | 6/8 |
| cuda | fp32 | single | warm | 4415.79 | 4128.33 | +4.1% | 7/8 |
| cuda | fp32 | mi_cov | warm | 1221.17 | 1222.88 | -0.6% | 4/8 |
| cuda | mixed | tiny_ties | warm | 2499.37 | 2615.50 | +0.6% | 4/8 |
| cuda | mixed | all | warm | 5461.15 | 5419.17 | +1.9% | 5/8 |
| cuda | mixed | single | warm | 4318.95 | 4238.52 | +0.6% | 6/8 |
| cuda | mixed | mi_cov | warm | 1812.08 | 1701.51 | +6.7% | 7/8 |
| cuda | fp64 | tiny_ties | warm | 3166.49 | 3022.71 | +4.8% | 8/8 |
| cuda | fp64 | all | warm | 30672.67 | 30832.35 | +5.8% | 4/8 |
| cuda | fp64 | single | warm | 27131.92 | 29093.49 | +0.3% | 5/8 |
| cuda | fp64 | mi_cov | warm | 3030.02 | 2903.59 | +3.8% | 8/8 |
| rocm | fp32 | tiny_ties | warm | 1963.27 | 1531.97 | +21.7% | 8/8 |
| rocm | fp32 | all | warm | 4608.83 | 4469.73 | +5.3% | 7/8 |
| rocm | fp32 | single | warm | 3527.69 | 3563.91 | -1.0% | 4/8 |
| rocm | fp32 | mi_cov | warm | 2454.66 | 2365.17 | +2.0% | 6/8 |
| rocm | mixed | tiny_ties | warm | 2312.61 | 2016.20 | +11.1% | 7/8 |
| rocm | mixed | all | warm | 7282.00 | 6782.41 | +5.4% | 8/8 |
| rocm | mixed | single | warm | 4291.49 | 4191.20 | +1.7% | 7/8 |
| rocm | mixed | mi_cov | warm | 3473.91 | 3268.33 | +5.3% | 6/8 |
| rocm | fp64 | tiny_ties | warm | 2573.15 | 2352.34 | +9.8% | 8/8 |
| rocm | fp64 | all | warm | 10511.32 | 10274.75 | +1.9% | 6/8 |
| rocm | fp64 | single | warm | 7618.95 | 7616.83 | +0.8% | 4/8 |
| rocm | fp64 | mi_cov | warm | 4554.44 | 4555.15 | +3.9% | 5/8 |

### How to read the public cases

The [installed worker](../../../tests/release_measure/time_device_extrema.py)
runs the following cases in fixed order. The first compile alone can
include process-cold startup. `single` follows two cases in the same
process. Each pair uses two processes.

| Case | Rows × features | Shortlist | Max arity | Candidates | Metrics |
|---|---:|---:|---:|---:|---|
| tiny_ties | 48 × 6 | 4 | 3 | 16 | Pearson, Spearman, MI, R² |
| all | 384 × 32 | 12 | 2 | 98 | Pearson, Spearman, MI, R² |
| single | 384 × 32 | 12 | 2 | 98 | Spearman |
| mi_cov | 2,048 × 48 | 16 | 2 | 168 | Pearson, MI, R² |

All use `mi_approximate=True`, seed 41, one repeat and a 0.2 decision
threshold. The complete eight-phase wall and CPU records include compile,
first analysis, warm analysis, target update, changed analysis, restore,
restored analysis and close. Peak RSS includes the oracle and interpreter.
It ranged from 300,304 to 302,784 KiB on CUDA and 156,124 to 160,020 KiB
on ROCm across both arms. Device peaks in the direct records are forecasts.

## Why this preserves results

- Both selectors already return the winning row indices to the host.
  The device score table is row-major. With one survivor, copy exactly
  `metric_count` elements beginning at `winner × metric_count`, using
  the checked input width even if the output stride is larger. Check
  `winner < total_rows` after sentinel removal. This applies even when
  multiple rows were requested and only one primary score was finite.
  Zero rows still return empty. Two or more winners retain the gather.
- Ranking, precision, arithmetic, candidate order and target generation
  are unchanged. CUDA keeps the completion fence for selection. The extra
  fence belonged to the removed gather. HIP still reads through the same
  explicit-copy or synchronized managed-storage helper. Ranking occurs
  outside graph capture. There is no graph speedup claim.
- A separate GDB probe counted entries to the double gather host stub
  for k=1 with one column, k=1 with four columns, then k=3 with one.
  Both payloads gave winner 31 throughout on both devices. A had counts
  `1,1,1`, B had `0,0,1`. These are launch-site witnesses. Timings were
  taken separately without debugger instrumentation.

### The reservation still matters

An earlier [pilot](https://github.com/onlyxItachi/GAFIME/commit/1331d8e4e9e75f5f2fd9ae6dc19371ae3f8a1e61)
also skipped reserving the gather scratch. It **failed** the first
strict paired comparison on CUDA. The k=3 forecasts were 4 bytes lower
in fp32 and 8 bytes lower in mixed and fp64. During growth the allocator
can hold old and new buffers together. Omitting a reservation changes
future capacities. In reverse case order the mixed/fp64 four-column
forecast **rose by 24 bytes** on each device. The subsequent one-column
forecast fell by 24 bytes. Small changes can still affect admission
exactly at a budget boundary.

B retains the established allocation sequence. All 216 matched direct
case pairs, including controls, agreed exactly on forecasts. The evidence
keeps the first failed pair and one reverse-order diagnostic pair per
device as negative controls, outside the timing summaries. The failed
wrapper logged only its first process before rejecting the pair. The
second record is pinned at packet creation. The diagnostic wrapper
overwrote the second process start variable with the last rank record.
Its log retains that record, the end timestamp and the worker digest.
No start time was inferred. The final measurements used the strict
wrapper with intact clocks for both processes.

### Correctness controls

Direct workers sort complete device results on the host, excluding
nonfinite primary scores and breaking ties by candidate ID. They check
ascending and descending signed correlations, duplicated metrics,
target reversal and restoration, padding, untouched tails and the
underfilled result. A zero-score tie and a negative winner also run through a
[legacy ABI test](https://github.com/onlyxItachi/GAFIME/commit/7d9baba7ef0125a8f7dbd5933ec6e66cf552de59)
added after B. This later commit changes only the Rust test. The packet
retains physical receipts for the typed extrema and split/full draw
tests on B and their rerun with the legacy extension against the same B
payloads. The duplicated success lines are the harness's grep checks.

Two closely spaced positive Pearson scores can square to the same
subnormal R² in fp32 or fp64. The worker swaps the rows. Choosing the
Pearson winner by rounded R² would then take the lower Pearson value on
the tie. With one draw that would give a Pearson p-value of 0.5 instead
of 1. The actual CUDA native p-values were `[1, 1]`. ROCm supplies the
score counterexample only. No reduction order or statistical decision
rule changed.

The installed worker compares reports on the original, replacement and
restored targets against complete same-device adaptive draws. Independent
shuffle reconstruction and host ordering, exceedance counts and decision
logic check the result including candidate identities and metric bytes.
Every worker in a backend/profile cell matched on inputs, reports and
full-draw fingerprints. The oracle tests selection and decisions.
It shares the numerical implementation of each individual score. Offline
replay checks the receipts and the rounded-square counterexample. It
cannot reconstruct unrecorded device calculations from fingerprints.

## Offline replay

Run from this directory with Python 3.11 or newer. The reader uses only
the standard library. Set `NEW` to a new empty directory if exporting.

```sh
python3 -IB replay.py
python3 -IB replay.py --all-phases
python3 -IB replay.py --json > "$NEW/packet.json"
python3 -IB replay.py --driver sgdirect29.py > "$NEW/direct.py"
```

[The reader](replay.py)
checks the manifest, bounded XZ stream, archived script bytes, worker hashes and placement, process windows, guard outcomes, repetitions,
timing summaries and equality of results. The traces and six pilot workers
are kept separate. `--json` emits the entire decoded record.
`batches[name].raw` maps worker filenames to exact text including LF.
The corresponding `log` contains wrapper rows or selected test and trace
lines. `events` contains the guard records and periodic samples.
`drivers` holds historical capture and analysis scripts as inert text.
Some wrappers refer to their original workspace layout. The exploratory
`sgsum29.py` names the diagnostic series. Replay here explicitly selects
the final strict series and uses paired percentage savings for both tables.

## Physical scope and reproduction

The measurements ran on the campaign workstation on 2026-12-29 UTC,
with an RTX 4060 Laptop GPU and a Radeon 890M. The workers requested
device 0. The [workstation inventory](../v1.1-host-retention/identities.json)
is separate hardware context. These workers did not record device UUIDs,
exact driver versions or live clock frequencies. The public workers verified
the installed extension and Python files against the wheel and checked
the mapped object identities. Process affinity was CPUs 2–3 on Linux
7.0.0-56-generic. The direct and public wrappers used fresh Python
interpreters. The public runner and the ABI helper are pinned to their LF
bytes in revision A. CPython 3.15.3 and NumPy 2.5.5 appear in the public
worker receipts.

The campaign serialized guarded batches with other scheduled heavy work.
The guard logged start and finish in UTC seconds, periodic memory samples,
and endpoint readings for device activity, memory and power where available.
For the timed CUDA batches the start utilization samples ranged from 9 to
70%. These can include preceding work and display activity. There were
no other CUDA compute processes in the start samples. This is a shared
machine with dynamic clocks. No samples were filtered for timing noise.

Use the exact revisions from the manifest and fresh source exports. For
the common wheel, use Rust 1.100.1, maturin 1.16.0, a locked Release
build for CPython 3.15 and a clean environment with Polars 2.2.0 and
NumPy 2.5.5. Build `src/cuda` and `src/rocm` separately for A and B
with CMake 4.5.1, Ninja, Release and GCC 15.2. CUDA used 13.5.37 with
`GAFIME_CUDA_ARCHITECTURES=89-real` and `GAFIME_CUDA_RT_BUILD_MODE=off`.
HIP used ROCm 10.2 with AMD Clang 24.0.0git and
`CMAKE_HIP_ARCHITECTURES=gfx1150`. Use default payloads. Keep new
artifact identities separate from this record.

Use trusted local builds and an isolated directory outside the checkout.
In the examples, `ROOT` is a clean LF checkout of A, `PY` the installed
interpreter, and `LIB` the absolute matching payload path for the arm.
Unset both payload overrides, the boundary override, cache tuning and
visibility masks before selecting one library. Set `BACKEND` to
`cuda` or `rocm`. Run one measured worker at a time under an equivalent
resource guard.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
HELPER="$ROOT/tests/release_measure/cold_lifecycle.py"
RUNNER="$ROOT/tests/release_measure/time_device_extrema.py"
nice -n 12 taskset -c 2,3 "$PY" -IB "$NEW/direct.py" "$BACKEND" "$HELPER" \
  "$LIB" "$LIB_SHA256" "$ORDER" > "$NEW/$STEM.jsonl"

# In Bash, for the installed comparison
export "GAFIME_${BACKEND^^}_V1_LIB=$LIB"
nice -n 12 taskset -c 2,3 "$PY" -IB "$RUNNER" run "$BACKEND" "$ARM" "$PAIR" \
  "$A_SHA" "$WHEEL" "$PAYLOAD_SHA" --precision "$PROFILE" > "$NEW/$STEM.json"
```

For each device use direct arm sequences
`AB AA BA BA BB AB BA AA AB AB BB BA` with order codes
`0 2 1 2 0 3 3 1 2 1 3 0`. Bit 0 reverses case order and bit 1
reverses profile order. For installed runs repeat each device/profile
cell with `AB BA BA AB BA AB AB BA`, mapping A to `off` and B to `on`.
Pass pairs 1–4 twice in sequence. `PAYLOAD_SHA` is the full source
commit and `LIB_SHA256` is the file digest. The older installed worker's
`compare` command assumes different wheels. This experiment varies only
the payload, so use the pair logic in this directory instead. These
measurements cover the named local routes and confer no release qualification.
