# Typed NumPy snapshots and target replacement

## What changes

An array whose dtype already equals the selected little-endian storage
type cannot acquire infinities through a dtype conversion. Layout changes
alone preserve that property. The NumPy adapter therefore skips the two
finite masks and their combination for each such input. At FP32 and
mixed precision it also skips the comparison against the FP32 finite
range. This eliminates row-scaled work even when the input already has
the requested layout.

The proof is structural. It says nothing about whether the data are all
finite. Existing NaNs and infinities still reach the same metric and
missing-data policies. Check X and y independently. The pre-cast finite
range check still rejects over-limit values that would round to the
largest finite FP32 value. The post-cast check still rejects a finite
source converted to a nonfinite value. Both checks keep their precedence
on an actual conversion. Resident hashing still takes a private immutable
snapshot before validation and binds the digest to the execution bytes.

The change applies to explicit replacement and the NumPy paired-input
fallback. Native contiguous paired acquisition already bypassed these
NumPy masks. There is no new native route, input lifetime, copying promise
or change in the statistical calculation.

## Why measure this boundary?

The [earlier dense MI campaign](../v1.1-dense-unary-mi/README.md) reported
an adverse first public target update. The hot histogram loop runs during
analysis. Ordinary unary replacement rebuilds the plan without scoring.
Only the screened pairs case in these panels also scores unaries inside
replacement. Two separate follow-ups distinguish a repeat of the earlier
observation from a new change to the Python input path.

Both studies use installed CPython 3.15.3 wheels on the AMD Ryzen AI 9 HX
370, NumPy 2.5.5 and Polars 2.2.0. The primary endpoint is the first
public `update_target` call on a previously scored, compiled Core handle.
The contiguous reversed label array exists before timing. The clock
includes conversion, serialization, admission, native replacement and
invalidation. The next report has a separate clock. Pairwise sums omit
intervening validation. A repeated cycle uses a different handle, one
discarded cycle and nine measured cycles. Recovery is checked against
the original report. The first replacement is a single observation per
process. Repeating an analysis in that process does not add observations
to the primary panel.

The primary fixture has 73,727 rows, six fixed-width MI unaries, mixed
precision, the 96-bin ceiling selecting 64 bins, one repeat, no permutations
and planning seed 201. Twelve paired blocks rotate the twelve workloads.
Four additional A/A pairs measure repeatability. For each endpoint, the
reported saving is the median of 100 × (A − D) / A across pairs. Arm
medians are separate statistics. A directional observation requires
at least 5% median wall change, ten strict wins or losses in twelve,
and the same direction in the median process CPU change and both
relative orders. Secondary endpoints are descriptive. The packets
retain all absolute changes of interest, including a separate list
of losses of at least 10%. No subset replaces the primary verdict.

## Historical replication

Seeds 4601–4612 used A `d991a61bc962007780048a1d6ff792f67e2a6cb0`,
T `65199b57ae86498cbfc1a5d81c7b4e60854bd107` and
D `3eb01c68099dfe05b42f2d9979f40df0884cd055`. All six orderings
appear twice. T adds descriptor preflight and temporal maxima. D also
adds the dense AVX2 counting work. These are different builds. This
test cannot isolate code placement or assign causality to AVX2.

| Mixed 73,727 unless marked | A µs | D µs | Paired saving | Wins / 12 |
|---|---:|---:|---:|---:|
| First public update | 100.915 | 107.240 | −7.42% | 5 |
| Next analysis | 457.155 | 352.250 | 22.73% | 12 |
| First update + next | 562.675 | 458.860 | 17.50% | 9 |
| Repeated update + next | 482.800 | 381.470 | 20.79% | 12 |
| Fresh handle, prepacked update | 12.205 | 13.795 | −18.94% | 2 |
| FP32 repeated update | 74.175 | 80.090 | −6.78% | 2 |

**Inconclusive first update.** The median paired difference was +9.875 µs.
A-first and D-first savings were +1.13% and −44.94%. Median A/A spread was
47.37%. The first combined latency also missed the win-count criterion.
Two A-to-D secondary comparisons did meet the adverse criterion, the
unscored prepacked probe and FP32 repeated replacement. The original
packet preserves 17 loss flags across all contrasts. Neither a faster
next analysis nor the noisy replication erases the earlier adverse result.

The historical ledger contains a refused preflight and a rejected untimed
attempt with a major fault. All sixteen measured blocks were accepted.
Small host page-in deltas occurred in two of these blocks. Primary
comparisons use every accepted pair under the preregistered rules.

## Selected-storage comparison

The second study uses fresh seeds 6001–6012. A and D each run first in
six blocks. X/Y are separate A/A worker pairs. Each arm loads its own
installed wheel in a fresh process. The two builds contain the same 25
unchanged Python modules and identical native extension bytes. Only
`gafime/v1_adapter.py` differs in the 26-module inventory. The historical
A/T/D labels above are local to the earlier study.

| Material | SHA or SHA-256 |
|---|---|
| A source | `6895fc17d6185603c796f6db1b5090b0901a88c4` |
| A wheel | `c2a4c0e3176912a08376e7d3aca3103fc6817c92e6baaccfb9df4a310b39248c` |
| D source | `f936cabc84fe15730384fe0413c1fb71396e18b5` |
| D wheel | `913198fa4d264be3cce09750d790bc985aa2e00cf9c3ae35d8e7e062e99c36f3` |
| Native extension in both | `5912bd3f553f0d06769418cef4bcec7edcbfa08363dabd73df3aff88a513817f` |

A differs from the integrated base `5d2e143113654991148f64f20c1f2c8bd1541104`
only in execution documentation. D precedes a test portability edit
and this evidence. The receipts describe the measured wheels only.

| 73,727 rows, mixed | A µs | D µs | Paired saving | Wins / 12 |
|---|---:|---:|---:|---:|
| First public update | 80.145 | 46.205 | 51.37% | 10 |
| Next analysis | 351.195 | 347.645 | 0.98% | 8 |
| First update + next | 434.145 | 399.659 | 10.28% | 10 |
| Repeated public update | 46.500 | 20.310 | 54.56% | 12 |
| Repeated update + next | 383.140 | 357.000 | 6.82% | 11 |
| Fresh handle, prepacked update | 11.270 | 11.560 | −2.46% | 4 |

**Favorable primary verdict, uncertain magnitude.** The median paired
difference was −41.9105 µs. Process CPU saving was 51.17% and the two
relative orders saved 44.76% and 55.23%. Yet the A/A median spread was
66.01%, with a median absolute gap of 52.620 µs. That gap is larger than
the measured paired difference. The zero-page-in subset won four of six
with 31.06% median saving. No accepted block was wholly sibling-idle.
All primary brackets had zero switches and faults. At indices 3 and 4
the monitor rejected two trials for sibling activity. Both favored D
and both accepted retries lost. A page-in preflight refusal at index 16
launched no worker. The ledger retains all 20 events.

**Repeated replacement has the clearer signal.** Here the A/A spread
was 1.37%. The combined update plus next analysis saved much less than
replacement alone. Neither the next analysis nor the prepacked probe
demonstrates a native scoring improvement. Repeated FP32 replacement on
the larger fixture went from 76.255 to 33.575 µs and won all twelve pairs.
For screened pairs the first update went from 802.159 to 724.225 µs,
with 9.74% median paired saving. The full panel contains no adverse
verdict or median wall loss of 10% or more. These are observations on
one host, with no physical accelerator timing or release qualification.

## Correctness and scope

* [Conversion probe](check_conversions.py) ran in each installed
  environment with `env/bin/python -IB check_conversions.py`. On this
  Linux host with NumPy 2.5.5 both produced 756 identical records,
  SHA-256 `3cf6b6498a1a6e2fbc2af422d4100c558c9c8cdb777623b72ed85a1e18847779`
  for the lines before the footer. It compares canonical bytes, digest
  ownership, source stability and exact exceptions across independent
  X and y dtypes, swapped and strided inputs, nonfinite data and
  near-range values. The wider-than-binary64 cases depend on long double.
* The focused installed D suite had 734 passes and 119 skips. Its source
  tests include the unsigned NaN-payload construction at
  `5ab7c41e4d03f93bd869f126605761461cbbee86`. The separate
  [generated-target lifecycle suite](../../../tests/python/test_v1_generated_target_lifecycle.py)
  passed 12 cases each on Core, the RTX 4060 Laptop GPU and the Radeon
  890M. CUDA and ROCm used existing default payloads from
  `31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb` with unchanged native
  sources and root CMake file. Skips are excluded from device evidence.
  No physical Metal run is claimed.

## Replay

[Historical packet](historical.json.xz) contains 121 entries and
[selected-storage packet](selected.json.xz) contains 112. The XZ streams
include the raw workers, guard observations, event chain, sources, plans
and summaries. They omit the installed wheels and datasets. The
[reader](inspect_record.py) checks the pinned packets, reconstructs the
primary comparison from raw measurements and displays recorded secondary
results without executing embedded code.

```bash
python3 -IBS inspect_record.py
python3 -IBS inspect_record.py --study selected
```

For the complete analysis on POSIX, export each to a **new** directory.
Inspect the sources and the instructions in its README before executing
them. Use the selected packet's manifest, tag, arms, final event and
summary digests printed by the reader for the corresponding replay.
Neither offline step requires a benchmark.

```bash
python3 -IBS inspect_record.py --study selected --export fresh-selected
cd fresh-selected
sha256sum -c MANIFEST.sha256
python3 -IB study.py replay 3af24a59722c9a4700408ce9004a1a516360f77a51646cf906e5a613fc160bf3 j61a1 7c649193f8034d0b6a290cd515f65419366f78f69ca932bd157e6e478a92cfaa 2da840fc05617a1b06fb0b80055406ea5355764d607a11a1220db54746f06a50
python3 -IB monitor.py audit 3af24a59722c9a4700408ce9004a1a516360f77a51646cf906e5a613fc160bf3 j61a1 7c649193f8034d0b6a290cd515f65419366f78f69ca932bd157e6e478a92cfaa 2fc0f005d93b154bb5da45f8f3a4d30b65ba64a56be1f111615e5b2411c2acd1
```
