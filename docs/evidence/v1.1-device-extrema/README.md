# Installed GPU maxT timings with projected metric queries

On 28 December 2026, the projected-query wheel returned warm adaptive
multi-metric analyses faster in **72 of 72 paired comparisons** on one
Linux workstation. The 18 workload medians ranged from 1.124× to 2.473×.
These comparisons came from 24 pairs of fresh processes. The three
multi-metric cases shared each process and its device history.

**Single-metric results were mixed.** Spearman alone keeps the original
plan in both arms. In the suite, the projected-query wheel took longer in
14/24 warm pairs and five of six cell medians. Starting Spearman alone in
48 separate workers gave 12/24 slower pairs and three slower medians.
In isolation, on was slower in all four ROCm mixed pairs. CUDA FP64 moved from
0.890× in the suite to 1.166× in isolation. These controls do not establish
timing parity or identify a cause for the losses.

## Warm analysis wall times

Each arm shows the median of four process medians in milliseconds. For the
ratio, divide off by on **within each pair**, then take the median of the
four ratios. Ratios above one favor on. Ratios use unrounded nanoseconds.
`single` ran third in the suite with three warm calls, like every suite
case. `isolated` ran only that same Spearman case with 15 warm calls.

| Backend and precision | Case | Off ms | On ms | Off/on | Ratios in pair order |
| --- | --- | ---: | ---: | ---: | --- |
| cuda-mixed | tiny_ties | 4.692 | 2.936 | 1.588 | 2.277, 1.674, 1.502, 1.355 |
| cuda-mixed | all | 14.216 | 7.133 | 1.993 | 4.220, 2.266, 1.224, 1.720 |
| cuda-mixed | single | 4.476 | 5.772 | 0.774 | 1.514, 0.811, 0.605, 0.736 |
| cuda-mixed | mi_cov | 2.282 | 2.120 | 1.124 | 1.309, 1.096, 1.152, 1.010 |
| rocm-mixed | tiny_ties | 3.758 | 2.203 | 1.682 | 1.443, 1.750, 1.659, 1.705 |
| rocm-mixed | all | 16.898 | 7.018 | 2.413 | 2.225, 2.646, 2.367, 2.459 |
| rocm-mixed | single | 4.393 | 4.192 | 0.998 | 0.939, 1.039, 0.958, 1.091 |
| rocm-mixed | mi_cov | 5.523 | 3.468 | 1.566 | 1.539, 1.862, 1.477, 1.592 |
| cuda-fp32 | tiny_ties | 3.622 | 2.416 | 1.528 | 1.464, 1.526, 1.531, 1.630 |
| cuda-fp32 | all | 13.727 | 5.720 | 2.401 | 2.388, 2.922, 2.324, 2.413 |
| cuda-fp32 | single | 4.381 | 4.839 | 0.936 | 1.001, 0.871, 1.017, 0.821 |
| cuda-fp32 | mi_cov | 1.836 | 1.277 | 1.331 | 1.117, 1.424, 1.670, 1.238 |
| rocm-fp32 | tiny_ties | 3.144 | 1.718 | 1.815 | 1.869, 1.761, 1.498, 1.928 |
| rocm-fp32 | all | 9.949 | 4.821 | 2.021 | 2.113, 1.928, 1.709, 2.219 |
| rocm-fp32 | single | 3.822 | 3.674 | 1.048 | 1.194, 0.998, 0.877, 1.099 |
| rocm-fp32 | mi_cov | 3.701 | 2.348 | 1.538 | 1.587, 1.488, 1.732, 1.358 |
| cuda-fp64 | tiny_ties | 5.954 | 3.696 | 1.671 | 1.972, 1.663, 1.679, 1.426 |
| cuda-fp64 | all | 75.282 | 32.491 | 2.237 | 3.393, 2.307, 2.167, 1.966 |
| cuda-fp64 | single | 24.388 | 27.503 | 0.890 | 1.221, 0.781, 0.818, 0.961 |
| cuda-fp64 | mi_cov | 5.334 | 3.093 | 1.788 | 1.759, 1.463, 1.817, 2.302 |
| rocm-fp64 | tiny_ties | 4.358 | 2.615 | 1.637 | 1.631, 1.432, 1.643, 1.798 |
| rocm-fp64 | all | 26.771 | 10.800 | 2.473 | 2.419, 2.579, 2.362, 2.527 |
| rocm-fp64 | single | 7.609 | 7.778 | 0.978 | 0.927, 0.950, 1.005, 1.007 |
| rocm-fp64 | mi_cov | 7.578 | 4.361 | 1.747 | 1.133, 2.011, 1.597, 1.897 |
| cuda-mixed | isolated | 4.545 | 5.500 | 0.919 | 1.002, 0.810, 1.001, 0.837 |
| rocm-mixed | isolated | 4.185 | 4.238 | 0.984 | 0.994, 0.987, 0.949, 0.981 |
| cuda-fp32 | isolated | 4.121 | 4.520 | 0.917 | 1.068, 0.695, 0.995, 0.839 |
| rocm-fp32 | isolated | 3.681 | 3.546 | 1.001 | 0.849, 1.006, 1.158, 0.996 |
| cuda-fp64 | isolated | 29.315 | 25.140 | 1.166 | 1.215, 1.173, 1.158, 1.005 |
| rocm-fp64 | isolated | 7.699 | 7.566 | 1.018 | 0.961, 1.032, 1.003, 1.038 |

All 18 multi-metric medians also favored on for first analysis, analysis
after target replacement and analysis after restoration. On lost 4, 5 and
2 of those 72 comparisons respectively. Only 9 of the 18 compile medians
favored on. Startup, compilation and target changes are separate costs.
The measurements provide no kernel throughput or end-to-end guarantee.

## Work and decisions

The [source argument](../v1.1-device-extrema.md) explains why a per-metric
query can return the maxT extremum. Here `off` was `e9492e16`, with a
full-width ranked query. `on` was `704fcc2e`, with projection for
multi-metric device extrema plus the accompanying host checks. Both
already used split adaptive maxima. The Python sources, Cargo.lock and
backend sources matched. This comparison covers the installed Rust
changes together, including the single-metric path through the new
extremum helper. It cannot attribute the difference to column count alone.

| Suite order | Rows × columns | Retained | Max arity | Candidates | Metrics |
| --- | ---: | ---: | ---: | ---: | --- |
| tiny_ties | 48 × 6 | 4 | 3 | 16 | Pearson, Spearman, MI, R² |
| all | 384 × 32 | 12 | 2 | 98 | Pearson, Spearman, MI, R² |
| single | 384 × 32 | 12 | 2 | 98 | Spearman |
| mi_cov | 2048 × 48 | 16 | 2 | 168 | Pearson, MI, R² |

The [runner](../../../tests/release_measure/time_device_extrema.py) used
five permutations, seed 41, one repeat, eight tested candidates, threshold
0.2, approximate MI, a per-arity cap of 256 and `keep_in_vram=False`.
`all` and `single` shared inputs. The runner checked installed files
against the wheel, executable mappings against the extension and supplied
payload, GPU placement, profile, typed snapshot and family size.

For each target it also analyzed the observed data and five independently
shuffled targets with permutations disabled on that same device. It
re-screened each draw, took finite maxima over all candidates (absolute
Pearson and Spearman), and sorted observed strengths with numeric
candidate-ID tie breaking. Inclusive exceedance counts plus one, divided
by six in output precision, gave the expected p-values. It checked the
signal decision at the typed threshold. Counting each of the 24 suite
cells once per target, the five draws visited 3–5 distinct sets of
features in higher-order interactions. In 376 of 720 comparisons across
draws and metrics, a higher-order maximum strictly beat the unary maximum.

Each successful worker matched that reference for both targets. Warm
and restored reports reproduced the first, and replacement changed it.
Within each backend and profile the arms matched exactly on input,
report and full-draw fingerprints, including the independent Spearman
cohort. Report hashes cover ordered IDs and tuples, metric bytes, tested
IDs and p-values, and the signal flag. Draw hashes cover each full
candidate table. Only digests survive for the reports and draws. Offline
replay cannot recompute p-values and decisions or certify hidden device
intermediates. Cross-device equality is outside this comparison. For
example, the CUDA and ROCm original `all` report hashes differ in every
profile, which alone does not identify which field differs.

## Timing and resource boundaries

Each worker ran in a fresh process. For each profile (mixed, FP32, FP64),
odd pairs ran CUDA then ROCm and off then on within each backend. Even
pairs reversed both orders. Start and finish logs matched the two sets
of 48 planned launches. All exited zero with distinct PIDs and disjoint
worker windows. The suite ran 00:33:23–00:34:34 UTC and the isolated
control 00:44:20–00:45:26 UTC, rounded outward. The cooperative locks
serialized these jobs. Clock state, carryover, display activity and other
system load could still matter. Before launch the CUDA utilization sample
reached 95% in the suite and 97% in isolation. The corresponding AMD busy
maxima were 7% and 5%. A sample can reflect recent work.

Every `ns` entry is [wall, process CPU] in nanoseconds through synchronous
public return. Only the first case can include process-cold GPU startup.
Input creation, lazy traversal, verification and independent draws are
outside those calls. The suite nevertheless executes verification and
reference work between cases. `process_peak_kib` is Linux
`getrusage(RUSAGE_SELF).ru_maxrss` near worker completion. GNU `time`
records elapsed seconds, peak RSS in KiB, involuntary and voluntary
context switches through process exit. Its peak differed from the
worker reading in 49/96 processes, by up to 2,384 KiB. Both include
verification. Neither measures device memory. Minimum sampled host
memory available to the supervisor was 10.614 GiB.

## Replay offline

From this directory use Python 3.10+ with NumPy on a little-endian host.
The original ran NumPy 2.5.5. The first command prints the table rows.
The second also creates a fresh output directory. No installed GAFIME,
build, GPU or network access is needed.

```sh
python3 -IB replay.py
python3 -IB replay.py --restore recovered
(cd recovered && find isolated suite -type f | LC_ALL=C sort | xargs sha256sum | sha256sum)
```

The final command hashes the sorted relative-path checksum manifest.
Expect `cc8f314cd83015a3f71e2d2ae5cc1fcb1917e761b3e90c331e67ca12e99e104f`.
The 204 files total 395,878 bytes, comprising 96 worker JSON lines, 96
`.time` lines and 12 `compare-results` files, including their final LFs.

[workers.jsonl](workers.jsonl) is in launch order. It retains every timing
pair, original JSON SHA-256, literal GNU `time` line, lifecycle, PID and
selected supervisor observations. `guard` records whole-second UTC bounds,
wrapper elapsed seconds, minimum sampled available GiB, prelaunch busy
percentage for the relevant device and exit code. The final wrapper for
each cell also performed comparison. [identities.json](identities.json)
factors out common metadata, artifacts and repeated proofs. It records
the historical wrapper hashes, hashes of just the 48 worker launch lines
per cohort, and comparison hashes. The hashes identify those private
launch helpers. They are unnecessary for replay.

[replay.py](replay.py) checks both archive hashes, order and windows,
reconstructs each worker byte for byte, regenerates the inputs and calls
the checkout runner's `compare` on each group of eight. It verifies
each comparison's bytes against the original digest. For the exact
historical runner use `325d2f59a6ccbd0f82cd08e78d8f88cb9640abcb`,
SHA-256 `8cdaa7c641aba395d3e4223832d3e1798062930e627c8c5ec4ef05d1cd2f1da0`.
All 96 workers logged that version.

## Repeat on hardware

Use the full wheel source commits in `identities.json`. Build each from a
clean Git archive with a fresh Cargo target, `CARGO_INCREMENTAL=0`,
Rust 1.100.1 and maturin 1.16.0. Run `maturin build --locked --offline
--release --interpreter "$PY" --out "$ARM/dist"` with cached inputs.
Install each wheel into its own `$ARM/env` with CPython 3.15.3, NumPy
2.5.5 and Polars 2.2.0 on x86-64 Linux. The two arms shared one library
per backend from `0b4ca2b46836efaa96f59ef6fb0def62e493db72`.
The wrappers verified `src` equality, wheel and library receipts.

Use CMake 4.5.1, Ninja, Release and backend tests enabled. CUDA used
13.5.37 with `89-real` and `GAFIME_CUDA_RT_BUILD_MODE=off`. ROCm used
10.2 with Clang 24 and `gfx1150`. Device 0 was requested with the three
visibility variables unset. A [separate inventory](../v1.1-host-retention/identities.json)
with these payload hashes records an RTX 4060 Laptop GPU and a Radeon
890M. These timing workers did not record model names or device UUIDs.

Follow `workers.jsonl` in order outside the checkout. Set the matching
`GAFIME_CUDA_V1_LIB` or `GAFIME_ROCM_V1_LIB` to the absolute library
path. Use the recorded runner, the corresponding arm environment and
wheel, both full source commits, and a fresh output stem for each row.
Use Bash with `mode` set to `suite` or `isolated` and split `cell` into
`backend` and `profile` at the hyphen.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1
extra=()
if [[ $mode == isolated ]]; then extra+=(--single-only); fi
nice -n 12 taskset -c 2,3 /usr/bin/time -o "$out.time" -f '%e %M %c %w' \
  "$ARM/env/bin/python" -IB "$RUNNER" run "$backend" "$arm" "$pair" \
  "$SOURCE" "$WHEEL" "$PAYLOAD_SOURCE" --precision "$profile" \
  "${extra[@]}" > "$out.json"
```

After each group of eight run `python -IB "$RUNNER" compare "$DIR"/*.json`
where `DIR` contains only that mode, backend and profile. Record fresh
identities for new builds and measurements. These historical observations
do not qualify another revision, Metal, fixed-family execution, different
budgets or any release artifact.
