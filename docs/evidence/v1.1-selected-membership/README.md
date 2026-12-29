# Selected-descriptor membership in installed Core

With 16 rows and 1,025 columns, mixed-precision warm analysis went from
**26.884 to 22.048 ms** across eight matched process pairs. B took less
wall time in all eight pairs. With 65 rows, ten columns and the default
permutation and repeat counts, B was **slower in seven of eight**.
This is evidence for a particular wide, short workload. The study covers
Pearson on one Linux CPU and cannot establish a general speedup.

The [Core check](../../../crates/gafime-cpu/src/significance.rs) validates
the complete plan before accepting any selected row. B shares that
validation with creation of the descriptor source. Where the unary pool
doesn't need collecting, B also tries a checked
[lookup by logical row](../../../crates/gafime-orchestrator/src/plan/mod.rs).
An ID is a hint. Every selected descriptor must match in full and in order.
A generated source, any unconfirmed hint or a request for the full unary
pool retains the bounded family walk. Arbitrary external IDs retain their
bootstrap seeds. The change leaves family scoring, rescreening, permutation
maxima and paired draws in place.

## Installed comparison

The first two timings are warm wall medians in ms for A and B. Each fresh
process contributes the median of seven calls. Each ratio is the median
of eight **within-pair A/B time ratios**. Values above one favor B.
Warm CPU uses process time. Other ratios use wall time. First is the
first compiled analysis and After is the analysis after target replacement.
RSS gives the median paired difference in process high water in KiB, B
minus A. It includes setup, report checks and the bootstrap control.

| Case | Candidates | A ms | B ms | B warm wins | Warm | Warm CPU | Eager | First | After | RSS Δ KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| above | 525,825 | 26.884 | 22.048 | 8/8 | 1.263 | 1.175 | 1.158 | 1.236 | 1.180 | -66.0 |
| below | 524,800 | 27.267 | 20.789 | 8/8 | 1.371 | 1.236 | 1.152 | 1.213 | 1.223 | +4,156.0 |
| trivial | 1,275 | 0.583 | 0.562 | 7/8 | 1.031 | 1.032 | 1.032 | 0.905 | 1.006 | +28.0 |
| nodraw | 1,275 | 0.343 | 0.325 | 3/8 | 0.992 | 1.020 | 1.088 | 1.106 | 1.110 | -76.0 |
| medium | 32,896 | 2.055 | 1.495 | 8/8 | 1.352 | 1.284 | 1.103 | 1.221 | 1.230 | -246.0 |
| f32 | 525,825 | 31.055 | 24.735 | 8/8 | 1.248 | 1.161 | 1.184 | 1.202 | 1.169 | -2,118.0 |
| f64 | 525,825 | 26.146 | 20.067 | 8/8 | 1.288 | 1.188 | 1.220 | 1.282 | 1.316 | -124.0 |
| small | 55 | 0.429 | 0.454 | 1/8 | 0.935 | 0.851 | 1.009 | 1.014 | 0.975 | +68.0 |
| sample | 70 | 0.413 | 0.435 | 2/8 | 0.955 | 0.975 | 1.008 | 0.953 | 0.996 | +96.0 |
| leaf | 74 | 0.369 | 0.378 | 3/8 | 0.983 | 1.020 | 1.034 | 1.003 | 1.015 | +104.0 |
| quatern | 75 | 0.398 | 0.407 | 4/8 | 0.985 | 0.995 | 0.997 | 1.032 | 1.028 | -10.0 |
| awake | 525,825 | 16.307 | 16.524 | 3/8 | 0.982 | 0.992 | 0.982 | 1.030 | 0.980 | +4.0 |
| unary | 1,025 | 0.639 | 0.552 | 6/8 | 1.135 | 1.004 | 1.049 | 1.069 | 1.059 | -8.0 |

The largest improvements occurred with tens or hundreds of thousands of
candidates, few rows and bootstrap alone. All five wide cases with bootstrap
favored B in both process orders and both time windows. Their scores and
bootstrap summaries matched A. RSS varied, including a 4,156 KiB increase at
1,024 columns. The small case lost warm CPU and wall time in aggregate, with
wall ratios of 0.888 and 0.956 in the two windows. The inference-off control
(awake) changed sign across windows. Three capped cases also had warm A/B
ratios below one. The apparent unary wall saving came with a CPU ratio of
only 1.004. No timing threshold or statistical significance test selected
these results. They include both validation changes and variation on a
shared machine. They cannot price either code change in isolation.

## Cases and controls

Each [case string](replay.py) gives rows, columns, precision, permutations,
maximum arity, per-arity cap, number of features for higher arities and
repeat count. The engine requests Core, Pearson alone, a resident handle
and 50 inference rows. The small case uses the default counts of 25
permutations and three repeats. The awake case uses one repeat and no
permutations, which disables inference.

| Case | Worker argument |
|---|---|
| above | `16:1025:mixed:0:2:600000:1025:3` |
| below | `16:1024:mixed:0:2:600000:1024:3` |
| trivial | `65:50:mixed:3:2:5000:50:3` |
| nodraw | `65:50:mixed:0:2:5000:50:3` |
| medium | `32:256:mixed:0:2:50000:256:3` |
| f32 | `16:1025:fp32:0:2:600000:1025:3` |
| f64 | `16:1025:fp64:0:2:600000:1025:3` |
| small | `65:10:mixed:25:2:5000:50:3` |
| sample | `128:257:fp32:3:2:64:4:3` |
| leaf | `128:257:fp64:3:3:64:4:3` |
| quatern | `128:257:mixed:7:4:64:4:3` |
| awake | `16:1025:mixed:0:2:600000:1025:1` |
| unary | `32:1025:mixed:7:1:5000:4:3` |

The historical labels below and above bracket a batch boundary. At 1,024
columns there are **exactly** 1,048,576 descriptor words including unaries.
At 1,025 there are 1,050,625. Both public plans are unranked and
[materialized](../../../crates/gafime-orchestrator/src/plan/combos.rs).
Neither label establishes generated-storage coverage. Every inference
report recorded 50 selected IDs equal to their row indices. This is a
necessary hint for the direct route. There was no branch counter. Generated
plans, external IDs and invalid hidden descriptors need separate Rust tests.

Inputs use NumPy default_rng with the pair seed. Draw integers from −16
through 16 inclusive in row-major order, cast to binary32 for FP32 and mixed
or binary64 for FP64 and divide by eight. The target is the product of the
last two columns plus 0.25 times column zero. The second target reverses
its row order. All of these inputs are finite.

The two passes ran on 2026-12-29 UTC, 01:35:48–01:36:29 and
01:41:36–01:42:16. The first pass ran four pairs per case in table
order. The second ran four more in reverse case order. Each pass used
AB, BA, BA, AB. The eight pair seeds in order were 201, 201, 1201,
1201, 7, 7, 201 and 201. These are repeated inputs with three distinct
seeds, not eight independent datasets. A guarded phase held campaign and
workstation locks around each group of four pairs. Logical CPUs 2 and 3
were allowed with two Rayon threads and a nice increment of 12.
This reduces overlap with cooperating tasks without reserving the CPU.
The Linux x86-64 workstation reported an AMD Ryzen AI 9 HX 370 at sealing.

## What was checked

The worker times the first eager analysis, compile, first compiled call,
one warmup, seven warm calls, target update, changed analysis and restored
analysis. All clocks end at public return. The second update restoring
the original target, report traversal, the fresh changed-target control,
bootstrap check and close are outside those timings. The raw clock pairs
are wall and process CPU nanoseconds. Cache counters are continuous metric
hits, continuous metric builds and candidate-table hits after the seven
warm calls. The update clock measures installing the reversed target only.

The worker checked all nine original compiled reports and the restored
report against eager. The changed report had to differ in its metric
table and match a fresh eager call for the new target. The two arms agreed
in all 104 pairs on feature and target hashes, configuration, counters,
full metric buffer hashes, selected indices and serialized selected rows,
permutation and stability reports, decisions and the bootstrap check.
The marker paired counts selected rows of arity greater than one.

For the 192 processes with bootstrap the worker independently reconstructed
the selected unary signals or ordered products of centered features,
using the full original data for fitted means. It regenerated paired
indices from the seed, candidate ID and repeat and scored each resample
through the installed **unary Core Pearson** route. The mean and population
standard deviation had to equal the restored report in the declared
reduction precision. The 28,800 resampled scores contribute per-process
hashes. The Pearson scorer itself is shared. This check does not independently
derive permutation p-values or prove the identity of unreported intermediates.

Only the complete bmj4 schedule is included. The early bmj1 and bmj2 pilots
used a control that reconstructed only unary features and pairs. A higher
arity exposed that harness error. The corrected control handles every
factor in descriptor order. The bmj3 preflight is also excluded.

## Reproduce

Run the following from the repository root with Python 3.11 or newer.
Replay uses the standard library, reads recorded data and runs no engine code.

```sh
packet=docs/evidence/v1.1-selected-membership
python3 -IB "$packet/replay.py"
python3 -IB "$packet/replay.py" --json
python3 -IB -m unittest discover -s tests/release_measure -p test_selected_membership.py
```

[records.json.xz](records.json.xz) has SHA-256
`a126d5e0536d806901c95fe4362cc1fe040663680ef6cdb85d4bd07041c32a0e`.
The JSON contains both source trees, Git archive digests, build, harness
and wheel identities, phase logs summarized with resource readings, worker
start and end timestamps, and 208 records. Each worker record keeps every
measurement and digest. Process identifiers were removed. Original file
and log hashes are references for custodians of those private inputs.
Replay checks the public archive, portable worker, provenance, complete
ordered schedule, contracts, paired and repeated-seed observations and
canonical payload. It does not reconstruct private originals. The JSON
report includes every timing boundary and splits by window and order.

| Arm | Source | Wheel SHA-256 |
|---|---|---|
| A | `0903766cf05b465201cc86d8b914c45bbd500b30` | `a4094f502648122504219e6333df68593355291c39b8421b8000e556595d073e` |
| B | `d915d6720baeddb0cc4d01feb71232fcf633cd7e` | `7349a7f63efa4cc9882fabee1d9829c30c16458ed4579fa19bae163318f453d9` |

Both are local development builds with the same filename. Their version
string does not identify the published Stable wheel. Each used a fresh
Git archive and target directory, incremental builds disabled, Rust 1.100.1,
LLVM 23.1.5, Maturin 1.16.0 and CPython 3.15.3. The build command was
`maturin build --locked --offline --release --interpreter "$python" --out "$dist"`.
Install each wheel into its own environment with NumPy 2.5.5 and Polars
2.2.0 and keep source, archive, wheel and extension hashes for new runs.

For a **new measurement**, set `python` to the arm's installed interpreter,
`wheel` to its matching wheel file, `source` to its full commit above and
`checkout` to either measured checkout with original LF bytes. The
[portable worker](worker.py) uses
[time_draw_axes.py](../../../tests/release_measure/time_draw_axes.py)
beside [time_core_statistics.py](../../../tests/release_measure/time_core_statistics.py).
Both helpers are hash checked. The worker checks native and packaged
Python files against the given wheel. The caller must verify that wheel's
source independently. Rebuilt wheels can differ in bytes. The worker
accepts explicit paths, narrows arguments to the study and removes process
identifiers. Its own digest differs from the original capture.

```sh
unset GAFIME_V1_BOUNDARY_MODULE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
export POLARS_MAX_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1
runner="$checkout/tests/release_measure/time_draw_axes.py"
nice -n 12 taskset -c 2,3 "$python" -IB "$packet/worker.py" \
  "$runner" "$source" "$wheel" '16:1025:mixed:0:2:600000:1025:3' 201
```

Use a fresh process per arm and the ordered schedule above. Coordinate
exclusive measurement windows and check local resource limits first.
Record changes in placement, hardware, build identity or environment
separately. No accelerated backend or release qualification is implied.
