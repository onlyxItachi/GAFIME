# Core permutation order capacity

This Linux CPU comparison isolates the policy for retaining shuffled
target ranks and adaptive mutual information (MI) labels during maxT.
Both installed wheels include the same paired bootstrap implementation.
All calls here use mixed precision and one bootstrap repeat, which disables
bootstrap. There is no GPU, release or cross-platform qualification.

| Arm | Build source | Policy |
|---|---|---|
| D | `b0e93b0f828b80d5da6d8c0abec17a94beb4632d` | Require capacity for the entire largest window |
| L | `fa173fcc5755085051056f28878a21010508b415` | Allow a bounded number of simultaneous orders |

D is the same wheel as arm D in the [four-arm study](../v1.1-draw-four/README.md).
The shared results for below and above also reproduce that study's lo and
hi cases. These are fresh process timings. The [receipt](receipt.json)
identifies both trees, wheels and native extensions, toolchain, runtime
and unchanged measurement scripts from
`5ed7b95ca41174b0245eacfb81ebe62f91e42131`. The Rust delta between the
measured builds is confined to Core precision kernels, significance and
their tests.

## What fits

The [Core implementation](../../../crates/gafime-cpu/src/kernels/precision/draw.rs)
allows 16 MiB of additional retained order vectors per request. Mixed
Spearman uses eight bytes per row. Adaptive MI adds one label byte.
For an eligible target of at least two rows, divide 16,777,216 by the
bytes per order and round down. Limit the result to the largest window,
`min(draws, 32)`. Successive windows join before the next one starts.
Requests with no permutations or no rank or label use no slots. Orders
larger than 16 MiB stay local.

D allows reuse only if the entire window fits. The original runner's
`eligible` flag records that rule for **both arms** in these fixtures.
L also allows partial capacity. If the whole window fits, no atomic
operations are needed. Otherwise the first complete candidate needing
the order tries to take one request-local slot. If none is available,
the draw uses local ordering for the rest of the family. A successful
draw releases its vectors before returning the slot, including on early
error. Missing pairs always require local calculation. A later complete
candidate can still use the order. A draw never borrows another draw's
order or the observed target order.

| Group | Rows | Draws | Bytes per order | Historical eligible | L simultaneous orders | L payload bound in bytes |
|---|---:|---:|---:|---|---:|---:|
| below | 74,565 | 25 | 671,085 | yes | 25 | 16,777,125 |
| above, partial | 74,566 | 25 | 671,094 | no | 24 | 16,106,256 |
| large | 131,079 | 25 | 1,179,711 | no | 14 | 16,515,954 |
| boundary | 65,537 | 32 | 524,296 | no | 31 | 16,253,176 |
| roll | 65,537 | 33 | 524,296 | no | 31 | 16,253,176 |
| small | 1,025 | 25 | 9,225 | yes | 25 | 230,625 |
| none | 1,025 | 0 | 9,225 | no | 0 | 0 |

These are capacity calculations. The 33rd draw in roll runs in a new
window. The two Rayon workers may use fewer slots and do not establish
saturation or an actual denial. The bound excludes shuffled targets,
resident caches, candidate signals, paired copies, temporary sorts,
rank and histogram scratch, allocator overhead and other requests.
The recorded public counters cover continuous metric hits, metric
builds and candidate table hits. They do not measure order hits.

## Timings

Four rounds used fresh adjacent processes per arm in D/L, L/D, L/D,
D/L order. Groups shuffled in place each round with Python seed 741.
Even rounds reversed case order within workers. Each process contributed
the median of three warm compiled calls. Columns D and L give the median
of the four process medians in milliseconds. Ratios use unrounded
nanoseconds. A win means L was faster in that pair.

| Group | Shape | D warm | L warm | Warm D/L | L wins | Eager D/L | After replacement D/L |
|---|---|---:|---:|---:|---:|---:|---:|
| below | fixed | 174.6339 | 181.6706 | 0.961 | 1/4 | 1.037 | 0.980 |
| above | fixed | 290.3336 | 174.0994 | 1.668 | 4/4 | 1.630 | 1.604 |
| large | fixed | 542.9584 | 339.0685 | 1.601 | 4/4 | 1.786 | 1.685 |
| small | screen | 2.9508 | 2.8427 | 1.038 | 3/4 | 0.984 | 1.042 |
| small | fixed | 1.3227 | 1.3095 | 1.010 | 2/4 | 1.127 | 1.023 |
| small | masked | 2.6181 | 2.6496 | 0.988 | 3/4 | 0.934 | 0.921 |
| none | screen | 0.0742 | 0.0790 | 0.939 | 1/4 | 0.813 | 1.035 |
| none | fixed | 0.0711 | 0.0717 | 0.991 | 2/4 | 1.052 | 0.918 |
| partial | masked | 354.5150 | 268.5015 | 1.320 | 4/4 | 1.229 | 1.264 |
| boundary | fixed | 289.7498 | 168.7482 | 1.717 | 4/4 | 1.633 | 1.763 |
| roll | fixed | 308.6956 | 182.5250 | 1.691 | 4/4 | 1.688 | 1.626 |

L won all 20 warm pairs at partial capacity across above, large,
partial, boundary and roll. For above, the median fell from 290.3 to
174.1 ms. The below case already fit the old policy. There L was 4.0%
slower by median and lost three of four warm pairs and all four first
analyses after replacement. The two row counts produce different data.
Each comparison uses matched inputs at one size.

Some controls varied substantially. With no permutations L's screened
median rose 6.5%. Small masked won three pairs for L but its median
increased. In round three the L process recorded 12.691, 8.522 and
6.279 ms against D's 2.603, 2.593 and 2.635 ms. All samples are included.
Target replacement alone also moved adversely in several groups. In roll,
L lost all four replacement pairs and its median rose from 0.181 to
0.236 ms. The subsequent analysis fell from 306.1 to 188.2 ms.

The largest input's median process RSS before the reference checks was
108,860 KiB for D and 110,714 KiB for L. For above it was 92,598 and
92,374 KiB. These marks include the interpreter, fixture, prior allocations
and other engine state. Replay reports per-case RSS comparisons only for
single-case workers. Multiple cases in small and none share a process.

The jobs ran serially under a workstation lock on December 28, 2026.
Starting one-minute load ranged from 1.52 to 3.41. The lowest sampled
available memory was 9.855 GiB. Four pairs, shared workers within some
groups and uncontrolled system noise limit inference. The comparison
establishes neither a general latency bound nor a guaranteed allocation
saving.

## Workloads and numerical checks

The input uses NumPy PCG64 seed 201, six normal columns narrowed to
binary32 and a target of `-x[:, 0] + x[:, 2] / 8`. Fixed tests six
unaries. Screen also tests all six pairs of the four features selected
on each target. Masked uses that same screening policy after dropping
values in columns 1, 3 and 5 at strides 17, 31 and 43 from offsets 0, 1
and 3 respectively. Only the features are masked. For partial the
missing counts are 4,387, 2,406 and 1,735. Boundary and roll request
Spearman alone. All other cases request Pearson, Spearman, adaptive MI
and R² in that order. The MI ceiling is 96 and the significance shortlist
limit is 50.

The [runner](../../../tests/release_measure/time_draw_axes.py) timed
eager analysis, compilation, the first compiled call, warm calls,
replacement with the reversed target and the next analysis separately.
One compiled warmup was checked and discarded. Compiled calls matched
eager output. The changed target matched a fresh uncached analysis.
Restoring the initial target restored the original output. Report
traversal, digest checks and handle close were outside the clocks.
There was no separate resident timing loop.

All eight records per case agree on inputs, ordered score bytes,
report hashes, warnings, target replacement, counters and numerical
checks. The report hash covers ordered candidates, diagnostics,
permutations, stability, decision and effective precision. Every original
target had a detected signal with anchor `interaction:0`. With permutations,
the anchor has zero exceedances in each requested metric and p-value
`1 / (draws + 1)` below 0.05. The zero-draw controls have neither
permutation p-values nor a maxT replay.

Off the clock each worker reconstructed the shuffles with engine seed 7,
updated the target in a separate no-significance analysis, re-screened
as needed and took the metric maxima. Pearson and Spearman use absolute
strength. The runner checked every reported p-value using inclusive
exceedances and the add-one correction. Across the 88 case records this
covers 1,920 shuffled analyses and 2,016 candidate-metric p-values.
The reference shares installed metric implementations. The archive keeps
the resulting count matrices and maxima hashes. It does not contain the
internal draw vectors or provide an independent scalar metric oracle.

## Replay and reproduce

The [case records](cases.jsonl) store identical numerical fields once per
workload. The [samples](samples.csv) preserve every clock in nanoseconds
and the process high-water marks in KiB. The [worker records](workers.csv)
give chronology, process IDs, guard status and elapsed time, initial load,
minimum sampled available GiB, JSONL hashes and GNU time fields. Process
clocks include startup and reference work. The [replay](replay.py)
checks the receipt, scripts and tables, reconstructs each original Linux
JSONL and time stream, checks their hashes and recomputes the medians
and paired ratios. The combined chronological JSONL SHA-256 is
`c1a717ff20879fa2ef344c53451cab491cd609a47f78116e077b348fc2ede743`.

Use Python 3.11 or newer. Replay needs only the standard library. The
[tests](../../../tests/release_measure/test_draw_limits.py) also regenerate
the launch plan and, with NumPy installed, both input hashes for each case.

```bash
d=docs/evidence/v1.1-draw-limits
python3 -I "$d/replay.py"
python3 -I "$d/replay.py" --summary
python3 -I "$d/replay.py" --worker above-2L
python3 -I "$d/replay.py" --time above-2L
python3 -I "$d/replay.py" --chronological | sha256sum
python3 -I "$d/replay.py" --schedule
python3 -m pytest -q tests/release_measure/test_draw_limits.py
```

With the original capture, `--check-raw DIRECTORY` compares every recovered
byte against `DIRECTORY/GROUP/ROUNDARM.jsonl` and the matching `.time` file.
Replay does not need the original wheels or a running Core installation.

For fresh timing use clean Git archives for the two build sources,
separate empty Cargo target directories and `CARGO_INCREMENTAL=0`.
Build each wheel with `maturin build --locked --offline --release
--interpreter "$python"` and install each into its own environment.
Use the tool versions in the receipt and the exact measurement scripts
with LF endings. The original wrapper checked the source tree and wheel
hashes. The runner compared Python files and the native extension against
the supplied wheel. Run from outside the checkouts. In launch order,
`--schedule` gives each worker name followed by the runner flags after
the source and wheel arguments. For example, for above-2L use the L
interpreter and absolute wheel and script paths.

```bash
unset GAFIME_V1_BOUNDARY_MODULE
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1 \
  nice -n 12 taskset -c 2,3 /usr/bin/time -o 2L.time -f '%e %U %S %M %c %w' \
  "$wheel_python" -I -B "$runner" fa173fcc5755085051056f28878a21010508b415 \
  "$wheel" --reverse --precision mixed --rows 74566 --shape signal-fixed \
  --metrics default --draws 25 --bootstrap 1 --repeats 3 > 2L.jsonl
```
