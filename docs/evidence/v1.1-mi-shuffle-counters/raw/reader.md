# PM34 offline worker reader

Python 3.11+ standard library. The format is bound to
`84df92806cc81010165c57ceee1a79dccafaf747`,
`tests/gpu/experiments/host_mi_shuffle_perf.md` and the corresponding
`-DGAFIME_L34_PMU` executable. The independent L34 oracle `words.json`
came from `lane34-tools/words.py` at the unchanged shuffle baseline
`d1d002acba3160bf5b366dfc3b8ef3b157fd7a23`. The reader pins its SHA-256.
That oracle uses integer source words, absolute stream steps, exact
remainder and draw-major output hashes. The PMU change preserves all
ten inputs and the same four draws.

## Procedure

Run from this directory. Supply a regular file from **one successful,
admitted process**. Use explicit identity fields even for renamed files.

```sh
python3 -IB selftest.py
python3 -IB read.py worker "$raw" --group div --cpu 2 --compiler gcc --tile 2048 --launch 0
python3 -IB read.py roster "$roster"
python3 -IB read.py roster "$roster" --out "$new_directory"
```

For a single worker, `--sha256 HEX` checks an independent digest and
`--compiler gcc` or `--compiler clang` records the externally supplied label.
Both are optional in this mode. `--k` is an alias for `--tile`.
The JSON result reports the key, hashes, observed min/max for all four
times and signed wall minus thread CPU time in ns, silent optional events
and staged divide diagnostics where applicable. Empty controls and
measured samples have separate ranges. Require exit zero.

The roster is UTF-8 CSV with this exact header.

```csv
group,cpu,compiler,tile,launch,file,sha256
```

Use canonical decimal identifiers, `gcc` or `clang`, tile 512 or 2048 and
lowercase SHA-256 for each complete raw file. Paths may be absolute or
relative to the roster's directory. List each admitted fresh worker once.
Each supplied (group, CPU, compiler, tile) requires launches 0–7 exactly
once. No other groups are inferred. Supported groups are `portable`,
`freq`, `branch`, `div`, `l2`, `tlb` and `fill`. A repeated body, even
with a different header, fails. The roster and workers have respective
size limits of 1 MiB and 192 KiB. Output requires a new directory. Use
the tables only after successful exit and retain the original roster,
JSONL and independent execution receipts.

## Validation boundary

The canonical LF-terminated header binds the study, ordered Linux event
names, types and configs, launch, CPU, K, copy direction and eight arm
labels. Each of ten panels binds its order, N, draw count and two hashes.
All 640 samples must follow the Williams order. All 80 empty windows are
required. Unsigned 64-bit integers, positive clocks, positive equal PMU
enabled/running deltas, positive cycles and instructions and bounded
cumulative totals are mandatory. Optional events may be zero. No threshold
filters clock gaps, outliers or departures from predicted divide counts.

The executable checks kernel event IDs live, then emits ordered values.
JSONL omits the IDs themselves. Verify the binary, source, compiler,
untimed gate, PMU availability, raw mappings, process freshness and exit,
launch order, supervisor limits, CPU policy, affinity and occupancy from
independent receipts. A supplied roster can omit a planned stratum. Compare
it to the study plan. Preserve denied counters and failed attempts separately.
No combination of files establishes hardware correctness on its own.

## Tables

Each row keeps group, CPU, compiler and tile separate. All metrics include
overhead as recorded. Wall and thread time enclose the control calls.
The counters exclude kernel and hypervisor work. Selectors include copies.
Use the separate ordinary L34 build for timing conclusions.

- `workers.csv` binds each key to exact bytes through the roster's digest.
- `arms.csv` reports min, median, max and zero count for the eight samples
  per worker, panel, arm and field. Counter medians also divide by
  4(N−1) swaps. Only `freq` adds cycles/reference cycles per individual
  interval before summarizing.
- `empty.csv` keeps the first empty observation, ranges and medians for
  the four windows before warmup and four after measurement, and the
  ratio of the eight-window median to that field in the arm with the
  shortest median wall time. Ties use original arm order.
- `divides.csv` covers staged arms in `div` only. The prediction 4(N−1)/L
  assumes one hardware divide per linked loop iteration. Each row
  retains the number of matches and all eight signed observed minus
  predicted counts in occurrence order. Check the linked ISA separately.
- `pairs.csv` pairs within-worker medians A and B. It reports A−B in
  original units and A/B, with individual launch results. `same_tasks=1`
  flags same-width staged labels at N=2049 and K=2048. These are
  within-process controls. Compare select2 only with select4.
- `shifts.csv` takes each launch's tall A/B divided by its short A/B,
  including 131083 over 8197 and two adjacent-size sensitivity checks.

Signs indicate above, below or equal to one in launch order. Forward and
reverse split even and odd launches. Only staged pre-copies change order.
A zero denominator leaves the ratio blank and marks its sign `?`.
A summary requiring an undefined ratio stays blank. Use raw differences
near zero. Arithmetic and comparisons use exact fractions before decimal
display at 12 significant digits. The synthetic self-test exercises the
parser, roster and tables in memory and performs no hardware work.
