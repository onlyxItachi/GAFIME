# Binary Pearson on one x86 thread

[Run D](TIMINGS.md) measures one fixed, cache-hot permutation decision at
[30e6a376](https://github.com/onlyxItachi/GAFIME/commit/30e6a376144aa580afcd1c23892cd73ad1959b5f).
The inputs are already packed. Each request examines 8 or 32 binary columns
of 1,024 rows against 20 stored target permutations. It reports a single
two-sided family correction. Input preparation, shuffling and public engine
execution are outside this experiment.

The eight-column layout finished ahead of the scalar cutoff in all eight
paired workers for each of the two CPUs, two compilers and two widths.
For example, at width 32 on logical CPU 2 under GCC, the median request took
**480 ns** with the transposed layout, **880 ns** with per-column vector
counts, and **1,875 ns** with scalar counts and the same cutoff. Layout
conversion took 110 ns measured separately. At width 8 under Clang on CPU
8, the vector requests took 300 and 350 ns respectively, with another 50 ns
for layout conversion. That leaves little headroom over direct vector counts
for a single use. These cases fit in cache and have just two support classes.
The experiment does not establish a dispatch threshold.

**Run A is excluded.** In [the earlier binary](diagnostic-a/TIMINGS.md),
Clang emitted the p-value division after the stop clock. D requires the
plan, answer and layout to be available at their measurement boundaries.
GCC inlined both measured request paths in `study`. The call to `answer`,
its division and return, then the end clock occur at these hex addresses
in the D binaries.

| Path | Call | Division | Return | Stop |
| --- | --- | --- | --- | --- |
| GCC first | 512a | 47e8 | 47fc | 512f |
| GCC second | 53fd | 47e8 | 47fc | 5402 |
| Clang | 41d5 | 469f | 46af | 41da |

The GCC call at `490f` belongs to verification and warmup. The supplemental
`caller-*.txt.xz` extracts contain GCC's `study` and Clang's `main`, obtained
with `objdump -Cd -Mintel` from the binaries identified in `build.sha256`.
Replay checks both timed paths, the layout boundaries and the Clang calls
into `request`. The barriers constrain the compiler. They do not imply
hardware serialization.

## What the clocks include

- `cell` uses scalar POPCNT and signed FP64 normalization per intersection.
  `cut` uses scalar POPCNT with two support-specific integer thresholds.
  `direct` uses a vector population count and horizontal sum per column.
  `stripe` accumulates eight columns in parallel using a transposed layout.
- D request clocks include the nested plan clock, joint counts, group votes,
  mask union and p-value. Parity checks and printing follow the stop clock.
  Each round separately measures the layout transform. Its cost is added
  only in the explicitly labeled estimate.
- [The design](protocol.md) pairs arms within each process. See
  [all worker medians and ranges](absolute.csv) and [paired ratios](ratios.csv).
  Each CPU, compiler and width stands alone. These short timings are sensitive
  to clock granularity, warmed caches and other desktop activity.
  [Topology and provenance](provenance.json) record CPU affinity, SMT siblings,
  shared L3, governor and maximum frequency settings. They do not measure
  attained frequency or prove isolation. Active ticks sum the changes in user,
  nice, system, IRQ and soft IRQ fields of the four logical CPUs surrounding
  each worker. The counters are too coarse to rule out interference.

## Decision contract

At threshold `0x1.4f2ec413cb52bp-4` the group masks are `[0,0]` and
`[656384,2562]` for widths 8 and 32. The represented FP64 decisions give
`1/21` and `7/21`. Draw 16, column 5 (zero-based) ties the observed squared
correlation at exactly `3/448` over the reals, but the rounded score is one
binary64 step lower. Substituting the real tie would change the correction.
The integer comparisons in this fixture preserve the represented decision.
No general-domain significance claim follows.

GCC, Clang and a separate Clang ASan/UBSan verification build checked 640
joint counts and signed score words plus 52 decisions each. D also checked
4,960 prefix comparisons per binary outside the timing interval. The replay
independently reconstructs target membership, signed scores, thresholds,
masks and the timed p-values. It checks both launch and round order, the raw
worker byte ranges and the generated tables. It cannot repeat hardware checks.

## Reproduce

Use Python 3.11+ with IEEE binary64. In this directory run

```sh
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py
```

Optionally pass `--source ROOT_D` and `--diagnostic-source ROOT_A` to verify
the corresponding source files after CRLF to LF conversion. Each
`workers.jsonl.xz` preserves all 32 original streams in order. The byte
offsets, lengths and hashes in the corresponding provenance index address
the decompressed bytes. `build.sha256` is the historical build manifest.
Executable digests identify the measured binaries, which are excluded here.

For a new experiment at the recorded revision, use an isolated directory
with the eight files in `sources.sha256` at their relative paths. Run
`python3 -IB tests/gpu/experiments/pearson_groups.py --header > pearson_groups_fixture.cuh`.
Use the compiler commands in the provenance index. Run each executable with
`verify` and inspect `objdump -Cd -Mintel` before timing. The hardware must
expose POPCNT, AVX512F and AVX512VPOPCNTDQ. Use only the two optimized
binaries for `taskset -c CPU ./cpu-COMPILER bench LAUNCH` in indexed order.
The filename format is `CPU-COMPILER-LAUNCH.jsonl`. Document actual topology
and preserve new results separately.
