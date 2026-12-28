# Fixed-width MI in installed Core analysis

J2 reduced warm compiled time in 73 of 88 pairs against E. At 131,079 rows,
six unary MI scores on ordinary mixed data took 26.6% less time by the
paired median. Compilation plus first use took 2.1% longer. Screened MI
with Spearman saved 2.0% in the primary window. A separate two-worker
diagnostic showed a similar small shift for Spearman alone. This study
supports a narrower claim for fixed MI scoring. It cannot establish a
general end-to-end or mixed-metric win.

| Arm | Exact development source | CPU fixed-width MI policy |
|---|---|---|
| E | `43d8dd1a3607aeadd1e7c8f9024afd67e90d3340` | Baseline counting joint and marginals together |
| J1 | `375010a35af94307e0a72078abb91b21239aa2aa` | Rejected pilot counting retained pairs in the bounds scan |
| J2 | `33bca97818923b6eeef213357bcf24612301e52c` | Use visited rows to choose joint-only counting |

For FP32 storage, including mixed, J2 can reconstruct both marginals from
the joint table. Its cost test requires at least `max(512, 8 × bins²)`
visited rows. A striped pass visits all input rows. A compacted array visits
only finite pairs. Score normalization still uses actual pair counts.
The configured 96 bins are a ceiling. FP64 and adaptive MI are controls.

## Primary paired measurements

Each window used its own fresh E processes on 2026-12-28 UTC. `jc1` ran
22:40:38–22:43:34, `jidx1` ran 22:54:51–22:55:30 and `jc2` ran
22:56:43–22:59:58. Compare each candidate only to E within its window.
Four rounds per case alternated which arm went first. Each fixture seed
(201 in rounds 1–2, 1379 in 3–4) saw each order once. The first five
smoke pairs in each primary window count once in round one.

All time changes are median paired `100 × (1 − trial/E)` percentages.
Positive means less trial time. Wins count strictly shorter warm medians
out of four. Sum combines compile and first call within each process
before taking paired changes. Eager is an independent API boundary.
Absolute ms below are medians of the four process medians in `jc2`.
These can move differently from paired percentages.

| Case | Rows | J1 warm (wins) | J1 sum | J1 eager | E → J2 ms | J2 warm (wins) | J2 sum | J2 eager |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m511 | 511 | +9.4 (2) | -5.5 | -6.3 | 0.0252 → 0.0249 | -2.0 (2) | -50.1 | -0.7 |
| m512 | 512 | +26.9 (3) | -13.4 | -23.9 | 0.0384 → 0.0383 | +1.1 (2) | -12.4 | -0.4 |
| m16384 | 16,384 | +29.4 (4) | +20.9 | +7.2 | 0.1568 → 0.0994 | +21.4 (3) | +16.7 | -4.0 |
| m16385 | 16,385 | +11.5 (3) | -11.1 | -18.8 | 0.1228 → 0.0886 | +27.8 (3) | +13.2 | +8.1 |
| m73727 | 73,727 | +19.0 (4) | +10.1 | +1.6 | 0.4424 → 0.3168 | +28.9 (4) | -15.7 | -4.1 |
| m73728 | 73,728 | +16.0 (4) | +10.6 | -13.8 | 0.5197 → 0.3985 | +24.2 (4) | +0.6 | +18.7 |
| m131079 | 131,079 | +25.3 (4) | +23.1 | +2.3 | 0.7955 → 0.5831 | +26.6 (3) | -2.1 | +9.2 |
| hot | 131,079 | +48.9 (4) | +7.4 | +17.0 | 1.0171 → 0.5083 | +50.0 (4) | +13.3 | +14.2 |
| binary | 131,079 | +42.6 (4) | +10.1 | -6.9 | 0.8316 → 0.5194 | +38.0 (4) | +34.0 | +18.9 |
| holes | 131,079 | -5.2 (1) | +4.4 | +3.7 | 1.4775 → 1.2398 | +16.1 (4) | +14.0 | +11.8 |
| thin | 131,079 | +6.8 (4) | +8.5 | +14.5 | 0.8411 → 0.8012 | +4.3 (4) | +4.0 | -2.1 |
| fp32 | 131,079 | +26.5 (4) | -5.5 | -22.1 | 0.7158 → 0.5608 | +19.7 (4) | -6.4 | +10.2 |
| fp32-hot | 131,079 | +49.9 (4) | +14.1 | +6.2 | 1.0036 → 0.4744 | +52.6 (4) | +24.1 | +20.7 |
| fp64 | 131,079 | +1.2 (3) | -0.03 | +2.6 | 1.5190 → 1.5642 | -1.7 (1) | +1.5 | -19.4 |
| fp64-hot | 131,079 | +3.0 (3) | +8.7 | +9.1 | 1.6487 → 1.6226 | +1.3 (3) | +0.1 | +3.0 |
| pairs | 131,079 | -16.9 (1) | -16.5 | -2.1 | 1.4849 → 1.1924 | +20.6 (4) | +13.6 | +5.0 |
| draws | 73,728 | +0.9 (2) | -17.1 | -4.3 | 3.0345 → 2.5742 | +15.7 (4) | +21.5 | +12.4 |
| draws-hot | 131,079 | +37.5 (4) | +22.1 | +1.1 | 5.6301 → 3.6027 | +36.1 (4) | +27.9 | +25.0 |
| screen | 73,728 | -9.3 (0) | +0.9 | -2.6 | 6.5441 → 5.9024 | +9.3 (3) | +7.9 | +3.2 |
| holes-draws | 131,079 | -6.3 (0) | -14.0 | -5.8 | 12.2522 → 11.8669 | +3.8 (3) | +4.2 | +8.6 |
| multi | 32,769 | -24.9 (0) | -22.8 | +0.6 | 26.9251 → 26.3555 | +2.0 (3) | +3.5 | +6.5 |
| adaptive | 32,769 | +1.0 (2) | +5.1 | +3.6 | 2.0497 → 2.0525 | +0.5 (3) | +1.8 | +2.8 |

J1 won 60/88 warm pairs but lost all four `screen`, `holes-draws` and
`multi` pairs. Its `multi` changes were −48.5, −46.3, −3.4 and −2.1%.
J2 won 59/88 compile-plus-first pairs and 62/88 eager pairs. Other J2
losses include FP32 first use (−34.0%), `m73727` target update (−122.4%),
and `m512` first analysis after update (−51.7%). Median paired process
peak RSS differences ranged from −264 to +248 KiB for J1 and −346 to
+262 KiB for J2. Small changes and single-call results are particularly
sensitive to scheduling. Four pairs on one shared system give limited
evidence about variability.

## Separate diagnostic window

`jidx1` measured E and J2 with the `multi` shape, seven warm samples
and two process-clock reads inside each elapsed interval. CPU time sums
all process threads. The original diagnostic reporter uses the opposite
sign for percent change. This replay consistently reports time saved.

| Metrics and Rayon workers | E → J2 wall ms | Wall % (wins) | CPU % (wins) | Wall % by round |
|---|---:|---:|---:|---|
| fixed-joint-1 | 45.157 → 43.928 | +3.6 (4) | +3.1 (4) | +7.1, +4.0, +3.2, +2.2 |
| fixed-joint-2 | 27.263 → 26.832 | +0.9 (3) | +1.5 (3) | +0.3, +1.7, -9.6, +1.5 |
| fixed-mi-1 | 5.509 → 4.864 | +11.7 (4) | +11.8 (4) | +9.5, +11.3, +18.1, +12.2 |
| fixed-mi-2 | 3.195 → 2.578 | +19.7 (4) | +13.1 (4) | +51.0, +18.2, +12.1, +21.1 |
| rank-1 | 41.265 → 41.807 | +1.4 (3) | +1.2 (3) | +1.5, -4.6, +1.4, +2.8 |
| rank-2 | 24.827 → 24.820 | +0.9 (3) | +0.6 (2) | -0.5, +9.9, +0.5, +1.2 |

`fixed-joint` uses Spearman and fixed MI, `fixed-mi` MI alone and `rank`
Spearman alone. The two-worker MI-only first pair saved 51.0% elapsed
but 11.3% CPU. The two-worker combined third pair lost 9.6% elapsed and
0.7% CPU. Metric sets can change screening. Subtracting one workload
from another cannot isolate kernel time.

## Observed code and interpretation

The recorded `objdump` excerpts come from one installed
`fill_fixed_histogram_f32` symbol per extension. E at `0x1cfbd0` and
J2 at `0x1cfa70` show two packed loads, paired `minps` and `maxps` and
a 16-byte index step. Both also have a scalar tail. J1's recorded match
at `0x1cf8e1` uses scalar loads, `minss` and `maxss` with a one-row step.
The raw J2 detector also returned an overlapping interval starting at
`0x1d0348` that crosses a return. Replay excludes it and retains the
scalar back edge to `0x1d035a`. Only selected excerpts and full-output
hashes are archived.

One explanation for J1's losses is that counting retained pairs impeded
vectorization during the bounds scan. Known finite unary ranges can bypass
this work. Screened interactions and missing targets can require it.
The snippets demonstrate instruction shapes. No dynamic branch counts,
hardware counters or causal attribution follow from these timings.

## Workloads and clocks

* Core CPU uses six Gaussian features with a noisy linear and product
  target. Mixed uses FP32 inputs and FP64 score snapshots. FP32 and FP64
  use their respective widths. `binary` thresholds at zero. `holes` adds
  NaNs and infinities to two columns and the target. `thin` retains every
  131st target. `hot` keeps row zero and one target per hundred thereafter.
  **Every hot and thin variant had an all-zero observed score table and
  an unchanged replacement digest** across 80 workers. Those cases have
  limited power to detect stale scores.
* Unless specified, cases use mixed fixed MI, six unaries, one worker and
  no permutations. `pairs`, `screen` and `multi` screen four features for
  six additional pairs. `multi` adds Spearman. `draws`, `draws-hot`,
  `screen`, `holes-draws` and `multi` use seven maxT draws and two workers.
  `adaptive` uses adaptive MI with two workers. All use seed 201 for
  permutations, a full shortlist, p threshold 0.05, stability threshold
  0.10 and one repeat, so no bootstrap. Seven draws give a minimum
  corrected p of 0.125 and cannot show a positive decision here.
* Each guarded pair used sequential isolated interpreters outside the
  checkout on logical CPUs 2 and 3. Rayon used the stated worker count,
  Polars and OpenBLAS one thread each. Analysis cache size was one and
  `keep_in_vram` was false. The eager clock covers `engine.analyze(x, y)`.
  Compile, first `handle.analyze()`, one discarded warm-up and repeated
  analyses follow. Primary warm series have seven samples without draws
  and three with draws. Target update and the following analysis are
  distinct clocks. The measured calls include work through API return.
  Fixture generation, lazy result traversal, validation, imports and file
  parsing fall outside these intervals.
* The worker checked eager, first, warm-up and warm results, reversed
  target against eager, restoration, and input immutability. It hashed
  score bytes, ordered reports including diagnostics, decisions and
  candidate identities, and warnings. For draws a separate handle with
  significance disabled reanalyzed each independently shuffled target.
  It checked inclusive maxima counts, corrected p-values and the decision
  using the same scoring kernels. This checks maxT aggregation and cross-arm
  equality. Independent MI arithmetic requires separate tests.

## Offline replay

From the repository root, use Python 3.10 or newer with the standard library.

```sh
python3 -IB docs/evidence/v1.1-joint-installed/replay.py
python3 -IB docs/evidence/v1.1-joint-installed/replay.py --json
python3 -IB tests/release_measure/test_joint_installed.py
```

`--inputs` additionally regenerates the 32 input pairs using little-endian
NumPy 2.5.5. Replay checks the archive hash before decompression, pinned
provenance, schedule, guard and timer records, identity, sample medians,
counters, oracle shape and equality of 48 workload/seed groups. It neither
loads a wheel nor executes archived code. `--json` prints all clock
components by round in ns and peak RSS in KiB, with time savings in percent
and memory changes as trial minus E. No rounds are excluded.

`workers.json.xz` is UTF-8 JSON. `windows[tag].pairs[].arms[]` follows actual
execution order. `worker.result.ns` and diagnostic `cpu_ns` preserve every
warm sample. `peak_kib` includes the off-clock oracle. GNU `timer` retains
whole-process wall, user and system seconds, maximum RSS in KiB and
involuntary and voluntary context switches. `provenance` contains inert
drivers, normalized build receipts, compilation excerpts, source tar
hashes and assembly matches. Local paths map to `$WORK` and `$EPHEMERAL`,
PIDs to unique ordinals, and machine/kernel tuples to a shared digest.
Guard projections omit unrelated telemetry. Original log, receipt and
worker hashes refer to private originals. Replay checks their recorded
bindings. Binaries, full logs and original score arrays remain outside
this packet.

The three Git archives used fresh temporary Cargo workspaces, locked
offline release builds and separate installed environments. Receipts
record Linux x86-64, rustc 1.100.1, LLVM 23.1.5, maturin 1.16.0, CPython
3.15.3, NumPy 2.5.5 and Polars 2.2.0. The workers compared installed Python
and extension bytes with their wheels. The shared development version
1.0.0 does not identify a published distribution. These results apply
only to the recorded sources and artifacts.
