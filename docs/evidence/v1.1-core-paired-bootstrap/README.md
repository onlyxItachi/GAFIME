# Paired bootstrap draws in installed Core

Peak process RSS fell in **36 of 36** matched pairs that ran bootstrap.
The reductions ranged from 272 to 3,184 KiB. Warm analysis took less time
in 32 of those 36 pairs. The control without bootstrap also moved in both
directions, so the timing results are local observations.

The [typed bootstrap workers](../../../crates/gafime-cpu/src/significance.rs)
used to store each repeat's row indices before gathering the two inputs.
The candidate copies the signal and target at each sampled index, in draw
order, including nonfinite pairs. This removes one index vector per live
worker. On this 64-bit host that saves 1,048,632 bytes of index payload
at 131,079 rows per worker. Sampling still needs two vectors in the input
storage type. Process RSS also includes the allocator, other scratch,
Python, input generation and report checks.

## Workloads and measurements

The [runner](../../../tests/release_measure/time_core_significance.py)
used eight standard normal columns from NumPy generator seed 201. The
target was another normal vector plus 0.125 times column zero. Both inputs
started as float64. Each process requested Core, Pearson alone and seed
201. Mixed uses binary32 inputs and binary64 reductions. The arity-three
cases included all 92 combinations through arity three and selected 80 for
inference. Unary used all eight columns.

| Case | Rows | Maximum arity | Permutations | Repeats |
|---|---:|---:|---:|---:|
| full | 32,769 | 3 | 3 | 3 |
| long | 131,079 | 3 | 0 | 3 |
| unary | 65,537 | 1 | 0 | 3 |
| ref | 32,769 | 3 | 1 | 1 |

Each cell shows **A → B**, original then paired draws. Each arm contributed
four fresh processes. Eager measures the first public analysis. Each process
then compiled a handle and ran five analyses. Warm uses the median of the
last three times per process. Table values are medians across processes.
The last column compares the two warm medians *within each pair*.

| Profile | Case | Peak RSS (KiB) | Eager (ms) | Warm (ms) | B faster warm |
|---|---|---:|---:|---:|---:|
| fp32 | full | 79,094 → 78,558 | 20.141 → 17.429 | 15.724 → 12.983 | 4/4 |
| fp32 | long | 107,920 → 105,904 | 68.969 → 65.278 | 53.475 → 49.011 | 3/4 |
| fp32 | unary | 87,266 → 86,410 | 9.639 → 9.688 | 2.513 → 2.374 | 2/4 |
| fp64 | full | 84,206 → 83,560 | 23.440 → 21.123 | 19.682 → 17.464 | 4/4 |
| fp64 | long | 124,016 → 121,784 | 81.486 → 72.474 | 73.501 → 59.939 | 4/4 |
| fp64 | unary | 93,864 → 92,998 | 8.973 → 9.759 | 2.829 → 2.379 | 3/4 |
| mixed | full | 79,196 → 78,546 | 22.878 → 25.157 | 18.966 → 16.369 | 4/4 |
| mixed | long | 108,004 → 105,584 | 75.804 → 64.856 | 56.344 → 52.197 | 4/4 |
| mixed | ref | 77,606 → 77,724 | 6.864 → 6.904 | 3.450 → 2.984 | 2/4 |
| mixed | unary | 86,988 → 86,280 | 11.742 → 9.357 | 3.002 → 2.416 | 4/4 |

Eager medians rose for fp32 and fp64 unary and mixed full. In one fp64
unary pair warm time rose 56.3%. The mixed ref case uses one repeat, which
disables bootstrap. Its four warm changes were −19.1%, +9.6%, +0.4% and
−21.0%. That control has a different permutation count from full. These
measurements cannot isolate elapsed time for the gather loop.

Timers end at public return. The [samples](samples.csv) preserve setup,
first, warmup and all three warm calls in nanoseconds. Report traversal,
hashing and close are outside these timers. Peak RSS is Linux process high
water through close. All 40 pairs agreed on input and output digests. The
runner checked each compiled report against eager. The output hash covers
serialized interaction, permutation, stability and decision fields. It
cannot establish equality of hidden intermediate bits, other metrics or
unmeasured platforms.

## Source and run conditions

- A used `4c087046a780a9cc8c4ed417f79b52405a7aa1dd`.
- B used `88868ac3d7164b135e37c30b08d87c779715e468`.

The [receipt](receipt.json) records both source trees, wheel and native
extension SHA-256 values, common environment fields, workload settings and
digests. Both local builds used the same development wheel filename in
separate directories. The installed extension matched the corresponding
wheel and each recorded process. Use the hashes to distinguish builds.

The Linux x86-64 workstation reported AMD Ryzen AI 9 HX 370 when checked
during archival. The [pair log](pairs.csv) follows the run plan and guard
order from 23:39:40 through 23:40:14 UTC on 2026-12-27. Each case ran AB,
BA, BA, AB across four rounds. A guard held campaign and shared workstation
locks for each pair and applied a nice increment of 12. Guard estimates
were 2.5 GiB RAM and 0.013 GiB disk per pair, or 2.3 and 0.015 GiB for
ref. The log retains
pair start and finish to the second, elapsed seconds including both launches
and checks, starting one-minute system load, the lower available RAM at
the two endpoints and exit status. Every pair finished before the first
three-second sample. All 40 pairs exited successfully. These controls still
allow desktop load, frequency changes and scheduler noise.

## Recover and reaggregate

From the repository root use Python 3.11 or later. The
[replay](replay.py) verifies both tables and the receipt, reconstructs each
runner line with its original field order, and checks all 40 two-line
SHA-256 digests. The original joined file uses lexicographic pair order.
Chronological recovery follows the guard log. Both streams preserve the
order within each pair.
The first and second lines of a single pair are the original individual
process files. The guard columns are selected metadata from the pair logs.

```bash
d=docs/evidence/v1.1-core-paired-bootstrap
a=4c087046a780a9cc8c4ed417f79b52405a7aa1dd
b=88868ac3d7164b135e37c30b08d87c779715e468
python3 -I "$d/replay.py"
python3 -I "$d/replay.py" --pair mixed-long-1
python3 -I "$d/replay.py" --raw chronological | sha256sum
tmp=$(mktemp -d)
python3 -I "$d/replay.py" --raw joined > "$tmp/boot-joined.jsonl"
python3 -I tests/release_measure/read_core_significance.py \
    "$tmp/boot-joined.jsonl" "$a" "$b" > "$tmp/boot-summary"
sha256sum "$tmp/boot-joined.jsonl" "$tmp/boot-summary"
```

The original joined SHA-256 is
`34d45c3608157f42a2e0a0f350e21ae4c19634fd573a8198e0b86283ac7efabf`.
The [reader](../../../tests/release_measure/read_core_significance.py)
must reproduce summary SHA-256
`58786130cf2fd4496eb2a5022b8613b85753a116e7eacb459d0a845adc3804e2`.
To check the paired comparison separately, take the median of `ns1`,
`ns2` and `ns3` in each sample row. Match A and B by pair name.
The default replay prints `100 × (B/A − 1)` for warm time and `A − B`
in KiB for peak RSS, in round order.

## Repeat with fresh wheels

For each exact source, use a clean Git archive and an empty Cargo target
directory with incremental compilation disabled. The recorded build used
Maturin 1.16.0, rustc 1.100.1, LLVM 23.1.5 and
`maturin build --locked --offline --release --interpreter "$python"` with
the project's default wheel configuration. Install each wheel into its
own environment with CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0.

Use the same runner for both arms. Run outside the checkout in a fresh
process per [sample row](samples.csv), following the case table and order
above. The example runs one long mixed arm. Set `source_sha` and
`wheel_python` to the corresponding build and interpreter and `runner` to
the absolute path of the script.

```bash
unset GAFIME_V1_BOUNDARY_MODULE
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 nice -n 12 taskset -c 2,3 \
  "$wheel_python" -I -B "$runner" "$source_sha" --precision mixed \
  --rows 131079 --columns 8 --arity 3 --top 80 --permutations 0 \
  --bootstrap 3 --samples 3
```
