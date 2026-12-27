# Pearson and R² on paired rows

A constant axis can look variable when its rounded mean differs from
every stored value. With two identical columns even the sign of that
tiny residual agrees across rows. Normalizing the residuals can report
a perfect relationship. The engine now compares stored values on the
**paired finite population**. A rounded or scaled mean cannot serve as a
witness. The [precision contract](../../precision-contract.md) also covers
the separate case of a failed moment computation.

## Correctness on installed Linux builds

Use the [spread probe](../../../tests/gpu/experiments/check_pearson_spread.py)
from an isolated installation. Set the selected backend's
`GAFIME_CUDA_V1_LIB` or `GAFIME_ROCM_V1_LIB` to an absolute payload path.
Run `python -I -B /path/to/check_pearson_spread.py cuda` (or `rocm` or
`core`). The probe prints hexadecimal values even if it exits 1.

In [spread.csv](spread.csv), each precision has 21 lengths from 3 to
65,537, three target states and four unary candidates. The expected
pair is exactly (1, 1) for column 3 against itself in the varying state
and (+0, +0) everywhere else. The first three columns repeat 0.1, 1.1
and −7.7. The fourth cycles through 0, 1 and 2. Target replacement
introduces either variation or one missing row. Count mismatched pairs
once even if both metrics differ.

| Backend | Old FP32 | Old mixed | Old FP64 | Corrected, all profiles |
| --- | ---: | ---: | ---: | ---: |
| RTX 4060 Laptop | 101 | 0 | 82 | 0 / 756 |
| Radeon 890M | 128 | 0 | 121 | 0 / 756 |

The Core control matched 756/756. It ran once and the old columns are
blank. Separate [tests](../../../tests/python/test_pearson_paired_spread.py)
cover one-ULP changes, nonfinite arithmetic and permutation decisions.
Those checks matter because a tolerance-based constant test could
suppress real variation.

An independent [native fixture](../../../tests/gpu/device_descriptor_partition.cpp)
changes chunk boundaries without changing descriptor array lengths or
generation. The same HIP executable failed 16 of 16 cases against
`2395c463` and passed 16 of 16 against `06a186ce`. It covers ABI 1.0
and 1.1, plain and graph execution and target replacement. The Metal
variant also exercises MI hints at fixed sizes. Local Linux measurements
do not establish Metal execution.

## Cost of the spread check and a second use for the first pass

The installed [timing driver](../../../tests/release_measure/time_covariance.py)
scores all unary and pair candidates and, in the triple cells, all triples.
The exact driver used here is at `46c231cecec1256f3f16ec35ccd82edcc4cba728`
before formatting. [Configuration](configuration.json) binds wheel,
extension, device, payload and runner hashes, profiles, inputs, process
order and times. One Core wheel from `e1d712fe` (CPython 3.15, NumPy 2.5.5)
loaded one payload per process on Linux. Development builds target
sm_89 with CUDA 13.5 and gfx1150 with ROCm 10.2. All three payloads used
the same build options per device.

- `old` is `4a8003d1`, before the paired-spread correction.
- `off` is `2395c463`, with spread detection and the original traversals.
- `on` is `06a186ce`, with spread detection, partition refresh and
  unscaled means collected alongside the pair count on CUDA, the HIP
  short path and HIP legacy dynamic arity. HIP already collected both
  on its long typed path. Scaled covariance still needs the magnitude pass.

[Control hashes](control.csv) for inputs, metric bytes and metadata
(including identities, diagnostics and ranking) matched within each
backend and cell across all builds and repetitions. These workloads
do not contain the failing constants. The masks exercise missing and
overflowing interactions. No cross-device bit equality is assumed.

[Wall measurements](wall.csv) are nanoseconds through synchronous public
API return. Each process records compile after probe, first plain
analysis, seven warm analyses on the same handle and close. Validation
and explicit ranking occur outside these intervals. Four counterbalanced
rounds used CPUs 2 and 3 with the shared workstation lock. A ROCm series
with changed CPU affinity was discarded in full and repeated. The same
workstation also drove a desktop. Treat small ratios as inconclusive.

Take the median of seven warm calls per process, then the median of
four paired off/on ratios per cell. The table gives the median of those
cell ratios across FP32, mixed and FP64, with counts above one. Larger
ratios favor the integrated build.

| Cases | CUDA | ROCm |
| --- | ---: | ---: |
| serial_pairs, serial_triples | 1.242 (5/6) | 1.066 (6/6) |
| generic_pairs, generic_triples, masked | 1.334 (9/9) | 1.096 (7/9) |
| scaled_generic, scaled_serial, pair_mask | 1.001 (5/9) | 0.991 (3/9) |

For 32,771 × 24 FP32 pairs, median warm return on CUDA went from
379.3 to 275.2 µs (off to on). **ROCm mixed pairs at the same shape
slowed from 2,799.7 to 3,107.4 µs**. This long HIP route has no traversal
saving. Its unscaled pair kernel used 34 VGPRs in both builds, 40 versus
36 SGPRs and zero reported VGPR spills. That is build metadata, not a
causal explanation for the timings. Scaled cells on CUDA also trailed
the pre-correction code in this run. Neither backend has a universal
speedup. These are development observations for resident Pearson and R²,
without graph replay, significance or stability.
