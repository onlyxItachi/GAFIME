# Short covariance grids on two physical GPUs

For at most 256 input rows, a thread can walk a whole candidate in the
original row order. A block need not spend the rest of its threads waiting.
Packing many candidates helps wide grids. Packing a *small* family into a
single block can do the opposite. This study measures that crossover with
ordinary installed continuous analysis, including the cost of returning
the report. See the [dispatch table](../../gpu-continuous-target-stats-cache.md)
for the resulting policy.

## Decisions and adverse cases

Each cell compares two native payloads with the same installed Python and
Rust code. The first two columns of numbers are separate medians in µs.
The ratio is the median of 16 paired left/right ratios. Wins count strict
improvements for the right arm. The two summaries can disagree. The 16
pairs are nested within four worker pairs, so these are descriptive
measurements. `verified` denotes the last measured dispatch, not release
qualification. All comparisons, including losses and controls, are
available from [replay.py](replay.py).

| Trial / GPU / profile / workload | Left µs | Right µs | Ratio | Wins |
|---|---:|---:|---:|---:|
| grid/cuda/fp32/tail | 104.825 | 120.580 | 0.866 | 1/16 |
| grid/rocm/fp32/tail | 67.175 | 76.270 | 0.884 | 0/16 |
| final/cuda/fp32/past | 94.905 | 100.815 | 0.939 | 0/16 |
| confirm/cuda/fp32/pair15 | 46.365 | 49.690 | 0.927 | 1/16 |
| occupancy/cuda/fp32/pair24 | 119.790 | 106.910 | 1.147 | 15/16 |
| mirror/cuda/fp32/pair24 | 120.070 | 106.840 | 1.148 | 15/16 |
| occupancy/cuda/fp64/pair32 | 173.685 | 278.645 | 0.624 | 1/16 |
| mirror/cuda/fp64/pair32 | 173.515 | 278.880 | 0.623 | 1/16 |
| verified/cuda/fp32/past | 95.050 | 94.445 | 1.005 | 11/16 |
| verified/cuda/fp32/pair15 | 46.765 | 46.775 | 1.007 | 9/16 |
| verified/cuda/fp32/wide | 550.106 | 122.440 | 4.516 | 16/16 |
| verified/cuda/mixed/wide | 1759.803 | 172.825 | 10.221 | 16/16 |
| verified/cuda/fp64/wide | 3987.780 | 246.386 | 16.470 | 16/16 |
| verified/cuda/fp32/scaled_n253 | 310.171 | 322.820 | 0.959 | 1/16 |
| verified/rocm/mixed/pair46 | 3471.721 | 159.565 | 21.748 | 16/16 |
| verified/rocm/fp64/pair46 | 4167.651 | 194.956 | 21.405 | 16/16 |
| verified/rocm/fp32/generic_triples | 1387.344 | 1516.409 | 0.892 | 5/16 |
| verified/rocm/fp32/pair_mask | 215.411 | 215.770 | 0.941 | 7/16 |
| confirm/rocm/fp32/generic_triples | 1669.930 | 1731.286 | 1.046 | 9/16 |
| idle/rocm/fp32/generic_triples | 1290.085 | 1315.575 | 1.006 | 9/16 |

- `tail` is 255 rows × 7 columns. The early full-warp CUDA and
  seven-candidate HIP policies both lost on this FP32 case. Keeping
  separate tiny blocks helped. On CUDA, going straight from one thread
  to 32 still hurt `past` (256 × 9) and an intermediate taper still hurt
  `pair15` (97 × 15). The last dispatch brought those close to parity.
- Growing the CUDA block in powers of two allows intermediate widths.
  With 24 SMs here, raising the group target from 32 to 128 helped
  FP32 on `pair24` (255 × 24) and hurt FP64 on `pair32` (232 × 32).
  Both directions survived reversing worker placement. Use the higher
  target only for FP32. The trial label `occupancy` refers to the
  scheduling hypothesis. Achieved occupancy was not measured.
- `wide` (256 × 64) and `pair46` (209 × 46) include all 2,080 and
  1,081 unary and pair candidates respectively. Both have enough parallel
  work to benefit from packed lanes. A control with large finite inputs,
  `scaled_n253` (253 × 6, through arity 3), lost about 4% at CUDA FP32
  despite the small-grid policy. All four worker medians showed the loss.
- HIP long cases included losses on `generic_triples` (8,195 × 16)
  and `pair_mask` (8,192 × 12). On the former, worker ratios spanned
  0.84–1.08, with two above and two below one. The earlier confirmation
  and same-payload controls did not show a similar pooled loss. The 30
  unpacked gfx1150 covariance function bodies matched byte for byte
  across the control and last build. This is a comparison of the device
  instructions for those functions alone. Other changes, power state,
  scheduling, memory pressure and run variation remain possible causes.
  Keep these adverse observations in follow-up comparisons.

## Measurement contract

Linux on one shared laptop, NVIDIA GeForce RTX 4060 Laptop GPU (sm_89)
and integrated AMD Radeon 890M (gfx1150, wave32). CPython 3.15.3,
NumPy 2.5.5, Rust 1.100.1, GCC 15.2, CUDA 13.5.37, ROCm 10.2 compiler
and HIP runtime, single architecture Release builds with tests enabled.
The CUDA build uses `GAFIME_CUDA_RT_BUILD_MODE=off`. The exact worker
device fields, runtime versions, extension, wheel and payload digests
are in the raw receipts. This was a local laboratory build. No
extrapolation to wave64 or other architectures.

One process per arm, pinned to logical CPUs 2 and 3, one Rayon and one
Polars thread per worker. One arm runs at a time while both keep their
own contexts and resident data. The workstation lock excludes cooperating
heavy phases. This is neither a reserved host nor a locked-clock study.
The first attempt at `idle` seed 802 and `verified` ROCm seed 911
replicate stopped at the pre-timing worker identity check. Neither
produced a receipt or a timed observation. Both were repeated with the
same checks and design. The original checks did not record which
metadata field differed.

For each shuffled profile and case, compile once per arm and compare a
control report before timing. For each of four adjacent comparisons,
alternate the active worker in AB BA BA AB order or its complement.
Each side warms up twice, then measures seven synchronous `analyze()`
calls using `perf_counter_ns`. Use the median of seven as one observation.
Timing stops when the installed API returns. Input creation, upload,
compilation, report materialization, digest checks, IPC and teardown are
outside. No graph, permutation or bootstrap. This measures warm compiled
report return. It is neither a kernel timing nor a cold workflow.

All profiles score Pearson and R² for the complete family through the
specified arity, including lower orders. Inputs use seed 201 except
`replicate`, which uses 1201. Scheduling seeds determine ordering and
worker placement, not independent draws of the dataset. The additional
shapes informed tuning. None is a blinded holdout for the final policy.
The runner checks placement, precision, candidate coverage, flags and
rankability. It compares score bytes, ordered candidate IDs and tuples,
diagnostics, ranks, report decisions and warnings across paired workers
and against each worker's control. Replay also checks repeated shapes
within a backend and the same input digests across backends. Cross-device
bitwise identity is not required.

## Sources and recovery

All trial commits are in the branch ancestry. `BASE` is `cb35a459`,
with the same CUDA, HIP and common source as `f0bbecec`. Control and
experiment refer to payload source. Both arms use the same Core wheel.

| File | Runner revision | Core revision | Trial, left → right and four scheduling seeds |
|---|---|---|---|
| [pairs](pairs.jsonl) | `799e5e26` | `f235c7b8` | sham BASE → BASE, grid BASE → `0b4ca2b4`, narrow CUDA `8ab66188` → `1dee2c54`, 201–204 |
| [retune](retune.jsonl) | `8857702d` | `f235c7b8` | tune `0b4ca2b4` → `76cd7181`, 301–304. final BASE → `76cd7181`, 401–404 |
| [groups](groups.jsonl) | `8857702d` | `f235c7b8` | CUDA spread `76cd7181` → `d8441972`, 501–504. aligned `76cd7181` → `de6657ba`, 601–604 |
| [validation](validation.jsonl) | `432aa8a3` | `d077d26b` | confirm BASE → CUDA `de6657ba` or HIP `76cd7181`, 701–704. idle HIP `76cd7181` → same, 801–804 |
| [qualification](qualification.jsonl) | `432aa8a3` | `d077d26b` | occupancy and mirror CUDA `9298af49` → `eb270528`, 901–904 in both worker orders. verified BASE → `983d6718`, 911–914 |

Seeds alternate which revision starts in worker 0 except for the two
opposite-placement studies. The filenames are reconstructed in lexical
order from the exact design. The [runner](../../../tests/release_measure/time_grid_pairs.py)
takes the Core revision and the two DSO revisions independently. To
repeat a worker pair, install the matching wheel in an isolated environment
and use that runner revision with full commit IDs and absolute paths.
From outside the checkout, for example:

```bash
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1
taskset -c 2,3 python -IB "$runner" cuda "$core" "$wheel" \
  "$base" "$base_cuda" "$candidate" "$candidate_cuda" --suite width --seed 911
```

The paths must point at the actual artifacts being compared. Check
build receipts independently. The runner verifies the installed bytes
and mapped library, but cannot authenticate a caller-supplied source SHA.
The records do not contain the binaries.

The following commands run from this directory using Python 3.11+
without GPU access. They check the archive digests, source and worker
identity, timing sequence, input and output agreement, and regenerate the
complete table or one original response. The study covers 220 worker
pairs, 5,424 measured profile/workload cells, 303,744 timed calls and
1,356 summaries. Trials use different workload mixes. Do not aggregate
them into one speedup.

```bash
python -IB replay.py > /tmp/grid-summary.json
python -IB replay.py --raw verified-rocm-replicate-911.json
```

Earlier [single-process controls](../v1.1-short-grid/README.md) and
[HIP resource measurements](../v1.1-rocm-short-covariance.md) cover
other policies. Neither is substituted for this comparison.
