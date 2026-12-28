# Host RSS with compiled GPU maxT

On 2026-12-28, Linux host RSS grew less from each worker’s precompile
baseline in the after arm for all 24 adaptive permutation-only pairs.
This held both after compilation and after target restoration.
The median difference was about 32 MiB with FP32 or mixed storage and
64 MiB with FP64. This is consistent with dropping one host feature buffer
after upload. The fixed mixed ROCm control also grew about 32 MiB less.
Fixed CUDA already allowed device permutation p-values. Its compiled
differences ranged from −88 to +92 KiB.

With bootstrap enabled both versions retain host feature rows. The large
bootstrap controls showed little change. In all eight small join pairs,
**the after arm grew 4–172 KiB more from precompile to restoration**.
Absolute RSS after restoration was lower in five of these eight pairs.
Four paired blocks per cell on one machine give descriptive evidence only.
These readings establish neither allocator ownership nor a benefit for
peak memory, latency, device memory or other workloads.

## Paired medians in KiB

Each phase uses Linux `/proc/self/smaps_rollup` `Rss`. For each block,
subtract that worker's own precompile RSS from the phase RSS, then subtract
the after arm's increase from the before arm's increase. Positive means less
RSS growth in the after arm. Take the median of the four differences,
including the pilot where applicable. For example, the first CUDA mixed
adaptive pair gives (301780 − 242760) − (268992 − 242652) = 32680 KiB
after compile.

| Backend | Precision | Case | Compiled | First | Restored | Closed |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| cuda | fp32 | adaptive | 32772 | 32774 | 32772 | 0 |
| cuda | mixed | adaptive | 32800 | 32814 | 32814 | 42 |
| cuda | fp64 | adaptive | 65544 | 65542 | 65544 | 4 |
| cuda | mixed | fixed | 44 | 44 | 44 | 44 |
| cuda | mixed | bootstrap | 2 | 16 | 16 | 16 |
| cuda | mixed | join | -38 | -58 | -88 | -88 |
| rocm | fp32 | adaptive | 32772 | 32774 | 32772 | 0 |
| rocm | mixed | adaptive | 32772 | 32774 | 32774 | 2 |
| rocm | fp64 | adaptive | 65540 | 65540 | 65540 | 0 |
| rocm | mixed | fixed | 32836 | 32772 | 32772 | 0 |
| rocm | mixed | bootstrap | 0 | 0 | 4 | 4 |
| rocm | mixed | join | 2 | 8 | -24 | -24 |

The caller keeps X, Y and alternate target Z alive throughout. The baseline
follows installation checks, device probing and input creation. Snapshots
follow compile, first analysis, restored analysis and close. A closed handle
does not imply process memory returned to the OS. The independent process
`getrusage(RUSAGE_SELF).ru_maxrss` reading after close includes startup.
It was 168–688 KiB below the largest sampled RSS in all eight ROCm join
workers. The archive retains both counters unchanged.

## Recheck offline

From this directory, Python 3.11+ suffices for the first three commands.
Only the last uses NumPy (recorded version 2.5.5).

```sh
python3 -IB replay.py
python3 -IB replay.py --pairs
python3 -IB replay.py --raw | sha256sum
python3 -IB replay.py --check-inputs
```

`--raw` restores the original compact JSON lines in launch order, including
LF terminators, 187355 bytes with SHA-256
`1af3dc8e1a7b1ef10a21ee23ffed67794bf86ebb80afb9d90098c3942899a9c0`.
`workers.csv` preserves all counters, epoch nanosecond lifecycle windows,
per-call wall nanoseconds and each original line hash. `identities.json`
factors out the identical build, device, workload and environment fields.
The decoder checks the archive hashes and each expanded line, including
input and result hashes. To recompute independently, pair the CSV rows by
backend, precision, case and block and apply the formula above.

`pairs.csv` preserves launch order and selected supervisor observations.
The first four pilot pairs and 44 subsequent pairs reconstruct both hashed
plans. All exited successfully. No worker windows overlap. Each cell used
before/after, after/before, after/before, before/after in fresh processes.
Cooperative workstation locks serialized jobs. Minimum sampled available
RAM was 10.306 GiB. The launch snapshots reached 52% CUDA utilization on
CUDA jobs and 6% AMD busy on ROCm jobs. Other system activity remained
possible. Pilot inclusion, fixed order and shared hardware limit inference.

## Work and identity

Each worker used 64 columns, Pearson and R², seed 201, three permutations,
`max_combinations_per_k=600` and `keep_in_vram=False`. The adaptive and
bootstrap cases screened four columns for pairs, giving 70 candidate rows
with six tested. Fixed used 64 unary candidates with six tested. All used
131079 samples except join, which used 129 samples and screened 32 columns
for pairs, giving 560 candidates with 520 tested. Bootstrap and join used
three repeats. All other cases used one. Mixed and FP32 used four bytes per
input, FP64 eight.

The [worker](../../../tests/release_measure/time_host_retention.py) checked
the installed wheel files, mapped native module and backend library, device
selection, precision, typed shape, tested rows and ordered bootstrap join.
The report digest covers raw metric bytes, ordered candidate IDs and tuples,
ranked indices, decision, warnings, permutation and stability rows. Three
warm analyses matched the first. Updating to Z changed the digest, and
restoring Y reproduced the original. Within each cell both digests matched
across arms and all four blocks. The archive retains hashes only for report
contents. It cannot independently recalculate statistics from those hashes.

The before and after wheels came from `d077d26b` and `4c087046`. The Rust
binding changes span `artifact.rs` and `continuous.rs`, including target
ownership, replacement and bootstrap row reuse. The Python sources and
Cargo lockfile were unchanged. Both arms loaded the same per-backend
library from `0b4ca2b4`, independent of each wheel's source revision. These
measurements compare the combined host changes. `identities.json` gives
full commits, trees, binary and script hashes, device and runtime details.
The offline checks need no external launch or build helpers. Their hashes
identify the original versions.

## Repeat the measurement

Use the runner and its sibling `time_covariance.py` at `2e46ecc8`. For
each wheel revision, use a clean Git archive and fresh Cargo target with
`CARGO_INCREMENTAL=0`, Rust 1.100.1 and maturin 1.16.0
`build --locked --offline --release --interpreter "$PY" --out "$ARM/dist"`.
Install the sole wheel into `$ARM/env` (CPython 3.15.3 on x86-64 Linux,
NumPy 2.5.5, Polars 2.2.0). Write `$ARM/receipt` from the repository and
wheel directory, using absolute paths for `ARM` and `RUNNER`.

```sh
{
    git rev-parse "$SOURCE" "$SOURCE^{tree}"
    (cd "$ARM" && sha256sum dist/*.whl)
} > "$ARM/receipt"
```

Build the two payloads once at the recorded payload revision. Use CMake
4.5.1 with Ninja, Release and backend tests enabled, CUDA 13.5.37
(`89-real`, `GAFIME_CUDA_RT_BUILD_MODE=off`) and ROCm 10.2 with Clang 24
(`gfx1150`). Select device 0, set `GAFIME_CUDA_V1_LIB` or
`GAFIME_ROCM_V1_LIB` to the matching library. Unset `GAFIME_V1_BOUNDARY_MODULE`
and `PYTHONPATH`.

Follow `pairs.csv` in order. For each arm set `SOURCE`, `ARM` and its
`before` or `after` label. Pass full commit IDs. Capture each worker's
stdout separately and compare `work` exactly before computing differences.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1
nice -n 12 taskset -c 2,3 "$ARM/env/bin/python" -IB "$RUNNER" \
    "$backend" "$precision" "$case" "$block" "$label" "$SOURCE" "$PAYLOAD_SOURCE"
```

New builds and runs need their own identities and measurements.
