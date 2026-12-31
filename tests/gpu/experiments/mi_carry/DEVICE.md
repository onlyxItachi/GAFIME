# Reproduce the CUDA MI carry probes

These standalone tests exercise two historical histogram implementations.
They do not select a library backend, install a payload or measure latency.
For CPU-only checks see [the scalar fixtures](HOST.md) and
[the archived records](../../../../docs/evidence/v1.1-mi-carry/README.md).

## Reconstruct the sources

Use Python 3.11 or newer from the repository root. The first command
verifies the inputs and both generated headers entirely in memory.
The second creates a new directory under an existing scratch directory
outside the checkout. Keep the same shell for the following commands.

```sh
p=tests/gpu/experiments/mi_carry
python3 -IBS "$p/extract.py" --check
scratch=$(mktemp -d) &&
    python3 -IBS "$p/extract.py" --out "$scratch/probes"
```

The extractor works with a shallow checkout or LF source archive.
It reads five unchanged headers and `src/cuda/precision_kernels.cu`.
Use `--root DIR` to select another source root. The three diffs apply
only to verified byte strings in memory. No Git history, patch utility
or network access is needed.

| Stage | Revision | Role |
| --- | --- | --- |
| Quotient | `3cee39fc1296963c113774c8704e0c2b18bddf9d` | `base.diff` removes the later quotient experiment when present |
| Public base P | `7b556406f06b8905f00d3582d712fdaa54910050` | Original starting kernel, also accepted directly |
| Revision 74 | `b9fd8b988457cd5d0dc2d22cc6b95e32736768e4` | `parent.diff` reconstructs the direct parent used by the oracle |
| Revision 78 | `02c795fe0021d28f63f424e4656c93588470cb1e` | `carry.diff` adds the two retained-key modes |

The drivers, shared host oracle, source headers, reconstructed kernels and
two emitted `.cuh` files use the SHA-256 digests in the
[acquisition record](../../../../docs/evidence/v1.1-mi-carry/records/acquisition.json).
This shared extractor replaces the original wrappers. Its output
`SHA256SUMS` covers the twelve build inputs. The original build manifests
also identify historical wrappers, compiler reports and executables.

## Build and run

The archived run used NVCC 13.5.37 and GCC 15.2.0 on Linux. Both drivers
require an SM89 GPU with 32-lane warps and support for 256-thread blocks.
Allow at least 39 KiB of shared memory per block. The drivers cap explicit
device buffers below 32 MiB for carry and 2 MiB for the oracle, excluding
CUDA runtime overhead. Each process resets its CUDA device before exit.

```sh
(
set -eu
cd "${scratch:?}/probes"
export LC_ALL=C TMPDIR="$PWD" CUDA_CACHE_DISABLE=1
sha256sum --strict --check SHA256SUMS
nvcc --threads 1 --split-compile 1 -Xptxas=-v -Werror=all-warnings \
    -std=c++20 -O3 -DNDEBUG -DGAFIME_GPU_BUILDING_DLL \
    --generate-code=arch=compute_89,code=sm_89 --ftz=false --prec-div=true \
    -Xcompiler=-ffp-contract=off -Isrc/cuda -Isrc/common carry78.cu -o carry78
nvcc --threads 1 -std=c++20 -O3 -DNDEBUG -DGAFIME_GPU_BUILDING_DLL \
    --generate-code=arch=compute_89,code=sm_89 --ftz=false --prec-div=true \
    -Xcompiler=-ffp-contract=off -Isrc/cuda -Isrc/common oracle80.cu -o oracle80
sha256sum --strict --check SHA256SUMS
./carry78 small > carry-small.csv
./oracle80 small > oracle-small.csv
./oracle80 checkpoint > oracle-checkpoint.csv
./carry78 all > carry-all.csv
./oracle80 all > oracle-all.csv
for file in *.csv
do
    tail -n 1 "$file" | grep '^PASS,'
done
)
```

Compare the logs with the same filenames under
`docs/evidence/v1.1-mi-carry/records`. The device line includes the GPU
name and CUDA versions. Require successful exit and a final `PASS` line.

| Driver | Selector | Cases | MI launches | Scores checked |
| --- | --- | ---: | ---: | ---: |
| carry78 | small | 16 | 112 | 252 |
| carry78 | all | 33 | 231 | 33,096 |
| oracle80 | small | 12 | 132 | 396 |
| oracle80 | checkpoint | 6 | 66 | 198 |
| oracle80 | all | 102 | 1,122 | 3,366 |

`carry78` selects modes 0, 2, 6, 8 and 9 explicitly for mixed precision
at 96 bins. Modes 8 and 9 add separate observed launches. Every guarded
table and warp trace must match the scalar model before it reports
logical update counts. Each score must match raw mode 0 bit for bit.

`oracle80` exercises the actual default at both revisions 74 and 78.
It compares each revision 78 mode above, raw and observed, with the
parent's score bits. Its long-double reference allows absolute errors
up to 2e-6 for FP32 and 3e-13 for mixed and FP64. The separate
`checkpoint` cases test an incumbent with 17 votes, replacement and a
partial ending. Modes 1 and 3 supply only saturation helpers.

## Optional sanitizer subsets

The archived sanitizer runs used Compute Sanitizer 2026.2.1.0 on the
three short selections below. Require clean summaries and the same
probe checks. Coverage excludes the full grids and racecheck.

```sh
(
set -eu
cd "${scratch:?}/probes"
export LC_ALL=C TMPDIR="$PWD" CUDA_CACHE_DISABLE=1
check_mi_subset() {
    program=$1
    selector=$2
    for tool in memcheck synccheck initcheck
    do
        log="$program-$selector-$tool"
        set -- --tool "$tool" --target-processes all --error-exitcode 77 --log-file "$log.log"
        if [ "$tool" = memcheck ]
        then
            set -- "$@" --leak-check full
        fi
        compute-sanitizer "$@" "./$program" "$selector" > "$log.out"
        grep -Fx '========= ERROR SUMMARY: 0 errors' "$log.log"
        tail -n 1 "$log.out" | grep '^PASS,'
    done
}
check_mi_subset carry78 small
check_mi_subset oracle80 small
check_mi_subset oracle80 checkpoint
)
```
