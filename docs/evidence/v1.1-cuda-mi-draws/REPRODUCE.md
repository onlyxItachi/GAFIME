# Verify the 10-arm CUDA draw study

From this directory, use Python 3.11 or later with standard-library XZ
support. The first three commands need neither Git nor a GPU. They do
not execute commands or code read from the measurement archive.

```bash
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables
python3 -IB replay.py --json
python3 -IB replay.py --trial first --json
python3 -IB replay.py --raw
```

The first command verifies both 2,400-sample studies and the intermediate
failure. The second challenges 18 rejection paths on copies in memory.
`--tables` regenerates [RESULTS.md](RESULTS.md). Each `--json` output
retains per-launch medians and within-round ratios. The `--raw` object
contains all original JSONL files and build, execution and guard records
as strings keyed by relative filename. Decode one string and split on
line boundaries to inspect a raw trial. Each `ns` row records the round,
arm number, total nanoseconds, admission and host shuffle. The last two
are zero placeholders for the ABI arms. Arm order is in each file's
first record.

## Integrity and boundaries

[The capsule](evidence.json.xz) has SHA-256
`083f7c28549ad8c251a307b2f916997d238cd43834cb59cb509504e8078253bc`.
It contains the original raw files, their attached receipts, both
original four-launch reports, public-safe guard traces, and each
historical experiment source variant. The one failed gate retains the
guard, failure and context through the failed assertion. The local
traceback was excluded. The [pinned verifier](oracle.py) has SHA-256
`870b6b71019569791cd234e265fa9690c8056c82205bf4b42d7d0f3d12fbb0db`.
It is the exact `tests/gpu/experiments/cuda_mi_draw_bank.py` from all
three measured builds, stored as reviewable source. The offline audit
calls its original `verify` function on read-only in-memory receipts.

All source, executable and JSONL hashes are in the build and run records.
No binaries are bundled. For a trusted clone containing these commits,
add `--git "$GAFIME_CHECKOUT"` to verify the chain from the base, the
32 recorded input hashes per revision and the scope of the source change.
The offline receipts preserve historical identity and cross-check the
host and device reports. They cannot certify another build.

| Trial | Tree | Build record SHA-256 |
| --- | --- | --- |
| first | `43ea85fa5a8fa3f3b82d8a959597a604f96b03f9` | `8d4e91afd93abd386f468487f407b5807436932e75190017742c6f844ecda098` |
| failed | `57c47cae143ca3bfd0ab638468ce45a1993da295` | `d1c798ba23addf74cf3e352bd224cd034b5a7ac37cc1896c63dd190b66bbb971` |
| final | `192677edbdd9254b9d5fe18be4fc7ec89f6a2456` | `d85ac37a063b8a1931116a4d9382e84acf7ae435cc712166ea46aed1240f4288` |

## Inspect or reproduce the corrected source

Extracting just the eight experiment files needs no external repository.
Use a **new destination**. The default is `--trial final`.
`--trial first` and `--trial failed` select the original and negative
control sources. A failed-trial timing request is invalid.

```bash
python3 -IB replay.py --extract "$NEW_FIXTURE_DIR"
```

To prepare a build, point `NATIVE_ROOT` at a trusted source directory
containing the matching `src/common` and `src/cuda` files. An unpacked
source snapshot is sufficient. The native input hashes match base
`4749185335e6c4c42d72e940a3028f11a61ddccd`. A later checkout may
have different native bytes. When needed, export those two directories
from the base with `git archive` into separate scratch space.
`--native-root` checks the fourteen native translation units and headers
and verifies the 5,601-byte extracted MI finalizer before copying them
alongside the fixture. Unused inputs such as CMake configuration and RT
sources are unnecessary to run this standalone command.

```bash
python3 -IB replay.py --native-root "${NATIVE_ROOT:?}" --extract "${NEW_BUILD_DIR:?}"
cd "$NEW_BUILD_DIR"
d=tests/gpu/experiments
python3 -IB "$d/cuda_mi_draw_bank.py" emit .
```

Read the extracted `cuda_mi_draw_bank.md` and sources before executing.
New builds and results are separate experiments. Use a Linux SM89 host
with compatible CUDA 13.5 and GCC, a fresh private scratch directory,
adequate headroom and an available device. Coordinate every build and
invocation under the local guard. Record driver, hardware, compiler,
source and binary hashes and keep all rejected trials. The original
launcher used logical CPUs 2 and 3 with low priority, no CUDA cache
and eager module loading.

```bash
set -euo pipefail
export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER
nvcc --threads 1 -ccbin /usr/bin/g++ -std=c++20 -O3 \
  -gencode=arch=compute_89,code=sm_89 -rdc=true --cudart shared \
  -DGAFIME_GPU_BUILDING_DLL -Xcompiler=-pthread -I src/cuda -I src/common -I . \
  "$d/cuda_mi_draw_bank.cu" "$d/cuda_mi_draw_device.cu" -o bank
sha256sum bank cuda_mi_draw_finalize.inc
taskset -c 2,3 ./bank check > check.jsonl
python3 -IB "$d/cuda_mi_draw_bank.py" verify check.jsonl
```

After the gate succeeds, run each group in a fresh, separately supervised
process. Use group order 0, 1, 2 on launches 0 and 2, then reverse the
group order on odd launches. Execute launches in numerical order.
Set `g` and `i` for that group and launch.

```bash
taskset -c 2,3 ./bank bench "${g:?}" "${i:?}" > "bench-$g-$i.jsonl"
python3 -IB "$d/cuda_mi_draw_bank.py" verify check.jsonl "bench-$g-$i.jsonl"
```

After all twelve batches, run the original aggregate check.

```bash
python3 -IB "$d/cuda_mi_draw_bank.py" verify check.jsonl bench-*.jsonl --launches 4
sha256sum check.jsonl bench-*.jsonl
```
