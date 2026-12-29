# Replaying CM2 and the three-arm native control

Keep this directory alongside [v1.1-cuda-target-scan](../v1.1-cuda-target-scan/README.md).
Use CPython 3.11+ with the standard library. The default commands do
not load native code, run archived programs, use an accelerator or
contact a service.

```bash
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
python3 -IB replay.py --render dma
python3 -IB replay.py --render public
python3 -IB replay.py --source dma/dma.cpp
```

Both scripts accept `--cm1 PATH` for a separate sibling location.
The replay checks the sibling verifier and oracle hashes before using
their shared design, oracle, guard, statistics and bridge checks.
It validates both implementations' observations independently against
the original gate's proof records. CM2 observations are preserved here,
including the gate controls, alongside the original CM2 timing samples.
CM1 timing samples never enter the new estimates.

Default replay verifies the [native](DMA.md) and [installed](RESULTS.md)
tables byte for byte. `--json` emits all block estimates, paired ratios
and summary data. [checks.py](checks.py) exercises rejection on altered
receipts and a case where summing separate medians would be wrong.

Optional checks require local Git history or NumPy respectively.

```bash
python3 -IB replay.py --git ../../.. --require-core
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB replay.py --inputs
```

The Git check requires the recorded experimental commits and compares
source trees, ancestry, bridge deltas, source patches, probe headers and
two helpers. Omitting `--require-core` allows an absent historical Core
commit with an explicit message. Input regeneration uses the companion
oracle on the shared fixture definitions. Its NumPy pass reconstructs
feature and target digests and checks histogram results. The ordinary
offline pass independently checks the stored reports, typed targets,
MI errors, ties and gate decisions. The sibling procedure describes the
[mathematical controls](../v1.1-cuda-target-scan/REPRODUCE.md).

## Evidence and source identities

| Version | Commit | Tree |
|---|---|---|
| Installed baseline | `4749185335e6c4c42d72e940a3028f11a61ddccd` | `ccd610602379f5d57150b4e68170fce4ff5ae95a` |
| HM3 | `7f7c178c25e5236e092402dedf4e8697669f9d46` | `90ff5d6b9670750d8942350ebd291631569c7526` |
| CM1 | `3d961d5cb75b1f89993d146d0a540406539b9f3f` | `97b3d601db0d8da6e7556413782177b50bf758de` |
| CM2 | `8741c80b615238910a020ecff42185e94037f9ef` | `fba4894682021b0f95231f75b62336fdc4c5a816` |
| Installed Core | `eaa8a14112fc89fda8863db86989034bdbc3c425` | `3669e936de8833ab659503052b789bc60fdb85a1` |

| Object | SHA-256 |
|---|---|
| Baseline CUDA library | `45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac` |
| HM3 CUDA library | `f485c5f3a8da980a293dee8034981f9039e59cd79231e1d37a371ce8f28ea1c3` |
| CM1 CUDA library | `135391e114625329f44193479af9aca998cb895b901f6be9fac9b5469bc67c55` |
| CM2 CUDA library | `c07ce71f0a8d8c84fcd788cde30021e519467a739a4b0ae4167952fc90532cac` |
| Native probe | `6f6112e2e0a6c6a03ba2148e6439279656cc39c7c7a3e405b0e3aaba27c9b8f2` |
| All three native gate outputs | `705ff409334da1193fdbbda191b0d88bede845f05ae63fc37822ec6b7b225bc9` |
| Installed Core wheel | `c5dedfadf776a97982ac6dc5dd1f39158321500c9d7d279d611c57f4459586ea` |
| CM2 gate before redaction | `e5e33789c7357b9acba9941546ccfacad16baa0e8e609409ed70bce30ed95ae7` |
| Original CM2 summary | `a252f9bb8ba8a55872a3cfa8e9bf61c65badb17dd5e2b6651f22f1ecf450bd0f` |
| [cm2.json.xz](cm2.json.xz) | `59759c94c5d232b61cbc21fc316402d06bde8d6d3a39f70b05a030cfa56ec5ef` |
| [dma.json.xz](dma.json.xz) | `b16b2e5e15a2a71d4b25390f77b889d75c4729201d3bcfa1123183d541a90450` |
| [runner.json.xz](runner.json.xz) | `353a1108b0ae298b71a151d4d461b938d518f5663192bf29c945c8ae4079a981` |

The extracts contain sorted compact JSON with a final LF and XZ
compression. [replay.py](replay.py) pins compressed digests before
decoding. `runner` holds the exact installed study scripts, native
probe and wrapper, three matching headers and source patches. The
unchanged installed helpers are in the companion runner archive.

`dma` retains every original stdout stream including final LF. Each
`sha` checks those bytes and `gates` checks all lines starting with `G `.
The wrapper verified the runtime library path with `dladdr` at
`gafime_gpu_matrix_upload_v2`. Extraction cross-checked the emitted
path and identity against the expected library, verified every raw
file against the logged SHA-256, and checked the launch order,
compiler, executable digest and file seals. The original log hashes
refer to private records. The public extract omits private paths.

`cm2` retains all measured nanoseconds, host timing windows and
telemetry, the installed client identity, two library manifests, setup
times, all 57 unique proofs and additional controls, guards and
the original summary. Proof hashes bind repeated cells to the gate.
Distinct worker PIDs were checked before removal. The `receipt` digests
refer to original pre-redaction JSON and cannot be regenerated from
these extracts. Full summary bytes remain reproducible. Original
workers verified loaded mappings before and after execution. The
eight-file seals are independently reconstructed from recorded hashes.
Offline replay does not rehash omitted binaries or authenticate the host.

## Native measurements

The original host used Linux x86-64 kernel 7.0.0-56-generic, Ryzen AI 9
HX 370 and one GeForce RTX 4060 Laptop GPU, sm_89, driver 620.70.10.
All four Release libraries used the same flags, CMake 4.5.1, Ninja
1.13.2.git.kitware.jobserver-pipe-1, G++ 15.2.0-16ubuntu1 and CUDA
13.5.37 with architecture `89-real` and RT mode off. The native probe
ran on logical CPU 2. It measures numeric ABI 1.1 through the matched
precision smoke adapter. The host source of the feature columns is
always an ordinary vector. Only the target memory kind changes.

1. Each gate runs 12 cases in a fresh process per library. Use the
   Cartesian product of 81,923 or 1,048,583 rows, FP32/mixed/FP64,
   ordinary vector storage or `cudaMallocHost` verified with
   `cudaPointerGetAttributes`. Column values are `i % 97` and
   `(7*i+9) % 113`. Each target normally copies one column. The two
   continuous unary candidates request Pearson and MI.
2. Gate trial 0 uploads column 0 as target. Trials 1–6 replace it with
   column 1, ones, ones, column 0, column 1 and column 0. Trials 3
   and 6 reupload the full matrix. Each of trials 1–6 zeros the
   target buffer immediately after return. `G` reports record
   profile, rows, pin flag, trial, result flags and four hexadecimal
   score words. Replay checks metadata, finite words, expected score
   direction, positive-zero MI in constant cases, equality across
   memory kinds, restoration, and cross-library equality. In total
   the gate recorded 3 × 84 reports.
3. Twelve matched timing blocks use all six permutations
   `ABC CBA BCA ACB CAB BAC` twice. Each arm has a fresh process.
   Within a block the three arms use the same shuffled case order.
   The recorded libstdc++ permutations are pinned in [dma.py](dma.py).
   Replacement runs first on even blocks and upload first on odd
   blocks. Each operation alternates target columns, beginning with
   the block parity. The initial upload, four warm-ups per operation,
   fixture creation, scoring and destruction are outside timing.
4. Each operation records 19 replacements or seven full uploads.
   `T` rows hold the first three case fields, upload flag, ordinal,
   target index and two cumulative ns intervals from the same start.
   `steady_clock` includes the checked C++ call on return. The second
   interval adds `cudaDeviceSynchronize`. Each timed pass ends with
   one untimed `G` report. Both passes end with the same target for a
   given block. Replay compares those words to the corresponding gate
   target. There are 11,232 timed calls and 864 post-pass reports.
   The probe never clocks a stand-alone `cudaMemcpy`.
5. Take the median per arm within each block and form the three ratios
   before aggregating those statistics separately across blocks. The
   two B/C rounds use blocks 0–5 and 6–11. Each permutation occurs
   once per round. No native A/A control was recorded.

## Installed client measurements

The older Core development wheel and extension are common to both
arms. CPython 3.15.3 and NumPy 2.5.5 ran on CPUs 2 and 3. The bridge
matches baseline Python, binding, common and CUDA sources. Eight CPU
path differences are recorded separately in `manifest.cpu_deltas`.
Use the [CM1 timing protocol](../v1.1-cuda-target-scan/REPRODUCE.md)
with the CM2 arm and its own receipts. Gate, AB0, AA0, AA1, AB1,
AB2 and AB3 ran in that order. Each A/A label loads the baseline twice.
Each launch uses two distinct workers, serial calls, seed 201 and
four paired rounds of 33 timed cases. Worker order reverses within
each round sequence. Repeated cases have 19,824 report and 10,560
update samples in total.

`compile` and `first` each record one observation per worker and case
with a live context. Reports stay alive through their timed block.
Enumeration and disposal are outside. `update-` cases time replacement
and restoration alone, potentially after a previous graph invalidation.
`cycle-` cases measure the immediate report as well. Their totals sum
adjacent samples before the median. Aggregate within workers per round,
then across the four paired rounds per launch, then across launches.
Aggregate ratios separately from times. Neither timing design supplies
a confidence interval. All observed launch ranges remain visible.

Guarded phases reported no competing compute process at admission.
The native timing phases started at reported GPU utilization of 13%
and 22% and ended at 55% and 72%. Installed worker launch boundaries
ranged from 5% to 38%. Minimum available RAM was 9.914 GiB across
the native phases and 9.994 GiB across installed phases. The largest
installed sum of controller and worker peak RSS was 972,728 KiB.
Point samples cannot prove continuous isolation. Busy graphics,
frequency variation and scheduling noise can affect short intervals.

## Source-level reproduction

Use a new guarded scratch location on compatible hardware. From this
directory, extract `HM3.patch` against the historical baseline, then
`CM1.patch` against HM3 and `CM2.patch` against CM1 with `--source`.
Apply each in order using `patch --fuzz=0 -p1` inside a fresh source
export, retaining separate copies for each measured arm. Exact Git
commits are preferable when available. Patches reproduce source deltas,
not Git archive metadata or an original shared-library hash.

For each arm set `SRC` to that exported source root, `BUILD` to its
own empty build directory and `CUDA` to the CUDA prefix. Serialize builds.

```bash
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
  -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off \
  -S "$SRC/src/cuda" -B "$BUILD"
cmake --build "$BUILD" -j 1 --target gafime_cuda_v1
sha256sum "$BUILD/libgafime_cuda_v1.so"
```

For the direct control set `scratch` to a new workspace, `HM3` to
its source root and `A`, `B` and `C` to the three respective native
build directories. Use Bash and match runtime library search paths
across arms.

```bash
python3 -IB replay.py --source dma/dma.cpp > "$scratch/dma.cpp"
g++-15 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -I"$HM3/src/common" \
  -isystem "$CUDA/include" "$scratch/dma.cpp" -L"$A" -lgafime_cuda_v1 \
  -L"$CUDA/lib" -lcudart -ldl -o "$scratch/probe"
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING CUDA_FORCE_PTX_JIT
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
probe_arm() {
  LD_LIBRARY_PATH="$1:$CUDA/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    taskset -c 2 "$scratch/probe" "$2" "$3"
}
probe_arm "$A" gate 0
probe_arm "$B" gate 0
probe_arm "$C" gate 0
```

Require successful exits, matching gate output, expected `DSO` and
`GPU` lines on stderr and correct probe source before timing. In each
block replace `gate 0` with `timing i` for its integer index 0–11.
Capture stdout and stderr separately for every worker. The installed
campaign additionally needs a compatible development wheel, GAFIME
Python environment and new build seals. Use `design.py`, `bench.py`,
`fixture.py` and their companion helpers as source references. Their
original guards depend on the private workstation layout. Bind all
new artifacts to fresh evidence before any comparison.
