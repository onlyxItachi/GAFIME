# Generated features and full-input host allocation requests

Three installed wheels were exercised on Core, CUDA and ROCm. A, B and C
gave identical captured public outputs **within each backend**, with and
without the observer. B removed one extension request per active screen.
C removed one further request per GPU decision-path permutation, including
when screening was disabled. The C change left time series and Core counts
unchanged.

Each cell gives **A / B / C matching requests per public call** for both
precisions. P was 0, 1 or 3. Analyze applies separately to first, repeated,
changed and restored targets.

| Family and backend | Screen | Compile | Update or restore | Analyze |
| --- | --- | --- | --- | --- |
| Time series, Core | on | 3 / 2 / 2 | 2 / 1 / 1 | 2P / P / P |
| Time series, either GPU | on | 2 / 1 / 1 | 1 / 0 / 0 | P / 0 / 0 |
| Time series, all | off | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| Decision path, Core | on | 4 / 3 / 3 | 2 / 1 / 1 | 0 / 0 / 0 |
| Decision path, Core | off | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| Decision path, either GPU | on | 3 / 2 / 2 | 1 / 0 / 0 | 2P / P / 0 |
| Decision path, either GPU | off | 2 / 2 / 2 | 0 / 0 / 0 | P / P / 0 |

Close had zero hits. The observer counts successful glibc malloc, calloc
and realloc requests of exactly 548,864 bytes (mixed) or 1,097,728 bytes
(FP64) by immediate return address inside the installed extension. An
in-place realloc counts too. Each handle has before/after external controls
at X and X ± 1 byte, with one matching request of each kind at X only.

**Outside the extension**, screened CUDA calls had one matching malloc on
compile, update and restore, and P on each analysis in every arm. Other
production windows had no outside hits. Those separate counts cannot
identify a caller or transfer. This probe misses other sizes, allocators
and mappings. It cannot identify a Rust line, measure peak memory, timings,
device allocations or bus traffic, or qualify a release.

## Fixture and checks

Each of 18 fresh processes compiled 24 handles. The fixture uses 2,048 rows
and 67 binary columns, a four-column eligible prefix and at most one derived
column to avoid an equal-size expansion. It uses unary Pearson, one repeat,
top-k 0 or 1, seed 41, a one-level decision tree or lag one. The target
changes from column zero to negative column one and back. Caller buffers
are overwritten after use and the first report is read again after close.

Replay checks the public rows, fitted identities, diagnostics, ranks, typed
words, warnings and decisions. The first four columns are orthogonal and
every nonconstant binary stump is an affine transform of its split column.
The lag drops its missing first row. Integer moments bound all eligible
absolute null correlations at 0.048828125 or less for both targets and the
three draws. The largest error allowed against the lag reference is 2e−9.
Nonzero observations exceed 0.25 in magnitude, so inclusive maxT gives
1/(1+P) for nonzero scores and 1 for zeros when P > 0. P = 0 has no shortlist.
Exact output digests include the observed floating-point words. The shuffle
checks three Rust vectors in `crates/gafime-cpu/src/significance.rs`.

## Offline replay

Verify the independently supplied SHA-256 of `SHA256SUMS`. From here,
use Python 3.10+ with the standard library and LZMA support.

```sh
sha256sum --check --strict SHA256SUMS
python3 -IBS replay.py
python3 -IBS replay.py --source worker.py
python3 -IBS replay.py --audit "$PRIVATE_ROOT"
```

Replay reconstructs nine run summaries and three saved Git-checked
comparisons. Nine mutations cover false zero and extra hits, switched arm,
stale source, wrong fitted split, p-value, affinity, calibration and close
state. `--source` emits archived text and `--audit` optionally checks original
logs, RAW, study files and comparison receipts at a retained collection root.
Replay never loads an engine, executes stored code or rechecks live Git.

`records.jsonl.xz` has nine canonical JSON views ordered Core, CUDA, ROCm,
then A, B, C within each. Local process IDs and peak RSS are removed after
checks. Monotonic times are rebased to the first launch. UTC and monotonic
order are checked separately. The last line stores the original `counter.c`
and `worker.py` and a `study.py` copy with the workspace and runtime lock
paths replaced. `guards.json` binds the original study manifest, full private
log and compressed RAW digests, view digests without LF and summary digests
with LF. The archived coordinator is for inspection. The study used the
TS44 observer and a corrected runtime-length shuffle. These receipts cannot
independently establish physical execution or machine isolation.

Four attempts exited 1 and are excluded. The earlier `b47ac1` used a fixed
8,192-row shuffle after saving RAW. `b48br1` and `b48br2` stopped at the
resource gate without RAW. `b48br3` saved RAW but failed counted-worker
affinity. All three accepted ROCm runs logged process-local
`HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0` for
[ROCr helper-thread affinity inheritance](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/latest/api-reference/environment_variables.html).
Worker affinity snapshots were checked separately.

## Historical developer setup

| Arm | Commit | Change |
| --- | --- | --- |
| A | `204dd5c5eeaec4c5f68b6d70887c05d317d0bf34` | Borrow resident features on target changes |
| B | `f40ace4829be4bf6a72ae7a55ed977b7bc3e841e` | Borrow the typed screening input |
| C | `ed92e51b23259042c09d15f3182f9a788b138d6e` | Borrow GPU decision-path draw features |

These are successive revisions of `crates/gafime-py/src/generated.rs`.
The shared GPU source was `31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb`.
The reader pins historical trees, archives, wheel, extension, installation
receipt, DSO and build-manifest digests. Linux x86-64, CPython 3.15.3,
Maturin 1.16.0 and Rust 1.100.1 were used. These abbreviated build commands
assume separate source archives and configured toolchains.

```sh
maturin build --locked --offline --release --interpreter "$PY" --out dist
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -S src/cuda -B cuda-build \
  -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -S src/rocm -B hip-build \
  -DCMAKE_HIP_ARCHITECTURES=gfx1150
cc -std=c11 -O2 -fPIC -shared -fno-builtin -Wall -Wextra -Werror -Wl,-z,now counter.c -o counter.so
```

Payload targets were `gafime_cuda_v1` and `gafime_rocm_v1`. Fresh acquisition
required installed artifacts, the private guard and coordinator, one-thread
limits, CPU 2 and nice 12. Workers ran plain then with observer `LD_PRELOAD`.
GPU runs selected a pinned `GAFIME_CUDA_V1_LIB` or `GAFIME_ROCM_V1_LIB`.
The guarded interface used one new file per arm and backend. Only C added
`--p47` with its full commit to `EXTRA`.

```sh
taskset -c 2 python3 -IB study.py run --manifest "$PIN" --backend "$BACKEND" \
  --arm "$ARM" --file "$NEW_RAW" "${EXTRA[@]}"
```
