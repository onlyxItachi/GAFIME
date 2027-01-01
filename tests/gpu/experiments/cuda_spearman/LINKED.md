# Cached unary Spearman in a linked CUDA experiment

These fixtures answer two questions. Can the radix scorer replace a real
launch while keeping linked reports intact? Which kernels account for
the remaining work when the target changes? See the
[physical results](../../../../docs/evidence/v1.1-cuda-spearman-linked/README.md).
Use an isolated output directory. None of these overlays belong in a
wheel, the installed CUDA search path, a build cache for supported
packages or the production source tree.

## Boundary

[export.py](export.py) reads a fixed Git tree and verifies the source
inventory. Stock has the original sources. The other exports add a
private header, a branch in `launch_spearman_erased` and a private
output name. They use the existing typed table, slots, buffer ownership,
stream, graph and error propagation. There is no extra allocation or
host readback. See [the original experiment](README.md) for the tie
algorithm, padding, fold, pass elimination and XOR layout.

| Export | Feature ranks |
| --- | --- |
| stock | Existing quadratic comparison |
| scan | Stage the finite column, then compare |
| base | Stable radix with all digits |
| sparse | Skip constant digits |
| joint | Skip constant digits and permute the shared lookup layout |

The additional predicate requires mixed precision, unary arity, a
non-null rank pointer supplied by the validated launcher, 256 threads
and 1,025–2,048 rows inclusive. On the private path one block scores
one descriptor. `combos[descriptor_offset+c]` addresses the column and
`out[c*metric_count+metric_index]` addresses the already shifted result.
The table itself cannot establish the population.

Why is the pointer meaningful? `src/cuda/precision_launcher.cu` applies
`spearman_rank_cache_eligible` to the whole plan. It requires finite
features and target, an allocated cache, a Spearman slot, 128–4,096
rows, no permutations on the **native protocol** and at least two unary
descriptors across chunks. Duplicates count. One chunk can have width
one. `prepare_spearman_rank_cache` waits for successful construction before
marking ranks ready. Only ready ranks for unary chunks are supplied.
An unused nonfinite column disables the entire fast path. Centered
products can overflow even on finite inputs and receive no such pointer.

For example, repeat `X=(1,2,3,NaN)`, `Y=(1,3,4,2)` 512 times. The
paired rows have perfectly matching midranks. Taking Y's ranks from the
unfiltered population leaves gaps and gives a different correlation
even if the final covariance is computed on the surviving rows.
Finite input flags on X and Y also do not certify a finite product.

Native schedules retain the original scoring and comparison paths.
A zero native count does **not** identify all statistical context.
Rust can submit individual screens or draws with no marker, and earlier
scores can change selection for subsequent bootstraps. See
`crates/gafime-py/src/continuous.rs` and
`crates/gafime-orchestrator/src/continuous.rs`. The overlay must remain
private unless all affected uses are independently qualified.

## Export and compile

From the checkout containing this kit, provide `CUDA_HOME` for the
tested toolkit and an **absolute** fresh `OUT`. Fetch the pinned ancestry
if necessary. The export and offline replay tools use CPython 3.11+.
The installed controls specifically require **CPython 3.15** with
`-IB` on Linux x86-64. These Bash examples use local source under
version control. Keep `LD_PRELOAD`, forced PTX JIT,
device remapping and preexisting GAFIME overrides unset. Set up the
matching runtime and an exclusive device window externally.

```bash
set -euo pipefail
umask 077
repo=$(git rev-parse --show-toplevel)
kit=$repo/tests/gpu/experiments/cuda_spearman
rev=edac659a49ec2601cef848e9675d880f56fac946
mkdir "$OUT"
export CUDA_CACHE_DISABLE=1 LC_ALL=C
for arm in stock scan base sparse joint
do
    d="$OUT/$arm"
    mkdir "$d"
    python3 -IBS "$kit/export.py" "$repo" "$d/source" "$arm" > "$d/generate"
    cmake -S "$d/source/src/cuda" -B "$d/build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off \
      "-DCMAKE_CUDA_FLAGS=--threads 1 --split-compile 1"
    cmake --build "$d/build" -j1 --verbose > "$d/compile"
    sha256sum "$d/build"/*.so
done
mkdir "$OUT/driver"
cd "$OUT/driver"
git --no-replace-objects -C "$repo" archive "$rev" -- src/common \
    tests/gpu/abi_consumers/abi_dynamic_load.h \
    tests/gpu/experiments/cuda_pearson_packets/driver/model.hpp \
    tests/gpu/experiments/cuda_spearman/input.hpp | tar xf -
cp "$kit"/{typed,linktiming}.cpp .
for name in typed linktiming
do
    g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
      -I src/common -I tests/gpu -I tests/gpu/experiments/cuda_spearman \
      "$name.cpp" -ldl -o "$name"
done
STOCK=$OUT/stock/build/libgafime_cuda_v1.so
CANDIDATE=$OUT/joint/build/libprivate_spearman_joint.so
```

Record the Git, exporter, tool, input, build log and artifact hashes before
testing. Compare actual exports, specialization count, dependencies and
SASS, and recheck inputs each time. Each invocation runs in its own
process. Check exit status, terminal PASS for native fixtures, actual
mapped payload and matching stdout independently. Use a fresh directory
for each trace. CUDA graph support and the mixed permutation route are
required.

## ABI and installed controls

```bash
for mode in short full
do
    args=()
    if [[ "$mode" = short ]]; then args=(--short); fi
    "$OUT/driver/typed" "$STOCK" "${args[@]}" > "$OUT/$mode.A"
    "$OUT/driver/typed" "$CANDIDATE" "${args[@]}" > "$OUT/$mode.B"
    cmp "$OUT/$mode.A" "$OUT/$mode.B"
done
```

Repeat with scan, base and sparse. The typed program binds the numeric
1.1 table locally with no driver link dependency on CUDA. It verifies
symbol ownership, row and slot identity, reported peak, graph flags,
order, scores, error controls and canaries. `exec` and `p` records
include the actual result words. A matching stdout alone cannot tell
which kernel executed.

For installed tests prepare a clean matching environment outside the
checkout. Use the 3.15 interpreter `PY` with the Core wheel `WHEEL`
installed from an absolute path and the runtime dependencies available. Record its SHA-256
and those of the two independently built libraries in `WHEEL_SHA`,
`STOCK_SHA`, `CANDIDATE_SHA`. The matching helper is in the parent
experiments directory. Set `PROBE=$kit/installed.py` and
`HELPER=$kit/../check_hidden_spearman.py`. Run the following in a
fresh output directory, repeating with each candidate and each group
(`short`, `ordinary`, `generated`, `controls`). The group `short` here
has the label `public` in the stored evidence.

```bash
set -euo pipefail
g=short
common=(--group "$g" --wheel "$WHEEL" --wheel-sha256 "$WHEEL_SHA" --helper "$HELPER")
GAFIME_CUDA_V1_LIB="$STOCK" "$PY" -IB "$PROBE" "${common[@]}" \
    --payload-sha256 "$STOCK_SHA" --receipt "$g.A.receipt.json" > "$g.A.json"
GAFIME_CUDA_V1_LIB="$CANDIDATE" "$PY" -IB "$PROBE" "${common[@]}" \
    --payload-sha256 "$CANDIDATE_SHA" --receipt "$g.B.receipt.json" \
    --expect "$g.A.json" > "$g.B.json"
cmp "$g.A.json" "$g.B.json"
```

The probe hashes the Python inventory and extension against the wheel.
It checks library identity, executable mappings, payload hashes, stdout
and device metadata. Preserve the separate receipts and compare all
common fields. The graph flags establish use. Graph lifetime and node
identity require the trace below.

## Link, graph and counter controls

Separate `nsys profile` runs used these options and wrapped the tested
command with `bash -c 'exec "$@" >out 2>err' action ...` to isolate its
output. Reject application stderr, failures and incomplete traces.

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --cuda-graph-trace=node --stats=false --output=nsys --export=sqlite \
    bash -c 'exec "$@" >out 2>err' action "$OUT/driver/typed" "$CANDIDATE"
python3 -IBS "$kit/trace.py" pair full "$STOCK_SQLITE" "$PWD/nsys.sqlite"
```

Use the matching stock run for `STOCK_SQLITE`. Repeat for `short` and
the four installed groups. `pair` checks expected **executions** by
CUDA activity correlation and graph ID. The recorded graph topology
omits timestamps, process paths and database internals. Per-launch
occurrence numbers start at 1, with 0 for non-graph kernels.

For the joint full typed run repeat with Compute Sanitizer, one tool
per process, `--tool memcheck` or `--tool synccheck`, or
`--tool racecheck --racecheck-num-workers 2 --kernel-name kns=_ZN4s10413device_detail5score`.
Use `--error-exitcode 77 --log-file sanitizer`. Require a clean summary,
valid exit status and unchanged application output.

For the counter panel replace the tested command with
`"$OUT/driver/linktiming" "$DSO" trace` for each arm. Capture one
separate Nsight Systems SQLite per arm, then collect two independent
**untimed** Nsight Compute runs under the same arguments. This example
selects exactly the five raw summed counters recorded by the fixture.

```bash
metrics=smsp__inst_executed.sum
for k in data_bank_conflicts_pipe_lsu data_pipe_lsu_wavefronts
do
    for op in ld st
    do
        metrics+=",l1tex__${k}_mem_shared_op_${op}.sum"
    done
done
ncu --config-file off --clock-control none --cache-control none \
    --print-units base --csv --page raw --metrics "$metrics" --log-file metric.csv \
    "$OUT/driver/linktiming" "$DSO" trace >out 2>err
python3 -IBS "$kit/check_link.py" out "$DSO" trace
```

Each trace uses one 1,537 × 18 matrix, one descriptor generation, one
Spearman slot and the 16 unary `s104` descriptor slots (column 7 occurs
twice). Upload column 6 as target. Run once, replace with column 7,
run four times, restore column 6 and run four times. Poison the result
before every call. The expected reported allocation is
`84*n + 684 + 12*width` bytes, including the target ranks. Driver
and graph memory lie outside this forecast. The checker reconstructs
storage fingerprints, paired ranks, FP64 result words, output order
and graph flags. For the preserved CSV the only edit is substituting
`/fixture.so` for the absolute DSO path, after requiring within-arm
stdout identity. Both the original output digests and artifact hashes
remain in the record.

The same consumer accepts `forward` and `reverse` followed optionally by
a row count and panel and then optionally a mode. Rows are 1,025, 1,537
or 2,048. Panels are 7 twice (`dup2`), 7 and 13 (`uniq2`), the 15
distinct slots (`uniq15`) and the complete 16 (`s104`). Modes are
`eager` or `graph`. These options are **for a future timing study**.
They include one initial call, two warm and eight sampled four-call epochs.
The synchronous execute interval excludes DSO loading, initial acquisition,
target update, peak queries, buffer reset, checks and printing.
Keep capture, first-after-update and subsequent calls separate. Compare
complete balanced fresh process blocks in admitted quiet windows. No
timing samples from this mode enter the records here.

## Replay and archive

```bash
d="$repo/docs/evidence/v1.1-cuda-spearman-linked"
python3 -IBS "$kit/trace.py" replay "$d/records.json.xz"
python3 -IBS "$kit/link_stats.py" "$d/records.json.xz" "$d/metrics.json.xz"
```

The replay uses standard-library Python and the checked-in compact
evidence. The optional capture paths are for regenerating records from
the original private run directory, separate from replay. `trace.py
capture RUN RECORD` consumes `sd105a/inputs` (two-space SHA-256 listing),
`sl105a{arm}/{binary.sha,source.sha,pin,markers}` and
`sp105a{arm}{group}{mode}/{files.sha,...}`. `pin` gives revision, tree,
arm and relative library on four lines. `markers` is 0 for stock and 1
for each other arm. The run modes are raw, nsys (stock and joint) and
the three tools (joint full). The file sets include device identity,
status (`rc`), application stdout/stderr (`out`, `err`), Python
`receipt.json` where applicable and the corresponding profiler database
or sanitizer log. `link_stats.py RECORD METRICS --capture RUN` also
expects `tl107a/inputs`, `tl107trace{arm}` and
`tlu107{a,b}{arm}` with per-directory `files.sha` including checker
stdout (`check`), SQLite or raw counter CSV, version and output files.
The Python tools read these manifests as data. Keep private absolute
paths, tool internals and full traces outside the repository.
