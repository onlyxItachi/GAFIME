# Standalone finite unary Spearman experiment

[Results, constraints and trade-offs](../../../../docs/evidence/v1.1-cuda-spearman/README.md).
This fixture calls the CUDA kernel table directly and provides its own
inputs and storage. It does not implement an ABI entry or select an
algorithm in a GAFIME build.

## Check the retained records offline

Run from the directory containing this file. Python 3.11+ with the standard
library suffices. Use the kit and evidence from the same revision.

```sh
python3 -IBS audit.py
python3 -IBS verify.py ../../../../docs/evidence/v1.1-cuda-spearman/full.csv.xz
```

The audit pins the evidence, regenerates device variants, replays the score
oracle and checks launch tables, counter coverage and sanitizer receipts.
The second command prints the detailed full-panel arithmetic comparison.
It can also check new uncompressed score CSVs. A successful arithmetic
replay can still report disagreements with exact mathematics.

## Rebuild a private probe

Use the repository containing the pinned revision. Set `repo` to its
absolute path, `kit` to this directory, and use a new external directory
for each variant. The recorded Ada run used CUDA 13.5.37 with GCC 15.2,
no fast math, and the same production kernel source for all variants.
Only run on an appropriate CUDA development machine. Confirm the actual
GPU, thread policy and tool versions. Requalify a different toolchain
or architecture separately.

```bash
set -euo pipefail
umask 077
rev=7de1fb7998be47b293eb717a0f56fc46b7976037
test "$(git --no-replace-objects -C "$repo" rev-parse "$rev^{tree}")" = 8fd509e1800fc89a93a3d9ca1e92b72838d04656
mkdir "$fresh"
cd "$fresh"
git --no-replace-objects -C "$repo" archive "$rev" -- src/common src/cuda | tar xf -
cp "$kit"/{spearman104.cu,input.hpp} .
if [[ "$variant" = base ]]; then
    cp "$kit/device.cuh" .
else
    python3 -IBS "$kit/layout.py" "$variant" device.cuh
fi
nvcc --threads 1 -std=c++20 -O3 -DNDEBUG --ftz=false --fmad=true \
    --prec-div=true --prec-sqrt=true --split-compile 1 -I src/common -I src/cuda \
    -arch=sm_89 -Xptxas=-v -Werror=all-warnings \
    -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off spearman104.cu -o spearman104 2>compile
cuobjdump --dump-resource-usage spearman104 >resources
cuobjdump --dump-sass spearman104 | sha256sum >isa.sha
sha256sum spearman104 spearman104.cu input.hpp device.cuh >binary.sha
./spearman104 resources >resources.csv
for mode in smoke panel full; do
    ./spearman104 "$mode" >"$mode.csv"
    python3 -IBS "$kit/verify.py" "$mode.csv" >"$mode.json"
done
```

Choose `base`, `digits`, `search`, `both`, `lift`, `sparse` or `joint`.
Keep each generated header beside its host source. Require identical
full CSVs on the same setup. A failed process can leave partial stdout.
Record command status independently and require the final PASS.
Compare the entry-specific compiler spill summaries and linked resource
usage, including the audit variants, before interpreting counter deltas.

## Instrument separately

Run on an otherwise available device in exclusive phases. For example, from
the fresh build directory set `mode=smoke` or `mode=panel` and run each
tool in turn. The racecheck substring selects the radix instantiations
in this particular mangling. Confirm the filter against the actual
compiler listing and executed modes, and reject missing coverage.

```bash
test "$(grep 'Compiling entry function.*_ZN4s10413device_detail5score' compile | grep -c ELNS_3ArmE1ELj)" = 24
for tool in memcheck synccheck racecheck; do
    args=()
    if [[ "$tool" = racecheck ]]; then
        args+=(--racecheck-num-workers 2 --kernel-name kns=ELNS_3ArmE1ELj)
    fi
    compute-sanitizer --tool "$tool" --error-exitcode 77 --log-file "$tool-$mode.log" \
        "${args[@]}" ./spearman104 "$mode" >"$tool-$mode.csv"
    cmp "$mode.csv" "$tool-$mode.csv"
done
```

Run the counter collectors independently for each repetition. Use unique
paths for each output. `counters.py` targets the CLI 2026.2.1 raw schema
and hardware in this report. It expects the two warnings for untouched
caches and clocks, one context and stream, and the exact launch sequence.
It drops machine paths, process details, elapsed time and unrequested
fields. No speed estimate should be made from the automatic timing fields
of an instrumented replay.

```bash
for group in instructions shared; do
    names=$(python3 -IBS - "$kit" "$group" <<'PY'
import runpy, sys
c = runpy.run_path(sys.argv[1] + "/counters.py")
extra = c["SHARED"] if sys.argv[2] == "shared" else (c["THREADS"],)
print(",".join((c["WARPS"], *extra)))
PY
)
    ncu --config-file off --clock-control none --cache-control none \
        --print-units base --csv --page raw --metrics "$names" \
        --log-file "$group-$rep.csv" ./spearman104 panel >"$group-$rep-scores.csv"
    cmp panel.csv "$group-$rep-scores.csv"
    python3 -IBS "$kit/counters.py" "$group-$rep.csv" >"$group-$rep.json"
done
```

For analysis, collect all score words, the command and tool versions,
GPU and driver, file hashes, compiler and linked resource reports, and
the recorded metrics per launch in their original order. The comparison
requires equivalent score and guard checks on fresh outputs. Source code
and archived counts alone cannot authenticate a fresh physical run.
