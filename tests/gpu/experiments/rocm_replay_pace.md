# Paired HIP maxT dispatch control

Measure the synchronous mixed ABI 1.1 `gafime_gpu_permutation_pvalues_v2`
call on device 0. The [driver](rocm_replay_pace.py) pins three source commits and trees.
Historical A (`aabd1482`) clears the inner permutation marker. Guarded B
(`66a87b9b`) retains it. C (`922bff9c`) clears both the marker and the graph
request, allowing rank sharing within a draw without recapture.
The [dispatch probe](rocm_replay_dispatch.md) checks actual launches
separately. Timing records identify requested flags only.

| Request | Historical A | Guarded B | Draw-local C |
| --- | --- | --- | --- |
| Eager Spearman, 2 or 8 columns | Build ranks per draw if allocated | Direct ranks | Same as A |
| Graph-requested Spearman, 2 or 8 | Same build plus recapture per draw | Direct eager | Build ranks per draw if allocated, eager |
| Eager Spearman, 1 column or eager Pearson | Eager without cached ranks | Same | Same |
| Graph-requested Spearman, 1 column or graph-requested Pearson | Recapture per draw | Eager | Eager |

All Spearman row counts (128, 512, 2048 and 4096) are inside the cache
window. Each cell has a fresh matrix. The [worker](rocm_replay_pace.cpp)
scores before and after the timing sequence and checks metadata and
restored score bits. Every timed call starts with poisoned output.
The first column is a balanced four-level axis X. A second axis Z forms
a Cartesian product with X. Z is the last column at widths two and eight.
The intervening columns shift Z cyclically within each 16-row block.
Three explicit bijections of the target give an axis independent of every
column, −X and −Z. Average ties preserve the affine relation. The first threshold
has magnitude one and receives one hit at width one or two hits otherwise.
The corrected p-values are 0.5 or 0.75 respectively. All remaining
thresholds have magnitude zero and p-value one.

Use Linux, Bash, Python 3.11+ and the ROCm runtime for all three builds.
Set `A`, `B` and `C` to their absolute shared library paths. Each library's
adjacent `source` receipt supplies commit and tree IDs on its first two
lines and `sha256sum` output for the library on the last. The [driver](rocm_replay_pace.py)
checks these before launch. The linked process checks its resolved symbol owner.

```bash
set -euo pipefail
src=tests/gpu/experiments/rocm_replay_pace
out=$(mktemp -d)
export HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
for arm in A B C; do
  c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -Isrc/common \
    "$src.cpp" "${!arm}" -ldl -o "$out/$arm"
done
for i in 1 2 3 4 5 6; do
  taskset -c 2,3 python3 -IB "$src.py" run "$i" "$out/A" "$A" "$out/B" "$B" "$out/C" "$C" >"$out/$i.json"
done
python3 -IB "$src.py" report "$out"/{1..6}.json
```

Schedule each triplet separately in order ABC BCA CAB CBA ACB BAC.
The first three rotate the cell list by 0, 5 and 10 positions respectively.
The final three reverse the corresponding cell and arm orders and swap
the initial request. All arms in a triplet use the same cell and request
order. Report checks the schedule, nonoverlapping process timestamps,
source identities, stable binaries and context, scores and p-values.
Each process makes 140 significance calls over 14 cells. The first E and
G calls are reported separately. The next eight calls balance both orders
within each half on the same handle. Each call includes the three draws,
target updates, scoring, host maxT and restoration. Matrix allocation, initial upload,
observation checks, process startup and output formatting are outside.
Reported warm times are medians of six process medians per arm. Ratios
are medians of paired A/B and A/C warm ratios. Above one favors B or C. The JSON
preserves raw stdout including all nanosecond values. Keep losses and
first-call costs visible. This offset schedule omits seeded shuffle work
and does not cover missing data, other metrics or installed Python costs.
