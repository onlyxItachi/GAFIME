# Paired HIP maxT dispatch control

Measure the synchronous mixed ABI 1.1 `gafime_gpu_permutation_pvalues_v2`
call on device 0. Historical A is `aabd1482` and guarded B is `66a87b9b`.
A clears the inner permutation marker. B retains it. An eligible eager
Spearman call on A already supplies the transient-rank diagnostic.
The [dispatch probe](rocm_replay_dispatch.md) checks actual launches
separately. These timing records identify requested flags only.

| Request | Historical A | Guarded B |
| --- | --- | --- |
| Eager Spearman, 2 or 8 columns | Build target ranks per draw if allocated | Direct ranks |
| Graph-requested Spearman, 2 or 8 | Same build plus recapture per draw | Direct eager |
| Eager Spearman, 1 column or eager Pearson | Eager without cached ranks | Same |
| Graph-requested Spearman, 1 column or graph-requested Pearson | Recapture per draw | Eager |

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

Use Linux, Bash, Python 3.11+ and the ROCm runtime for both builds.
Set `A` and `B` to their absolute shared library paths. Each library's
adjacent `source` receipt supplies commit and tree IDs on its first two
lines and `sha256sum` output for the library on the last. The [driver](rocm_replay_pace.py)
checks these before launch. The linked process checks its resolved symbol owner.

```bash
set -euo pipefail
src=tests/gpu/experiments/rocm_replay_pace
out=$(mktemp -d)
export HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
for arm in A B; do
  c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -Isrc/common \
    "$src.cpp" "${!arm}" -ldl -o "$out/$arm"
done
for i in 1 2 3 4; do
  taskset -c 2,3 python3 -IB "$src.py" run "$i" "$out/A" "$A" "$out/B" "$B" >"$out/$i.json"
done
python3 -IB "$src.py" report "$out"/{1..4}.json
```

Schedule each pair separately if needed. The order is AB BA BA AB.
Each process makes 140 significance calls over 14 cells. The first E and
G calls are reported separately. The next eight calls balance both orders
within each half on the same handle. Each call includes the three draws,
target updates, scoring, host maxT and restoration. Matrix allocation, initial upload,
observation checks, process startup and output formatting are outside.
Reported warm times are medians of four process medians per arm. Ratios
are medians of paired A/B warm medians, so above one favors B. The JSON
preserves raw stdout including all nanosecond values. Keep losses and
first-call costs visible. This offset schedule omits seeded shuffle work
and does not cover missing data, other metrics or installed Python costs.
