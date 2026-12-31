# Rebuild the MI carry records on a CPU

Run from the repository root with a C++17 compiler and a POSIX shell.
Use IEEE floating point with gradual underflow. The archived GCC 15.2
and Clang 22.1.6 runs disabled contraction. Neither test reads a data
file or needs a GPU. Only the final comparisons read the
[archive](../../../../docs/evidence/v1.1-mi-carry/README.md).

```sh
(
set -eu
export LC_ALL=C
p=tests/gpu/experiments/mi_carry
e=docs/evidence/v1.1-mi-carry/records
out=$(mktemp -d)
printf 'Host results in %s\n' "$out"
compile_carry_host_test() {
    "${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pedantic \
        "$p/$1.cpp" -o "$out/$1"
}

compile_carry_host_test carry78case
"$out/carry78case" small > "$out/small.csv"
head -n 11 "$e/host.csv" > "$out/expected-small.csv"
cmp "$out/small.csv" "$out/expected-small.csv"
[ "${SMALL_ONLY:-0}" = 1 ] && exit 0

compile_carry_host_test epoch77
"$out/epoch77" all > "$out/epochs.csv" 2> "$out/worst.csv"
cmp "$out/epochs.csv" "$e/epochs.csv"
cmp "$out/worst.csv" "$e/worst.csv"
"$out/carry78case" all > "$out/host.csv"
cmp "$out/host.csv" "$e/host.csv"
)
```

Set `SMALL_ONLY=1` before the block for a quick check. The ten small
rows cover five fixtures at both 128 and 256 threads, including tied
descriptors, masked pairs, split votes and partial final tiles. The
test also checks zero scores on early exits without emitting rows.

* `epoch77.cpp` compares each tally against a direct joint table and
  both marginals. It sweeps four election policies on 17 full grids.
  The 15 nonrotating `once` rows retain earlier first-election controls.
  Standard error captures the worst input orders for site and lane
  totals separately, one line per pattern and policy.
* `carry78case.cpp` uses the same `carry78host.hpp` oracle as the CUDA
  carry probe. Its 27 rows omit the six extra cases in the CUDA driver.
  The `ep77a` label in the header refers to the original
  `epochs.csv` run. Each full grid must match its `carry16` tags and
  all 42 metrics, including six per-warp maxima.

A site is a nonempty logical warp update. Lanes count participating
increments. All three cold-update policies must account for one lane
per finite pair, minus accumulated hot pairs, plus one per hot flush.
The host runs reconstruct these counts and expected guard fingerprints.
Checking actual device memory, score parity or latency requires separate
device work.
