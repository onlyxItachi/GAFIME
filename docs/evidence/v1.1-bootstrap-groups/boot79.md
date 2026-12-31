# Installed Core bootstrap comparison

`boot79.py` compares public CPU outcomes across independently installed
Linux wheels. It uses the top-level analysis and compilation APIs. The
small-panel oracle adapts the paired rank calculation from
`docs/evidence/v1.1-observed-target-ranks/inst69.py`. The large fixture
follows the family shape in `tests/release_measure/time_core_significance.py`.

## Run one cell

Use a fresh process outside the checkout under the workstation guard.
Set `PY` to the wheel installation's CPython 3.15, `WHEEL` to the wheel,
`DRIVER` to the absolute path of this script, and `OUT` to a fresh output.
Keep the build records mapping source revisions, toolchain and wheel
digests separately. Use matching Python, NumPy and package sources.

```sh
RAYON_NUM_THREADS=1 "$PY" -IB "$DRIVER" --wheel "$WHEEL" --profile mixed > "$OUT"
```

Repeat separately for each wheel, worker request of 1 and 2, and
`--profile fp32`, `--profile mixed` and `--profile fp64`.
`--part all` is the default. Use `--part small` and `--part wide` as
separate guarded blocks when needed. Keep the partition identical
across the compared records. The driver sets library thread counts and
the eager cache capacity to one. It requires an explicit Rayon setting
and reports the requested worker count. Worker participation and the
internal sorting route require separate native instrumentation.

Compare a single profile and part using the same script bytes. The
comparison uses only the Python standard library.

```sh
python3 -IBS "$DRIVER" compare A1.json B1.json A2.json B2.json
```

The comparator checks a balanced set of wheel and worker combinations,
rejects duplicate cells and identical extensions packaged in distinct
wheels, and requires equal environments and result objects. Two records
from one wheel at different worker counts check replay only. For a
two-build comparison verify that `native_builds` is 2. The JSON includes
SHA-256 digests of the runner, supplied wheel, loaded native extension
and installed Python members. The driver compares those installed
members and the extension byte for byte with their wheel entries.

## Checks

Each case uses seed 201 and two targets. Eager analysis disables the
resident cache. A compiled artifact must reproduce the first target twice,
then reproduce the replacement target. The first report is checked after
close. Small cases also cover resident eager replay, rejected target length,
recovery after rejection and restoring the first target. The driver checks
Core selection, result and storage widths, full candidate membership, stable
tie order among selected rows, positive variation in at least one Spearman
summary per target, unchanged input bytes and the public decision.

| Panel | What the cases discriminate |
| --- | --- |
| `short`, `ties`, `two` | 63 and 64 rows with three repeats, 65 rows with two repeats. Equal columns have different candidate IDs. Signed zeros, constant and opposite signals exercise ties. |
| `threshold` | A single candidate must pass at its independently checked standard deviation and fail at the immediately smaller value in the result type. |
| `duplicates`, `multi` | Repeated Spearman columns in the result and a control with all four default metrics. Five repeats and five permutations. |
| `overflow`, `masked` | A finite-input pair overflows in exactly two rows. The masked fixture covers NaN, both infinities, different paired populations, one empty axis and adjacent representable inputs. |
| `wide0`, `wide3` | 16,387 rows and eight features, all 92 combinations through arity three, 50 selected rows including triples, nine repeats, zero and three permutations. Observations, selected IDs and stability bytes must agree between permutation settings. |

For each small target, the reference generates the original row draws
from the public candidate ID, seed and repeat. It forms each interaction
once before sampling, removes nonfinite pairs after drawing, then sorts
each sampled axis directly. Twice the centered midrank equals the count
below minus the count above. Through 257 rows the absolute rank moment
sums in these units are bounded by `n(n²−1)/3 < 2²⁴`. The reference uses
integer moments, then the declared precision for normalization and the
ordered mean and population standard deviation. It checks exact numeric
equality for observed Spearman, bootstrap summaries and inclusive maxT
p-values using the complete family. Other metrics and large cases rely
on matched public results across installations.

The result stores hashes of inputs, configuration, observed metric bytes
and public report fields. For each selected ID in order, `stability` encodes
all means then all standard deviations in configured metric order, and
`permutations` encodes p-values. Both are hexadecimal little-endian result
words. The reference digests cover the independently computed repeat
values. Public reports expose summaries only. These comparisons establish
neither hidden execution counts nor timing, memory cost or release status.
