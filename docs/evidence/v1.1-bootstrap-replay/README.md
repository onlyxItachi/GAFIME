# Reusing the ordered bootstrap rank buffers

In the first installed comparison the new sampler made the mixed Pearson
report faster and the mixed and fp64 Spearman reports slower. A second
study reproduced the Spearman cost. **Keep the new sampler and also reuse
initialized rank ranges on complete draws** (D). Against the original
build A this retains the Pearson gain and removes the observed direction
of the full-data rank slowdown on this host. The mixed Spearman result
against A is below the repeatability threshold. Lightly masked inputs
still show a cost.

## What changed

* A uses ordinary remainder and pushes sampled pairs.
* B uses the [exact reciprocal](../v1.1-bootstrap-remainder/README.md)
  for both paired sampling and ordered Spearman. Paired sampling can
  overwrite its two initialized buffers. Ordered Spearman still pushes.
* C restores ordinary remainder for the ordered path alone. This is a
  diagnostic build. It helps some dense inputs and hurts sparse ones.
* D starts with B. On ordered Spearman it records whether every source
  row is jointly finite. After both rank buffers reach the draw length
  it can overwrite existing slots on subsequent complete draws. Every
  repeat still zeros both sets of counts, counts both new multiplicities,
  builds both sets of midranks and correlates in draw order.

A masked draw can fill every slot just by chance. For example, seed 357
in the four-row unit test gives indices `[0,0,1,2]`. With row 3 missing
the next seed 0 gives `[3,0,3,0]` and only two survivors. The worker must
use the source test independently of the two length tests. First draws,
unequal scratch lengths and masked populations take the checked push
path. D adds one Boolean per worker scratch, no new row-sized buffer.
See the [precision contract](../../precision-contract.md).

## Installed comparisons

Linux x86-64, Ryzen AI 9 HX 370, logical CPU 2, one requested Rayon
worker. The metric is wall time through warm compiled `analyze()` return
including replacement of retained report references. Compilation,
acquisition, explicit snapshot and list reads, deletion of the caller's
reference and close are outside. The reads between calls can affect
subsequent cache state. No profiler ran during the timed calls.

The two [plans](protocols.json) were fixed separately before measurements.
Each process used a fresh scratch location, verified the installed Python
and extension files against its wheel and ran every case in the assigned
direction. Eight calls per case on one artifact, with the first call and
two further warmups retained but excluded from the five-call median.
The process summary is the observation within a block. Wall and process
CPU time are distinct. Seed 201, unaries only, no permutations.

[B109](b109worker.py) used 16 AB or BA comparisons plus eight AA or BB
controls. The mixed Pearson primary (8,191 rows, 8 columns, 17 repeats)
fell from 2.9210 to 1.7007 ms. The median paired A/B ratio was 1.7171
and all 16 favored B. Mixed and fp64 rank-only times **increased** in
all 16 pairs, with ratios 0.9456 and 0.9458. Those changes failed the
self-noise threshold. The one-repeat Pearson control had ratio 0.9961.

[OR110](or110worker.py) followed up with 24 fresh four-arm blocks in two
panels, balancing ordinal slot and immediate predecessor with Williams
rows and an extra first-arm control. This table gives arm medians in
**milliseconds** and separately the median of within-block ratios. A
ratio above one favors the denominator. **Bold** marks directional
screens passed in either direction. B/D mixed-rank was primary. Other
comparisons diagnose mechanisms or explore workload dependence.

| Workload | A | B | C | D | A/B | B/C | B/D | A/D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed-rank | 4.4042 | 4.6453 | 4.3984 | 4.2787 | **0.9479** | **1.0566** | **1.0872** | 1.0284 |
| fp64-rank | 4.4338 | 4.6794 | 4.4431 | 4.3118 | **0.9485** | 1.0550 | **1.0836** | 1.0278 |
| fp32-rank | 4.7358 | 4.6612 | 4.8451 | 4.1279 | 1.0138 | 0.9645 | **1.1305** | **1.1457** |
| short | 1.6651 | 1.7065 | 1.6645 | 1.6584 | 0.9751 | 1.0252 | 1.0288 | 1.0047 |
| long | 7.5093 | 8.0013 | 7.5394 | 7.2603 | **0.9392** | **1.0613** | **1.1041** | 1.0346 |
| unique | 11.7972 | 11.9760 | 11.8054 | 11.5579 | 0.9840 | 1.0128 | 1.0369 | 1.0210 |
| masked | 5.5437 | 5.7347 | 5.5620 | 5.7122 | 0.9661 | 1.0309 | 1.0043 | 0.9708 |
| sparse | 6.0377 | 4.8710 | 6.1084 | 4.9282 | **1.2397** | **0.7973** | 0.9890 | **1.2258** |
| small | 0.1207 | 0.1228 | 0.1208 | 0.1169 | 0.9803 | 1.0157 | 1.0441 | 1.0289 |
| wide | 10.5912 | 11.0690 | 10.6181 | 10.3816 | 0.9593 | 1.0431 | **1.0657** | 1.0144 |
| control | 0.4052 | 0.4035 | 0.4036 | 0.4017 | 1.0067 | 0.9996 | 1.0044 | 1.0092 |
| mixed-p | 2.9243 | 1.7003 | 1.7024 | 1.6974 | **1.7187** | 0.9991 | 1.0010 | **1.7230** |

Rank profiles use Spearman, 8,191 rows × 8, 17 repeats with ties. Short
and long use 3 and 33 repeats. Unique removes ties in the source.
Masked changes target and feature validity. Sparse leaves approximately
one fifth of the pairs finite. Small uses 257 rows × 4, wide 65,537 × 4
with 7 repeats. Control uses one repeat and skips bootstrap. Mixed-p is
Pearson. All except the two explicit fp profiles use mixed precision.

* Mixed rank B/D favored D in 24 of 24. Median panel ratios were
  1.0815 and 1.0884 for wall and 1.0815 and 1.0893 for CPU. Median
  B−D differences grew from 47.8 to 372.3 to 753.3 µs for 3, 17
  and 33 repeats. Every block showed this ordering. This implicates
  repeat-scaled work but does not isolate any instruction.
* B reproduced the adverse A/B direction on mixed and fp64 rank. C
  reversed much of it but lost to B on sparse data. A/D on mixed rank
  favored D throughout, yet did not clear 5%. Masked A/D was 0.9708
  with D slower in every block. Sparse B/D was 0.9890 with D slower in
  22 blocks. Both miss the screen. Retain the single checked masked
  route given the sparse A/D gain, the small observed masked cost
  and the absence of a qualified general alternative.
* OR110 required 21/24 directional wins, both panel wall ratios beyond
  the 1.05 factor and twice the largest median self deviation, agreement
  on CPU, both version orders and case directions, and a quiet control.
  These are local descriptive screens. They supply no statistical
  confidence guarantee or multiworker, GPU or release performance claim.

## Admission and integrity

On 2027-01-01 UTC both panels used an exclusive workstation lease and
a second project lock. The observer ran on CPU 8. The supervisor checked
AC, performance governor, temperatures, available memory, disk margin,
sibling 14 activity and CPU accounting. It required quiet preflight,
no major worker faults and unchanged memory pressure stall, swap and OOM
counters within each admitted interval. Accelerator client checks were
at boundaries only. B109 retains that decision, OR110 also retains counts.
The archive omits process and lock identifiers and rebases monotonic
times and system counters to study start. Original private guard hashes
are provenance labels. Replay verifies the redacted decisions, worker
receipts, controls and summary hashes. It cannot reestablish physical
lock ownership or recompute the unredacted guard hashes.
These checks cannot detect all outside activity. No claim of continuous
idle time between blocks.

Two of 26 attempts in B109 and four of 28 in OR110 exceeded sibling
activity limits. Each was excluded in full and retried per plan. Two
lightweight controller status queries around 14:53:10–16 UTC intersected
only the already rejected OR110 block 04a. No cause is inferred. All
positions were filled. Maximum process RSS including Python, installation
checks and rejected attempts was 81,000 KiB in B109 and 84,060 KiB in
OR110. Peak sampled Tctl on admitted blocks was 65.375 and 72.0 °C.

Each call matched its case's typed result digest including the raw metric
snapshot and stability summaries. Every process matched its untimed input,
configuration and output controls. This tests agreement on fixed inputs.
Separately the ten-case [bootstrap panel](../v1.1-bootstrap-groups/README.md)
ran again on A and D in three profiles and with one and two requested
workers. The A records matched the earlier A data exactly. All four cells
per profile agreed including the small-case sampled-rank oracle and
target replacement checks. [D records](repeat.json.xz) reuse the original
A receipts on replay.

## Reproduce

Local default-feature development builds. The common metadata version
1.0.0 does not identify the released wheels. B109 used A and B, OR110
used all four. A matches the baseline Rust, Python and Core sources.
The original [linked instructions](../v1.1-bootstrap-remainder/linked.md)
refer to A and B only.

| Arm | Source commit | Wheel SHA-256 |
| --- | --- | --- |
| A | `cef60087efee3b669c21c6e8d2897c52d3aba1fa` | `74e769140ee528f603bfe5e5b618c16e3708324564330cebc297697866ca88b6` |
| B | `56998d4822563cb624663863cabf97be9c72c5b3` | `3b994dcde17688535630df5d808c035f98e821ebf893175c93e12b8290468845` |
| C | `1d61ff25bd34788c34df7d9bcc66bcb0b0be0739` (local) | `0a47b2763e89f6a0a33813604a0150ee6bf215586acc5626d583f08b8574443c` |
| D | `123b9e415736405d0cab53cad824fbc7c54dcd59` | `650aaf103464372feab099ea86fe24f3dc502188ce07fc78b8798f95eefaca78` |

Replay the [raw clocks and compact guard records](ordered.json.xz) with
Python 3.11+ from this directory. These commands need no accelerator.

```sh
python3 -IBS replay.py
python3 -IBS replay.py --json or110
python3 -IBS ../v1.1-bootstrap-remainder/verify.py
```

For C apply [the isolated patch](ordered-modulo.patch) in a clean
disposable checkout of `432707c6a75cfca32dfa36997d4ed6bccfbdf930`
with `git apply --index --unidiff-zero`. Require `git write-tree` to give
`fd7c7d57788f320f83e5a26638c79cf8d8b33c60`. Keep each build separate. Rust
1.100.1 (LLVM 23.1.5), Maturin 1.16.0, CPython 3.15.3, Polars 2.2.0,
NumPy 2.5.5. Run `maturin build --release --locked --offline --interpreter "$PY"`
with fresh target and incremental disabled. Install the single wheel in
an isolated environment. Use the worker and wheel paths from outside
the source checkout. Set the following for each arm.

```sh
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 2 "$PY" -IB "$WORKER" "$WHEEL" check forward 2
taskset -c 2 "$PY" -IB "$WORKER" "$WHEEL" warm "$DIRECTION" 2
```

Require control agreement before measuring. Use fresh processes in
the order in the corresponding plan (`f` forward, `r` reverse).
The commands alone supply neither exclusive machine access nor the
host-specific rejection checks. Use equivalent monitoring and declare
new inputs, hardware, policies and exclusions for a new campaign.
