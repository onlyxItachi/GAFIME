# Rebuilding sampled Spearman ranks from tie groups

A bootstrap draw may repeat a source row or leave out other rows. Gathering
the source ranks would therefore change the statistic. For example,
`x = [0, 1, 2, 3]`, `y = [0, 2, 1, 3]` and row indices `[0, 0, 1, 2]`
give a correlation of 7/11 with the gathered ranks. The sampled ranks
are `[0.5, 0.5, 2, 3]` and `[0.5, 0.5, 3, 2]`, giving 7/9.

The [implementation](../../../crates/gafime-cpu/src/significance/bootstrap_order.rs)
sorts the jointly finite source indices and labels equal values. Every
repeat counts the surviving multiplicities again. For a sampled tie of
size `m` with `p` sampled values below it, the zero-based rank is
`p + (m - 1)/2`. A missing pair consumes its draw. Storing integer IDs
in the future rank slots preserves the original draw order without a
second pass over the random stream. Only actual ranks reach the existing
typed reducer. A complete target order can serve several candidates.
An incomplete population requires its own target labels.

The [precision contract](../../precision-contract.md) gives the limits.
This Core route is confined to Spearman as the sole metric on 64-bit
hosts, 64–524,288 rows and at least three repeats. A constant paired
axis or an empty population gives positive zero for every repeat. The
other cases use the original seeds, filtering and arithmetic. Permutation
significance retains its own evaluator.

## Work and cost

Three instrumented Rust exports ran the same 15 cases on each precision
with one and two requested Rayon workers. All **1,332 summary words**
matched over 90 calls per export. The table shows one mixed call per
case. A sort counts one invocation, and sorted rows count inputs to
those sorts. Group visits count the prefix loops, including unoccupied
groups. The counters have different units.

| Case | Sorts A → C | Sorted rows A → C | Random indices A → B → C | C group visits |
| --- | ---: | ---: | ---: | ---: |
| 2,048 rows, 50 candidates, 9 repeats | 900 → 51 | 1,843,200 → 104,448 | 921,600 → 1,843,200 → 921,600 | 967,950 |
| 8,191 rows, 9 candidates, 7 repeats | 126 → 10 | 1,032,066 → 81,910 | 516,033 → 1,032,066 → 516,033 | 1,032,066 |
| 4,099 rows, mixed masks | 150 → 16 | 467,348 → 47,774 | 307,425 → 409,900 → 204,950 | 157,375 |
| 16,384 rows, sparse | 60 → 12 | 31,886 → 6,338 | 491,520 → 983,040 → 491,520 | 18,935 |
| 16,384 rows, two pairs | 20 → 8 | 60 → 16 | 196,608 → 311,296 → 196,608 | 28 |

The first prototype B regenerated seeded indices after determining the
tie counts. C consumes a single pass. The mixed-mask reduction in C
also reflects constant populations. The two-pair case illustrates the
limit of saving sorts when most work is in rejected draws. Source
filtering, map initialization, count clearing, scattering, prefix scans,
the initial wait for a shared target order and the correlation all cost
work. No latency or scaling claim follows from these counts.

A separate single-worker [allocation census](bytes82.md) matched all
810 result words in 66 calls per export. Across those calls cumulative
requested bytes fell in 51 and were unchanged in 15. Peak live requested
bytes fell in 39, were unchanged in 15 and rose in 12. All values below
are bytes for one instrumented mixed call, including output storage.

| Case | Requests A → C | Cumulative bytes A → C | Peak bytes A → C |
| --- | ---: | ---: | ---: |
| 2,048 × 50, 9 repeats | 1,471 → 126 | 22,160,464 → 132,112 | 69,560 → 69,584 |
| 16,384 × 8, dense first then alternating | 127 → 38 | 6,705,816 → 1,115,184 | 524,888 → 590,464 |
| 4,099 rows, two oversampled pairs | 25 → 17 | 132,096 → 50,132 | 65,952 → 49,748 |
| 524,288 rows, two pairs | 22 → 13 | 16,777,784 → 6,292,016 | 8,388,712 → 6,291,824 |
| 524,288 rows, dense | 19 → 13 | 41,943,560 → 16,777,704 | 16,777,296 → 16,777,512 |

The larger alternating peak includes a masked target map alongside the
shared map and retained dense capacity. The oversample forces four
resizes in C. Initial capacity is a hint. The census accounts for the
requested storage of live allocations, excluding process RSS and allocator
internals. See the [sample and allocation traces](heap.json.xz) for
candidate order, lifetimes and the limits just outside the selected range.

## Reproduction

| Arm | Source | Use |
| --- | --- | --- |
| A | `e2132d1d7c197d48f9017f6396bd430ffd94e506` | Original paired bootstrap |
| B | `e9b392d36407fc01a7f101bd1cc2870497fbde41` | Two-pass prototype for work attribution |
| C | `9acfa7defba05fc1f56be765c1cb3a4441497574` | One pass with sparse capacity growth |

The installed comparison used the parent of A,
`ec6a9e2e07cf8c29f45b8119953c21d050194ba5`. Only evidence and Git attributes
differ between it and A. C is the exact installed proposal. Both were
local development wheels with the repository version label. The
[record](records.json.xz) binds the exact trees, native identities, wheel
hashes and installed outputs. Builds used Rust 1.100.1, Maturin 1.16.0,
CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0 on Linux x86-64.

Run the offline checks from this directory with Python 3.11 or newer.

```sh
python3 -IBS recheck.py
python3 -IBS verify_heap.py
```

The first checks the pinned [work counters](order82.py), typed outputs
and 12 wheel reports. The second reconstructs all heap events in a
fresh temporary directory and checks the full summary. For new native
runs, fetch the listed revisions and use external scratch space with
locked Cargo dependencies available offline.

```sh
python3 -IBS order82.py "$REPO" "$SCRATCH/orders"
```

Use the [census procedure](bytes82.md) separately for allocator tests.
For wheel comparison, export the two wheel sources separately, build
each with `maturin build --locked --offline --release --interpreter "$PY"`
and install into separate environments. Follow the [installed protocol](boot79.md).
Per profile, the ten cases across two targets delivered 460 observed rows,
292 selected rows with stability and 160 with permutation results. The independent
small-case calculation covered 398 reference draws per profile. The
wide cases check matched public results, including compiled replay and
target replacement. These development observations cover Core only.
