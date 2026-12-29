# Bounded prefixes of ordered pair slots

This follow-up compares the earlier full-table trial with a version that
can reserve a prefix of the same directed keys. Only these two revisions
were timed in this study. The arm letters are local to each comparison.
A here is B in the [first study](README.md).

| Arm | Exact development source | SHA-256 of Git export |
|---|---|---|
| A, full table (P2) | `557ca4a3504ae5e0b8b446304be7476ffd1ca6a5` | `ada84a2315bdfd289fed885fcca1637175fe44b88ef72c96b9dbd5a5934deaed` |
| B, bounded prefix (PP1) | `3f56663d834cf1dc28dbefdf7d0f4c13bcebfb00` | `5cacb760295e0981581ce6b696a4cc97ee0c26c4bee52bf89cf746a5859b1d38` |

## Installed results

At 30,555 rows, B took less time in all four warm pairs and increased
peak RSS by a paired median 8,022 KiB. At 30,554 rows, both builds had
similar warm medians and B won only one pair. The four groups where
B won all warm pairs also used more peak RSS in every pair.

| Case | Rows | A warm ms | B warm ms | Warm A/B | Wins | Eager | Compile | First | Sum | Update | Next | Wall | RSS change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fit | 30,554 | 93.895 | 94.364 | 0.9961 | 1/4 | 1.0157 | 0.9212 | 1.0050 | 1.0017 | 0.9670 | 0.9681 | 1.0040 | −308 |
| spill | 30,555 | 218.046 | 100.847 | 2.1613 | 4/4 | 2.0050 | 0.9756 | 2.0708 | 2.0348 | 1.1483 | 2.2704 | 1.4362 | +8,022 |
| knee | 38,341 | 290.543 | 182.262 | 1.5374 | 4/4 | 1.5096 | 1.0647 | 1.4602 | 1.4492 | 1.0299 | 1.4348 | 1.2464 | +5,610 |
| middle | 49,157 | 354.428 | 313.564 | 1.1092 | 4/4 | 1.1354 | 0.9290 | 1.0771 | 1.0742 | 1.1280 | 1.1265 | 1.0824 | +3,546 |
| narrow | 57,256 | 398.989 | 399.347 | 1.0084 | 3/4 | 0.9762 | 1.0213 | 1.0419 | 1.0428 | 1.0393 | 1.0403 | 1.0167 | −240 |
| outside | 60,013 | 427.904 | 422.361 | 1.0049 | 3/4 | 1.0036 | 0.9969 | 1.0116 | 1.0114 | 1.1665 | 0.9980 | 1.0070 | +72 |
| screened | 38,341 | 129.037 | 97.523 | 1.3232 | 4/4 | 1.3074 | 0.9705 | 1.3039 | 1.2929 | 0.9871 | 1.4838 | 1.0899 | +5,900 |

The ratios are medians of four paired A/B values. Above one favors B.
Warm ms are medians of process medians, wins count shorter B warm medians,
and RSS change is the paired median of B minus A process peaks in KiB.
Sum adds compilation and the first compiled call per process. Update times
reversed-target replacement and Next times the following analysis. Wall
covers subprocess launch through exit, including validation and oracle
work. No process CPU clock was taken. B lost all four post-update calls for
`fit` and three of four compilations for `spill`. At `narrow`, B's
separate warm median was slightly higher despite the paired ratio.
At `outside`, neither build was expected to reserve a pair slot. Its
small changes illustrate the limits of interpreting near-unit ratios.

The [first study's fixtures and clocks](README.md#fixtures-and-clocks)
apply here. Each process ran one mixed-precision signal case with 25
permutations, three bootstrap repeats, three warm samples and no resident
series. Each dense case scored six unaries and 15 products. `screened`
selects four of the same six columns as `knee` for six products. Replay
requires identical input digests between them. It checks that the common
wheel and the two duplicated boundary cases agree across studies, including
typed score and report digests, warnings, replacements, counters and
oracle evidence. Clock comparisons stay within a study.

The same shared workstation ran 14 guarded phases between 00:51:46 and
01:02:13 UTC on 2026-12-29. Each case had two phases, AB then BA in the
first, BA then AB in the second. The gap between phases was 208 seconds for
`middle` and 183 seconds for `outside`. There are just four pairs per case
on one host with one fixture seed. Scheduling variation and different
input sizes limit comparisons.
The timings do not isolate the cost of any individual slot.

## Separately observed layouts

Between 00:59:38 and 00:59:49 UTC, a separate Rust test ran in each exact Git
export, with an identical test-only addition to the pair fixture module.
These unoptimized builds used rustc 1.100.1, x86-64 Linux and two Rayon
workers. They passed complete synthetic matrices to `prepare_orders`
with the mixed default metric set. They measured Rust type sizes, checked
the allocated slot table and its empty cells, and verified each directed
key. The byte totals below are calculations from those observations.
The probes did no scoring. They reported SSE2, AVX, AVX2, FMA and AVX-512
F, DQ and VL support on the host.

| Rows | A pair slots | B pair slots | B charged bytes | B remaining bytes | Cost of one slot |
|---:|---:|---:|---:|---:|---:|
| 30,554 | 30 | 30 | 16,777,058 | 158 | 275,066 |
| 30,555 | 0 | 29 | 16,502,532 | 274,684 | 275,075 |
| 38,341 | 0 | 17 | 16,565,184 | 212,032 | 345,149 |
| 49,157 | 0 | 6 | 16,370,273 | 406,943 | 442,493 |
| 57,256 | 0 | 1 | 16,490,320 | 286,896 | 515,384 |
| 60,013 | 0 | 0 | 16,744,139 | 33,077 | 540,197 |

At each size, both test builds prepared six typed unary slots and retained
25 target leases. The 38,341-row layout applies to both `knee` and `screened`.
A table costs 24 bytes plus eight for the pair count. Each slot adds 80
bytes and a mixed rank and MI order of nine bytes per row. With `k` pair
slots and `n` rows the calculation is
`32 + (6 + k) × (80 + 9n) + 25 × 9n` bytes, including the pair count even
when no pair fits. B chooses the largest `k` from 0 to 30 within 16 MiB
and the 4,096-slot cap. A admits all 30 or zero. At 30,555 rows one more
slot would exceed the budget by 391 bytes.

The keys enumerate ordered pairs by first and then second physical column,
skipping the diagonal. The first key is (0, 1) and the last is (5, 4).
The probe checked the mapping including absent and reversed directions.
Reservation does not imply use. The timed processes reported full target
window eligibility for all seven cases. Their public counters cannot
identify pair hits, allocation failures or the selected instruction set.
The model excludes matrix inputs, observed caches and scoring scratch.

## Replay

From the repository root use the standard library with Python 3.11+.

```sh
packet=docs/evidence/v1.1-pair-orders-installed
python3 -IB "$packet/replay.py" --prefix
python3 -IB tests/release_measure/test_pair_orders_installed.py
```

The [companion archive](prefix.json.xz) has SHA-256
`c8c1df8660313b695ffaf51ed2937ca0ec7623ec104ba0720f1faf826c419fee`.
The 56 workers recorded 1,400 target shuffles, 4,416 maxT checks and
13,248 bootstrap values. Replay checks both phases
of each case, the original study for the common controls, and the separate
probe records. Each `groups` entry stores both guard logs and budget
event streams under `phases`, with all worker samples under `workers`.
The same redactions and checksum rules apply. The probe records include the
appended Rust text, each original module, checksums of the original logs
and normalized logs. Probe paths use `$PROBE`, `$TARGET` and `$EXPORT`.

To repeat the wheel calls, follow the [two-wheel instructions](README.md#offline-replay-and-reproduction)
with this study's A and B wheels and a new output directory. Add
`--prefix` to the command that prints the script. It checks both wheel
hashes and prints 56 worker calls. The probe is a separate source test.
For each matching Git export, append the archived `probe.snippet` once to
`crates/gafime-cpu/src/kernels/precision/draw/tests/pairs.rs`, then run the
following in that disposable export with the locked dependencies available.

```sh
RAYON_NUM_THREADS=2 CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 \
  CARGO_PROFILE_DEV_DEBUG=0 CARGO_BUILD_JOBS=2 cargo test -p gafime-cpu \
  --lib --locked --offline exact_pair_order_layout_probe -- --nocapture --test-threads=1
```
