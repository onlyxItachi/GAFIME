# Core resident setup and finite-target checks

Which part of native setup still matters after [NumPy capture](../v1.1-core-capture.md)?
For a one-column matrix an owned, exact-capacity vector already has the
right layout. Moving it into the resident matrix saved a copy. The larger
repeatable gain on target updates came from reducing the finite flags
in chunks of 256. Warm recipe scoring changed little.

These are paired development measurements on an AMD Ryzen AI 9 HX 370,
Linux x86-64. The two columns of work address different owners. A foreign
buffer still requires an owned snapshot. An incoming target still has to
be validated, including on replacement.

## Native decomposition

All three arms construct the same resident data. No Python or scoring
work enters these clocks. Times below are medians in microseconds at
131,079 rows with **one exact-capacity column**. Setup includes the
constructor. Update includes replacing the target with the reverse of
the original, including disposal of the displaced vector.

| Profile | Phase | Original ec0d4321 | Adopt 3af181de | Adopt + scan 08f8a2bc |
|---|---|---:|---:|---:|
| FP32 | Setup | 454.558 | 413.318 | 395.003 |
| Mixed | Setup | 423.313 | 419.175 | 400.488 |
| FP64 | Setup | 521.380 | 443.935 | 413.861 |
| FP32 | Update | 25.543 | 25.505 | 8.643 |
| Mixed | Update | 26.105 | 26.095 | 8.845 |
| FP64 | Update | 33.525 | 52.100 | 26.093 |

The intermediate FP64 update regression was real in these binaries.
It also occurred in the spare-capacity and three-column controls, where
the pointer check verified that no adoption occurred. This comparison
cannot assign the regression to adoption alone. Across the nine eligible
shapes, adoption alone won seven setup comparisons with a median
original/adopt ratio of 1.006. The combined change won nine with a
median ratio of 1.057. Spare capacity is never retained for this shortcut.

## Isolated check

The [second probe](../../../crates/gafime-cpu/src/precision/compile_layout_probe.rs)
starts from an already prepared matrix. It alternates ordinary and
finite-required target updates, checking rejection and pointer ownership
outside the timer. The scan at `0d469e1c` beat the scalar check at
`d17f57df` in **42/42** finite comparisons at 255–524,291 rows. Twelve
smaller comparisons tied at timer resolution. At 131,079 rows, strict
FP64 updates went from 32.970 to 20.968 µs. At 524,291 they went from
153.288 to 126.055 µs.

A failed chunk can inspect up to 255 extra elements after the first
nonfinite value. The median time difference on 54 first-element NaN
comparisons was **+20 ns**, with a worst difference of +532.5 ns.
The scan combines boolean flags only. It preserves target order, rejection
semantics, the original resident target after a failed checked update and
the permissive path's nonfinite flag. The scalar and reduced FP64 update
bodies in the first study's release test binaries differed in generated
code. Inspection showed a scalar exit in the former and packed comparisons
and OR instructions in the latter. This observation does not establish
cycle attribution or portable SIMD availability.

## Installed calls

Each of the 27 cells combines an input length (1,025, 8,191 or 131,079),
a profile and a metric set (MI, Spearman or both). The
[runner](../../../tests/release_measure/time_core_statistics.py) uses
the scrambled one-column recipe cases with a float64 source.
Each clock ends at public return. The runner checks outputs and
replacement against fresh scoring outside the clocks.

| Phase | Capture 60745af8 (µs) | + adopt 7f54f2d1 (µs) | + scan b16ec65a (µs) | Faster vs capture | Median capture/final |
|---|---:|---:|---:|---:|---:|
| Compile | 45.820 | 45.320 | 43.765 | 25/27 | 1.041 |
| Replace | 8.890 | 8.630 | 7.865 | 24/27 | 1.134 |
| First analysis | 262.965 | 264.730 | 264.725 | 10/27 | 0.999 |
| Warm analysis | 115.110 | 116.508 | 116.425 | 12/27 | 0.999 |
| Analysis after replacement | 244.115 | 245.271 | 245.100 | 12/27 | 0.996 |

Times summarize the median cell, ratios the median of paired cell ratios.
For example, replacing the target for 131,079 FP64 rows with MI alone
took **214.855 → 231.595 µs**, slower even with the faster scan.
The worst warm ratio was 0.983. The small sample and shared workstation
do not support a throughput guarantee. No old capture times enter this
study, and the two studies' ratios must not be multiplied.

## Audit and repeat

[The compact receipt](streams.jsonl) includes every measurement stream's
source and tree, binary and applicable wheel SHA-256, UTC interval, wall
duration, exit code, nanosecond samples and original data-line digest.
For installed processes `time` is GNU time's elapsed seconds, peak RSS
in KiB, involuntary and voluntary switches, user and system seconds.
All 18 installed processes used 77,024–78,912 KiB peak RSS. Native streams
exclude the test harness headers and footers. Installed replay reconstructs
unchanged output fields from the [reference cases](../v1.1-core-order/receipts.json).
The replay checks both the full envelope and all 56 data streams before
emitting a selected stream.

```bash
python3 tests/release_measure/replay_core_owned.py
python3 tests/release_measure/replay_core_owned.py --raw 27
python3 -m pytest -q tests/release_measure/test_replay_core_owned.py
```

Use the checkout for each recorded source with a fresh target directory,
Rust 1.100.1 (LLVM 23.1.5), release settings and incremental compilation
disabled. Pin each test process to logical CPU 2 with one test thread.
In the first two studies exclude trial zero from medians and keep eight
trials per case and process. Keep the earlier four two-arm rounds
(December 17, AB BA AB BA) separate. On December 27 the three-arm order
was ABC CBA BCA ACB CAB BAC. The isolated check alternated AB and BA
three times. Take the median of process medians for each arm and case.

```bash
export CARGO_INCREMENTAL=0
# Use the first name on the three constructor revisions, the second on the two isolated revisions.
probe=core_owned_column_probe  # or core_checked_target_probe
taskset -c 2 cargo test --locked --release -p gafime-cpu --lib \
        "precision::compile_layout_probe::$probe" -- --ignored --exact --nocapture --test-threads=1
```

Require exactly one executed test for the selected probe. For the final
study use separate Maturin 1.16.0 release wheels, fresh processes and
environments with CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. Use the
same runner for all builds (SHA-256
`705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd`).
Take one sample per phase per process except for the two warm calls,
which use their median. The six orders were ABC ACB BAC BCA CAB CBA.
Use the [replay sequence](../../../tests/release_measure/replay_core_owned.py)
to associate each arm with its recorded source.

```bash
RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
taskset -c 2 "$installed_python" -I "$runner" "$commit" "$wheel" --focus scrambled --repeats 2
```
