# Direct Core discovery columns

The native fitter produces a contiguous signal per declaration. Previously Core
scattered those signals into rows, compacted valid declarations, then transposed
the rows back to columns. Now Core appends accepted signals into the allocation
that becomes its resident matrix. Rejected declarations can leave unused
capacity until close. Admission still charges the full declared width.
Device upload retains its existing layout.

## Installed comparison

The [workload](../../../tests/release_measure/time_resident_discovery.py)
times a call from entry to return of Python `compile_discovery` using an
in-memory Polars table via paired Arrow. This includes acquisition, projection,
fitted metadata and ordinary compilation. It excludes creation of the table
and recipes, subsequent analysis, result checks and close.

The 48 declarations include parameterized Leaky ReLU, one rejected square
root, a centered product and square. Every process checks the rejected row,
47 successful declarations and the top candidate. For each shape and
precision the SHA-256 of ordered declaration indices, rejections, fitted JSON
and every candidate's Pearson score in hexadecimal matched across all eight
processes. These inputs do not characterize arbitrary operator mixes.

| Rows | Profile | Row staging ms | Direct ms | Paired ratio (range) | Process peak MiB |
|---:|---|---:|---:|---:|---:|
| 257 | fp32 | 0.278 | 0.288 | 0.98× (0.90–1.08) | 77.8 → 79.7 |
| 257 | mixed | 0.256 | 0.272 | 0.95× (0.75–1.15) | 77.7 → 79.4 |
| 257 | fp64 | 0.416 | 0.297 | 1.37× (0.95–1.65) | 77.7 → 79.4 |
| 131,079 | fp32 | 72.862 | 49.244 | 1.48× (1.46–2.10) | 130.8 → 107.4 |
| 131,079 | mixed | 76.197 | 48.295 | 1.60× (1.42–2.00) | 130.9 → 107.3 |
| 131,079 | fp64 | 102.216 | 77.770 | 1.33× (1.26–1.38) | 177.4 → 133.9 |

Each time is the median of four process medians. A process makes a first call
then four timed warm calls, closing each selection. Ratios are the median and
range of four matched row-staging/direct ratios. Each column lists its own
statistic. Peak RSS covers the entire process, including imports, analysis and
checks. Values show the median of each arm. See [raw observations](observations.jsonl)
for all first calls, warm times, peaks and control digests.

All large cases improved in all pairs. At 257 rows every interval straddles
one and process peaks are slightly higher for the direct build. No claim
about replay latency, GPU scoring or highly rejected workloads follows.

## Reproduce

Linux x86-64, Ryzen AI 9 HX 370, Rust 1.100.1, CPython 3.14.3, NumPy 2.5.5,
Polars 2.2.0. Install default wheels built with
`maturin build --release --locked --strip` in separate environments.

| Arm | Native revision | Wheel SHA-256 |
|---|---|---|
| base | 4e218add1ffd855c712d97ee672468a02986bdb8 | cb45ba0589ca1e0f7073a79a919c0f09d852f18f90d28b37e80cd3a8f323a25a |
| direct | 5b970c7114caa4541c59d6ab7b7cf05329bf3f2d | 718bfa83fa994712f0ee9c284e5b7ef359ac4556c210d7afa07c9374356c6874 |

Use the harness from this revision on both wheels. For each of four rounds
loop over 257 and 131079 rows, then fp32, mixed and fp64. Run the arms back
to back for each cell, baseline first in rounds 0 and 2, direct first in
rounds 1 and 3. Label each output with run and arm.

```sh
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
  nice -n 10 taskset -c 4 python tests/release_measure/time_resident_discovery.py "$profile" "$rows"
```
