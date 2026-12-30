# Mixed MI96 · Returning the maximum for each draw

We tested whether a GPU should send individual null maxima directly to mapped
host memory. On this laptop, one asynchronous copy to pinned memory was
at least as competitive on our primary workload. The result from a smaller
packed binary experiment does not transfer automatically to a changing
real-valued target. Keep this path experimental.

## What the host waits for

The [experiment](../../../tests/gpu/experiments/cuda_mi_prefix_delivery.md)
alternates two target states on the same input. Each warm request includes
exact host shuffles, bank upload, scoring the nulls, complete-family maxima,
inclusive comparisons and delivery of corrected p-values. State construction,
the independent observed-score reference and memory allocation are outside
that clock. The report contains the fixed selected IDs even if their order
of merit changes. No public invocation, graph replay or end-to-end user
workflow was timed.

All three variants run a maximum kernel for each draw. **Device** compares
on the GPU and copies selected counts. **Copy** returns a vector of doubles
in one transfer. **Mapped** writes one mapped double per draw instead.
Both latter variants wait for the stream and compare on the host. Only
copy / mapped isolates the return mechanism. Device / copy additionally
changes setup, atomic launches, output volume and where comparison runs.

## Results on a physical RTX 4060 Laptop GPU

Per target and variant, first take the median of six observations within a
worker, then the median across eight independent processes. Ratios are the
medians of matched worker ratios. A copy / mapped ratio below one favors
the copy. The final column counts strictly faster mapped workers.

| Fixture | Target | Device µs | Copy µs | Mapped µs | Copy / mapped | Mapped wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Five-way, hidden competitor | A | 4,964.67 | 4,945.67 | 5,045.23 | 0.9853 | 1/8 |
| Five-way, hidden competitor | B | 4,978.87 | 4,934.95 | 4,969.98 | 0.9975 | 2/8 |
| Unary, hidden competitor | A | 539.74 | 510.84 | 519.39 | 0.9828 | 0/8 |
| Unary, hidden competitor | B | 539.32 | 514.12 | 519.57 | 0.9836 | 1/8 |
| Tall | A | 5,297.25 | 5,382.53 | 5,292.47 | 0.9946 | 3/8 |
| Tall | B | 5,476.48 | 5,368.05 | 5,200.54 | 1.0088 | 4/8 |
| Wide | A | 3,752.73 | 4,407.79 | 3,712.12 | 1.0693 | 6/8 |
| Wide | B | 3,720.68 | 3,985.83 | 4,196.25 | 0.9983 | 3/8 |

The primary five-way request has 82,944 rows, two candidates, one reported ID,
20 shuffles and 160 bytes of maxima. Median paired copy minus mapped was
−75.14 µs for A and −12.52 µs for B. B changed direction under reversed
initial target order (0.9941 versus 1.0015). We cannot justify a mapped
default. On the smaller unary fixture the broader device / copy comparison
was 1.0514 for A and 1.0579 for B, with copy faster in all eight workers for
each state. That includes avoided device launches. It does not measure the
cost of memory transport alone.

[All paired results](TIMINGS.md) retain extrema, both initial orders,
the nested shuffle and the per-sample remainder. Host remainder includes
host work. The wide case is noisy and its zero scores make a weak decision
test. The short and wide cases force 96 bins where normal planning would
choose 32. No adaptive re-screening or general metric support is implied.

## Why a hidden competitor matters

On the first null of target A an unreported competitor exactly ties the
selected observation. Including that candidate changes the plus-one result
from 1/21 to 2/21 and crosses 0.05. The balanced target B yields 21/21.
Interchanging thresholds breaks both hit vectors. Every arm must match the
complete family and use inclusive comparisons without a significance
tolerance. The no-competitor case is an untimed control.

[Supplementary checks](supplement.json) bind the earlier full-null and
interleaved-lane gates and the new delivery gate to their builds. The two
older manifests omit three delivery-only files. The supplement identifies
those differences. An instrumented disposable build differed in one header. Two switches
deliberately dropped or reused a result. With both switches off, its gate
output matched the unchanged delivery executable. Both stopped in the untimed gate. The production
sources and the timed binary were unchanged. The CUDA memcheck receipt
records zero reported errors and leaks in the tested scope.

## Evidence and replay

The [protocol](protocol.md) covers 32 admitted workers, 1,152 matched
request and shuffle observations, 64 hardware snapshots and 216 paired
summaries. Two additional blocks failed the host swap-out gate. The raw
streams remain excluded and are checked as opaque payloads. No elapsed
times were selected from those attempts. The 25% GPU entry limit was
checked once per block. Seventeen of 32 before-worker snapshots were above
25%. The GPU also drove the desktop. Sampling cannot exclude transient
competition. This is a shared-workstation comparison.

- Source `1a1fcf8a1579f45c7d3f6d2c8b95ebb5b13a667e`, tree
  `345eccafa3f3e9128181edcbdc6dac7d1cf17b6f`.
- CUDA 13.5, SM 89. The score library came from
  `4749185335e6c4c42d72e940a3028f11a61ddccd`. The native runtime,
  headers and top-level build input matched. See
  [provenance](provenance.json) for the exact commands, hashes,
  detector limitations and capture records.
- [Worker medians](absolute.csv), [paired ratios](ratios.csv),
  [hardware samples](exterior.csv) and [gate observations](check.jsonl).

From this directory on Linux with Python 3.11 or later, verify the sealed packet. The script validates the recorded data,
recomputes tables and checks them byte for byte. It does not run a GPU.

```sh
sha256sum --strict --check SHA256SUMS
python3 -IB replay.py
python3 -IB replay.py --json | sha256sum
```

Expected JSON SHA-256 is
`ff916b5bfec3c8262f32256be10b9896196f59e06ba6bf4e07249ca9899d5c3b`.
Use `--source /path/to/exact/source` with a checkout or Git archive of
the measured commit to check the source manifest as well.
