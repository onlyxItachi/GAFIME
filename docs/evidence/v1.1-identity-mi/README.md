# Reuse finite-pair facts in adaptive MI

A direct identity already borrows its source column. If that column and
the current target are both finite, every observation belongs to the
paired population. Borrow those slices for adaptive binning. A constant
range can return the estimator's existing positive zero early. Retain
the filtered-pair route where the joint population is unknown. Range
endpoints never substitute for adaptive bin edges. Transformed signals
have no such resident certificate.

The [installed benchmark](../../../tests/release_measure/time_adaptive_identity.py)
measures CompiledRecipes.analyze returning one 96-bin-maximum adaptive
MI score and its fitted state. Each call uses 131,079 rows. Timing excludes
input acquisition, compile, target replacement and result comparison.
The tied case has 17 source values, the continuous case 65,537, and the
transformation control squares the tied input. The target has 257 values.
Each process uses one untimed reference, then seven timed repetitions.
All returned values matched the reference in Python, and reference score
hex strings matched across all processes. See [raw records](samples.jsonl).

All 96 timed cases returned positive zero after correction. They measure
execution cost but cannot establish parity for positive scores. Run
[the untimed control](../../../tests/release_measure/check_identity_replacement.py)
on both installed wheels and compare stdout byte for byte. The
[matching outputs](replacement.jsonl) record profile, input cardinality,
and scores in hexadecimal for a matching target, a constant replacement
and the restored matching target. All six comparisons recovered the
original positive score across generations.

Process medians in microseconds, summarized by their median over four
pairs. Ratios divide the baseline by the changed implementation. The
range spans all four per-pair ratios.

| Precision | Column | Baseline | Reuse | Ratio | Range |
|---|---|---:|---:|---:|---:|
| fp32 | continuous | 18070.01 | 18177.04 | 0.99× | 0.97–1.03 |
| fp32 | ties | 7051.18 | 6509.12 | 1.08× | 1.05–1.12 |
| fp32 | constant | 269.13 | 3.57 | 75.49× | 73.66–84.23 |
| fp32 | transform | 7319.03 | 7218.23 | 1.01× | 0.98–1.04 |
| mixed | continuous | 18090.81 | 17683.00 | 1.02× | 1.01–1.08 |
| mixed | ties | 7127.44 | 6466.55 | 1.10× | 1.07–1.13 |
| mixed | constant | 264.74 | 2.85 | 92.73× | 87.86–97.28 |
| mixed | transform | 7273.24 | 7457.21 | 0.98× | 0.92–1.01 |
| fp64 | continuous | 20327.71 | 19194.94 | 1.06× | 1.01–1.10 |
| fp64 | ties | 7520.00 | 6343.70 | 1.19× | 1.16–1.19 |
| fp64 | constant | 276.12 | 2.94 | 93.92× | 91.78–95.16 |
| fp64 | transform | 7789.58 | 7803.40 | 1.00× | 0.94–1.05 |

The clearest effect is on the **constant** case, where a known answer
avoids the scan entirely. For nonconstant columns, eliminating a copy
does not eliminate sorting. The continuous FP32 and transformed controls
show why this evidence supports no blanket speed claim.

## Reproduce

Linux x86_64, Ryzen AI 9 HX 370, CPython 3.14.3, Rust 1.100.1 and
Polars 2.2.0. Build and install isolated default wheels using
`maturin build --release --locked --strip` and separate Cargo targets.

* The baseline native code is `9123df92ffeb3523362e8894d861ab50f3debd84`
  from #235, wheel SHA-256 `cd41c1b8766cdb7b1c036859bd52a20e3eb645f1f6ae37a6e879919822a4f2ff`.
* The changed build is `dc4ac205ed10eb9979678d42896fac439718f66d`,
  wheel SHA-256 `580df4d6a35a20343f916dc8ad27aea2327cb4f83255e8e9dfd8dc1f8ac438cd`.
  This includes the underlying range tracking from #220. The comparison
  covers their combined effect. It does not isolate the cost of tracking
  ranges during acquisition.

Use the harness from this revision for both builds, alternating process
order AB, BA, AB, BA. Label each JSON line with the zero-based run and arm.

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
  nice -n 10 taskset -c 4 python tests/release_measure/time_adaptive_identity.py
```
