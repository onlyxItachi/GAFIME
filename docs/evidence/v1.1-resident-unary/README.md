# Core unary signal generation in two public workflows

The CPU row probe suggested moving the operator decision outside the row
loop. This follow-up compares installed builds of the actual engine. The
change keeps identity column reuse and shared transformed terms. It removes
the fold loop for uncentered single terms with identity output. Square and
Softplus use a constant descriptor for the existing checked transform.
Negate takes the generic unary branch and helps distinguish shape from
operator specialization.

## Measurements

Each cell reports the median of four process medians in microseconds.
Ratios divide the unrounded base by the changed time. Each process does
two untimed calls and nine measured calls per route, on 131,072 rows.
Each process compared each timed return to its untimed reference using
Python equality. Across builds and processes, the reference replay bytes
and the reference scoring tuple's Python representation (including fitted
metadata) had matching SHA-256 digests. See [all samples](samples.jsonl).

| Precision | Transform | Replay base | Replay changed | Ratio | Score base | Score changed | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | square | 664.4 | 142.6 | 4.66× | 771.1 | 150.9 | 5.11× |
| fp32 | softplus | 1424.4 | 1094.7 | 1.30× | 1384.6 | 999.0 | 1.39× |
| fp32 | negate | 677.0 | 322.9 | 2.10× | 776.4 | 311.8 | 2.49× |
| mixed | square | 657.3 | 140.8 | 4.67× | 760.7 | 199.6 | 3.81× |
| mixed | softplus | 1422.2 | 1086.1 | 1.31× | 1443.9 | 1042.7 | 1.38× |
| mixed | negate | 699.2 | 322.8 | 2.17× | 764.5 | 359.8 | 2.12× |
| fp64 | square | 715.0 | 172.1 | 4.15× | 696.4 | 217.7 | 3.20× |
| fp64 | softplus | 1865.4 | 1499.2 | 1.24× | 1899.0 | 1307.4 | 1.45× |
| fp64 | negate | 687.0 | 304.4 | 2.26× | 696.2 | 302.4 | 2.30× |

**Replay** times an already fitted feature's apply_to_compiled call on
an ordinary Core artifact through the return of owned bytes. **Score**
times CompiledRecipes.analyze through the return of one Pearson score and
fitted recipe. Input acquisition, compilation, result hashing and comparison
are outside the timers. These are repeated resident calls. This single
host and shape cannot establish cold workflow speed, other metrics,
other shapes, SIMD throughput or GPU improvements.

## Reproduction

Use separate source checkouts and isolated environments with CPython 3.14.3,
Rust 1.100.1 and Polars 2.2.0. Build each with maturin build --locked
--release --strip and install the corresponding default wheel. The changed
wheel was built from the working tree before its code commit. The native
source is recorded by its crates tree below. Later evidence-only files
do not participate in execution.

| Build | Source | crates tree | Local wheel SHA-256 |
|---|---|---|---|
| base | `abe774fe0c3e7e6806984e1fd1193b58de1d3e62` | `e7ccdd5c9a825b5b0eb12b45100b9cd46c8683f9` | `cb6be53006358ed8e018da4c44f12930c331993d154c3328bcfaee46d87b792a` |
| next | `9123df92ffeb3523362e8894d861ab50f3debd84` | `6d3763604cb17fc666a3b578f3d09f5c3984f1a6` | `cd41c1b8766cdb7b1c036859bd52a20e3eb645f1f6ae37a6e879919822a4f2ff` |

Linux x86_64, Ryzen AI 9 HX 370, logical CPU 4, niceness 10. Run the
[same script](../../../tests/release_measure/recipe_resident_dispatch.py)
from this revision against both environments. Alternate the process order
base/next, next/base, base/next, next/base. Record each JSON line with its
zero-based run number and arm. No outlier filtering.

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
  nice -n 10 taskset -c 4 python tests/release_measure/recipe_resident_dispatch.py
```
