# Reusing a complete Core identity projection

An ordered, uncentered identity of **every** finite source column already
has exactly the resident scoring layout. The [existing projection](../v1.1-resident-append/README.md)
copies those columns and recomputes the same summaries. Core can move the
matrix into the result and build only the ordered fitted means. The target
and all column allocations remain under Rust ownership.

## Conditions

* First validate the complete shape, declared projection budget, finite
  target and recipe declarations. Even an identity must fit the full cap.
* Require the same width and an untransformed finite identity at every
  source position. Use the existing direct-column check. A reorder, a
  repeat, a subset, centering, an output transform or a nonfinite feature
  still goes through the fitter. In particular, a nonfinite feature can
  reject a declaration without dropping other columns.
* Require exact feature capacity and cold target facts. A previous wide
  projection can retain the allocation of many rejected declarations.
  Adopting that capacity could keep it alive under a much smaller budget.
  Passing a warm target order through could change subsequent workspace
  planning. These cases keep the existing rebuild.
* The ordinary and wide transposers and the projected-column constructor
  accumulate each column in source row order, starting from zero in the
  declared reduction type. Mixed reduces the stored fp32 values in fp64
  and narrows the mean to fp32. An uncentered identity needs no fitted
  mean, even if a finite column's stored sum overflowed. The fit carries
  one absent mean. The regression tests compare the resulting values,
  ranges, means and centered maxima with the previous construction,
  including negative zero, cancellation and overflow.

This avoids copying the feature payload and walking it again for
summaries. The added eligibility test is proportional to the number of
declarations at worst. Caller storage is still acquired and validated.
There is no change to row-major export, device input or target replacement.

## Native measurements

The [probe](i66alloc.rs) counts successful Rust heap requests matching
the entire admitted payload size only inside `project_resident_discovery`.
It checks that no resize occurred, checks feature and target addresses,
and verifies every stored value by bits against the original generator.
It excludes input construction and inspection. Run it alone. Its allocator
is process-wide. Metadata, cache traffic, elapsed time and process RSS
are outside the claim.

On Linux x86-64 with Rust 1.100.1, each exact revision yielded identical
TSVs in three fresh processes. On all nine ordered cases the full payload
request fell from one to zero and the original feature address survived.
All six reversed controls retained one request and a distinct address.

| Rows × columns | Bytes avoided in fp32 or mixed | Bytes avoided in fp64 |
| --- | ---: | ---: |
| 2,049 × 1 | 8,196 | 16,392 |
| 4,097 × 11 | 180,268 | 360,536 |
| 16,385 × 257 | 16,843,780 | 33,687,560 |

The widest fp64 case exercises grouped transposition with a final
one-column group. For reproduction, in clean temporary trees copy the
probe to `crates/gafime-cpu/examples/i66alloc.rs`, then run the following
with cached dependencies. Each file below stores one copy of the observed
rows.

```sh
CARGO_INCREMENTAL=0 cargo +1.100.1 build --offline --release --locked -p gafime-cpu --example i66alloc
RAYON_NUM_THREADS=1 target/release/examples/i66alloc > observed.tsv
```

| Trace | Source | SHA-256 |
| --- | --- | --- |
| [Before](before.tsv) | `7ca468fd3d522ced65b399b262f5f0d0644901f2` | `d9e2e2b666b9000b882601625efc4328543bab752329b6ecb6f63d4865abd555` |
| [After](after.tsv) | `db825e235b9e7413daaf26e84be88ddeb605ff2c` | `eaffa1369981b69fe026ec82e798c7041d24eec88c77589d32bf12cd80363162` |

## Installed checks

Run `python -IB installed.py` in each installed environment. Both wheels
gave the [same 24 records](installed.txt) on CPython 3.15.3, NumPy 2.5.5,
Polars 2.2.0 and PyArrow 26.0.1. These are default Core builds on Linux
x86-64 with Maturin 1.16.0. The baseline wheel precedes only tests and
documentation relative to the native baseline.

| Wheel | Source | SHA-256 |
| --- | --- | --- |
| Before | `b4041e660bc705d4affc58e27c8e9d6749b28a3b` | `60fb3c0dd5bc797c60815925eff7d4dbc97c609f2edefdf5ae23593ba7272d06` |
| After | `db825e235b9e7413daaf26e84be88ddeb605ff2c` | `c3d33f0dbec6312e8545acae429f8b67d20dd5749259373adf080f2986bd0fc1` |

Each precision profile covers rows and paired Arrow, one column and
eleven, a swap of the last two columns and a rejected identity on the
last row. Controls include the exact budget and one byte short, mutation
of the original arrays after acquisition, fitted JSON round trips,
resident column bytes before and after target replacement, rankings,
permutation evidence and stability compared with ordinary analysis.
The [nonlinear comparison](../v1.1-resident-append/installed.py) still
matches its 12 recorded controls. The after wheel passed 245 installed
recipe and discovery tests.
