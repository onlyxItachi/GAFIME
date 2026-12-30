# Appending fitted columns in Core

The [first resident projection](../v1.1-resident-discovery/README.md)
removed the row scatter, compaction and transpose on the Core discovery
route. A reusable typed temporary column remained between fitting a
nonlinear signal and appending the accepted data. This change makes the
destination of fitting explicit.

* Core appends transformed rows in declaration order into the admitted
  column-major allocation. On the first invalid row it truncates to the
  saved length and returns the original zero-based rejection row. Earlier
  columns and fitted means survive. An accepted identity still copies its
  borrowed input into the result.
* Explicit scoring and row-major export retain their scratch and borrowed
  identities. All consumers use the same checked transforms, centering
  order, optional shared term and precision lanes. The device projection
  layout and execution policy are unchanged.
* Admission still budgets every declared column, including later failures.
  Success may retain unused capacity until close. An optional shared
  transformed term has a separate bounded allocation. No promise of a
  zero-copy input path or smaller resident budget follows.

## Source accounting

For **n** rows, **b** bytes per stored scalar and **m** accepted computed
columns, the old route requested one extra n × b payload when a fitted
signal needed scratch space and copied m × n × b bytes from completed signals.
The new resident route omits both. These are allocation requests and
logical copies derived from the two loops. They exclude allocator
rounding and do not measure DRAM traffic. In particular, writes on an
invalid prefix still occur. Truncating the vector makes them inaccessible
and the next declaration starts at that same offset.

The 48-declaration panel at 131,079 rows accepts 47 computed columns
and rejects one root at row zero. Four-byte storage requests 524,316
fewer scratch bytes and avoids a 24,642,852-byte copy per full successful
compilation. Eight-byte storage doubles both numbers. A borrowed-only
family had no signal scratch to remove.


## Native allocation comparison

A [single-threaded Rust probe](p63alloc.rs) forwards allocation requests
to System and counts them only inside `project_resident_discovery`. Its
counters include metadata allocations. They exclude creation of the
fixture, assertions, output and destruction of the returned matrix. Size
classes distinguish one typed column and the full requested projection
for these shapes. A temporary free counts a column-sized deallocation
within the call. The probe also checks expected values bitwise, fitted
means, target address, declaration failures and cap enforcement. The
fingerprint is a same-toolchain diagnostic.

On Linux x86-64, Rust 1.100.1 (LLVM 23.1.5), three fresh executions per
revision gave identical TSVs within each revision. The [before](before.tsv)
and [after](after.tsv) files each contain one copy of those results. The
panels use 257 and 8,193 rows in fp32, mixed and fp64.

| Declarations | Pairs | Column requests before → after | Result |
| --- | ---: | --- | --- |
| Mixed identities, centering and late rejections | 6 | 1 → 0 | Same columns, fits and invalid rows |
| All rejected | 6 | 1 → 0 | No matrix returned |
| Shared log and derived expressions | 6 | 2 → 1 | Shared term retained |
| Reordered and repeated identities | 6 | 0 → 0 | Same copied identities |
| One byte below required budget | 6 | 0 → 0 | Rejected before allocation |

All 18 affected pairs eliminate one request, one in-call free and exactly
one column of requested bytes. For example, at 8,193 fp64 rows the mixed
family goes from 11 requests for 393,647 bytes to 10 for 328,103 bytes.
Neither revision reallocates. Each admitted case requests the same full
projection once.

To reproduce, use clean temporary source trees of the two exact commits
below. In each, copy the probe to `crates/gafime-cpu/examples/p63alloc.rs`
and run the following from the tree root with dependencies cached.

```sh
CARGO_INCREMENTAL=0 cargo +1.100.1 build --locked --offline --release -p gafime-cpu --example p63alloc
target/release/examples/p63alloc > observed.tsv
```

| Revision | Commit | SHA-256 of recorded TSV |
| --- | --- | --- |
| Before | `cc6254975617e4bad2361cb00a1e04d04a55625d` | `dcb7b030fd1639bfe8a5ee698e1e2b4b29c3f5e5e0783b314e19b04de3d55ffe` |
| After | `20a3b6d40897bdff8467e358fa7cfdb702035cb2` | `1b3a9dbbdb3bc6371c834f618d3ef170c12c2c52cbd08d542cdb84378c5341e8` |

## Installed controls and latency limit

The installed differential used default Linux x86-64 wheels built with
Maturin 1.16.0 for CPython 3.15.3. The before wheel precedes a test and
documentation update upstream. The after wheel precedes a test-only
change here. Each has identical production inputs to its corresponding
native comparison revision. Both use NumPy 2.5.5, Polars 2.2.0 and
PyArrow 26.0.1.

| Wheel | Source | SHA-256 |
| --- | --- | --- |
| Before | `f936cabc84fe15730384fe0413c1fb71396e18b5` | `913198fa4d264be3cce09750d790bc985aa2e00cf9c3ae35d8e7e062e99c36f3` |
| After | `b4041e660bc705d4affc58e27c8e9d6749b28a3b` | `60fb3c0dd5bc797c60815925eff7d4dbc97c609f2edefdf5ae23593ba7272d06` |

Run `python -IB installed.py` in each installed environment. Both emitted
the same [12 lines](installed.txt) for row input and paired Arrow with
three profiles and two domain cases. Controls include eager, compiled and
batched scores, target replacement, fitted JSON and replay, column bytes,
negative zero, late failure, budget boundaries, reports, rankings,
significance and stability. The installed after wheel also passed 245
feature recipe and discovery tests.

**No latency estimate.** A separate paired compile study on a Ryzen AI 9
HX 370 stopped after six attempts. Only one of 60 planned pairs passed
before the next stage exhausted four attempts. The controls rejected
sibling activity, major faults, preflight load and paging. The study
provides no basis for claiming a clock or peak RSS improvement.

[The stopped study](incomplete.json.xz) is an XZ-compressed UTF-8 JSON map
of filenames to original text, including design, scripts, build identities,
plan and all attempts. Its full-series audit requires completion and must
reject these records. From this directory, `python3 -IBS check.py` verifies
the allocation differences, installed output digest and stopped ledger
without running the archived code. This offline check cannot establish
fresh machine behavior.
