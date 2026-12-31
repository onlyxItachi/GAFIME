# Observed Core Spearman with missing targets

Every candidate in one call sees the same ordered target. The paired
filter visits rows in input order. While gathering, it records whether
any **finite target** lost its partner. If none did, the compact target
is exactly the finite subsequence of the original typed target. The
first such candidate can supply its midranks to every other qualifying
candidate. There is no mask search or extra traversal. A nonfinite
interaction at an already absent target row is harmless to this proof.

Counts alone are unsafe. With target `[NaN, 1, 3, 2]`, signals
`[0, 1, 2, +Inf]` and `[0, +Inf, 1, 2]` retain two pairs each. Both
feature orders ascend. Their correct correlations are +1 and −1.
Neither may initialize or read the slot. The Rust tests include this
case, exhaustive small masks, target narrowing, a concurrent first use
and replacement. The shared filter also serves fixed MI. The change
leaves adaptive MI, arbitrary slices, draws and resamples on their
respective existing paths.

## Work counts

The [native records](native.json.xz) compare A
`c36bb4c0bc82f1d78d57f32ebfc96656407ba485` to B
`bf74e52c6c3e7a858a4e00a9b0668ddef036266a`. They contain one trace per
instrumented private build. Each has **174 invocations** across three
profiles, one and two workers, 13 continuous cases in ranked and
unranked mode and three explicit recipe controls. The harness checks
the rank calls, typed score words, selection, order, candidate IDs,
descriptor fields and recipe results. All deterministic outputs matched.

| 1,025 rows | Filtered X sorts each | Filtered Y sorts A | Filtered Y sorts B |
|---|---:|---:|---:|
| Y missing at row 47 | 23 | 23 | 1 |
| Y hides every missing signal row | 23 | 23 | 1 |
| Y hides only the first overflow row | 23 | 23 | 4 |
| Every signal rejects a finite target | 8 | 8 | 8 |

Each entry is per call, unchanged across profiles, worker counts and
ranking modes. The 23 descriptors are eight unaries and 15 pairs among
the first six columns. In the middle rows two unaries have missing input
and one product overflows. In the third row those three candidates still
sort their own compact targets. In the final control missing inputs
disable the pair scores before sorting, leaving only the eight unaries.

The filter still allocates both paired vectors and orders X. It can
test Y on a rejected X. Workers may wait for initialization. One compact
rank vector can now live until the invocation ends even if only one
candidate qualifies. The existing 16 MiB allowance applies to that
payload using the original row count. Scratch and concurrent calls are
additional. The counts establish eliminated sorts. They give no wall
time, RSS or universal speed prediction.

## Installed comparison

[Receipts and common output](installed.json.xz) cover four separate
Linux x86-64 processes on a Ryzen AI 9 HX 370. The two installed builds
are `c6aa78f7da6732211f6f24f05daf9e87f66be2aa` (A before its
documentation and evidence commit) and B above. Requested Rayon workers
were 1 and 2 per build. Each process produced the same 27-case JSON,
including 60 case-target reports and 474 candidate population sizes.
The archive stores the common JSON once and four stdout digests. The
worker request is configuration. Only the instrumented native trace
records actual worker participation.

The [installed probe](probe.py) checks eager, cached and compiled paths,
invalid replacement, replay, target reversal, return to the first
target, retained results and unchanged input bytes. It checks the small
cases against independent typed rank arithmetic and exact binary joint
counts where applicable. The wide case uses 144 independent invocations
on already paired columns of a 16,387 × 24 input across the three
profiles. These isolate mask handling while sharing the same scoring
implementation. Repeated metrics, significance, bootstrap, zero or one
usable row, signed zero, infinity and overflowing interactions are
included. This comparison is specific to Core.

## Reproduction

Use the complete Git history with both native pins and cached locked
Cargo dependencies. Use Rust 1.100.1, Maturin 1.16.0, CPython 3.15.3,
NumPy 2.5.5 and Polars 2.2.0 for the recorded environment. Set `KIT` to
this directory, `REPO` to a checkout, and `OUT` to fresh external scratch
with space for a serial dev build. The native harness imports the
[pinned earlier probe](../v1.1-observed-target-ranks/rank72.py). The
offline check validates archive bytes and retained comparisons. It does
not rebuild or execute the installed code.

```sh
python3 -IBS "$KIT/verify.py"
python3 -IBS "$KIT/rank.py" --build "$REPO" "$OUT/native"

# Once per installed build. Build in separate clean checkouts with
# maturin build --release --locked --offline --interpreter "$PY"
# Install each wheel in its own environment, then run outside the trees.
for workers in 1 2; do
  "$PY" -IB "$KIT/probe.py" --workers "$workers" --source "$REV" \
    --wheel "$WHEEL" --sha256 "$DIGEST" > "$OUT/$ARM-$workers.json" \
    2> "$OUT/$ARM-$workers.log"
done
# With ARM=A and ARM=B complete, compare all four outputs.
for name in A-2 B-1 B-2; do
  cmp "$OUT/A-1.json" "$OUT/$name.json" || exit 1
done
```

Use absolute paths, a matching wheel digest and the actual source
revision for each run. The probe checks installed package bytes against
the supplied wheel. The revision string is supplied by the builder.
