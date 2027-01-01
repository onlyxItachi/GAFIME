# Directed pair orders for adaptive Core significance

In an adaptive permutation test the six unaries chosen for screening
may sit anywhere in a wide matrix. On each draw a different four can
win and produce six pairs. In this fixture 23 of 25 draws select at
least one feature outside the observed shortlist. Caching only the
observed pairs would miss this work. Restricting the **null family** to
them would change the test.

## Planner decision

Keep screening, descriptor order, original physical indices and all
maxT comparisons. Change only the assignment of the existing 16 MiB
order budget. With a useful sorted index of complete screening columns,
address a directed pair by the two positions of its operands. A physical
table still uses the original IDs. Missing operands, overflows and
nonfinite targets never acquire a complete order by projection. A
fixed family can contain additional pairs so its rules stay unchanged.

The [contract](../../precision-contract.md) ranks unary coverage, cold
target source, full-width coverage and simultaneous target capacity
before pair slots. A tie needs a strict improvement. Restricting the
physical lexicographic prefix to complete screening IDs leaves a prefix
of their directed pairs. Convert the **last** proposed pair back to
its physical key. Reaching or exceeding the old exclusive cutoff
proves additional coverage without counting all pairs. Tests enumerate
all restrictions through eight columns and exercise actual partial
slots, reverse keys and missing directions.

An index has a cost. At 2,048 columns, 4,096 rows, a two-draw window
and labels alone, indexing columns 0 through 2,046 loses a useful pair
on this layout. The 8,212-byte index costs more than the one unary
slot it saves. The planner keeps the physical table. Other costs include
two binary searches per indexed pair lookup, a bounded index sort, and
the possibility of retaining orders that no subsequent draw requests.

## Three revisions

| Arm | Source | Change |
| --- | --- | --- |
| A | `56998d4822563cb624663863cabf97be9c72c5b3` | Previous physical pair keys |
| B | `9ce38d1bc374e186951bc0bd5850177844e2d204` | First projected table |
| C | `c6aa78f7da6732211f6f24f05daf9e87f66be2aa` | Preserve the zero shortcut on projected pairs |

B and C include A. Between A and the integration parent
`432707c6a75cfca32dfa36997d4ed6bccfbdf930` only tests and documentation changed.
The [native probe](pool98.rs) ran on instrumented exports with one
Rayon worker, mixed precision, 128 physical columns and six competing
unaries. The controls place these at 0–5 or at 38, 42, 47, 68, 87 and
125. Visits, first publications, later uses and raw product constructions
count different events. A joint score includes Spearman, adaptive MI and
Pearson. Rows with a zero control keep two varying inputs and four
signed-zero inputs. The fixed control requests Spearman, Pearson, R² and
fixed-width MI.

| Workload | Pair visits | A published / reused | C published / reused | Raw products A → B → C |
| --- | ---: | ---: | ---: | ---: |
| 1,025 rows, prefix, joint | 150 | 30 / 120 | 30 / 120 | 150 → 150 → 150 |
| 1,025 rows, late, joint | 150 | 0 / 0 | 30 / 120 | 150 → 150 → 150 |
| 257 rows, late, Spearman | 198 | 0 / 0 | 30 / 168 | 198 → 30 → 30 |
| 257 rows, three masked, joint | 150 | 0 / 0 | 6 / 25 | 31 → 31 → 31 |
| Prefix zero, joint | 150 | 7 / 143 | 7 / 143 | 150 → 150 → 150 |
| Late zero, joint | 150 | 0 / 0 | 2 / 23 | 25 → 150 → 25 |
| Late zero, fixed | 150 | 0 / 0 | 2 / 23 | 25 → 150 → 25 |

Pearson still reads every raw product on the ordinary joint case.
A previously sorted product can serve the other two metrics. On the
late joint case A offers 1,650 physical pair slots with zero useful
hits. C reserves 30 pair slots plus its index. The first 30 orders
can retain 276,750 additional bytes of rank and label payload
(`30 × 1,025 × 9`), even though the header table shrinks. The budget
continues to charge each admitted slot at full size whether populated
or not. No peak-memory or latency measurement follows from these counts.

**Negative result.** B turns 125 zero shortcuts into raw products in
each late zero case, just to allow a tied rank order. C retains all
125 when the existing zero proof applies. The proof concerns scores
only. It establishes neither the count of surviving pairs nor an order
that another score could use. Physical Spearman slots stay unchanged.
All three revisions preserve the 119 empty-product shortcuts in the
masked case and match on each seed, descriptor, maximum word and
first-unary p-value for all seven native cases.

## Independent public comparison

For each revision and worker request the [installed driver](proof.py)
covers 25 cases across fp32, mixed and fp64. The two paired runs (A/B,
A/C) give 24 profile processes with 1 or 2 requested workers. All eight
outputs per profile match byte for byte. Per full panel, 421 fresh
shuffled-target replays with significance off reconstruct the family
maxima, and 648 typed adjusted p-values are checked against inclusive
comparisons and the add-one rule. The schedule and statistical check
use independent code with the same Core scoring backend.

The 16,387-row mixed case checks larger input. Other controls cover
ties, 33 draws, missing targets, masked inputs, product overflow and
a hidden winner. On the first hidden draw all six unary rank scores
vanish and a newly selected pair reaches +1. The original shortlist
contains neither operand. The late case checks replay, changed and
restored targets, eager agreement and retained results after close.
The driver records modeled coverage, separate from native publication
counts. The four matching native cases check actual pair sequences,
maximum bits and first-unary p-values against this mixed panel. The
three zero controls compare native traces across arms.

## Replay

On Python 3.11+ run `python3 -IBS verify.py` from this directory.
[records.json.xz](records.json.xz) retains each native test log, build
identities, driver receipts and output hashes, one copy of each
identical panel and reconstructed counters. The [checker](check.py)
follows cold-to-warm transitions and actual score and shortcut events.
It replays comparisons offline. Test harness elapsed times include
instrumentation and have no benchmark meaning.

For fresh runs use Linux x86-64 (Ryzen AI 9 HX 370 here), Rust 1.100.1,
Maturin 1.16.0, CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. Build
each default wheel with `maturin build --release --locked --offline`
using the matching interpreter. Use a separate clean installation per
wheel. Supply absolute paths to this directory (`KIT`), a checkout
with the three commits (`REPO`), and a fresh output directory outside
the source trees (`OUT`). Run from outside the checkout.

```sh
# Each arm, with its interpreter, wheel, wheel digest and source revision
for workers in 1 2; do
  for profile in fp32 mixed fp64; do
    large=
    if [ "$profile" = mixed ]; then large=--large; fi
    "$PY" -IB "$KIT/proof.py" --helpers "$REPO/tests/release_measure" \
      --wheel "$WHEEL" --sha256 "$DIGEST" --source "$REV" --workers "$workers" \
      --profile "$profile" $large > "$OUT/$ARM-$profile-$workers.json" \
      2> "$OUT/$ARM-$profile-$workers.log"
  done
done
# Compare JSON across arms and workers within each profile.
```

The [preparer](prepare.py) injects test hooks in new Cargo exports.
Each lookup records entry state, publication and consumption separately.
Instrumentation is absent from the three installed builds. Supply C's
full revision and tree in `REV` and `TREE` for the third export.

```sh
"$PY" -IB "$KIT/prepare.py" c96a "$OUT/A" --repo "$REPO"
"$PY" -IB "$KIT/prepare.py" p97a "$OUT/B" --repo "$REPO"
"$PY" -IB "$KIT/prepare.py" extra "$OUT/C" --repo "$REPO" --commit "$REV" --tree "$TREE"
for arm in A B C; do
  (cd "$OUT/$arm" && CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=1 \
    CARGO_TARGET_DIR="$OUT/$arm/target" cargo test -p gafime-cpu --lib -j1 \
    --offline --locked significance::pool98::census -- --exact --test-threads=1 --nocapture) \
    > "$OUT/$arm.log"
done
python3 -IBS "$KIT/check.py" --proof "$OUT/A-mixed-1.json" \
  "$OUT/A.log" "$OUT/B.log" "$OUT/C.log"
```
