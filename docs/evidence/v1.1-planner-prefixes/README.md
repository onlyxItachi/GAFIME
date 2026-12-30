# Continuous planning with capped lexicographic families

A 65,536-column planner fixture kept **575 feature IDs** for a shared order,
down from 65,536. For distinct reversed and ascending orders it kept **1,087**
instead of 131,072. These are measured retained `u32` words from
`CompiledPlan::retained_descriptor_metadata_words()`. They exclude the input
orders, validation scratch, allocator overhead, descriptors and result tables.
The study measures neither peak RAM nor latency.

## What changed

| Stage | Source | Purpose |
| --- | --- | --- |
| A | `9f2c4b37f589809b3c6b4583d2a67cfae78e2a29` | Previous planner |
| B | `5ea40aae4a07bfb992525a311d7a7d77548d5f77` | Capped counts, feasible arities and direct unary and singleton delivery |
| C | `d991a61bc962007780048a1d6ff792f67e2a6cb0` | Validate the original orders, borrow for eager delivery, retain generated prefixes |

The [planner](../../../crates/gafime-orchestrator/src/plan/combos.rs)
enumerates positions in each supplied order. In a family of width *n* and
arity *k*, the first *n − k + 1* tuples hold the first *k − 1* positions fixed.
Each row touches one more position until all *n* are used. For *c* positive
rows the required prefix has exactly *min(n, k − 1 + c)* entries. Higher
arities share the longest such prefix. Unary IDs can share that storage when
the shorter prefix agrees in order, retaining a separate length for each
family. Draw generation and ranking still see the original family definitions.

In the 64-arity fixture, the per-arity cap is 512, rank capacity 8 and batch
limit 257 descriptor words. This gives 32,768 rows and 1,064,960 logical
words. The unary prefix needs 512 IDs. The longest higher-order prefix needs
63 + 512 = 575. Swapping positions 511 and 512 in the higher order creates
a mismatch at the last consumed unary ID and prevents sharing.
The runs of width 574, 575 and 576 retain 574, 575 and 575 IDs respectively.
A smaller 63-arity request fits eager storage at 1,032,192 words.

The work does not remove the cost of building or checking a full input
order. Invalid and duplicate IDs in unused suffixes still fail. Dense
unordered input can reserve more scratch than a tree that fails on its
first duplicate. The bitmap fits within the supplied order's byte size,
and sparse orders and failed reservations use the previous tree check.

## Recorded correctness

The standalone Rust harness uses the actual types and orchestrator sources,
one Core mixed Pearson request shape with 64 samples, and **no scoring**.
It checks raw descriptors and batches against Python combinations over full
orders. The count probe calls the public helper. For the capped count it
uses A's prior offset and minimum rule or B and C's pinned private source
slice. The separate Rust tests exercise the helper inside its crate.

| Stage | Count inputs | Public u128 disagreements | Capped u64 disagreements / checks | Plan requests | Expected rejections | Batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 11,364 | 987 | 0 / 102,276 | 94 | 42 | 1,140,363 |
| B | 11,366 | 0 | 0 / 102,294 | 107 | 49 | 1,140,394 |
| C | 11,366 | 0 | 0 / 102,294 | 107 | 49 | 1,140,394 |

A could saturate an intermediate product before dividing. This even affects
representable results such as C(126,63). B and C saturate the result at
the requested width. Two additional central counts on B and C use the bound
C(n,r) ≥ 2ʳ for n ≥ 2r to establish saturation. For 13 additional large-arity
requests, B and C must match equivalent plans with bounded maximum arity.
A received only the bounded controls to avoid disproportionate loops. Fourteen plans per
arm use generated storage. Checks include a one-row batch in the middle of
a larger family, detached delivery, eager boundaries, integer overflow and
host admission. No enlarged allocation or device budget was needed.

## Reproduce

The [compressed witness](records.json.xz) contains per-case digests, input
definitions, outcomes, observed retention, source and compiler identities,
build commands, and both original tools. It stores hashes of descriptor
streams instead of persisting each full stream. Inspect the archive and
export the tools to a new private directory. Inspect their contents before
running them. The inspector runs no embedded code.

```bash
packet="$PWD/docs/evidence/v1.1-planner-prefixes"
work=$(mktemp -d)
python3 -IB "$packet/inspect_record.py" --export "$work/proof"
digest=6148f7769d64d9d0b75f2629279a80214b27632e03098045d6d7fa4d7e24ec9b
arm=(
  --future d991a61bc962007780048a1d6ff792f67e2a6cb0
  ea5c9a5439c9708ad88e7298e50b41e861690777
  76b52c713262003b7c0f113dc6571f121478b4d2307d899cb687da406a04e4f7
  --policy prefix
)
python3 -IB "$work/proof/study.py" replay --file "$packet/records.json.xz" \
  --sha256 "$digest" "${arm[@]}"
```

Offline replay reconstructs the expected streams and checks recorded hashes
without invoking Rust. For a new Linux x86-64 run use a local checkout with
all three stages and the [historical fixture ancestry](https://github.com/onlyxItachi/GAFIME/tree/0b3f0b85231f616ab7c83d2a22b192905d112eee/docs/evidence)
(`8ea2d140` and `5aea5a2d`). Use CPython 3.11 or newer, Rust 1.100.1
at the original rustup location, CPU 2 available, and over 4.8 GB free
in the working volume. The harness verifies source listings and historical
inputs, builds into temporary directories and refuses to overwrite a label.

```bash
nice -n 12 taskset -c 2 python3 -IB "$work/proof/study.py" run \
  --repo "$PWD" --label local "${arm[@]}"
```

Compare the reported counts and outcomes. Build fingerprints can vary
with paths and environments. Installed wheels, statistical decisions and
hardware execution require separate checks.
