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

## Refusing an oversized family before allocating chunks

The final preflight at [a0e15a81](https://github.com/onlyxItachi/GAFIME/commit/a0e15a8155d0128827a2fe36db2d8bbf1477d262) keeps the same admission policy.
After validating both full orders, it first tests an upper bound using the
per-arity cap. If that bound is too high, it computes the exact capped totals.
For width *n*, once the coefficient at *k* reaches the cap, symmetry and
unimodality put every coefficient from *k* through *n − k* at or above it.
The planner sums that interval at once. It counts the two tails separately.
Even the largest u64 cap is smaller than C(68,34). Width and arity fit u32,
so triangular word sums times a u64 cap fit u128. Descriptor overflow
still takes precedence over an unranked host-budget rejection.

A [second run](preflight.json.xz) replaced C with this source and kept
A and B. The new C matched the counts, rejections and batches above,
including the 13 cases outside A's measurement scope.

A separate [allocation probe](trace.rs) compares the prefix planner with
and without this check. It supplies one ascending order for both pools,
includes unary candidates and sets width, maximum arity and per-arity cap
to **65,536** each. Core mixed Pearson, 64 samples and a 96-bin setting
are fixed. Each cell uses a fresh Linux x86-64 process. The unranked
request fails the same 512 MiB limit on both versions.

| Explicit-order construction | Allocator events | Bytes requested | Peak live requested bytes |
| --- | ---: | ---: | ---: |
| [7da8a646](https://github.com/onlyxItachi/GAFIME/commit/7da8a646ede6f37ca8b084670feca10f1a37ba39), unranked | 34 | 15,728,164 | 7,864,324 |
| `a0e15a81`, unranked | 2 | 4 | 4 |
| Both versions, top 1 | 38 | 16,514,668 | 8,650,772 |

The [raw traces](receipt.json) count successful allocation, zeroed allocation,
resize and free calls. A resize contributes the full new request and replaces
the old size in the live sum. The interval begins with the four-byte metric
vector clone and ends at return from construction. It excludes caller input,
allocator bookkeeping, later validation and drop. It measures neither process
RSS nor latency. The implicit-order entry point still constructs its input.

Both ranked traces are identical. Both validated plans have 65,536 chunks,
4,294,901,761 logical rows and 140,735,340,937,216 logical descriptor words,
with 65,536 order entries retained and zero materialized words. The probe
checks every chunk offset. It does **not** enumerate or score those rows.

### Replay the two checks

Run from the repository root. Inspect the exported tools before running
them. The offline trace check reconstructs allocation totals from the
recorded event stream. The second command group replays the descriptor
study using the same two tools as the original.

```bash
packet="$PWD/docs/evidence/v1.1-planner-prefixes"
python3 -IB "$packet/trace.py" "$packet/receipt.json" \
  --expect 5e4560fe6d9075a038ae1d70fc2262b6761f1a4cbbddee06ba62914ba1f16620
work=$(mktemp -d)
python3 -IB "$packet/inspect_record.py" --preflight --export "$work/proof"
arm=(
  --future a0e15a8155d0128827a2fe36db2d8bbf1477d262
  fdc6fc29caa427ea0fda53ce2b89f7d91e558040
  1507818f329cab185091957113e741ef588660c747351fab0030737ffb0bf012
  --policy prefix
)
python3 -IB "$work/proof/study.py" replay --file "$packet/preflight.json.xz" \
  --sha256 5f6c01e1200408c68a25f637665009ec064aecb8c798f8a59c40229fc4692182 "${arm[@]}"
```

To recapture the allocations, keep the exported directory, use the Rust
environment above and include both source commits in the checkout. Each
probe process has a 256 MiB address-space limit. Inspect the new digest
and totals independently of the original receipt.

```bash
nice -n 12 taskset -c 2 python3 -IB "$packet/trace.py" "$work/fresh.json" \
  --capture "$PWD" "$work/proof/study.py"
```
