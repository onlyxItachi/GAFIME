# Single-worker bootstrap allocation census

Run each step separately from this directory. Set REPO to the absolute
Git root and SCRATCH to a fresh existing directory outside it. The driver
uses only the Python standard library, Git, tar, Rust and cached locked Cargo
dependencies. The pin table lives in `bytes82.py`. Each export checks both Git
objects before inserting hooks into that private copy.

```sh
python3 -IBS bytes82.py build A "$REPO" "$SCRATCH"/bytes82-A
python3 -IBS bytes82.py build C "$REPO" "$SCRATCH"/bytes82-C
python3 -IBS bytes82.py run "$SCRATCH"/bytes82-A
python3 -IBS bytes82.py run "$SCRATCH"/bytes82-C
python3 -IBS bytes82.py compare "$SCRATCH"/bytes82-A "$SCRATCH"/bytes82-C --output "$SCRATCH"/bytes82-summary.json
```

Both build phases use release mode with `-j1 --locked --offline`. Each run uses
one primed private Rayon worker. To shard a run, invoke it separately for each
of `--profile Fp32`, `--profile Mixed`, and `--profile Fp64`. The same flag
selects a subset for comparison. Existing traces and reports cannot be replaced.
Run the Python wrapper only. The Rust example streams temporary pointer values
through its private stdout pipe. The wrapper substitutes allocation ordinals
before saving traces. No addresses, absolute paths or timings enter the JSON.

## Scope and interpretation

The window starts immediately before the typed Core bootstrap call on supplied
signal slices. It includes actual Rust global allocator requests through return
and the final drop of the summaries. Fixture preparation, signal materialization,
pool startup, permutations, downstream work, trace formatting and file output
are outside the window. The forwarding allocator lives in the disposable
example only. The trace uses bounded static storage and const native TLS.
Foreign activity, overflow, unknown pointers, size mismatches, unexpected live
blocks at return or after drop, and invalid capacity bounds reject the run.

* `peak` is the maximum sum of concurrently live requested payload bytes.
  `returned` counts only result vectors still live when the call returns.
  `requests` and `requested` count fresh, zeroed and resize requests and their
  cumulative bytes. A successful resize replaces its old layout in one step and
  contributes the entire new request even if the allocator reused its address.
* `row_peak` and `row_requested` isolate tagged row vectors, including both
  target maps when their lifetimes overlap. `scratch_peak` omits the shared
  target map as well. Per-role totals, resize counts and the first peak snapshots
  are included. Untagged allocations remain under `other` in full-call totals.
* The census excludes allocator padding, internal transient copies, stack,
  direct system allocations, fragmentation and process RSS. Instrumentation
  can affect optimization. These observations apply to these instrumented
  single-worker binaries only. Rayon can initialize multiple scratch objects
  over one worker's lifetime. Never multiply these peaks by a worker count.

## Replay

`build82.json` records source and executable hashes, version strings, pins and
the command. Each `trace82-*.json` binds that manifest to 22 cases, ordered
mean and deviation bit patterns, derived statistics and the allocation history.
The compare command replays every trace and checks all 810 result words across
66 calls for the full panel. It prints tab-separated bytes and counts to stdout
and matched totals to stderr. The optional summary includes the per-profile
trace hashes and an address-independent digest of the result words.

Events are `[operation, allocation, size, extra]`. Operations 1–4 are allocate,
zeroed allocate, resize and free. Resize stores the old and new sizes. Operations
5–8 mark candidate index, return, paired rows and reserve hint, and draw survivor
count and capacity. Vector witnesses use the role table in `bytes82.py` with
capacity and length in bytes. Each allocation keeps one ordinal across resizes.
Replay applies its observed role to the entire lifetime. Hints and draws use
element counts and include candidate indices in the derived statistics.

The panel includes dense, tied, constant, empty, disjoint and sparse data,
alternating mask order, a seeded two-pair oversample requiring growth on both
axes, mixed metrics, and the row limits 63/64 and 524288/524289.
`cap-pair` exercises simultaneous shared and masked target maps. `cap-needle`
checks storage for two finite pairs at the upper limit. Compare role totals,
actual draw capacities and simultaneous peaks before drawing conclusions about
reuse. Output equality compares summary bits across revisions and does not
establish separate per-draw, end-to-end or performance qualification.
