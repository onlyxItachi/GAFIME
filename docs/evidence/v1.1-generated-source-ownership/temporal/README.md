# Core time series · full-input host allocation requests

Borrowing the resident features removed **one matching request per target
change and one per permutation** in this installed-wheel comparison. Both
precisions gave the same counts. All captured outputs matched byte for
byte across revisions and with the observer off and on.

| Native operation | Screen on, A → B | Screen off, A → B |
| --- | --- | --- |
| Compile, including ingestion | 3 → 3 | 1 → 1 |
| Replace or restore the target | 3 → 2 | 1 → 0 |
| Analyze with P draws | 3P → 2P | P → 0 |
| Reseed or reset the seed | 2 → 2 | 0 → 0 |
| Reject a short target or close | 0 → 0 | 0 → 0 |

Each cell counts successful requests for the original feature matrix
size from the extension during **one call**. Across 210 observed calls
per arm the count fell from 390 to 202. The difference of 188 consists
of 28 target changes and 160 draws across eight analyses per handle.
The separate A calibration also counted 390. Totals depend on the call
mix. They do not measure latency, bytes copied, live memory or peak savings.

## Revisions and scope

| Role | Git commit |
| --- | --- |
| A, installed baseline | `65199b57ae86498cbfc1a5d81c7b4e60854bd107` |
| Parent of B | `27995a77f1110a93939f63aded616811fa90a7b5` |
| B, installed candidate | `204dd5c5eeaec4c5f68b6d70887c05d317d0bf34` |

Only five documentation files changed from A to the parent of B.
B changed `crates/gafime-py/src/common.rs` and `generated.rs`.
`NumericView` pairs the retained features with a staged target during
preparation and permutation replay. The rebuild commits the replacement
after native preparation succeeds. Screening still takes an owned copy
and Core still builds resident columns. The two remaining full-size
requests per screen are consistent with those steps. Attribution to Rust
operations comes from source inspection and control cases.

This study covers compiled time series through the native Python module
on Core. The high-level Python cache, decision paths, GPU execution,
later screening changes and release qualification are outside its scope.

## What the probe checks

Each of six fresh processes ran 14 handles with one Rayon worker on CPU 2
at nice 12. Calibration used A alone. The paired study ran A and B anew,
each plain then instrumented. The installed environment was Linux x86-64,
glibc 2.43 and CPython 3.15.3, with Rust 1.100.1 and Maturin 1.16.0.

The observer bins successful glibc malloc, calloc and realloc calls by
the immediate caller's executable mapping. In-place realloc counts.
Only requests of exactly 2,129,920 bytes (mixed) or 4,259,840 bytes
(FP64) match. No other mapping produced a matching request in a native
window. Controls before and after every counted handle exercise the
selected size and its two byte neighbors, expecting one outside hit
per function. Other sizes, hidden or aligned entry points, pools,
mappings and frees are unobserved. The worker peak below 400 MiB is
an admission check.

Each typed input has 8,192 rows and 65 columns. The first 17 columns
are eligible. With two sources and a generation cap of three, the winner
supplies lag, delta and velocity at lag one. Setting either limit to zero
disables screening and leaves the width at 17 instead of 20. P is 0, 1
or 3 with screening and 0 or 3 in each control. Both seeds (203 and 204)
retain columns 8 and 10 within the cap of nine unary Pearson candidates.
The original target is column 8 and the replacement is negative column 10.

Replay reconstructs candidate order, inputs, names, diagnostics, ranks,
score words and significance. Raw Pearson references are exact. Generated
scores allow 2e-12 absolute error. Integer moments bound shuffled scores
for all 17 sources below 0.10, while nonzero observed magnitudes exceed
0.20. With one repeat this yields inclusive p-values of 1 for zero scores
and 1/(P+1) otherwise when P is positive. P = 0 has no selected rows.

The worker overwrites caller buffers, repeats analysis, changes and
restores the target, reseeds and checks the held first report after close.
The rejected short update exercises early length validation. The subsequent
report still uses the accepted target. This cannot establish rollback
after an internal preparation failure.

## Offline verification

Use little-endian Linux with CPython 3.11+ and standard-library LZMA.
Check the independently supplied SHA-256 of `SHA256SUMS` first.

```sh
sha256sum --check --strict SHA256SUMS
python3 -IBS replay.py
```

The verifier checks the pinned study scripts before invoking their
validation routines, reconstructs both guarded PASS summaries and rejects
eight mutations covering counts, outside hits, calibration, significance,
scores, held reports and closed state. It runs no collector, engine,
compiler or Git command. The common output digest is
`472d8bcb27ddac56ed389ee92e8e7ef1372b7732a0530f2ebc05a3c68b4d0e87`.

`records.jsonl.xz` contains the A calibration then the A/B comparison,
one canonical JSON object per line. Each worker's process ID was checked
for positivity and uniqueness within its run, then replaced by a run-local
ordinal. The verifier uses these ordinals for the original distinctness
check. The historical peak field is retained for its guard. `guards.json`
pins the original source manifest, private log and compressed RAW digests,
public line digests without LF and summary digests with LF. The records
include the tree, Git archive, receipt, wheel and extension identities.
The source-to-binary link relies on the historical build receipts.

Holders of the original study directory (including the RAW files) and
guard logs can also check all original hashes and reproduce the redaction.
The public packet alone cannot establish physical execution or isolation.

```sh
python3 -IBS replay.py --audit "$ORIGINAL_STUDY" "$LOG_DIR"
```

The [acquisition note](study/README.md) describes a separate fresh run.
