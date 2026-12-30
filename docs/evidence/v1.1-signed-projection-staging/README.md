# Signed maxT projection reuse on two installed GPU fixtures

Each fixture has six same-backend A/B pairs across CUDA and ROCm in FP32,
mixed and FP64. Each arm used fresh plain and traced installed processes.
The recorded public reports matched, including the tested IDs, scores,
p-values and decisions. The table gives counts **per traced process**, for
either fixture and each precision.

| Descriptor work in marked sections | A | B |
| --- | ---: | ---: |
| Copy calls | 314 | 234 |
| Requested bytes | 14,068 | 10,068 |
| CUDA descriptor synchronizations | 0 | 0 |
| Managed ROCm descriptor synchronizations | 157 | 117 |

Four multi-metric phases each run five draws and two signed searches.
B keeps each signed projection for the adjacent low search. Each of 40
reuses avoids a 96-byte combination upload and a 4-byte metric upload.
The Spearman-only phase reuses its projection on both arms. MI and R²
remain transient. Each trace has 162 peak checks, 162 executions, 32
target updates and 130 projected winners. The markers exclude compilation
and the separate exhaustive score tables.

## Two different checks

* **S43** has duplicate observed rows with tied negative Pearson scores.
  It checks winner words, tie order, short-target rejection, replay,
  replacement and restoration. A tie alone cannot establish sensitivity
  to the lower winner.
* **S46** has a binary target. Among all 41 unary, pair and triple products,
  only pair (1, 2) reaches unit magnitude on any of ten shuffled targets.
  On draw zero of the original target it equals the negative of that draw.
  The observed shortlist excludes this pair. The draw selects it at local
  ID 2. Its exact −1 supplies the sole inclusive hit for the first tested
  candidate on each signed axis. Omitting just that low projection changes
  2/6 to 1/6 and changes the decision from false to true at 0.2. The
  Spearman-only phase isolates the effect. After target replacement the
  pair wins the observation, with zero hits and a true decision.

The omission is an offline counterfactual. Replay independently enumerates
the binary products and checks signed scores by their dot products. It allows
absolute error of 2e−6 in FP32 or 2e−13 in wider lanes on nonperfect scores.
Perfect scores, projected winner words against exhaustive tables, IDs,
typed p-values and decisions require exact agreement. S43 scores and both
fixtures' MI and R² values come from the captured device tables.

## Replay and audit

Verify the external SHA-256 of `SHA256SUMS`. Run from this directory with
standard-library Python 3.10 or newer.

```sh
python3 -IB replay.py
python3 -IB replay.py --source S46 worker.py
```

The first command checks 24 records, 12 comparisons and 91 in-memory
mutations. It expects specific rejections independent of checksums. Seven
use S43 managed mixed B. Seven per S46 record include a substituted high
winner, stale descriptor, missing hit, bad staging, generation drift,
wrong Spearman-only winner and inverted single-metric decision. The six
original S46 mutation receipts separately report five rejections each.
The second command emits a stored source file as data. Neither command
loads the harness, native code or a debugger.

`records.jsonl.gz` has three concatenated gzip members. The first preserves
the original S43 archive byte for byte. Each of the first two contains 12
triples in `RECEIPTS.sha256` order. Remove the added LF from each line to
recover `record.json`, `plain.json` and `trace.json`. The identical
`traced.json` is represented by the plain bytes. Both report hashes, the
trace hash and private log hashes are in the record. The last member is a
single JSON source map with shared files stored once. To audit against
retained originals, use `python3 -IB replay.py --audit DIR43 DIR46 RUN`
with the two collection roots and the outer guard receipt directory.

## Provenance and limits

| Arm | Commit | Wheel SHA-256 |
| --- | --- | --- |
| A, both | 9bf815b16133adb4b815299153e1d728a61e349e | 16fc78f2bc81c4a6e7623c4b9552b8744cf2abd74967fe07b1f56197dfa6663c |
| B, S43 | 119d80bc75910cc20617133142885c892aadf4d9 | f9027710bb93fbbebc8db35dae3204c12d3e4e474d9e8575f066eea6c99880a8 |
| B, S46 | 119d80bc75910cc20617133142885c892aadf4d9 | 18ac70dbf67c317dfcad12cfaf67dba3708e74fa70989c11d88c6daf7975662e |

A is B's direct parent. B's rebuilt wheel has a distinct installation
receipt and the same installed extension digest. The common GPU source
is 31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb. CUDA sm_89 and HIP gfx1150
are build targets. Tree, harness, installation, extension, payload and
build-manifest hashes are pinned in the reader and records. Only the
extension hash is excluded from public equality. Normalized traces omit
generation, immutable bit, copies and descriptor syncs, all checked separately.

The Linux x86-64 collections used CPU 2, single-thread limits, CPython
3.15.3, NumPy 2.5.5 and GDB 17.1. `guards.json` retains outer receipt
hashes and sanitized start/finish fields. Both collections had concurrent
display activity. The compute list was populated at all 24 S46 boundaries
and empty at all 24 S43 boundaries. The samples cannot establish isolation.
Preflight deferrals produced no measurement. The refused S46 ROCm mixed B
attempt was followed by successful rm2 with collection label k1. A storage
guard stopped the first replacement build before the second completed.

These functional observations establish only the marked call sites on
these payloads. The package omits private logs, addresses and binaries.
Replay cannot independently establish physical device identity, inspect
live pointers, or establish latency, bus traffic, fault recovery, graph
coverage or release readiness.
