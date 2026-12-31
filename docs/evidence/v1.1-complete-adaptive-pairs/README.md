# Borrowing complete pairs in Core adaptive MI

Every accepted fitted signal has already passed the numerical contract at
each row. Many centered interactions also have a proof of finiteness in
their resident metadata. If the current target is complete, filtering
those pairs in forward order would simply copy both columns. A call to
the adaptive estimator can borrow them instead.

In this 128-row panel the instrumented estimator visited **112,128 → 30,720**
rows in its paired filter. All typed outputs matched. This is a measurement
of work removed at one boundary. Timings, allocator traffic, peak memory
and end-to-end performance remain unmeasured.

## Proof and limits

1. Only the native fitter constructs a certified `ScoringSignal` on a
   successful score handoff. Every row passed the output transform,
   including shared terms and specialized unaries. A rejected signal
   retains the first failing row. The evidence follows the borrow and
   expires with it. A bare slice, reused scratch and a projection supplied
   by a device carry no such certification.
2. For ordinary interactions, each stored centered magnitude bounds
   the absolute rounded subtraction on that column by monotonicity.
   Missing values, a bad mean or subtraction overflow prevent a finite
   bound. Starting at one, multiply these *nonnegative* bounds in
   descriptor order at pointwise width. FP32 and mixed use binary32,
   including the stored mean. FP64 uses binary64. Monotonicity of
   rounded multiplication bounds every absolute prefix. Stop on the
   first nonfinite prefix, even if a later factor is tiny. Diagnostics
   use the same computation and still test its finiteness.
3. A normal final bound certifies a finite signal and excludes the
   empty and zero-factor shortcuts. This pass replaces their usual
   metadata check on success. A zero result can reflect underflow.
   A nonfinite result may combine maxima from different rows. Zero,
   subnormal, unknown and nonfinite bounds go through the prior logic.
   The proof is sufficient, never required. Construct the actual
   signal as before unless an existing shortcut applies.
4. Require equal lengths matching the resident height and a complete
   target for **this** call. Projected constants can have nonconstant
   sources. No fitted range or bin edge is inferred from the proof.
   Keep the original constancy checks, target order lifecycle, midranks,
   bin selection, correction and reductions. Mixed still reduces in
   binary64. Valid replacements use the new target. A failed replacement
   leaves the original owner and facts intact.

This covers adaptive MI alone or with other metrics, including shared
Spearman ordering, and matrix scoring within temporal maxima. The
[directed draw proof](../v1.1-pair-membership/README.md) is separate.
Standalone Spearman and its fallback after constant-axis MI, direct
identity ranges, fixed MI, bootstrap, delivery, device scoring and
diagnostic counts retain their prior behavior. No public API, persistent
allocation, cache limit or admitted descriptor range changes.

## Paired filter evidence

| Captured at the adaptive gather | A | B |
| --- | ---: | ---: |
| Calls into adaptive scoring | 1,008 | 1,008 |
| Gather calls including empty inputs | 972 | 336 |
| Paired rows visited | 112,128 | 30,720 |
| Pairs appended | 111,888 | 30,480 |
| Logical bytes appended | 1,193,472 | 325,120 |
| Adaptive axis sorts | 1,080 | 1,080 |
| Other paired filter visits | 73,728 | 73,728 |
| Other pairs appended | 73,368 | 73,368 |

One retained pair contributes 8 bytes in the narrow profiles and 16
in FP64. A complete borrow avoids two row-sized vector reserves and
writes at this site. Values, ordering and histogram scratch elsewhere
are outside the count. Full X/Y rank calls stayed at 720/210, filtered
calls at 192/72. Each product request can pay a metric check and a typed
multiply and finite test per factor. Inconclusive products may require
another pass over the descriptor. This can matter on short columns and
unfavorable distributions.

The [native trace](native.json.xz) contains 342 calls per build. For each
profile and pool size, six product cases × four schedules × two selection
modes plus three recipe states × three schedules give 57 calls. Per call
with adaptive MI, the paired filter alone did the following work.

| Case | Visits A → B | Retained A → B |
| --- | ---: | ---: |
| Six complete products, also with a constant target | 768 → 0 | 768 → 0 |
| One missing target row | 768 → 768 | 762 → 762 |
| Bad source mean invalidates four products | 256 → 0 | 256 → 0 |
| Two overflowing prefixes on two rows each | 768 → 256 | 764 → 252 |
| Disjoint extrema, same inconclusive bounds | 768 → 256 | 768 → 256 |
| Three fits, one direct identity, two rejections | 384 → 0 | 384 → 0 |

[rank.py](rank.py) derives per-call expectations, injects counters in
temporary trees and runs [pairs.rs](pairs.rs) with the pinned
[rank fixture](../v1.1-observed-target-ranks/). Empty shortcuts still
pass empty slices. Complete paired signals here can use four adaptive
bins and masked signals two. The checks compare typed words, IDs, order,
rejections and fitted state. They include scalar rank and adaptive MI
checks and fixed MI and rank-only controls. No counter is compiled into
the distributed implementation.

## Sources and replay

| Build | Commit | Tree |
| --- | --- | --- |
| A | `7de1fb7998be47b293eb717a0f56fc46b7976037` | `8fd509e1800fc89a93a3d9ca1e92b72838d04656` |
| B | `a2a39144d0b7de1aa372eeb6bf30a247e585058f` | `1ba24d59a98030afa00a1b621979c13ab888ceac` |

Between A and B's immediate parent only the
[unary evidence](../v1.1-observed-unary-facts/README.md), precision text
and attributes changed. B is the code commit before this evidence.
On Linux x86-64 use Rust 1.100.1 and the locked dependencies. Run from
this directory with Python 3.11 or newer and both commits locally
available. The first command checks the retained data offline. The
other two rebuild and check a fresh native trace.

```sh
python3 -IBS verify.py
python3 -IBS rank.py --build "$repo" "$new_external_directory"
python3 -IBS rank.py --check "$new_external_directory/native.json.xz"
```

Build A and B separately with Maturin 1.16.0, release mode,
`--locked --offline` and CPython 3.15.3. Install each wheel in an isolated
environment with NumPy 2.5.5 and Polars 2.2.0. The
[installed comparison](installed.json.xz) stores four receipts and one
deduplicated stdout panel. Its SHA-256 with compact sorted keys and a
final newline was
`9bf3fd1c664cb866b1e7bdc84a4cbf3a8dfbb9d88ba89f5c21990343d927c2c2`
in every run. Each profile includes 22 ordinary target reports with
160 candidate populations, two sets of nine temporal shuffles, and
four fitted schedules. The supplied revision names and recorded wheel
hashes identify the local builds. Fresh builds may have different hashes.

## Installed Core differential

Run [probe.py](probe.py) outside the checkout with each wheel installed in
its own environment. Keep the two pinned [target-rank helpers](../v1.1-observed-target-ranks/)
in the sibling directory or pass their directory with `--helper`. Repeat
the command for each build and each worker request (1 and 2).

```sh
"$env/bin/python" -IB "$kit/probe.py" --source "$revision" --wheel "$absolute_wheel" \
  --sha256 "$wheel_sha256" --workers "$workers" >"$stem.json" 2>"$stem.receipt"
```

Require four successful exits and compare stdout byte for byte. The JSON
retains input and result digests, paired and overflow counts, and temporal
draw identities. Report digests include native metric bytes and public
results. Stderr records the supplied commit label, verified wheel hash,
loaded extension hash, driver, helpers, versions and requested worker count.
Use build records to bind the label to the artifact. The probe checks
installed Python and native bytes against the wheel. It does not count
active workers or measure time, allocation or device execution.

- Explicit eager and compiled recipes cover transforms, shared terms,
  constant outputs, direct identities and first-invalid rows. The checks
  include fitted replay, owned inputs, rejected and successful replacements,
  stale iterators and bounded pulls. Squaring 2⁸⁰ rejects row 23 in both
  narrow profiles. A finite 2¹⁴⁰ input instead fails narrow acquisition.
- Ordinary Core checks all unaries, pairs and triples from three columns.
  Centered products follow the seeded descriptor order at storage width.
  The same co-located extremes overflow on two rows before a tiny third
  factor, or remain finite with the tiny factor second. Separate maxima
  give an inconclusive bound and no overflow. Tests include distinct source
  and target masks, warm reports, failed target changes and restoration.
- Independent midranks and contingency tables use only paired finite rows.
  At 128 rows adaptive MI can use four bins. One deletion reduces it to
  two. Fixed MI keeps four bins and normalizes by occupied cardinality.
  Up to 16 rounded contributions allow absolute error 2e-6 for FP32 and
  4e-15 for mixed and FP64 against the scalar MI calculation. The direct
  Core MI check and cross-wheel comparisons remain exact.
- For two temporal targets per profile, nine deterministic shuffles each
  regenerate the winning lag and full family through public analyses.
  Recompute both inclusive maxima and plus-one probabilities for three
  reported rows. This replay shares Core scoring with the tested route.
  The separate numerical checks also cover each regenerated family.
