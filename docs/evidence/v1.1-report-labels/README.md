# Installed Core reports and feature labels

For the implementation that freezes both column references and generated
boundaries, see the [combined installed-wheel study](combined/README.md).
The earlier stages below isolate the cost of labels and batch iteration.

With 65,536 input columns capped to 32 effective columns, warm public
`analyze()` returned the same 60 interactions in **1.132 ms versus
3.130 ms** with five permutation draws and **1.070 ms versus 2.068 ms**
without them. D was faster than A in all eight blocks in both cases.
The 32-column controls were much closer, 58.72 versus 59.75 µs and
14.52 versus 15.31 µs respectively. One large effect was in **creating
a lazy ranked view** on wide input. The five-draw top four took 5.96 µs
versus 1.936 ms. Reading the entries is a separate operation.

D also recovered the small-batch regression seen in C. Fully consuming
60 rows by batch took 94.44 µs versus 96.74 µs for A. Reading 15,968
rows took 34.87 versus 36.53 ms by batch, and 39.52 versus 41.79 ms
by direct indexing. D beat A in six of eight large blocks for each
method. Block 2 (zero-based) was adverse. A large batch took 43.25 ms
in D versus 35.84 ms in A, also visible on the process clock.
D beat B in just two of eight large-batch blocks. All samples remain
in the comparison.

The evidence points to report construction as the dominant cost for
the wide cases. The isolated five-draw adapter fell from 3.006 to
1.011 ms. The native extension was byte-identical. Its own handle-call
medians still varied between arms. In the 32-column five-draw control,
D's native call and final release were each slower in six of eight
blocks, with the latter rising from 1.06 to 1.08 µs. Do not attribute
the variation to a new kernel or extrapolate these local timings to a
complete cold discovery workload.

[Verify the packet or repeat the experiment](REPRODUCE.md).

## Why the same numerical work cost more

The [baseline report view](https://github.com/onlyxItachi/GAFIME/blob/f50e5f745e5f81198edb868bb2167cfa60853f0b/python/gafime/reporting/report.py)
copied all feature labels and built a per-column family tuple at each
construction, including ranked views. Significance separately walked the
labels. With a 32-column candidate limit on 65,536 physical columns, only
32 unary candidates and 28 pairs reach scoring. Creating even a four-entry
view still traversed the full physical width.

B shared a tuple across lazy views and significance and replaced the
family tuple with a generated-column suffix boundary. B is a diagnostic
comparison. An object's `__str__` can return a subclass with mutable
behavior. A foreign provider can supply negative indices or a mutable
`__index__` whose second invocation addresses a different column. B also
left distinct scalar and batch conversion rules. Its faster times on
ordinary labels do not justify keeping those inconsistencies.

C materialized exact strings, resolved each external index once, and
canonicalized negative indices before generating metadata. D retained
these rules, fast-pathed exact strings and already-normalized IDs in
frozen tuples, and used tuple lookup through `map` for lazy rows.
A report keeps its own public mutable list. Previously returned views
retain their labels after edits, subsequent analysis or close. An edit to
the compiled handle's list affects the next report. There is no cache
keyed on mutable list identity. The current snapshot and public copy
still take work proportional to physical width at each new report.
D also builds a temporary list of normalized labels. Peak allocation
during that conversion was not isolated.

The integrated version adds two safeguards after these measurements.
It freezes the column references before formatting a name, so a custom
`__str__` cannot replace the next column while the report is being built.
It also resolves the generated suffix boundary and family to immutable
values shared by rows and significance. Taking a temporary tuple from a
list costs one additional reference per column during conversion.
The A–D timings below still describe the recorded builds.

## Source and installed artifacts

| Arm | Commit | Tree |
| --- | --- | --- |
| A | `f50e5f745e5f81198edb868bb2167cfa60853f0b` | `86882d3c03be508cd4b9e4ae961e215d2ca5ef88` |
| B | `4626f0c63a11465e11ad84da43247fa1cb16e93d` | `ee34f8a55761a8f5c7f511431e79f7c3a6dcefab` |
| C | `a69182d56da4a857e2785057e2936f7d4cd7eaa2` | `253a4613d3aba9b1b319bc3daf279b98470b78e1` |
| D | `1013951710319059cbe6674f0baa1923a06e569d` | `d5758227712201cba35c65814f4457e19e2fc433` |

| Arm | Local development wheel SHA-256 |
| --- | --- |
| A | `55b59689976077667629cdfc55f5cda230bf32ca65711effa8a2f010e9f405f5` |
| B | `06934261b99dbc03fcdac4dcfd18d8fab983f9be3b0850ec1eb0390689f329ad` |
| C | `166a8cb880427f04654e04670e53d6a1b3299844d59f7132599e6e03dae0968c` |
| D | `5a80d82172e11ecdd29b9dfe04ec015219cceb8451b22f2c729afef149a70260` |

All measured wheels had the same installed native extension SHA-256
`c353effc7a006448a8dffd4c2cefa54a769fe3f72f99c4bc7199572356fb0ab4`.
These were default-feature local development wheels. Their package
version field does not identify a published release. Before measurement
the launcher checked the commit, tree, Git archive hash, complete wheel,
smoke receipts and the two modified Python modules against Git. Each
worker checked every installed wheel Python member and extension bytes,
loaded module paths, and the extension's executable file mapping on Linux.

## What the clocks cover

The CPU was an AMD Ryzen AI 9 HX 370 under Linux 7.0.0-56-generic,
pinned to logical CPU 2. The Rayon, OpenMP, OpenBLAS and Polars thread
limits were each one. The build receipts identify Maturin 1.16.0,
Rust 1.100.1 with LLVM 23.1.5, CPython 3.15.3 built with Clang 23.1.3,
Polars 2.2.0 and NumPy 2.5.5. A workstation guard serialized heavy phases
on a shared machine. Background activity, cache state, allocator state
and frequency variation were not controlled away. Times use
`perf_counter_ns` and `process_time_ns` with no timer subtraction.

Each block used one fresh installed process per arm. Two-arm orders
were AB BA BA AB BA AB AB BA. Three arms used ABC BCA CAB CBA BAC ACB.
Four used ABDC BCAD CDBA DACB followed by DACB CDBA BCAD ABDC. Each arm
ran six timed calls per phase and case after warm-up. Case order varied
by block and phase order rotated within each case. The delivery probe
alternated direct and batch order with three of each order per block.

Report creation uses 32 observations, mixed precision, one Pearson
metric, random seed 41, no stability repeats and either zero or five
permutation draws. The synthetic FP32 columns come from NumPy seed 29,
signed integers from −128 through 128 divided by 64. The target is
`−2 x₀ + x₁ x₂`. Both widths use byte-identical first 32 columns and
target. `uncap` has 32 physical columns and no feature limit.
`limit` has 65,536 with the first 32 admitted. The suffix 0 or 5 is
the draw count. Eight screened columns produce all 28 pairs after
the 32 unaries.

| Phase | Timed work |
| --- | --- |
| native | Warm native-handle analysis reached through Python, including the binding |
| adapter | Build a fresh diagnostic report around an existing real native report |
| top4 | Rank the full compact view by absolute strength and return a lazy top four |
| subset4 | Rerank an existing eight-row view by ascending signed Pearson and return four lazy entries |
| public | Warm compiled `analyze()` including replacing its previous unheld report |
| held | Same call with an additional strong reference to the previous report |
| release | Delete that last strong reference after `held`, with weak-reference checks outside the timer |

These boundaries are separate observations and cannot be summed into a
workflow time. Compilation, cold acquisition and result verification
are outside every interval. The delivery probe separately times reading
a previously computed, unranked report into a list of complete row objects,
by repeated indexed lookup or via `list(view)`. Result checks and list
destruction are outside these intervals. Both delivery cases have 32
observations and no permutation draws. The small case matches the
32-column report above. The larger case has 512 columns, a screened
shortlist of 32, arities 1–5 and a 5,000-per-arity cap. Its
512 + 496 + 4,960 + 5,000 + 5,000 = 15,968 rows span 15 full
1,024-row batches and one 608-row tail.

## Correctness evidence and limits

The measured workers checked exact candidate identities and order using
CPython's seeded shuffle, the native unary strengths, numeric ID tie
breaking and independent combination enumeration. Both delivery paths
had to exactly match all reconstructed row objects, including diagnostics,
and the bytes of the reshaped native score snapshot. In report tests the
workers also compared rankings, expressions, metadata, current names,
warnings, backend, decisions, and complete interactions and permutations.
After timing they edited the public lists and closed the handle, checking
old and refreshed expressions independently. The measurement inputs
use ordinary labels. The targeted Python tests cover custom aliases and
malformed indices separately.

For the five-draw check, a separate no-permutation handle was fed five
independently shuffled targets. The changing shortlists produced five
distinct feature sets. A full sort and per-draw maxima with the
`>=` tie rule and add-one correction gave p-values 1/6, 1/6, 2/6
and 3/6 for interaction IDs 0, 51, 31 and 57. The signal at 0.2
matched. This checks reporting and adaptive significance against the
same native Pearson arithmetic. It supplies no independent proof of
that arithmetic or of alternate GPU reductions.

Offline replay checks the physical and effective input receipts,
reconstructs the complete delivery order from the recorded shortlists,
links the observed 60-row identity and score digest across the two
studies, and verifies the recorded maxT decision and report digests.
Individual observed scores and all draw tables were hashed during
measurement. Recomputing p-values from scalar scores requires a fresh
execution. These timings cover one CPython build, one host, ordinary
continuous Core mixed reports and these specific shapes. No GPU,
interpreter-wide, peak-memory or release qualification follows.

## Measurements

All times are microseconds per call. Each worker contributes its median
of six wall samples. Column times are medians across blocks.
The ratio is the median of the per-block ratios. The last column counts
strictly faster worker medians for the right arm. These two summaries
need not agree in a noisy case. Neither is a confidence interval.
Both the full raw observations and process-clock contrasts are
available in the replay.

### Warm reports and ranked views · labels45

| Case | Phase | A µs | B µs | C µs | D µs | Paired A/D | D faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uncap0 | public | 15.31 | 14.40 | 15.09 | 14.52 | 1.048× | 6/8 |
| uncap0 | native | 7.71 | 7.65 | 7.62 | 7.63 | 1.009× | 7/8 |
| uncap0 | adapter | 6.49 | 5.66 | 6.37 | 6.12 | 1.060× | 7/8 |
| uncap0 | held | 14.62 | 13.76 | 14.38 | 14.00 | 1.050× | 6/8 |
| uncap0 | release | 0.53 | 0.53 | 0.52 | 0.52 | 1.025× | 4/8 |
| uncap0 | top4 | 3.91 | 2.50 | 2.58 | 2.58 | 1.503× | 8/8 |
| uncap0 | subset4 | 4.00 | 2.71 | 2.83 | 2.73 | 1.472× | 8/8 |
| uncap5 | public | 59.75 | 58.50 | 59.32 | 58.72 | 1.018× | 7/8 |
| uncap5 | native | 38.56 | 38.16 | 38.42 | 38.59 | 0.994× | 2/8 |
| uncap5 | adapter | 19.82 | 18.36 | 18.70 | 18.49 | 1.077× | 8/8 |
| uncap5 | held | 59.11 | 57.42 | 58.24 | 57.95 | 1.017× | 8/8 |
| uncap5 | release | 1.06 | 1.05 | 1.10 | 1.08 | 0.975× | 2/8 |
| uncap5 | top4 | 4.27 | 2.84 | 2.81 | 2.97 | 1.455× | 8/8 |
| uncap5 | subset4 | 4.47 | 3.01 | 2.98 | 3.12 | 1.419× | 8/8 |
| limit0 | public | 2,068.25 | 679.61 | 1,403.28 | 1,070.23 | 1.924× | 8/8 |
| limit0 | native | 16.50 | 9.06 | 9.69 | 9.37 | 1.205× | 5/8 |
| limit0 | adapter | 1,961.89 | 609.22 | 1,350.50 | 989.11 | 1.978× | 8/8 |
| limit0 | held | 1,989.77 | 612.24 | 1,337.03 | 998.22 | 1.971× | 8/8 |
| limit0 | release | 89.85 | 62.34 | 63.75 | 70.23 | 1.270× | 8/8 |
| limit0 | top4 | 1,932.47 | 3.77 | 3.91 | 3.91 | 491.274× | 8/8 |
| limit0 | subset4 | 1,949.06 | 4.68 | 5.62 | 4.33 | 450.228× | 8/8 |
| limit5 | public | 3,130.27 | 757.99 | 1,500.12 | 1,132.38 | 2.803× | 8/8 |
| limit5 | native | 62.28 | 49.62 | 50.14 | 48.24 | 1.163× | 8/8 |
| limit5 | adapter | 3,005.60 | 642.96 | 1,358.21 | 1,011.19 | 2.961× | 8/8 |
| limit5 | held | 3,072.00 | 696.98 | 1,431.56 | 1,054.88 | 2.931× | 8/8 |
| limit5 | release | 87.62 | 70.84 | 72.11 | 70.93 | 1.249× | 8/8 |
| limit5 | top4 | 1,936.26 | 4.91 | 6.86 | 5.96 | 322.081× | 8/8 |
| limit5 | subset4 | 1,921.00 | 7.29 | 7.25 | 7.85 | 244.073× | 8/8 |

### Consuming all rows · iteration46

| Case | Phase | A µs | B µs | C µs | D µs | Paired A/D | D faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | direct | 123.22 | 121.94 | 121.44 | 117.80 | 1.057× | 8/8 |
| tiny | batch | 96.74 | 95.93 | 101.95 | 94.44 | 1.024× | 8/8 |
| large | direct | 41,792.83 | 40,783.28 | 41,572.36 | 39,520.53 | 1.067× | 6/8 |
| large | batch | 36,526.82 | 34,478.66 | 37,173.83 | 34,868.67 | 1.052× | 6/8 |

### Earlier runs and the batch regression

The summary below preserves the original contrasts independently.
B reduced the physical-width cost. C tightened normalization and
index handling, losing part of B's wide gain. In iteration44 the
canonicalization cost was especially visible when consuming *batches*.
C beat A on only one of six blocks at each size and never beat B
on this boundary. That adverse result motivated the D comparison.
No samples were pooled across studies.

| Run | Case | Phase | A µs | B µs | C µs | Paired A/last | Last faster |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| labels42 | limit0 | public | 2,066.44 | 697.99 | — | 2.979× | 8/8 |
| labels42 | limit5 | public | 3,166.54 | 742.24 | — | 4.324× | 8/8 |
| labels42 | uncap5 | public | 59.52 | 58.49 | — | 1.021× | 8/8 |
| labels42 | uncap5 | release | 1.04 | 1.06 | — | 0.988× | 2/8 |
| labels43 | limit0 | public | 2,054.41 | 698.16 | 1,417.79 | 1.452× | 6/6 |
| labels43 | limit5 | public | 3,136.40 | 757.44 | 1,451.99 | 2.165× | 6/6 |
| labels43 | uncap5 | public | 59.32 | 58.19 | 59.51 | 0.997× | 3/6 |
| labels43 | uncap5 | release | 1.09 | 1.09 | 1.12 | 1.009× | 3/6 |
| iteration44 | tiny | direct | 123.41 | 121.19 | 120.99 | 1.010× | 5/6 |
| iteration44 | tiny | batch | 96.35 | 95.51 | 101.85 | 0.938× | 1/6 |
| iteration44 | large | direct | 42,531.98 | 40,384.39 | 40,723.83 | 1.040× | 6/6 |
| iteration44 | large | batch | 35,866.80 | 34,969.54 | 37,580.59 | 0.980× | 1/6 |

### Pinned summaries and archives

| Saved run or archive | SHA-256 |
| --- | --- |
| `labels42` | `64483ef9e017ab36613cc49673538f69259cb6930a9cc58e6b48d3004072a084` |
| `labels43` | `de1427ab8ca63ca2e76abcac94213324dbffdeef9138b41de98ec8a9b762144c` |
| `iteration44` | `1cf0acf65312c3c5b76b06bb9161f766b14a19a66bc5b0756481553ba1883c76` |
| `labels45` | `14c5ddabff01c968be9070393ae66ae306b5a2fa0219cb757a946fd65be61e60` |
| `iteration46` | `837d8434a0081a1ae5e37659d0b975863d63e3cb55dbbe25fe3e68838d466fe6` |
| `raw.json.xz` | `1f7a7b6f800b1afe6e0245a3bfb50569c19f895d771cd2fd368c771d529757e0` |
| `runner.json.xz` | `2a4766b402c428cf0bcc4ec14d4d8f8adea13b1e4f22866f4c6e7813ce32f5e9` |
