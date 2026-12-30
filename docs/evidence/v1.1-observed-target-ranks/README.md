# One target ranking per Core scoring call

For Spearman on a complete pair, the target's average ranks depend on
the target values, their ties, the precision and the row population.
They do not depend on the feature or its transform. A shared immutable
vector can serve the complete candidates within one call. The first
eligible worker publishes it after ranking its own X. A later worker
still ranks its own X. The correlation calculation is unchanged.

An earlier resident order can supply the ranks. A labels-only adaptive
order must survive intact. A missing target or a nonfinite feature or
interaction can change the paired population, so those pairs still
rank both filtered axes. Adaptive MI keeps its own combined order.
The [precision contract](../../precision-contract.md) describes the
16 MiB payload bound, lifetime and exclusions. The payload can coexist
with worker scratch and independent calls. We measured rank calls,
not peak memory or wall time.

## Typed executor

[rank72.py](rank72.py) adds [instrumentation](rank72.rs) to fresh
source exports with a counter at the actual rank function. It distinguishes
the two slice addresses after filtering and counts adaptive sorts separately.
The experiment starts after handle validation and any warm-up used
to create the specified residency state. Each invocation uses 1,025 rows.

| Input and call | Full Y rankings before → after | Unchanged work per call |
| --- | ---: | --- |
| 8 unaries + 15 pairs, complete | 23 → 1 | 23 full X rankings |
| Three filtered candidates among those 23 | 20 → 1 | 20 full X, 3 filtered X and 3 filtered Y |
| Fixed-bin MI with Spearman | 23 → 1 | 23 full X |
| Labels already resident, or replaced target | 23 → 1 | 23 full X |
| Ranks already resident | 0 → 0 | 23 full X |
| Nonfinite target | 0 → 0 | 23 filtered X and 23 filtered Y |
| Adaptive MI with Spearman | 0 → 0 | 24 adaptive sorts |
| One candidate | 1 → 1 | 1 full X |
| No Spearman, no adaptive MI | 0 → 0 | No rankings |
| 10 explicit declarations, 8 scores, 2 rejections | 8 → 1 | 8 full X, one or two scratch groups |
| Same declarations pulled in groups of at most 4 | 8 → 3 | 8 full X, no reuse across pulls |

The [record](report.json) has 138 matched calls per revision. Each of
three profiles and two Rayon pool sizes has ten ordinary cases in both
ranked and unranked modes plus three explicit recipe cases. Each arm
recorded simultaneous rank scopes in 45 calls. Scheduling can change
that number. The verifier checks every output word, candidate ID, combo,
rank and flag across arms, checks the ranked subset against the complete
table, and compares explicit score bits and rejection rows. It also
checks equality between the one-thread and two-thread cases.

## Installed execution

Linux x86-64, Ryzen AI 9 HX 370, Rust 1.100.1, Maturin 1.16.0,
CPython 3.15.3, Polars 2.2.0, NumPy 2.5.5. The default release-profile
development wheels have no extra Core features. They retain the project's
development version string. Use their hashes for identity.

| Arm | Native probe commit | Wheel commit | Wheel SHA-256 |
| --- | --- | --- | --- |
| A | `0dfc05a12a89968cda309d9f53a78fc9b157a749` | `7b556406f06b8905f00d3582d712fdaa54910050` | `0ebd46725f63f3682412a17f289df5a941d25e1e733ef80c701d8c581bb785fa` |
| B | `760fb82c707f14ad2377d44b64a2afb2be55d102` | Same as probe | `ce470d29ee5c3625e8595b813f0da0f976fed688e7d14628583393ad0c4651d6` |

The two reference commits have identical crates, native and Python
source, Cargo manifests and lock, and Python project metadata.
Separate installations matched their own Python and extension bytes
against the wheel. The two scripts produced byte-identical JSON
across installations, including input and output digests.

* [Ordinary discovery](inst69.py) checks 84 reference reports per
  wheel across three profiles, 642 Spearman results, 306 significance
  and 306 stability rows. It checks paired midranks, ties including
  signed zeros, overflow, screening, hidden competitors and the effects
  of target updates on installed eager, retained and compiled reports.
  The MI cross-check uses a separate call into the same estimator plus
  a balanced binary identity with a known result.
* [Explicit recipes](inst72.py) checks 33 profile and workload pairs
  with four targets each. Of 1,008 declarations, 696 score and 312
  report invalid rows. It compares against single declarations,
  fitted and direct signals, rejected and successful target replacements,
  stale iterators and pull sizes of 1, 3 and 1,024. Python uses one
  native group. The instrumented Rust check exercises two as well.

## Reproduce

Run `python3 -IBS recheck.py` here to verify the original
[compressed transcripts](traces.json.xz), recompute the counter
and output comparisons and check coverage. The installed records
are digests and check totals. Verifying the saved records does not
rerun the numerical oracles.

For fresh native observations run
`python3 -IBS rank72.py /path/to/repo /outside/new-directory`
with both commits, Rust 1.100.1 and the locked dependencies cached.
For each wheel revision build from a clean export with
`maturin build --locked --offline --release --interpreter /path/to/python3.15`.
Install each wheel in a separate environment with its dependencies and
run these commands outside the source checkout with absolute paths.
Compare the two copies of each JSON file with `cmp`. Rebuilt wheel hashes
can differ. These are correctness and work-count checks only.

```sh
"$env/bin/python" -IB "$probes/inst69.py" --wheel "$wheel" > ordinary.json
"$env/bin/python" -IB "$probes/inst72.py" --wheel "$wheel" > recipes.json
```
