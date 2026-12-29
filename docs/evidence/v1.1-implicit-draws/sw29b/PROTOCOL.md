# Direct-shuffle follow-up, sw29b

These decisions precede sw29b. The exploratory sw29a observations stay unchanged, including the adverse CUDA complete graph cell, control drift and long HIP stalls.

**Question.** Does the adverse CUDA graph median persist in longer blocks, and does direct shuffling help a complete resident scoring and significance call? The primary cells are complete-graph-mixed on CUDA and complete-mixed on ROCm. This is a host ABI comparison on two individual devices. It cannot establish isolated kernel time, application speedup, or general support.

Use exactly the sw29a inputs and hardware per backend. Reuse its pinned gate, client, matched payloads, compiler and warmups. Recompute the full final maxT and explicit/implicit equivalence on every fresh worker. No changes to work per call. Include six pair rounds of **nine** consecutive timed calls per worker per cell. All nine count, including the first after switching workers. Randomize cell order deterministically from the phase ID. Alternate worker startup on repeated launches and which worker receives a case first. Balance the paired block sequence L R R L L R by first worker or its complement. Use four A/B launches alternating the initial process order, plus two A/A comparator launches. No outlier removal.

- CUDA disputed or variable cells are complete-graph, complete eager, wide eager, explicit eager and long graph. Positive controls are narrow eager and minority graph.
- ROCm disputed or variable cells are complete, wide, explicit and long eager. Positive controls are narrow and minority eager.
- All use mixed precision. Complete includes ordinary observation then implicit significance over all eight unaries and all 28 distinct pairs with Pearson, R² and MI. Wide uses significance only on those same resident data. Explicit and long use the same large shape. On CUDA the explicit path avoids the direct-shuffle change. HIP baseline also reserves the order vector on explicit offsets, so this control can include a small allocation difference.
- Report wall and caller-thread CPU nanoseconds. The CPU clock includes polling and CPU-side library work. No inference that it isolates shuffle cost. The GPU graph request is active for graph cases, and the gate confirms observation replay. There is no independent replay flag for a permutation.

## Summaries and limits

For each phase and cell, take the median within each block, then the median across six paired block ratios A/B. Report the median across four A/B launches, their minimum and maximum, both A/A ratios, and separately aggregated absolute A and B times. Compute the same ratios for thread CPU. Also split the pooled wall block ratios by which side ran first.

Call a median gain or loss consistent only if every A/B launch wall ratio in that direction clears both 1.02 and the largest symmetric A/A departure from unity, both order strata agree in direction, and the median CPU ratio agrees in direction. Classify other shifts as inconclusive. This is an empirical screen, with no significance or population claim. Report controls even if they fail.

Report nearest-rank per-arm pooled wall p95, maximum, p95 for each launch and counts above 1.5 times that arm's pooled median. Report the median first-call / median calls 2–9 to expose context-switch sensitivity. Flag a possible adverse B tail if pooled B/A p95 exceeds both 1.05 and the symmetric pooled A/A p95 envelope, and at least three of four launches have B/A p95 above 1.05. Report tails and extremes whether or not this fires. A mixed result stays mixed. Positive control findings cannot be generalized to a disputed or complete cell.

The corrected counts and signed or unsigned score handling remain mandatory. A hardware drift, payload mismatch, missing arm, failed correctness check or invalid guard receipt invalidates the affected phase. No retries selected on timing results.
