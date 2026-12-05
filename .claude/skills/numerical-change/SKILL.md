---
name: numerical-change
description: Evaluate or implement a GAFIME numerical change across precision routes, metrics, or backends while preserving declared semantics and evidence-backed tolerances.
metadata:
  audience: contributor
---

# Numerical Changes

Resolve current semantics from the [precision contract](../../../docs/precision-contract.md),
[numerical policy](../../../docs/contract.md#numerical-policy), and the
affected ABI or backend specification.

Identify every affected lane before editing:

- ingest and resident storage;
- pointwise transformation or interaction materialization;
- reductions and statistics;
- ranking and public result representation;
- cache, compiled, graph, and artifact identity; and
- each supported backend and metric.

Prove semantic correctness against the approved independent oracle. Exercise
finite, non-finite, constant, high-dynamic-range, overflow/underflow, boundary,
and deterministic-order cases relevant to the change. Cross-backend agreement
is not sufficient when every backend could share the same error.

Exact parity is required where the contract requires it. When unavoidable
hardware or compiler behavior prevents exact floating-point parity, retain an
explicitly documented and maintainer-approved tolerance supported by measured
evidence. Performance is not a justification for an undocumented numerical
difference, and fast-math or reassociation behavior must not be introduced
through a compiler flag, intrinsic, or convenience refactor without the
required contract decision.

Use the [governance evidence rules](../../../docs/governance.md#changes-and-evidence)
for affected acquisition, execution and cost boundaries. Preserve checked
narrowing, source NaN/Inf distinctions and the declared lane arithmetic.

Report which profiles, metrics, backends, data shapes, and public fields were
validated, along with the oracle and tolerance rationale. If a proposed change
needs a new precision meaning, public selector, ABI route or fallback policy,
record the proposed compatibility transition and evidence for its review.
