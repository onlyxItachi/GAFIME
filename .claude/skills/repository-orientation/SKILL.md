---
name: repository-orientation
description: Orient a GAFIME repository contribution by locating its authoritative contracts, ownership boundaries, and required evidence without freezing replaceable internals.
metadata:
  audience: contributor
---

# Orient a Repository Contribution

Use the active checkout as one coherent source of contributor truth. Begin with
its [agent guidance](../../../AGENT.md) and [engineering governance](../../../docs/governance.md),
then read the task-relevant specification and tests. GitHub
state is authoritative for live branches, pull requests, issues, and checks;
historical evidence describes only the source state to which it was bound.

The task defines scope and authorization. Repository guidance constrains how
that work may be implemented; this skill grants no additional permission to
change code, external state, issues, releases, or infrastructure.

## Classify the affected boundary

Before defending or replacing an existing design, determine which category the
checkout actually assigns it:

- Identify engineering invariants and affected public or versioned guarantees,
  including their consumers. Follow the governance amendment procedure for
  changes to support or compatibility.
- Treat current algorithms, file roles and toolchains as qualified
  implementations. Verify the protected outcomes when replacing them.
- Read historical decisions and measurements with their source and scope.

Do not preserve a poor internal seam by creating a parallel ownership model,
and do not call a surface internal until exports, consumers, compatibility
tests, package contents, and contracts support that conclusion.

## Justify the change

A material architectural deviation should make its reasoning reviewable:

- identify the affected contract and consumers;
- state what remains invariant and what intentionally changes;
- explain why the existing internal shape is insufficient;
- provide correctness, compatibility, and affected-runtime evidence
  proportionate to the change; and
- isolate independent work into focused or explicitly stacked pull requests.

Use domain guidance for affected performance, numerical or backend evidence.
Document proposed boundary changes and carry them through the amendment and
admission procedure.
