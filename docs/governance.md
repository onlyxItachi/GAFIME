# Engineering governance

This document governs development and changes to policy on active branches.
[Contributing](../CONTRIBUTING.md) defines the review and admission procedure.
The [technical contract](contract.md) and its linked specifications describe
current behavior and compatibility obligations. The [release branch policy](releases/release-branches.md)
and [release runbook](releases/release-operations.md) govern candidate
qualification and publication. The [security policy](../SECURITY.md) governs
private reporting.

Use instructions and specifications from the revision under development.
For an installed or published version, use its tagged documentation and
artifact receipts. Release notes, benchmark reports and historical decisions
retain their original source, artifact, scope and conditions. They provide
evidence for future decisions without setting policy for future versions.

## Engineering invariants

- Preserve the declared mathematics. Test against an independent expected
  result for affected calculations. Preserve exact results where promised
  and use a justified, reviewed tolerance where variation is allowed.
  Ordering, ties, seeds, nonfinite inputs, overflow and rejection behavior
  are part of the contract where specified.
- Keep public behavior and capability information truthful. Validate inputs
  and negotiate supported versions, precision, devices and operations before
  dispatch. Fail closed on unsupported explicit requests. Expose defaults,
  opt-in behavior and any fallback through the documented API.
- Preserve memory, ownership and resource safety. Validate sizes and
  lifetimes at trust boundaries, bound allocations and work, and define who
  owns each buffer and handle through concurrency, errors and cleanup. Review
  unsafe and foreign calls against their actual preconditions. The location
  of a check or the language implementing it alone cannot establish safety.
- Keep public and artifact provenance verifiable. Match the claim to the
  actual committed source, installed bytes, execution route and environment.
  Preserve published tags, artifacts, corresponding evidence and protected
  admission. Changes to development policy do not change an existing release.
- Protect supported product capabilities. Identify whether a proposal changes
  public Python behavior, semantic or numerical results, supported backends,
  interoperability, ABI or distribution compatibility. Preserve them unless
  a maintainer approves an explicit compatibility transition with an
  appropriate version, migration guidance and verification. When retiring an
  implementation, list the capabilities its users rely on and show equivalent
  semantics on the replacement routes or document the approved removal.

Source layouts, compilers, dependencies, internal interfaces, dispatch and
planner algorithms, fixture shapes and resource budgets have a purpose in
the current implementation. They may change when the proposal explains
that purpose and verifies the replacement. A supported toolchain, package
surface or versioned ABI is a compatibility obligation until a reviewed
transition changes it. See the [ABI evolution policy](abi-evolution.md) and
the [precision contract](precision-contract.md).

## Changes and evidence

State the objective and affected guarantees in the PR. More than one row
may apply. Consider routes reached through shared boundaries as well as the
code directly edited.

| Change | Evidence for admission |
| --- | --- |
| Documentation, governance or validation | Check affected examples, links and policy routing. For gate changes, show that the new checks still detect the relevant failures or explain the evidence that replaces a retired check. |
| Maintenance, refactoring or preparation | Explain the engineering benefit and demonstrate preserved behavior on affected paths. Add a bounded cost check when a change could materially affect a hot path, resource envelope or shipped default. |
| Correctness, compatibility or capability | Test the affected supported and rejected routes. Cover boundary, ownership, numerical and installed public behavior according to how the change reaches users. |
| Performance claim or material cost trade-off | Use matched workloads and an appropriate baseline. Establish correctness before comparing performance. Report the claimed boundary, raw samples and relevant resource costs. Document justified trade-offs and their scope. |
| Experimental route | Describe the opt-in, support boundary, resource limits and required validation. Check that the ordinary route and release outputs are independent of the experiment. |
| Release qualification | Follow the candidate's approved platform, artifact and evidence requirements. Verify the exact published inputs and keep qualification distinct from ordinary PR validation. |

Debt reduction, maintainability, simpler boundaries and a path to a future
capability are legitimate objectives. A PR for one of these objectives may
merge without a speedup claim. It still needs evidence for affected regressions
and an explicit disposition for a material adverse change. An optimization
claim needs measurement of the claimed improvement. No optimization gets an
exception to correctness, safety or truthful capability reporting.

A staged transition should record the intended change, intermediate
compatibility, how affected routes are isolated or switched, evidence still
needed for adoption and how to revert or stop the transition. Each stage
must preserve its stated production behavior and pass the normal review and
checks. A disabled route may develop independently. Promotion to a default,
supported capability or release artifact requires evidence at that boundary.
Keep experimental artifacts out of standard packages and publisher inputs
until the publication contract explicitly admits them.

### Performance and resource claims

A device kernel, a compiled resident replay and an installed public
workflow have different timing boundaries. Include acquisition, input
conversion, planning, transfer, reporting or materialization when those
costs fall inside the claimed boundary. A file workflow claiming end-to-end
improvement includes parsing. Preserve default-route coverage when the
default is affected. Where applicable, check cold acquisition, cache hit,
target update and invalidation independently.

Bind comparisons to source, artifact and workload identities, precision,
backend, environment, and baseline. Record wall-time samples and relevant
CPU, memory, allocation or copy costs. Use fresh processes and a stated
baseline for peak-memory comparisons. Distinguish measured, estimated,
combined and unobservable costs. Preserve or measure the installed entry
point outside the source tree when the claim concerns that route. Focus
measurement on affected surfaces and keep broader workloads as qualification
profiles. The [measurement guide](../tests/release_measure/README.md) describes
current harnesses, thresholds and raw evidence.

## Changing a rule

Use a focused PR or a clearly staged PR series. Identify the rule, its
owner and protected outcome, the proposed change, and affected support or
qualification. Show why a replacement preserves its purpose or why the
protection is no longer needed. A change to a test, threshold, workflow,
source layout or technical restriction is legitimate evidence-bearing work.
No policy amendment needs to demonstrate a performance gain.

Apply the **accepted base revision's admission procedure** to the proposal.
Amending a rule does not require the proposed end state to satisfy the exact
old implementation shape. Include an old-to-new check or an independent
test of the protected outcome, and give the reviewer a way to examine the
change under both the old and proposed assumptions. Document the active
transition and the conditions for retiring any temporary gate or route.
Keep current specifications and enforcement in agreement. A failing or
skipped test is evidence to evaluate, never a reason by itself to remove a gate.

The maintainer makes the final decision and records explicit acceptance
when a change alters a public guarantee, a safety or qualification gate,
or this policy. Existing rules and required checks remain active until the
approved change is admitted. An external protection is outside the
authority of a documentation or code PR. A release-specific qualification
exception may substitute evidence or defer a named measurement only within
its recorded scope. Record the approving decision, justification, coverage
and residual uncertainty. Preserve correctness, safety, artifact identity
and the meaning of published claims under any exception.

## Enforcement

Keep machine checks close to the behavior they can verify. Prefer tests of
interfaces, outputs, failure cases, artifact content and executable workflows
over matching narrative wording. An implementation inventory can aid review
or diagnose drift without acting as a permanent test of acceptable designs.
Automation does not grant approval to merge, change a protection or publish.
The [reform record](evidence/v1.1-governance-reform.md) explains the original
restrictions, their protection and where the related evidence lives.
