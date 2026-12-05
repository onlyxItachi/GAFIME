---
name: performance-change
description: Evaluate or implement a GAFIME performance change with claim-matched correctness, production, kernel, code-generation, and physical-hardware evidence.
metadata:
  audience: contributor
---

# Performance Changes

Read the [performance policy](../../../docs/governance.md#performance-and-resource-claims),
the affected execution specification and the [measurement guide](../../../tests/release_measure/README.md).
Choose evidence for the claim and affected public cost boundaries. A change
made for maintenance or preparation can be reviewed on its own objective
with focused regression evidence.

Match evidence to the claim:

- semantic and numerical tests establish correctness, not speed;
- public end-to-end timing measures the user-visible lifecycle it executes;
- native or kernel timing isolates that layer but does not establish product
  throughput;
- IR, assembly, device ISA, counters, registers, and spills explain generated
  code but do not replace runtime evidence; and
- a GPU performance claim requires execution on the named physical device.

For Core product throughput, exercise the installed production executor
under its workload's normal worker and backend policy. Single-worker and
leaf-kernel measurements establish only the corresponding diagnostics.

Compare an exact base and exact candidate under the same controlled environment,
workload, affinity, worker policy, toolchain, and measurement method. Preserve
raw samples, ordering, provenance, and relevant artifact hashes. Establish
correctness before timing, identify contamination or censoring honestly, and do
not repeatedly rerun a campaign merely to obtain a preferred result.

Keep conclusions bounded to the measured shapes, host, device, precision,
metric, and lifecycle. Capability probes, successful compilation, static target
coverage, or a smaller binary are useful facts but are not universal throughput
claims. If an apparent optimization changes numerical, API, ABI, fallback, or
ownership semantics, treat it as the corresponding contract change rather than
explaining the difference away as performance work.

Update durable benchmark infrastructure only when that is the task. Do not turn
a focused optimization into an open-ended benchmark-system redesign.
