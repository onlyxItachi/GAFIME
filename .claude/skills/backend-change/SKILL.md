---
name: backend-change
description: Evaluate or implement a GAFIME Core, CUDA, ROCm/HIP, or Metal change while preserving ownership, ABI, lifecycle, capability, and distribution contracts.
metadata:
  audience: contributor
---

# Backend Changes

Use the [technical contract](../../../docs/contract.md) as the current ownership
map. Read the affected portions of `docs/abi-evolution.md`,
`docs/backend-selection.md`, `docs/capabilities.md`, and the manifest-derived
release artifact policy rather than copying their mutable details here.

Review the current boundary:

- Rust owns validation, planning, scheduling, backend selection, and safe public
  lifecycle policy.
- A native backend owns its device kernels, launcher, runtime interaction, and
  backend-local resources behind the approved C ABI.
- Python remains the public declaration/reporting surface rather than a scalable
  data-plane fallback.

Validate ABI-visible pointers, lengths, shapes, strides, counts, enums, flags,
structure versions, and arithmetic before native access. Keep unsafe ownership
and asynchronous lifetimes explicit. Backend-local execution and teardown must
preserve caller device state and avoid sharing mutable device resources across
incompatible devices or lifetimes.

Capability reporting must describe what the loaded payload and selected device
actually support. Explicit unsupported requests fail closed; do not turn a
payload, runtime, precision, or operation failure into silent execution on
another backend. Preserve deterministic candidate/result identity across
parallel or asynchronous execution.

For validation, separate source/build coverage, exported ABI inspection,
installed-package behavior, and physical device execution. Compilation and
static architecture targets do not prove runtime execution. Test the public API,
the native boundary, affected lifecycle paths, numerical parity, error
propagation, and artifact/package composition proportionately.

Apply the [evidence rules](../../../docs/governance.md#changes-and-evidence) to
affected public workflows and material boundary costs. Report the measured
scope, including acquisition and transfers when they belong to that scope.

Check the active release manifest before making distribution claims. A new
ownership model, public ABI, package identity or fallback policy needs a
reviewed transition with the corresponding evidence. Experimental paths need
an explicit opt-in and evidence before promotion.
