# Current Release-Train Status

This file is mutable operational status, not an immutable historical release
record. On a work or candidate branch it describes that branch's preparation.
Check live refs and the public release channels for current state.

## Published Stable

GAFIME [v1.0.0](https://github.com/onlyxItachi/GAFIME/releases/tag/v1.0.0)
was published on December 3, 2026. The tag points at frozen commit
`06d82a4082e96f0821abe0e323ea91f4c7ee6744`. Admission
[PR #129](https://github.com/onlyxItachi/GAFIME/pull/129) brought that commit
into `main` without changing the candidate tree. The published source and
artifact identities, evidence and release-specific dispositions are recorded
in the pinned [publication receipt](https://github.com/onlyxItachi/GAFIME/blob/d014207aa33f199c9eafed63a3a9c58277009fca/docs/evidence/v1.0.0-maintainer-handoff/READINESS.md).
Live installation versions are listed on [PyPI](https://pypi.org/project/gafime/).

The [previous source-preparation and retirement record](stable-integration.md)
describes the earlier attempt. Historical releases and qualification records
retain their original source, artifact, hardware, harness and coverage.

## v1.1 Development

The v1.1 development matrix covers CPython 3.11–3.15 and requires
`polars>=2.2,<3`. Only standard GIL-enabled builds are in scope. For the
published v1.0.0 matrix, including Python 3.10, see the
[tagged manifest](https://github.com/onlyxItachi/GAFIME/blob/v1.0.0/.github/release-artifacts.json).

Development builds still carry version `1.0.0`. Record the source commit
and artifact digest to distinguish them from the published packages. The
[post-Stable handoff](https://github.com/onlyxItachi/GAFIME/blob/d014207aa33f199c9eafed63a3a9c58277009fca/docs/evidence/v1.0.0-maintainer-handoff/POST-STABLE-V1.1.md)
records separate future work, including mathematical capability restoration,
the planner and data plane, and native execution.

For release operations, use the [candidate branch policy](release-branches.md),
[publication runbook](release-operations.md) and
[artifact matrix](release-artifact-matrix.md). Future candidates receive
qualification against their own source and artifacts.
