# Contributing to GAFIME

Use the [engineering governance](docs/governance.md) to decide what evidence a
change needs and how to propose a policy or compatibility change. The
[technical contract](docs/contract.md) and its linked specifications describe
the current implementation and supported behavior.

## Local Development

Use a project-local environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip "maturin==1.16.0"
python -m pip install -e ".[dev,sklearn]"
```

With `uv`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python "maturin==1.16.0"
uv pip install --python .venv/bin/python -e ".[dev,sklearn]" --no-build-isolation
```

The root build produces Core only. GPU payload development builds are staged
and installed explicitly after Core; there are no root-build skip or strictness
switches for CUDA or ROCm.

CUDA payload:

```bash
python .github/scripts/stage_gpu_payload.py cuda payload-src/gafime-cuda
uv pip install --python .venv/bin/python -e payload-src/gafime-cuda \
  --no-build-isolation
```

ROCm/HIP payload with an explicit supported offload target:

```bash
python .github/scripts/stage_gpu_payload.py rocm payload-src/gafime-rocm \
  --rocm-wheel-policy system
GAFIME_ROCM_ARCHS=<rocm-offload-target> \
  uv pip install --python .venv/bin/python -e payload-src/gafime-rocm \
    --no-build-isolation
```

## Verification

Run focused checks before committing native changes:

```bash
python -m gafime --check
python -m pytest tests/python/test_v1_public_truthfulness.py -q
python -m pytest tests/python/test_v1_rocm.py -q
```

ROCm and CUDA tests that require device access may skip in restricted
environments. Do not count sandbox-only device skips as hardware validation.

## Developer Docker Images

Docker is for maintainers and contributors who need reproducible source-build
environments. Docker images in this repository are not distribution images.
Normal users should install the published artifacts documented in `README.md`;
the prebuilt thin ROCm wheel comes from the matching GitHub Release rather than
PyPI.

CUDA development environment:

```bash
docker compose run --build gafime-cuda-dev
```

CPU/Core smoke environment:

```bash
docker compose run --build gafime-core-smoke
```

The CUDA developer image includes:

- CUDA Toolkit 13.5 base image,
- compiler toolchain,
- Rust,
- CMake/Ninja,
- Python development headers,
- GAFIME `dev`, `sklearn`, and `bench` Python dependencies.
- locally staged `gafime-cuda` payload installation by default.

Extra workstation packages can be layered without editing the Dockerfile:

```bash
docker build \
  --build-arg EXTRA_PIP_PACKAGES="torch" \
  -t gafime:cuda-dev .
```

The Core smoke image skips CUDA and ROCm and verifies the Rust/PyO3 CPU path.

## Pull Requests And AI Review

The maintainer, `@onlyxItachi`, admits changes to protected `main` through a
pull request. The configured GitHub approving-review count is zero. The
following requirements apply to human and AI-assisted contributions.

1. State the objective, affected surfaces, compatibility changes and evidence
   in the PR. For a reviewable stage of a larger transition, link the remaining
   adoption checks and rollback plan.
2. Have an independent reviewer submit an AI Review Record on the current
   head. A GitHub `COMMENTED` review can carry the record.
3. Verify all required status checks on the current PR merge commit for that
   head/base pair and resolve review conversations.
4. Obtain the maintainer's admission decision. For a rule or public guarantee
   change, record the explicit decision and any approved transition or
   qualification exception as described in the governance document.

Use this record shape:

```markdown
### AI Review Record
- Model: <model name>
- Role: <review role>
- Reviewed commit SHA: <40-character head SHA>
- Verdict: PASS | CHANGES_REQUIRED
- Findings: None | <findings and dispositions>
```

The reviewed SHA must equal the current PR head. A later head commit invalidates the record and requires a new review. A base change invalidates the merge-commit CI evidence and requires the configured checks to run against the new merge commit. A merge-blocking verdict or unresolved blocking finding prevents merge.

Intermediate PR commits do not need to be green. Merge eligibility is based on the final reviewed head and required checks that execute against GitHub's current PR merge commit for that exact head/base pair. Workflows configured for `main` must then validate the resulting commit on `main`; a failure blocks release use and follow-on integration until it is corrected or reverted through another PR.

## Release branches and publication

Follow the [candidate branch lifecycle](docs/releases/release-branches.md)
for stabilization, freeze and exact-tip admission. The
[release operations runbook](docs/releases/release-operations.md) specifies
package and tag identity, artifact provenance and publisher ordering.
Release tagging, publication and changes to external protections require
maintainer authorization.
