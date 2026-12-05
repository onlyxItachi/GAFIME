#!/usr/bin/env python3
"""Check policy entry points, declared Rust support, and protected CI coverage."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[2]
GOVERNANCE = "docs/governance.md"
POLICY_ROUTES = {
    "AGENTS.md": ("AGENT.md", GOVERNANCE),
    "AGENT.md": (GOVERNANCE,),
    "CLAUDE.md": (GOVERNANCE,),
    "CONTRIBUTING.md": (GOVERNANCE,),
    GOVERNANCE: (
        "docs/contract.md",
        "CONTRIBUTING.md",
        "docs/releases/release-operations.md",
    ),
}
PROTECTED_BRANCHES = {"main", "release/v*"}
PROTECTED_WORKFLOWS = (
    "v1_contract_validation.yml",
    "native_platform_validation.yml",
    "build_wheels.yml",
)


def _validate_policy_routes(root: Path) -> None:
    for entrypoint, routes in POLICY_ROUTES.items():
        path = root / entrypoint
        # Check navigable relative links. Their labels and section titles may evolve.
        text = path.read_text(encoding="utf-8")
        links = {
            (path.parent / target).resolve()
            for target in re.findall(r"\]\(([^\s#):]+)(?:#[^\s)]*)?\)", text)
        }
        for route in routes:
            destination = root / route
            if destination.resolve() not in links or not destination.is_file():
                raise AssertionError(f"{entrypoint} must link to {route}")


def _workflow_section(text: str, section: str) -> str:
    # Workflows use block-style top-level mappings for these sections.
    match = re.search(rf"^{section}:[ \t]*(?:#.*)?\n((?:[ \t].*\n|\n)*)", text, re.M)
    if match is None:
        raise AssertionError(f"workflow must declare a block-style {section} mapping")
    return match[1]


def _validate_protected_branch_triggers(path: Path) -> None:
    triggers = _workflow_section(path.read_text(encoding="utf-8"), "on")
    declarations = list(re.finditer(r"^  (\w+):[ \t]*(?:#.*)?$", triggers, re.M))
    events = {}
    for index, match in enumerate(declarations):
        end = (
            declarations[index + 1].start()
            if index + 1 < len(declarations)
            else len(triggers)
        )
        events[match[1]] = triggers[match.end() : end]

    required_events = {"pull_request", "push", "workflow_dispatch"}
    if missing := required_events - events.keys():
        raise AssertionError(
            f"{path.name} missing required triggers: {sorted(missing)}"
        )

    for event in ("pull_request", "push"):
        filters = [
            line
            for line in events[event].splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not filters:
            continue
        match = re.fullmatch(r"    branches:[ \t]*(?:#.*)?", filters[0])
        if match is None or any(
            not line.startswith("      - ") for line in filters[1:]
        ):
            raise AssertionError(
                f"{path.name} {event} must run without path or activity filters"
            )
        branches = {
            line.removeprefix("      - ").strip().strip("'\"") for line in filters[1:]
        }
        if not PROTECTED_BRANCHES <= branches or any(
            branch.startswith("!") for branch in branches
        ):
            raise AssertionError(
                f"{path.name} {event} must cover {sorted(PROTECTED_BRANCHES)}"
            )


def _toolchain_version(version: str | None) -> str:
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version):
        raise AssertionError(f"expected a Rust version, found {version!r}")
    return version if version.count(".") == 2 else f"{version}.0"


def _validate_rust_policy(root: Path, workflow: str, wheel_workflow: str) -> None:
    cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    workspace = cargo["workspace"]
    msrv = _toolchain_version(workspace["package"].get("rust-version"))
    clippy = tomllib.loads((root / "clippy.toml").read_text(encoding="utf-8"))
    if _toolchain_version(clippy.get("msrv")) != msrv:
        raise AssertionError(f"Clippy MSRV must agree with the workspace MSRV {msrv}")

    safety_lints = workspace.get("lints", {}).get("clippy", {})
    for lint in ("missing_safety_doc", "undocumented_unsafe_blocks"):
        if safety_lints.get(lint) != "deny":
            raise AssertionError(f"workspace Clippy policy must deny {lint}")

    members = {
        member
        for pattern in workspace.get("members", [])
        for member in root.glob(pattern)
    }
    if "package" in cargo:
        members.add(root)
    excluded = {
        member
        for pattern in workspace.get("exclude", [])
        for member in root.glob(pattern)
    }
    for directory in sorted(members - excluded):
        manifest = directory / "Cargo.toml"
        member = tomllib.loads(manifest.read_text(encoding="utf-8"))
        if member.get("lints", {}).get("workspace") is not True:
            raise AssertionError(
                f"{manifest.relative_to(root)} must inherit workspace lints"
            )
        member_msrv = member["package"].get("rust-version")
        if (
            member_msrv != {"workspace": True}
            and _toolchain_version(member_msrv) != msrv
        ):
            raise AssertionError(
                f"{manifest.relative_to(root)} must use the declared workspace MSRV {msrv}"
            )

    wheel_env = _workflow_section(wheel_workflow, "env")
    release_pin = re.search(
        r"""^  RUST_VERSION:[ \t]*['"]?(\d+\.\d+\.\d+)['"]?[ \t]*(?:#.*)?$""",
        wheel_env,
        re.M,
    )
    if release_pin is None:
        raise AssertionError(
            "wheel workflow must declare an exact Rust release toolchain"
        )

    validation_commands = {line.strip() for line in workflow.splitlines()}
    for toolchain in sorted({msrv, release_pin[1]}):
        commands = (
            f"rustup toolchain install {toolchain} --profile minimal --component clippy,rustfmt",
            f"cargo +{toolchain} fmt --all -- --check",
            f"cargo +{toolchain} check --workspace --all-targets --locked",
            f"cargo +{toolchain} clippy --workspace --all-targets --locked -- -D warnings",
            f"cargo +{toolchain} test --workspace --locked --quiet",
        )
        for command in commands:
            if command not in validation_commands:
                raise AssertionError(
                    f"contract CI must validate Rust {toolchain}: {command}"
                )


def main() -> None:
    _validate_policy_routes(ROOT)
    workflows = ROOT / ".github" / "workflows"
    for workflow in PROTECTED_WORKFLOWS:
        _validate_protected_branch_triggers(workflows / workflow)
    _validate_rust_policy(
        ROOT,
        (workflows / "v1_contract_validation.yml").read_text(encoding="utf-8"),
        (workflows / "build_wheels.yml").read_text(encoding="utf-8"),
    )
    print("policy routes, protected CI coverage, and declared Rust support verified")


if __name__ == "__main__":
    main()
