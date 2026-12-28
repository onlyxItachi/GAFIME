"""Generate host GDB breakpoints or verify a ROCm replay trace. See the companion .md."""

import argparse
from pathlib import Path
import re
import subprocess


def commands(library):
    # Host stubs run for eager submissions and during capture. A replay hits
    # hipGraphLaunch without another host submission of the captured kernels.
    symbols = subprocess.check_output(
        ["nm", "--defined-only", str(library.resolve(strict=True))], text=True
    )
    local = re.findall(r"^[0-9a-f]+ t (_Z\w+)$", symbols, re.M)
    stubs = {"build": "build_spearman_target_ranks_kernelIfdEE"}
    for abi, score, mean, mi in (
        ("legacy", "fdf", "f", "fff"),
        ("mixed", "fdd", "d", "fdd"),
    ):
        stubs[f"{abi}.direct"] = (
            f"score_spearman_chunk_kernel_staticI{score}Lj1E{mean}EE"
        )
        stubs[f"{abi}.cached"] = (
            f"score_spearman_unary_cached_target_ranks_kernelI{score}EE"
        )
        for bins in (2, 4):
            stubs[f"{abi}.mi{bins}"] = (
                f"score_mutual_info_chunk_kernel_staticI{mi}Lj1ELj{bins}EE"
            )
    targets = {"instantiate": "hipGraphInstantiate", "launch": "hipGraphLaunch"}
    for tag, suffix in stubs.items():
        found = [s for s in local if "__device_stub__" + suffix in s]
        if len(found) != 1:
            raise ValueError(f"expected one unstripped {tag} stub, found {len(found)}")
        targets[tag] = found[0]
    print("""set pagination off
set print thread-events off
set breakpoint pending off
set disable-randomization off
set debuginfod enabled off
set confirm off
start""")
    for tag, symbol in targets.items():
        print(f'break {symbol}\ncommands\nsilent\nprintf "HIT {tag}\\n"\ncontinue\nend')
    print("continue\nquit")


def expected(old, guarded):
    yield "legacy.prime", ["EAGER"]
    yield "legacy.cold", ["legacy.direct", "instantiate", "launch", "GRAPH"]
    yield "legacy.warm", ["build", "legacy.cached", "EAGER"]
    yield "legacy.single", ["legacy.cached" if old else "legacy.direct", "EAGER"]
    yield "legacy.replay", ["launch", "GRAPH"]

    def trio(abi, name, build, bins=4, mi=2, ranks=2):
        kernels = [f"{abi}.mi{bins}"] * mi + [f"{abi}.cached"] * ranks
        eager = ["build"] * build + kernels + ["EAGER"]
        graph = kernels + ["instantiate", "launch", "GRAPH", "launch", "GRAPH"]
        return f"{abi}.{name}", eager + graph

    for abi in ("legacy", "mixed"):
        yield trio(abi, "six", abi == "mixed")
        yield trio(abi, "tail", False, mi=1, ranks=3)
        yield trio(abi, "bins", False, bins=2, mi=1, ranks=3)
        yield trio(abi, "inline", False, mi=1, ranks=1)
        yield trio(abi, "replacement", True)
        yield trio(abi, "restore", True)

    for name, after, count in (
        ("draw_eager", "after_eager", 3),
        ("draw_graph", "after_graph", 3),
        ("reject", "recover", 1),
    ):
        draw = ["mixed.mi4"] * 2
        if not guarded:
            draw = ["build"] + draw + ["mixed.cached"] * 2
            if old and name != "draw_eager":
                draw += ["instantiate", "launch"]
        else:
            draw += ["mixed.direct"] * 2
        yield "mixed." + name, draw * count + ["UNTOUCHED" if count == 1 else "PVALUES"]
        yield trio("mixed", after, True)


def verify(trace, direct, old, guarded):
    if not any("exited normally" in line for line in trace):
        raise ValueError("GDB inferior did not exit normally")
    transcript, cases = [], []
    for line in trace:
        if line.startswith("HIT "):
            if not cases or transcript[-1] == "DONE":
                raise ValueError("submission outside a case")
            cases[-1][1].append(line[4:])
        elif line.startswith(
            ("DEVICE ", "CASE ", "GRAPH ", "EAGER ", "PVALUES ", "UNTOUCHED ", "DONE")
        ):
            transcript.append(line)
            if line.startswith("CASE "):
                cases.append((line[5:], []))
            elif line != "DONE" and not line.startswith("DEVICE "):
                cases[-1][1].append(line.split()[0])
    if transcript != direct or not transcript or transcript[-1] != "DONE":
        raise ValueError("traced results differ from the standalone transcript")
    for actual, wanted in zip(cases, expected(old, guarded), strict=True):
        if actual != wanted:
            raise ValueError(f"got {actual}, expected {wanted}")
    print(
        "verified",
        len(cases),
        "cases for",
        "historical aabd1482"
        if old
        else "guarded 66a87b9b"
        if guarded
        else "eager draw-local ranks 922bff9c",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("emit").add_argument("library", type=Path)
    check = modes.add_parser("check")
    check.add_argument("trace", type=Path)
    check.add_argument("direct", type=Path)
    policy = check.add_mutually_exclusive_group()
    policy.add_argument("--historical-aabd1482", action="store_true")
    policy.add_argument("--guarded-66a87b9b", action="store_true")
    args = parser.parse_args()
    if args.mode == "emit":
        commands(args.library)
    else:
        verify(
            args.trace.read_text().splitlines(),
            args.direct.read_text().splitlines(),
            args.historical_aabd1482,
            args.guarded_66a87b9b,
        )
