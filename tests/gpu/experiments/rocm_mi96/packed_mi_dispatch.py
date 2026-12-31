"""Generate GDB commands for one payload or verify both standalone and traced runs."""

import argparse
from pathlib import Path
import re
import subprocess


CASES = (
    "mixed.A96", "mixed.A64", "mixed.A96_again",
    "mixed.AB96", "mixed.ABC96", "mixed.restore96",
    "mixed.before_null64", "mixed.null", "mixed.before_zero64", "mixed.zero",
    "mixed.before_unknown64", "mixed.unknown95",
    "fp32.A96", "fp32.A64", "fp32.null", "legacy.A96",
)
RECOVERIES = {
    "mixed.A96": ("RECOVER",),
    "mixed.restore96": ("RECOVER_NULL", "RECOVER_ZERO", "RECOVER_95"),
    "mixed.null": ("RECOVER",),
    "mixed.zero": ("RECOVER",),
    "mixed.unknown95": ("RECOVER",),
}
RECOVERY_COUNT = sum(map(len, RECOVERIES.values()))


def commands(arm, library):
    symbols = subprocess.check_output(
        ["nm", "--defined-only", str(library.resolve(strict=True))], text=True
    )
    local = re.findall(r"^[0-9a-f]+ [tTwW] (_Z\w+)$", symbols, re.M)
    targets = {
        "begin": "hipStreamBeginCapture",
        "end": "hipStreamEndCapture",
        "instantiate": "hipGraphInstantiate",
        "launch": "hipGraphLaunch",
    }

    def stub(tag, suffix):
        found = [s for s in local if "__device_stub__" + suffix in s]
        if len(found) != 1:
            raise ValueError(f"expected one unstripped {tag} stub, found {len(found)}")
        targets[tag] = found[0]

    for types, bins in (("fdd", 96), ("fdd", 64), ("fff", 96), ("fff", 64)):
        for k in (1, 2, 3):
            stub(f"{types}.k{k}.{bins}",
                 f"score_mutual_info_chunk_kernel_staticI{types}Lj{k}ELj{bins}EE")
    packed = [s for s in local if "__device_stub__score_mi_packed_96" in s]
    if len(packed) != (2 if arm == "packed" else 0):
        raise ValueError(f"unexpected packed stub inventory for {arm}")
    if arm == "packed":
        for k in (1, 2):
            stub(f"packed.k{k}", f"score_mi_packed_96ILj{k}EE")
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


def expected(arm, direct):
    if (len(direct) != 4 * len(CASES) + 2 * RECOVERY_COUNT + 2 or direct[-1] != "DONE" or
            not re.fullmatch(r"DEVICE gfx1150 wave=32 driver=\d+ runtime=\d+", direct[0])):
        raise ValueError("incomplete standalone run or incorrect device")

    def baseline(case):
        return direct[direct.index("CASE " + case) + 1]

    dense = baseline("mixed.A64")
    explicit = baseline("mixed.A96")
    yield direct[0]
    pos = 1
    for case in CASES:
        name, eager, capture, replay = direct[pos:pos+4]
        pos += 4
        if name != "CASE " + case or not re.fullmatch(r"EAGER( [0-9a-f]{16}){8}", eager):
            raise ValueError(f"invalid standalone case {case}")
        if capture != "CAPTURE" + eager[5:] or replay != "REPLAY" + eager[5:]:
            raise ValueError(f"standalone graph results differ for {case}")
        types = "fdd" if case.startswith("mixed.") else "fff"
        bins = 64 if case.endswith("64") else 96
        if types == "fdd" and case not in ("mixed.AB96", "mixed.ABC96"):
            if eager != (dense if bins == 64 else explicit):
                raise ValueError(f"mixed target A score bits differ for {case}")
        if case == "fp32.null" and eager != baseline("fp32.A96"):
            raise ValueError("FP32 default and explicit MI96 score bits differ")
        hits = []
        for k in (1, 2, 3):
            packed = arm == "packed" and types == "fdd" and bins == 96 and k < 3
            tag = f"packed.k{k}" if packed else f"{types}.k{k}.{bins}"
            hits.extend(["HIT " + tag] * 2)  # two metric slots, chunk-major order
        yield name
        yield from hits
        yield eager
        yield "HIT begin"
        yield from hits
        yield "HIT end"
        yield "HIT instantiate"
        yield "HIT launch"
        yield capture
        yield "HIT launch"
        yield replay
        for label in RECOVERIES.get(case, ()):
            overwrite, recover = direct[pos:pos+2]
            pos += 2
            if (overwrite != "OVERWRITE" + dense[5:] or
                    overwrite.split()[3] == eager.split()[3] or
                    recover != label + explicit[5:]):
                raise ValueError(f"expected MI64 overwrite then exact {label} for {case}")
            for k in (1, 2, 3):
                yield from [f"HIT fdd.k{k}.64"] * 2
            yield overwrite
            yield "HIT launch"
            yield recover
    yield "DONE"


def check(out):
    reference = (out / "stock.direct").read_bytes()
    if reference != (out / "packed.direct").read_bytes():
        raise ValueError("stock and packed standalone transcripts differ")
    for arm in ("stock", "packed"):
        trace = (out / f"{arm}.log").read_text().splitlines()
        if sum("exited normally" in line for line in trace) != 1:
            raise ValueError(f"{arm} inferior did not exit normally exactly once")
        prefixes = ("HIT ", "DEVICE ", "CASE ", "EAGER ", "CAPTURE ", "REPLAY ",
                    "OVERWRITE ", "RECOVER", "DONE")
        events = [line for line in trace if line.startswith(prefixes)]
        wanted = list(expected(arm, reference.decode("ascii").splitlines()))
        if events != wanted:
            for i in range(max(len(events), len(wanted))):
                if events[i:i+1] != wanted[i:i+1]:
                    raise ValueError(f"{arm} event {i}: got {events[i:i+1]}, want {wanted[i:i+1]}")
        print(f"{arm} verified {len(CASES)} eager/capture/replay cases, "
              f"{RECOVERY_COUNT} overwrite recoveries and exact bits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    emit = mode.add_parser("emit")
    emit.add_argument("arm", choices=("stock", "packed"))
    emit.add_argument("library", type=Path)
    mode.add_parser("check").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "emit":
        commands(args.arm, args.library)
    else:
        check(args.out)
