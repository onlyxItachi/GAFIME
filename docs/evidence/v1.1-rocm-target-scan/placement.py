"""Independent replay of the matched HM3 packer placement study."""

import argparse
from collections import Counter
import json
import lzma
from pathlib import Path
import shlex
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as r  # noqa: E402

SEAL = "ca7414cb5fc5643858e8fc15f8ded09863069b6ba16a642ec9eae8fe5e4deea8"
GATE = "73b9c4da013865d913529ba5e2f92ccb7d0827e4d4d172b943e43af38bb744a5"
SYMBOL = "_ZN14gafime_gpu_abi24build_feature_major_hostIfLb0EffEEbPKT1_mmPS1_PT2_Pi"
VARIANTS = {"B": 0, "C": 16, "D": 32, "F": 48}
PAIRS = ("B/F", "A/E", "B/C", "B/D", "B/E", "E/F", "A/F")
need = r.need


def unpack():
    data = (r.ROOT / "placement.json.xz").read_bytes()
    need(r.sha(data) == SEAL, "placement digest")
    return json.loads(lzma.decompress(data))


def verify_file(path, metadata, proof, n, tail):
    """Read exact, retained libraries as bytes only. No loading or execution."""
    need(path.stat().st_size == proof["size"], "library size")
    data = path.read_bytes()
    need(r.sha(data) == metadata["sha"], "library hash")
    va, offset, size = proof["sections"][".text"]
    text = bytearray(data[offset : offset + size])
    d = tail["loop"] - va
    need(r.sha(text[d : d + 78]) == tail["sha256"], "FP64 loop bytes")
    _, offset, _ = proof["sections"][".pack_control"]
    pack = bytearray(data[offset + n : offset + n + metadata["size"]])
    need(r.sha(pack) == proof["pack"] and r.sha(text) == proof["text"], "ELF sections")
    need(r.sha(pack[0x910:0x94D]) == metadata["loop"], "loop bytes")
    j, delta, _ = proof["entry"]
    need(
        text[j - 1] == 0xE9 and struct.unpack_from("<i", text, j)[0] == delta,
        "entry jump",
    )
    text[j : j + 4] = bytes(4)
    for j, delta, _, _ in proof["displacements"]:
        need(struct.unpack_from("<i", pack, j)[0] == delta, "host displacement")
        pack[j : j + 4] = bytes(4)
    need(
        r.sha(pack) == proof["pack_norm"] and r.sha(text) == proof["text_norm"],
        "masked hashes",
    )


def study(data, raw, asm, directory=None):
    measured = data["gate"]
    sig = measured["signature"]
    build = data["build"]
    ref = build["reference"]
    old = raw["gate"]["manifest"]
    programs = data["programs"]
    driver = programs["hmalignment.py"]
    need(
        sig["new"] == data["original"]["build.json"]
        and sig["old"] == r.GATE
        and sig["driver"] == r.sha(driver.encode())
        and build["code"] == r.sha(programs["hmalign.py"].encode())
        and all(
            h in driver
            for h in (
                sig["new"],
                sig["old"],
                build["code"],
                raw["gate"]["build"]["script"]["experiment.py"],
            )
        ),
        "control signatures",
    )
    need(
        all(build[key] == old["E"][key] for key in ("source", "tree", "archive"))
        and build["args"] == shlex.split(old["E"]["args"])
        and build["compiler"].splitlines() == old["E"]["tools"][-5:]
        and set(build["objects"]) == {"launcher.hip.o", "kernels.hip.o"},
        "build binding",
    )
    for a in "AE":
        need(sig["lib"][a] == old[a]["sha"], "unchanged library")
    for a in r.ARMS:
        tail = data["tails"][a]
        need(
            tail["sha256"]
            == "1bf3b285bfc4452ac17adb2dfded92cee6c806eef2733fb8ba90026f286db259"
            and tail["loop"] == tail["symbol"] + 0x950
            and tail["loop"] % 64 == (32 if a in "AE" else 0)
            and len(tail["instructions"]) == 20
            and tail["instructions"][-4] == f"{tail['loop'] + 64:x}: pand xmm3,xmm5",
            "FP64 layout",
        )
    pack = asm["E"]["functions"]["build_feature_major_host<float, false"]
    need(
        ref["sha"] == sig["lib"]["E"]
        and ref["size"] == pack["size"]
        and ref["offset"] == int(pack["loop"]["address"], 16)
        and ref["loop"] == pack["loop"]["sha256"]
        and all(
            build["unmodified"][k] == ref[k]
            for k in ("exports", "size", "offset", "loop")
        ),
        "reference placement",
    )
    need(
        set(build["variants"]) == set(map(str, VARIANTS.values()))
        and len(set(sig["lib"].values())) == 6,
        "variant identities",
    )
    common = data["proof"]["B"]
    for arm, n in VARIANTS.items():
        m = build["variants"][str(n)]
        proof = data["proof"][arm]
        script = f"SECTIONS {{ .pack_control ALIGN(64) : {{ . += {n}; *(.text.{SYMBOL}) . += {48 - n}; }} }} INSERT BEFORE .text;\n"
        need(
            m["script"] == script
            and m["sha"] == sig["lib"][arm]
            and all(m[k] == ref[k] for k in ("size", "loop", "exports")),
            "layout input",
        )
        a, _, length = proof["sections"][".pack_control"]
        ta, _, size = proof["sections"][".text"]
        start = a + n
        need(
            proof["sections"] == common["sections"]
            and length == 48 + ref["size"]
            and ta == int(m["text"], 16)
            and a % 64 == 0
            and a + length <= ta
            and start + 0x910 == m["offset"]
            and m["offset"] % 64 == m["residue"] == (16 + n) % 64,
            "loop placement",
        )
        j, delta, to = proof["entry"]
        need(
            0 < j <= size - 4
            and j == common["entry"][0]
            and ta + j + 4 + delta == to == start
            and delta >> 8 == common["entry"][1] >> 8,
            "text jump",
        )
        disp = proof["displacements"]
        need(
            len(disp) == 41
            and Counter(row[3] for row in disp) == {"rip": 32, "call": 9},
            "displacement set",
        )
        previous = 0
        for row, other in zip(disp, common["displacements"], strict=True):
            j, delta, to, kind = row
            need(
                previous <= j <= m["size"] - 4
                and (j + 4 <= 0x910 or j >= 0x94D)
                and to == start + j + 4 + delta
                and (j, delta + n, to, kind) == tuple(other),
                "external target",
            )
            previous = j + 4
        need(
            proof["text_norm"] == common["text_norm"]
            and proof["pack_norm"] == common["pack_norm"],
            "layout parity",
        )
        if directory:
            verify_file(directory / str(n) / r.DSO, m, proof, n, data["tails"][arm])
    need(
        measured["proof"]["A"]["lines"] == raw["gate"]["proof"]["A"]["lines"],
        "prior gate",
    )
    need(
        r.sha(json.dumps(measured, sort_keys=True, allow_nan=False).encode()) == GATE,
        "placement gate bytes",
    )
    phases = ["alignment1-1"] * 6 + ["alignment1-2"] * 6
    return r.measurements(data, GATE, "AEBCDF", "alignment1-0", phases, 301)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--elf-dir",
        type=Path,
        help="optional exact recorded 0, 16, 32, 48 library directories",
    )
    p.add_argument("--table", action="store_true", help="render LAYOUT.md to stdout")
    args = p.parse_args()
    raw, sources, asm = map(r.unpack, r.SEALS)
    r.replay(raw, sources, asm)
    blocks = study(unpack(), raw, asm, args.elf_dir)
    rows = r.table(
        blocks,
        PAIRS,
        "Matched placement measurements",
        "Loop residues modulo 64 are A 0, B 16, C 32, D 48, E 16 and F 0. Only B, C, D and F are relinks.",
    )
    data = ("\n".join(rows) + "\n").encode()
    if args.table:
        sys.stdout.buffer.write(data)
    else:
        need(data == (r.ROOT / "LAYOUT.md").read_bytes(), "placement results")
        print(
            "PASS placement · 1,152 rows · 12 × 6 launches · 35,136 calls timed · 576 PMU groups · table"
        )
        print(
            "Four original library files verified"
            if args.elf_dir
            else "Recorded section hashes only"
        )


if __name__ == "__main__":
    main()
