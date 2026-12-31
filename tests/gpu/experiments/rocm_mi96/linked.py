"""Compare ELF function bodies and resources in like-built ROCm code objects."""

from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile


def require(value, why):
    if not value:
        raise ValueError(str(why))
    return value


def run(*args):
    return subprocess.check_output(args, text=True)


def digest(b):
    return sha256(b).hexdigest()


def inspect(path, rpt, packed):
    original = digest(path.read_bytes())
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        fat, co = tmp / "images", tmp / "code"
        # Supplying an output here avoids in-place objcopy behavior.
        run("llvm-objcopy", "--dump-section", f".hip_fatbin={fat}", path, tmp / "copy")
        listing = run("clang-offload-bundler", "--list", "--type=o", f"--input={fat}")
        bundle = rpt["select_hip_bundle"](listing, None)
        require(bundle.endswith("gfx1150"), bundle)
        run("clang-offload-bundler", "--unbundle", "--type=o", f"--targets={bundle}",
            f"--input={fat}", f"--output={co}")
        notes = rpt["parse_hip_metadata"](run("llvm-readelf", "--notes", co))
        symbols = run("llvm-readelf", "--symbols", "--wide", co)
        sections = run("llvm-readelf", "--sections", "--wide", co)
        content = co.read_bytes()
    require(original == digest(path.read_bytes()), "unexpected change")
    elf = require(re.search(
        r"^\s*\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)",
        sections, re.M), ".text")
    index, base, offset, length = elf.groups()
    code = content[int(offset, 16):int(offset, 16) + int(length, 16)]
    require(len(code) == int(length, 16), "section size")
    records = {}
    for line in symbols.splitlines():
        f = line.split()
        if len(f) != 8 or f[3] != "FUNC" or f[6] != index or f[7] not in notes:
            continue
        name = f[7]
        size = int(f[2])
        start = int(f[1], 16) - int(base, 16)
        require(size > 0 and 0 <= start <= len(code) - size, name)
        item = dict(notes[name], size=size, text=digest(code[start:start+size]))
        require(records.setdefault(name, item) == item, name)
        require(item["wavefront"] == 32, name)
    require(set(notes) == set(records) and len(notes) >= 150,
            ("missing symbols", len(notes), len(records), sorted(notes.keys()-records.keys())[:2]))
    special = {k for k in records if "score_mi_packed_96" in k}
    require(len(special) == (2 if packed else 0), special)
    specific = {}
    for arity in (1, 2):
        for layout, key in (("dense", f"score_mutual_info_chunk_kernel_staticIfddLj{arity}ELj96EE"),
                            ("packed", f"score_mi_packed_96ILj{arity}EE")):
            if layout == "packed" and not packed:
                continue
            name, = [s for s in records if key in s]
            specific[layout + str(arity)] = records[name]
    return (dict(dso=original, dso_bytes=path.stat().st_size, code_object=digest(content),
                 text=digest(code), n=len(records), kernels=specific),
            {k: v for k, v in records.items() if k not in special})


def main(report, before, off, on):
    rpt = runpy.run_path(str(report))
    info, baseline = inspect(before, rpt, False)
    result = {"before": info}
    for name, path in (("off", off), ("on", on)):
        info, records = inspect(path, rpt, name == "on")
        require(set(baseline) == set(records), name)
        changed = {k: [v, records[k]] for k, v in baseline.items() if records[k] != v}
        result[name] = dict(info, changed=changed)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main(*(Path(s) for s in sys.argv[1:]))
