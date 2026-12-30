"""Inspect either pinned planner witness and optionally export the shared tools."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = "6148f7769d64d9d0b75f2629279a80214b27632e03098045d6d7fa4d7e24ec9b"
PREFLIGHT = "5f6c01e1200408c68a25f637665009ec064aecb8c798f8a59c40229fc4692182"
FILES = {
    "probe.rs": "459c7b187141683836750513a193fe49f3c4769ff3047be09fdc161e1f6de2ef",
    "study.py": "93f9c6e9c6e45542c35dba1a30845c22865a82b58c9fa4c932211a1b48b070f8",
}


def load(path, expected=ARCHIVE):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536 or sha256(raw).hexdigest() != expected:
        raise ValueError("planner archive digest")
    decoder = lzma.LZMADecompressor(memlimit=64 << 20)
    document = decoder.decompress(raw, max_length=2_000_000)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("planner archive length")
    data = json.loads(document)
    if data["schema"] != "pa40-1" or data["policy"] != "prefix":
        raise ValueError("planner witness schema")
    if {
        name: sha256(text.encode()).hexdigest() for name, text in data["tools"].items()
    } != FILES:
        raise ValueError("planner study sources")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight", action="store_true", help="select the arity preflight rerun"
    )
    parser.add_argument("--export", type=Path, help="new directory for manual review")
    args = parser.parse_args()
    if args.preflight:
        data = load(ROOT / "preflight.json.xz", PREFLIGHT)
    else:
        data = load(ROOT / "records.json.xz")
    cases = data["cases"]
    for arm in "ABC":
        samples = [r for r in cases.values() if arm in r["observations"]]
        counts = data["counts"][arm]
        print(
            arm,
            data["builds"][arm]["identity"][0],
            {
                "counts": counts["pairs"],
                "u128_disagreements": counts["public_u128_mismatch"],
                "cap_checks": counts["caps"],
                "cap_disagreements": counts["capped_u64_mismatch"],
                "plans": len(samples),
                "rejections": sum("generated" not in r for r in samples),
                "batches": sum(r.get("batches", 0) for r in samples),
            },
        )
    for name, row in cases.items():
        if name.startswith("retention/") and row.get("generated"):
            print(name, {a: r["retained"] for a, r in row["observations"].items()})
    if args.export is not None:
        args.export.mkdir(mode=0o700)
        for name in FILES:
            with (args.export / name).open("xb") as out:
                out.write(data["tools"][name].encode())
            print(FILES[name], name)


if __name__ == "__main__":
    main()
