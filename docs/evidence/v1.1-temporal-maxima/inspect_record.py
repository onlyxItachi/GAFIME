"""Inspect the exact development witness or export its scripts and raw text.
No execution, file replacement, symbolic links or external archive tools.
"""

import argparse
import hashlib
import json
import lzma
from pathlib import Path
import re


PIN = "6b4a233351fa77aa174d277d02fb1eb86d1caac39bdb0e47b7307186e847cbc6"
EXACT = 132
ROOTS = ["t42-center", "t42-monitor", "t42-oracle", "t42-panel", "t42-proof", "t42-tie"]
REQUIRED = [
    "t42-center/probe.py",
    "t42-center/tc42a-core.jsonl",
    "t42-center/tc42a-cuda.jsonl",
    "t42-center/tc42a-rocm.jsonl",
    "t42-center/tc42b-core.jsonl",
    "t42-center/tc42b-cuda.jsonl",
    "t42-center/tc42b-rocm.jsonl",
    "t42-monitor/monitor.py",
    "t42-oracle/MANIFEST.sha256",
    "t42-panel/MANIFEST.sha256",
    "t42-panel/t42a1/arms.json",
    "t42-panel/t42a1/event-0000021.json",
    "t42-panel/t42a1/summary.json",
    "t42-proof/replay.py",
    "t42-tie/tie.py",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(file):
    with file.open("rb") as f:
        compressed = f.read(2_097_153)
    if len(compressed) > 2_097_152 or sha(compressed) != PIN:
        raise ValueError("witness digest")
    decoder = lzma.LZMADecompressor(memlimit=64 << 20)
    data = decoder.decompress(compressed, max_length=16 << 20)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("witness length")
    entries = json.loads(data)
    if set(entries) != {"files", "digests", "schema"} or entries["schema"] != 1:
        raise ValueError("schema")
    items = entries["files"]
    if (
        len(items) != EXACT
        or set(items) != set(entries["digests"])
        or set(REQUIRED) - set(items)
    ):
        raise ValueError("inventory")
    seen = set()
    for name, body in items.items():
        parts = name.split("/")
        if (
            len(parts) < 2
            or len(parts) > 5
            or parts[0] not in ROOTS
            or any(
                not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", p)
                or p.endswith(".")
                for p in parts
            )
            or not name.endswith(
                (".json", ".jsonl", ".sha256", ".rs", ".md", ".py", ".sh", ".txt")
            )
            or name.lower() in seen
        ):
            raise ValueError("entry")
        seen.add(name.lower())
        if not isinstance(body, str) or sha(body.encode()) != entries["digests"][name]:
            raise ValueError("member digest")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        type=Path,
        help="new private directory, never overwrite an existing directory",
    )
    args = parser.parse_args()
    items = load(Path(__file__).resolve().with_name("witness.json.xz"))
    print("SHA-256", PIN, "files", len(items))
    for k in REQUIRED:
        print(sha(items[k].encode()), k)
    if args.export is None:
        return
    args.export.mkdir(mode=0o700)
    for key, text in sorted(items.items()):
        p = args.export / key
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as out:
            out.write(text.encode())


if __name__ == "__main__":
    main()
