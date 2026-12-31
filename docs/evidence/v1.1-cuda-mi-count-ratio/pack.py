"""Pack only the 18 original, newline-terminated Q84a installed CUDA receipts.

Run python3 -IBS pack.py RECEIPT_DIRECTORY [OUTPUT] with Python 3.11+.
The sibling verifier checks the inputs before creating a single XZ stream
of JSON lines in ASCII filename order. It contains no filesystem metadata.
Record the manifest digest independently from the original receipts using
the following command in the receipt directory with Bash and the default tag.

    set -o pipefail
    sha256sum q84-{off,on}-{basic,family,limits}-{fp32,fp64,mixed}.json | sha256sum
"""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    default = Path(__file__).with_name("installed.jsonl.xz")
    parser.add_argument("output", type=Path, nargs="?", default=default)
    parser.add_argument("--tag", default="q84")
    parser.add_argument("--manifest-sha256", help="independently recorded receipt manifest digest")
    args = parser.parse_args()
    audit = runpy.run_path(str(Path(__file__).with_name("verify.py")))
    records = {}
    for name in audit["names"](args.tag):
        path = args.directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular receipt file: {name}")
        with path.open("rb") as receipt:
            data = receipt.read(audit["MAX_RECORD"] + 1)
        if len(data) > audit["MAX_RECORD"]:
            raise ValueError(f"oversized receipt: {name}")
        records[name] = data
    if args.manifest_sha256 is not None and args.manifest_sha256 != audit["manifest"](records):
        raise ValueError("receipt manifest")
    result = audit["verify"](records, args.tag)
    raw = b"".join(records.values())
    stream = lzma.compress(raw, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6)
    with args.output.open("xb") as out:
        out.write(stream)
    result.update(raw_bytes=len(raw), raw_sha256=sha256(raw).hexdigest(),
                  xz_bytes=len(stream), xz_sha256=sha256(stream).hexdigest())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
