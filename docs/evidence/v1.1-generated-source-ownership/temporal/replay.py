"""Check the two recorded Core studies offline. Never call a collection entry point."""

import argparse
import ast
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import lzma
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
GUARDS = "2e20c17a30dd70bef2069e6350d6e5e2398b6865b61c1bea88e84c29dff9c9cf"
RECORDS = "0c8244d049b4fd10fba52f33d57609bc5ffe79b91cdb034df436fdc92d41dc09"
CANDIDATE = "204dd5c5eeaec4c5f68b6d70887c05d317d0bf34"
IDENTITIES = {
    "A": "8c9c93ed3b744782e39eededdecd2c121d66ec7772fea7d9d379ded1b6584eea",
    "B": "d99537961c6689bc541dcccf7f34bb39f6e365afbb0485c4237f9786f77ef8a5",
}
RUNS = ("ts44-baseline1", "ts44-ab1")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(buf):
    return sha256(buf).hexdigest()


def read(path, digest):
    with path.open("rb") as f:
        buf = f.read(65537)
    check(len(buf) <= 65536 and sha(buf) == digest, path.name)
    return buf


def unpack(buf):
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    plain = dec.decompress(buf, max_length=1 << 20)
    check(dec.eof and not dec.unused_data, "XZ framing")
    return plain


def sources(guards, audit):
    files = ("counter.c", "probe.py", "study.py")
    pins = {k: sha((STUDY / k).read_bytes()) for k in files}
    pins["README.md"] = guards["readme"]
    old = "".join(f"{digest}  {k}\n" for k, digest in pins.items()).encode()
    check(sha(old) == guards["manifest"], "original source manifest")
    if audit:
        for name, digest in pins.items():
            read(audit[0] / name, digest)
        read(audit[0] / "SHA256SUMS", guards["manifest"])
    # Only the pinned local scripts are loaded. Neither is run as __main__.
    return runpy.run_path(str(STUDY / "study.py")), runpy.run_path(str(STUDY / "probe.py"))


def workers(data):
    for role, arm in sorted(data["arms"].items()):
        for mode in ("plain", "count"):
            yield role, arm["modes"][mode]


def audit_original(dirs, name, receipt, line, packed):
    raw = read(dirs[0] / (name + ".json.xz"), receipt["raw"])
    log = read(dirs[1] / (name + ".log"), receipt["log"])
    first, marker, summary, last = log.splitlines(keepends=True)
    check(marker == f"RAW {sha(raw)} {len(raw)}\n".encode()
          and len(raw) == receipt["size"] and sha(summary) == receipt["summary"], "receipt")
    start, end = ast.literal_eval(first.decode()), ast.literal_eval(last.decode())
    check(start["event"] == "start" and end["event"] == "finish"
          and start["name"] == end["name"] == name and start["ts"] == receipt["start"]
          and end["ts"] == receipt["finish"] and end["reason"] is None and end["rc"] == 0,
          "guard log")
    data = json.loads(unpack(raw))
    seen = set()
    for _, worker in workers(data):
        pid = worker.pop("pid")
        check(type(pid) is int and pid > 0 and pid not in seen, "original process inventory")
        seen.add(pid)
        worker["ordinal"] = len(seen)
    check(packed(data) == line, "private to public projection")


def verify(name, receipt, data, manifest, study, probe):
    arms = {"A": study["BASE"]}
    if name == RUNS[1]:
        arms["B"] = CANDIDATE
    for role, source in arms.items():
        identity = data["arms"][role]["identity"]
        check(identity["source"] == source and sha(probe["packed"](identity)) == IDENTITIES[role],
              "installation identity")
    # The original validator uses pid only to check positivity and distinctness.
    for i, (_, worker) in enumerate(workers(data), 1):
        check(worker["ordinal"] == i and "pid" not in worker, "worker inventory")
        worker["pid"] = i
    args = argparse.Namespace(mode="replay", repo=None, manifest=manifest)
    with redirect_stdout(StringIO()) as capture:
        study["validate"](args, arms, probe, data)
    summary = json.loads(capture.getvalue())
    summary["mode"] = "run"  # Restore the sole presentation difference for hashing.
    check(sha((json.dumps(summary, sort_keys=True) + "\n").encode()) == receipt["summary"],
          "original PASS summary")
    totals = {}
    for role in arms:
        cases = data["arms"][role]["modes"]["count"]["cases"]
        totals[role] = sum(sum(v[:3]) for case in cases.values() for v in case["traces"].values())
    print(name, "PASS", totals, "outputs", summary["outputs"])


def mutations(data, probe):
    worker = data["arms"]["B"]["modes"]["count"]
    trial = worker["cases"]["mixed/screen/p3"]
    tests = [
        (trial["traces"]["update"], 0, 0, "requests"),
        (trial["traces"]["first"], 0, 4, "requests"),
        (trial["traces"]["reject"], 3, 1, "requests"),
        (trial["controls"][1], 4, 0, "calibration"),
        (trial["reports"]["changed"]["p"], 0, "00" * 8, "inclusive maxT"),
        (trial["reports"]["rollback"], "scores", "00" * 72, "independent Pearson"),
        (trial["held"], "names", [], "old report mutated"),
        (trial, "closed", False, "case scope"),
    ]
    for obj, key, bad, expected in tests:
        old, obj[key] = obj[key], bad
        try:
            probe["validate"](worker, False, True)
        except ValueError as exc:
            check(expected in str(exc), "unexpected mutation rejection")
        else:
            raise ValueError("accepted mutation: " + expected)
        finally:
            obj[key] = old
    print(len(tests), "mutations rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", nargs=2, type=Path, metavar=("ORIGINAL_STUDY", "LOG_DIR"))
    args = parser.parse_args()
    check(sys.flags.isolated and sys.flags.dont_write_bytecode and sys.byteorder == "little",
          "use python3 -IBS on a little-endian host")
    guards = json.loads(read(ROOT / "guards.json", GUARDS))
    study, probe = sources(guards, args.audit)
    lines = unpack(read(ROOT / "records.jsonl.xz", RECORDS)).splitlines()
    for name, line in zip(RUNS, lines, strict=True):
        receipt = guards["runs"][name]
        check(receipt["rc"] == 0 and receipt["reason"] is None
              and receipt["start"] < receipt["finish"] and sha(line) == receipt["view"], name)
        if args.audit:
            audit_original(args.audit, name, receipt, line, probe["packed"])
        data = json.loads(line)
        verify(name, receipt, data, guards["manifest"], study, probe)
    mutations(data, probe)


if __name__ == "__main__":
    main()
