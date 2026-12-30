"""Replay S48 from the authenticated S47 reader and the S46 capture bytes."""
import argparse
import ast
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import subprocess

ROOT = Path(__file__).resolve().parent
PARENT_MANIFEST = "bcbfc8bb859b4a04a09f38ae584fe35b6d15950fbaaa32b572a56f64e318bc9d"
CAPTURES = "2622680f9cbcaba56c3a31b4b1ee3bdd8172055383eedb86d45f1511fc1ea53d"
HARNESS = "5a5e3fa730e92225e327ccbcf8003802e77e932c3d43a9e532f4d7c0be9f032d"
FIRST_PARENT = "e4b87a83aec339d4b6e616f35d5c68f7e7e62b60"
ARMS = {
    "A": ["3eb01c68099dfe05b42f2d9979f40df0884cd055", "26d3502e70b42a11ddb484ec64883a82fefe7e67"],
    "B": ["1b9e925aaad764a068b2d66fa73bc5ce99c95fb8", "fe286204a37479451b3ce2490c95e6e7a0a7ce02"],
}
PAYLOAD = ["31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb", "a7cac9648e5c434aed05d7aee46b03b20dc48d41"]
ROUTES = tuple(itertools.product(("cuda", "rocm"), ("fp32", "mixed", "fp64")))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit=2**20):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < limit, path.name)
    return path.read_bytes()


def manifest(root, expected=None):
    raw = read(root / "SHA256SUMS", 4096)
    if expected:
        require(sha(raw) == expected, "S47 manifest")
    names = set()
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ")
        require(Path(name).name == name and name not in names and
                sha(read(root / name)) == digest, name)
        names.add(name)
    return names


def collection(packet):
    # Only the digest-bound, human-readable parent reader runs. Archived
    # harnesses and all original logs are data, never Python modules.
    require("replay.py" in manifest(packet, PARENT_MANIFEST), "S47 reader")
    reader = runpy.run_path(str(packet / "replay.py"))
    anchors = reader["manifest"]()
    lines = reader["read"]
    captures = {}
    with gzip.open(packet / "records.jsonl.gz", "rb") as stream:
        for case, (backend, lane), arm in itertools.product(("S43", "S46"), ROUTES, "AB"):
            key = f"{backend}-{lane}-{arm}"
            raw = lines(stream, 4096)
            require(next(anchors, None) == [sha(raw), f"{case}/{key}-k1/record.json"], "S47 index")
            plain, trace = lines(stream, 65536), lines(stream, 220000)
            rec = json.loads(raw)
            files = rec["files"]
            require(files["plain.json"] == files["traced.json"] == sha(plain)
                    and files["trace.json"] == sha(trace), "S47 observations")
            if case == "S46":
                captures[key + "-v1"] = rec, plain, trace
        harness = reader["sources"](json.loads(lines(stream, 131072, False)), {})["S46"]
        require(next(anchors, None) is None and not stream.read(1), "S47 extent")
    return reader, captures, harness


def harness_files(reader, harness, data):
    files = dict(harness)
    files.pop("SOURCES.sha256")
    for arm, source in ARMS.items():
        require(data["arms"][arm]["source"] == source, "host identity")
        for old, new in zip(reader["ARMS"][arm][:2], source, strict=True):
            require(files["stage.py"].count(old) == 1, "original host pin")
            files["stage.py"] = files["stage.py"].replace(old, new)
    marker = "## Mathematical control"
    files["README.md"] = data["harness_intro"] + marker + files["README.md"].split(marker, 1)[1]
    content = {name: text.encode() for name, text in files.items()}
    manifest_bytes = "".join(f"{sha(content[name])}  {name}\n" for name in sorted(content)).encode()
    require(sha(manifest_bytes) == HARNESS == data["harness"], "S48 sources")
    content["SOURCES.sha256"] = manifest_bytes
    return content


def repository(repo, reader, files):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), *args])
    a, b = (ARMS[k][0] for k in "AB")
    for rev, tree in [*ARMS.values(), PAYLOAD]:
        require(git("rev-parse", rev + "^{tree}").decode().strip() == tree, "git tree")
    require(git("rev-list", "--parents", "-n1", b).decode().split() ==
            [b, FIRST_PARENT, reader["ARMS"]["B"][0]], "merge parents")
    git("merge-base", "--is-ancestor", a, FIRST_PARENT)
    changes = git("diff-tree", "-r", "--no-renames", "--name-only", "-z", a, FIRST_PARENT)
    require(all(p.startswith((b"docs/", b"tests/")) for p in changes.split(b"\0") if p),
            "baseline runtime")
    for rev in (a, b):
        require(not git("diff-tree", "-r", "--no-renames", PAYLOAD[0], rev,
                        "--", "src", "CMakeLists.txt"), "GPU sources")
        require(git("cat-file", "blob", rev + ":tests/release_measure/time_device_extrema.py")
                == files["fixture.py"], "fixture source")


def guard(remaining, name, output, run, capture=False, sorted_keys=False):
    row = remaining.pop(name)
    line = json.dumps(output, sort_keys=sorted_keys, allow_nan=False).encode()
    require(sha(line) == row["output"], "guard output " + name)
    if capture:
        require(row["compute_present"] == [True, True], "guard context")
    if run:
        raw = read(run / (name + ".log"), 65536)
        require(sha(raw) == row["sha256"], "guard receipt")
        first, result, last = raw.splitlines()
        a, b = (ast.literal_eval(x.decode()) for x in (first, last))
        require((a["event"], b["event"], b["rc"], result) == ("start", "finish", 0, line),
                "guard result")
        if capture:
            require([bool(x["compute"]) for x in (a, b)] == row["compute_present"],
                    "guard samples")


def reconstruct(reader, old, tag, data, src, run):
    backend, lane, arm, _ = tag.split("-")
    record, plain, trace = old
    info, files = record["info"], record["files"]
    report, events = json.loads(plain), json.loads(trace)
    anchor = data["records"].pop(tag)
    build = data["arms"][arm]
    require((record["arm"], report["backend"], report["precision"]) == (arm, backend, lane)
            and (*info["source"], report["native"]) == reader["ARMS"][arm]
            and info["harness"] == reader["HARNESS"]["S46"]
            and info["payload_source"] == PAYLOAD and info["payload"] == reader["PAYLOAD"][backend]
            and report["payload"] == info["payload"][0], "route or historical identity")
    for k in ("source", "wheel", "receipt"):
        info[k] = build[k]
    info["harness"] = HARNESS
    report["native"] = record["result"]["native"] = build["native"]
    blob = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(sha(blob) == anchor["plain"] and sha(trace) == anchor["trace"], "S48 capture")
    files["plain.json"] = files["traced.json"] = anchor["plain"]
    files["trace.log"] = anchor["trace_log"]
    record["minimum_sampled_free"] = anchor["minimum_sampled_free"]
    raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    require(sha(raw) == anchor["record"], "S48 record")
    if src:
        reader["audit"](src / tag, raw, blob, trace, files)
    # S47 checks one omitted draw-zero low at a time, including the typed
    # 1/6 result. The original S48 observer removed all five lows on one axis.
    result = reader["inspect"]("S46", backend, lane, arm, report, events)
    require(result == record["result"], "reconstructed signed extrema")
    fields = ("peaks", "executes", "targets", "winners", "skipped_pairs", "copies",
              "requested_bytes", "syncs", "mode", "public", "semantics", "outcomes")
    observed = {k: result[k] for k in fields}
    out = dict(observed, backend=backend, precision=lane, native=result["native"], gdb=result["gdb"])
    guard(data["guards"], "s48" + tag, dict(result=out, tag=tag, record=sha(raw)), run, True)
    if arm == "B":
        guard(data["guards"], f"s48{backend}-{lane}-compare-v1-verify",
              dict(observed, rejected=5), run, sorted_keys=True)
    return sha(raw), result, reader["mutations"]("S46", backend, lane, arm, report, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=ROOT.parent, help="parent S47 directory")
    parser.add_argument("--audit", type=Path, nargs=2, metavar=("S48", "RUN"))
    parser.add_argument("--repo", type=Path, help="local checkout with all original commits")
    args = parser.parse_args()
    require(manifest(ROOT) == {"README.md", "verify.py", "captures.json", ".gitattributes"},
            "overlay files")
    raw = read(ROOT / "captures.json", 32768)
    require(sha(raw) == CAPTURES, "overlay anchors")
    data = json.loads(raw)
    reader, captures, original = collection(args.packet.resolve())
    files = harness_files(reader, original, data)
    if args.repo:
        repository(args.repo, reader, files)
    src, run = args.audit or (None, None)
    if src:
        for name, blob in files.items():
            require(read(src / name) == blob, "private source " + name)
    proof = reader["binary_proof"]()
    guard(data["guards"], "s48proof1", proof, run, sorted_keys=True)
    rejected = omissions = 0
    for backend, lane in ROUTES:
        pair = f"{backend}-{lane}"
        sides = []
        for arm in "AB":
            tag = f"{pair}-{arm}-v1"
            receipt, result, count = reconstruct(reader, captures.pop(tag), tag, data, src, run)
            sides.append((receipt, result))
            rejected += count
            omissions += sum(len(row["axes"]) for phase, row in result["outcomes"].items()
                             if phase != "changed")
        (left, a), (right, b) = sides
        require(a["native"] != b["native"] and all(a[k] == b[k] for k in
                ("public", "semantics", "outcomes", "mode")), "combined A/B")
        saved = {k: a[k] - b[k] for k in ("copies", "requested_bytes", "syncs")}
        require(saved == dict(copies=80, requested_bytes=4000, syncs=40 if backend == "rocm" else 0),
                "combined requests")
        output = dict(A=left, B=right, backend=backend, precision=lane, mode=b["mode"],
                      public=b["public"], semantic_trace=b["semantics"], saved=saved)
        guard(data["guards"], "s48" + pair + "-compare-v1", output, run)
        print(json.dumps(output, sort_keys=True))
    require(not captures and not data["records"] and not data["guards"] and rejected == omissions == 84,
            "coverage")
    print(json.dumps(dict(records=12, pairs=6, guards=25, rejected=rejected,
                          single_omissions=omissions, proof=proof,
                          private_audit=bool(src), git_audit=bool(args.repo)), sort_keys=True))


if __name__ == "__main__":
    main()
