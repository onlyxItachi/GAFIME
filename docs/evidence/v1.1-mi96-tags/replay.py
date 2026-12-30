"""Offline verification of the recorded mixed MI96 study. Run with python3 -IB."""

import argparse
import hashlib
import json
import lzma
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cuda_mi_tag_red as red  # noqa: E402
import cuda_mi_tag_tables as tables  # noqa: E402
import cuda_mi_tag_verify as v  # noqa: E402

SOURCE = "50ee40acd7410d71f59e7c2e56fc9c4dbc099042"
TREE = "a16f1d67894d94f3ba4911a649cbf21e910790f8"
INDEX = "24b59aaa8118f8b7db131e19a192af97be9aaec84f2464f2d6b8738886ebff64"
PROTOCOL = "6202f549f26a8dff00f7738df8d9120c2cf3c6410b16fd2423bca35fe253c328"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local(name):
    path = ROOT / name
    v.need(path.parent == ROOT and path.is_file() and not path.is_symlink(), name)
    v.need(path.stat().st_size <= 262144, f"oversized {name}")
    return path.read_bytes()


def provenance():
    # Keep the checked files at this level. Extra checkout files are irrelevant.
    files = set()
    for line in local("SHA256SUMS").decode().splitlines():
        value, name = line.split("  ")
        v.need(name not in files and digest(local(name)) == value, f"digest {name}")
        files.add(name)
    required = {
        ".gitattributes", "README.md", "TIMINGS.md", "absolute.csv", "ratios.csv",
        "provenance.json", "protocol.md", "workers.jsonl.xz", "check.jsonl", "replay.py",
        "cuda_mi_tag_red.py", "cuda_mi_tag_tables.py", "cuda_mi_tag_verify.py",
        "sources.sha256", "build.sha256", "resources.txt",
    }
    v.need(files == required, "packet manifest coverage")
    index = local("provenance.json")
    v.need(digest(index) == INDEX, "provenance digest")
    meta = json.loads(index, object_pairs_hook=v.unique)
    v.need(meta["source"] == SOURCE and meta["tree"] == TREE, "measured revision")
    v.need(meta["protocol_sha256"] == digest(local("protocol.md")) == PROTOCOL, "protocol")
    manifest = local("build.sha256")
    v.need(digest(manifest) == meta["build_manifest_sha256"], "build manifest")
    build = {name: sha for sha, name in (line.split("  ") for line in manifest.decode().splitlines())}
    v.need(build["identity"] == digest(f"{SOURCE}\n{TREE}\n".encode()), "identity")
    v.need(build["sources"] == digest(local("sources.sha256")), "source manifest")
    v.need(build["resources"] == digest(local("resources.txt")), "compiler resources")
    steps = meta["steps"]
    v.need([steps[k]["returncode"] for k in ("tag30b", "tg30g1", "tg30mg1", "tg30mg2", "tg30ana")]
           == [0, 0, 1, 0, 0], "recorded phase outcomes")
    gate = local("check.jsonl")
    mem = steps["tg30mg2"]
    v.need(digest(gate) == steps["tg30g1"]["stdout_sha256"] == mem["stdout_sha256"] == tables.GATE, "gate")
    banner, leak, errors = [(s + "\n").encode() for s in mem["log"]]
    v.need(digest(banner + leak + errors) == mem["log_sha256"], "memcheck output")
    v.need(digest(banner + gate + leak + errors) == steps["tg30mg1"]["stdout_sha256"], "first comparison")
    return meta


def unpack(meta, directory):
    blob = local("workers.jsonl.xz")
    stream = meta["worker_stream"]
    size = stream["uncompressed_bytes"]
    v.need(size == 187295 and digest(blob) == stream["xz_sha256"], "worker archive")
    reader = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=16 << 20)
    data = reader.decompress(blob, max_length=size + 1)
    v.need(reader.eof and not reader.unused_data and len(data) == size, "XZ framing")
    v.need(digest(data) == stream["uncompressed_sha256"], "worker stream")
    directory.mkdir()
    cursor, previous = 0, ""
    for k, launch in zip(range(4), meta["launches"], strict=True):
        v.need(launch["launch"] == k and launch["returncode"] == 0, f"launch {k}")
        order = v.TIMED if k < 2 else v.TIMED[4:] + v.TIMED[:4]
        for case, item in zip(order[::-1] if k % 2 else order, launch["workers"], strict=True):
            name = f"bench-{k}-{case}.jsonl"
            v.need(item["name"] == name and item["offset"] == cursor, f"index {name}")
            v.need(previous < item["utc_before"] < item["utc_after"], f"chronology {name}")
            previous = item["utc_after"]
            raw = data[cursor : cursor + item["bytes"]]
            v.need(digest(raw) == item["sha256"], f"worker {name}")
            (directory / name).write_bytes(raw)
            cursor += len(raw)
    v.need(cursor == size, "unindexed bytes")


def diagnostics(report):
    timings = report["timings"]
    for clock in ("host_us", "event_us"):
        for mode in v.MODES:
            for pair in tables.PAIRS:
                cells = [t[mode][clock]["ratios"][pair] for t in timings.values()]
                medians = [r["median"] for r in cells]
                wins = sum(r["launches_above_one"] for r in cells)
                print(f"{clock} {mode} {pair} {wins}/32 above one, medians {min(medians):.6f}..{max(medians):.6f}")
    for case, modes in timings.items():
        clocks = modes["resident"]

        def times(metric, arm):
            return clocks[metric]["absolute"][arm]["launch_medians"]

        prep, total = times("event_prepare_us", "recount"), times("event_us", "recount")
        share = median(x / y for x, y in zip(prep, total, strict=True))
        print(f"{case} resident recount preparation / total event {share:.2%}")


def main(export):
    v.need(__debug__, "run without -O for the synthetic assertions")
    meta = provenance()
    check = ROOT / "check.jsonl"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        benches = root / "benches"
        unpack(meta, benches)
        report = v.verify(check, benches)
        output = root / "view"
        tables.write(report, output)
        for name in ("TIMINGS.md", "absolute.csv", "ratios.csv"):
            raw = (output / name).read_bytes()
            if name.endswith(".md"):
                raw = raw.replace(b"\r\n", b"\n")  # Path.write_text uses platform newlines.
            v.need(raw == local(name), f"table mismatch {name}")
            v.need(digest(raw) == meta["steps"]["tg30ana"]["outputs"][name], f"recorded view {name}")
        diagnostics(report)
        synthetic = root / "synthetic"
        synthetic.mkdir()
        red.run(check, synthetic)
        if export is not None:
            export.mkdir()
            for worker in benches.iterdir():
                (export / worker.name).write_bytes(worker.read_bytes())
    print("Verified 18 checks, 32 worker files, 2,048 timed calls and all tables offline.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path, help="restore the 32 workers into a new directory")
    main(cli.parse_args().export)
