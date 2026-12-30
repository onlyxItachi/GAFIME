"""Reproduce the two arity allocation traces. Requires the PA40 driver only for capture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess as sp
import tempfile

HERE = Path(__file__).resolve().parent
DRIVER = "93f9c6e9c6e45542c35dba1a30845c22865a82b58c9fa4c932211a1b48b070f8"
PROBE = "5d292d2cb15ce45fc2ba377e22b99de02b9ab166d87f4630a5b258f3ca8c0e9c"
SOURCES = {
    "original": [
        "7da8a646ede6f37ca8b084670feca10f1a37ba39",
        "64618874ee46578c3afe02424e4ae637a6ab831e",
        "76b52c713262003b7c0f113dc6571f121478b4d2307d899cb687da406a04e4f7",
    ],
    "preflight": [
        "a0e15a8155d0128827a2fe36db2d8bbf1477d262",
        "fdc6fc29caa427ea0fda53ce2b89f7d91e558040",
        "1507818f329cab185091957113e741ef588660c747351fab0030737ffb0bf012",
    ],
}
N = 65_536


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return sha256(raw).hexdigest()


def version():
    return dict(schema=1, probe=PROBE, driver=DRIVER, coordinator=digest(Path(__file__).read_bytes()))


def capture(repo, driver):
    require(digest(driver.read_bytes()) == DRIVER, "different PA40 compiler harness")
    lib = runpy.run_path(str(driver))
    compiler = sp.check_output([lib["RUSTC"], "-Vv"], text=True, timeout=10).strip()
    require(compiler == lib["COMPILER"].strip(), "compiler drift")
    data = dict(version(), compiler=compiler, runs={})
    for role, source in SOURCES.items():
        with tempfile.TemporaryDirectory(prefix="arity-") as tmp:
            dest = Path(tmp)
            files = lib["extract"](repo, source, dest)
            (dest / "probe.rs").write_bytes((HERE / "trace.rs").read_bytes())
            builds = {}
            # Only the public-crate linkage. No generated include from private functions.
            for output, command in lib["commands"]("A"):
                sp.run([lib["RUSTC"], *command[1:]], cwd=dest, check=True, timeout=40)
                builds[output] = [command, digest((dest / output).read_bytes())]
            traces = {}
            for rank in ("0", "1"):
                raw = sp.check_output(
                    [dest / "probe", rank], cwd=dest, text=True, timeout=12, preexec_fn=lib["limited"]
                )
                traces[rank] = raw
            data["runs"][role] = dict(source=source, files=files, builds=builds, traces=traces)
    return data


def account(raw, ranked):
    header, *entries = raw.splitlines()
    expected = (f"generated {N} {N * (N-1)+1} {N*N*(N-1)//2+N}" if ranked
                else "refused unranked")
    require(header == expected and 1 <= len(entries) <= 512, "outcome")
    total = peak = live = 0
    sizes = {}
    for e in entries:
        op, old, new = map(int, e.split())
        require(0 <= old <= (256 << 20) and 0 <= new <= (256 << 20), "size")
        require(op in (1, 2, 3, 4) and (old != 0) == (op in (3, 4))
                and (new != 0) == (op != 4), "allocator operation")
        if old:
            require(sizes.get(old, 0) > 0, "unmatched free or resize")
            sizes[old] -= 1
        if new:
            sizes[new] = sizes.get(new, 0) + 1
        total += new
        live += new - old
        peak = max(peak, live)
    require(ranked or live == 0, "live bytes on refusal")
    return dict(events=len(entries), requested=total, peak=peak, live=live)


def inspect(data):
    require(all(data.get(k) == v for k, v in version().items()), "source changed")
    require(set(data["runs"]) == set(SOURCES), "arms")
    rows = {}
    for role, source in SOURCES.items():
        result = data["runs"][role]
        require(result["source"] == source and set(result["traces"]) == {"0", "1"}, "arm")
        rows[role] = {r: account(t, r == "1") for r, t in result["traces"].items()}
    require(rows["original"]["0"]["peak"] >= 120 * N, "original did not exhibit the issue")
    require(rows["preflight"]["0"]["peak"] == 4, "unexpected auxiliary allocation")
    require(data["runs"]["original"]["traces"]["1"] == data["runs"]["preflight"]["traces"]["1"],
            "ranked trace changed")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--capture", nargs=2, type=Path, metavar=("GIT", "REVIEWED_PA40_STUDY"))
    parser.add_argument("--expect")
    args = parser.parse_args()
    require(digest((HERE / "trace.rs").read_bytes()) == PROBE, "source drift")
    if args.capture:
        require(not args.path.exists() and not args.expect, "use a new receipt")
        data = capture(*args.capture)
        raw = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
        with args.path.open("xb") as out:
            out.write(raw)
    else:
        with args.path.open("rb") as src:
            raw = src.read(100_001)
        require(len(raw) < 100_001 and digest(raw) == args.expect, "receipt pin")
        data = json.loads(raw)
    print(digest(raw), inspect(data))


if __name__ == "__main__":
    main()
