"""Exercise semantic checks on in-memory copies without reusing the outer seals."""

from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "layout_replay", Path(__file__).with_name("replay.py")
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
seen = set()


def reject(label, fn):
    try:
        fn()
    except ValueError:
        r.need(label not in seen, "duplicate check")
        seen.add(label)
        return
    raise ValueError("accepted mutation " + label)


def mutate(data, path, value):
    out = deepcopy(data)
    obj = out
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = value
    return out


def main():
    bundle = r.load()
    r.verify(bundle)
    meta, raw, mask, gate, _, _, previous, isa, builds = bundle
    for dev in r.DEVICES:
        kernel, launcher = gate["builds"][dev]["off"]["commands"].keys()
        layout = builds[dev]["xor"]
        for name, path, value in (
            ("source", ("build", "source"), r.CLIENT),
            ("kernel blob", ("build", "kernel"), "0" * 40),
            ("archive", ("build", "archive"), "0" * 64),
            ("walk", ("build", "arm"), "mask"),
            ("layout", ("build", "layout"), "mix"),
            ("compiler", ("build", "gcc"), "other"),
            ("recipe", ("build", "recipe", 4), "-DLAYOUT=linear"),
            (
                "wrong define",
                ("commands", kernel),
                layout["commands"][kernel].replace("MI96_LAYOUT=1", "MI96_LAYOUT=2"),
            ),
            (
                "unexpected option",
                ("commands", launcher),
                layout["commands"][launcher] + " -ffast-math",
            ),
            ("host test", ("log", "ctest"), "Failed"),
            ("receipt swap", ("receipt",), builds[dev]["linear"]["receipt"]),
        ):
            bad = mutate(builds, (dev, "xor", *path), value)
            reject(dev + " " + name, lambda: r.check_builds(meta, gate, bad))
    for label, path, value in (
        ("row order", (0, "arm"), isa["rows"][1]["arm"]),
        ("wrong DSO", (1, "lib"), isa["rows"][2]["lib"]),
        ("wrong image", (3, "gpu"), isa["rows"][4]["gpu"]),
        ("build digest", (5, "build"), isa["rows"][3]["build"]),
        (
            "missing arity",
            (5, "functions"),
            {k: f for k, f in isa["rows"][5]["functions"].items() if k != "fdd-5-96"},
        ),
        ("prior linear", (0, "functions", "fdd-0-96", "sha256"), "1" * 64),
        ("unrelated FP32", (1, "functions", "fff-0-96", "sha256"), "1" * 64),
        ("64-bin control", (5, "functions", "fdd-2-64", "sha256"), "1" * 64),
        (
            "identical variants",
            (2, "functions", "fdd-0-96", "sha256"),
            isa["rows"][1]["functions"]["fdd-0-96"]["sha256"],
        ),
        (
            "effective arity",
            (5, "functions", "fdd-2-96", "symbol"),
            isa["rows"][5]["functions"]["fdd-3-96"]["symbol"],
        ),
        ("opcode sum", (4, "functions", "fdd-4-96", "instructions"), 1),
        ("CUDA register", (2, "functions", "fdd-0-96", "resources", "REG"), 48),
        ("HIP spill", (5, "functions", "fdd-5-96", "resources", "sgpr_spill_count"), 1),
    ):
        bad = mutate(isa, ("rows", *path), value)
        reject(label, lambda: r.check_isa(meta, builds, bad, previous))
    for name, key, before, after in (
        ("guard", "jl30a.txt", b"'rc': 0", b"'rc': 1"),
        ("compute", "jl30a.txt", b"'compute': []", b"'compute': [1]"),
        ("one run", "jl30a.txt", b"cuda-xor.out", b"cuda-mix.out"),
        ("missing confirmation", "jl30a.txt", r.READY.encode(), b""),
        ("input index", "live-sums.txt", b"inputs", b"other"),
        ("resource log", "j30isa.txt", b"1552", b"1553"),
        ("change scope", "j30isa.txt", b"differs fdd-0-96", b"differs fff-0-96"),
    ):
        path = "logs/" + key
        r.need(before in raw[path], "mutation target")
        bad = raw | {path: raw[path].replace(before, after, 1)}
        reject(name, lambda: r.check_logs(meta, bad, builds, isa, gate["host"]))
    # Synthetic adapter inputs, no disassembler needed for this control.
    fresh = deepcopy(isa)
    for row in fresh["rows"]:
        row.update(source=None, tree=None, lib="1" * 64)
    images = r.compare_fresh(isa, fresh)
    r.need(
        len(images) == 6
        and not any(row["same_library_bytes"] for row in images.values()),
        "new library labels",
    )
    reject(
        "new tool",
        lambda: r.compare_fresh(isa, mutate(fresh, ("tools", "amd"), "0" * 64)),
    )
    reject("historical provenance on fresh capture", lambda: r.compare_fresh(isa, isa))
    reject(
        "new function drift",
        lambda: r.compare_fresh(
            isa,
            mutate(fresh, ("rows", 4, "functions", "fdd-2-96", "instructions"), 111),
        ),
    )
    for dev in r.DEVICES:
        stream = gzip.decompress(raw[dev + ".jsonl.gz"])
        lines = stream.splitlines()
        other = r.DEVICES[int(dev == "cuda")]
        reject(
            dev + " cross-backend", lambda: r.check_stream(mask, gate, other, stream)
        )
        reject(
            dev + " truncation",
            lambda: r.check_stream(mask, gate, dev, b"\n".join(lines[:-1])),
        )
        reject(
            dev + " duplicate",
            lambda: r.check_stream(
                mask,
                gate,
                dev,
                stream.replace(b'{"device"', b'{"device":"x","device"', 1),
            ),
        )
        rows = [r.decode(line) for line in lines]
        null = next(i for i, x in enumerate(rows) if type(x) is dict and "trials" in x)
        long = next(i for i, x in enumerate(rows) if type(x) is list)
        for kind, path in (
            ("driver", (0, "driver")),
            ("score", (1, "score", 0)),
            ("first", (1, "first")),
            ("replay", (1, "replay")),
            ("draw", (null, "trials", 0, "draws", 1)),
            ("maximum", (null, "trials", 0, "max", 1)),
            ("inclusive p", (null, "trials", 1, "p", 0)),
            ("eager p", (long, 1, "eager", 0)),
            ("requested p", (long, 1, "graph_requested", 2)),
        ):
            idx = path[0]
            row = deepcopy(rows[idx])
            obj = row
            for k in path[1:-1]:
                obj = obj[k]
            obj[path[-1]] ^= 1
            alt = lines.copy()
            alt[idx] = json.dumps(row).encode()
            reject(
                dev + " " + kind,
                lambda: r.check_stream(mask, gate, dev, b"\n".join(alt)),
            )
    print(len(seen), "altered records rejected, both original streams matched.")


if __name__ == "__main__":
    main()
