"""Negative and positive controls over copies of the frozen records. No file writes."""

import ast
import importlib.util
from copy import deepcopy
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "mi96_read", Path(__file__).with_name("replay.py")
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def check(dev):
    m = r.manifest
    cap = m["captures"][dev]
    data = {
        p: r.unpack(f"{dev}/{p}.json.gz", cap["phases"][p]["gzip"]) for p in r.PHASES
    }
    g = r.unpack(dev + "/gate.json.gz", cap["gate"])
    seen = set()

    def reject(label, fn):
        try:
            fn()
        except ValueError:
            r.need(label not in seen, "duplicate test")
            seen.add(label)
            return
        raise ValueError("corruption accepted " + label)

    # No fallback to a single backend or to a phase from an aborted study.
    for key, mutate in {
        "missing study": lambda m: (m["captures"].pop(dev), m["builds"].pop(dev)),
        "aborted study": lambda m: m["captures"][dev].update(
            tag="t96p2" if dev == "cuda" else "t96p1"
        ),
        "preflight omitted": lambda m: m["rejected"].pop(),
    }.items():
        altered = deepcopy(m)
        mutate(altered)
        reject(key, lambda: r.scripts(altered))

    # Bypass the outer file digests deliberately to exercise the semantic checks.
    for key, mutate in {
        "tag": lambda d: d.update(tag="t96p2" if dev == "cuda" else "t96p1"),
        "unknown field": lambda d: d.update(unplanned=True),
        "cell field": lambda d: d["runs"]["short"].update(unplanned=True),
        "source": lambda d: d.update(source="0" * 40),
        "gate": lambda d: d.update(gate="0" * 64),
        "script": lambda d: d["build"]["scripts"].update(guard="0" * 64),
        "host": lambda d: d["build"]["files"].update(probe="0" * 64),
        "backend": lambda d: d["device"].update(units=1),
        "library": lambda d: d["mapped"][0].__setitem__(0, "0" * 64),
        "startup": lambda d: d["plan"]["startup"].reverse(),
        "case assignment": lambda d: d["plan"]["cells"].reverse(),
        "proof": lambda d: d["runs"]["balanced"].update(proof="0" * 64),
        "signed zero": lambda d: d["runs"]["short"]["proof"][0]["score"].__setitem__(
            0, 1 << 63
        ),
        "target": lambda d: d["runs"]["triples"]["proof"][0].update(y=3),
        "replay": lambda d: d["runs"]["short"]["proof"][0].update(replay=0),
        "missing cell": lambda d: d["runs"].pop("many"),
        "placement": lambda d: d["runs"]["short"]["layout"][0].__setitem__(1, 4096),
        "sequence": lambda d: d["runs"]["large"]["blocks"][0][0].reverse(),
        "sample count": lambda d: d["runs"]["many"]["blocks"][0][2][0].pop(),
        "zero CPU": lambda d: d["runs"]["many"]["blocks"][0][2][0][0].__setitem__(1, 0),
        "counter": lambda d: d["runs"]["slots"]["blocks"][0][2][1].__setitem__(1, 7),
        "block span": lambda d: d["runs"]["slots"]["blocks"][0].__setitem__(1, 1),
        "phase span": lambda d: d.update(elapsed_ns=81 * 10**9),
        "external NVIDIA": lambda d: d["context"][0].update(cuda=1),
        "external KFD": lambda d: d["runs"]["constant"]["after"].update(kfd=2),
    }.items():
        altered = deepcopy(data["ab0"])
        mutate(altered)
        reject(key, lambda: r.phase_check(m, dev, g, "ab0", altered))

    control = deepcopy(data["aa1"])
    control["plan"]["arms"][-1] = r.ARMS[dev][-1]
    reject("A/A contamination", lambda: r.phase_check(m, dev, g, "aa1", control))
    reject("missing phase", lambda: r.chain(dev, dict(list(data.items())[1:]), g))
    for key, mutate in {
        "overlap": lambda d: d.update(utc=data["ab0"]["utc"]),
        "entry drift": lambda d: d["runs"]["balanced"]["layout"][0].__setitem__(1, 1),
        "peak drift": lambda d: d["runs"]["balanced"]["layout"][0].__setitem__(0, 1),
        "extra drift": lambda d: d["runs"]["triples"]["proof"][0].update(x=1),
    }.items():
        altered = dict(data)
        altered["aa1"] = deepcopy(data["aa1"])
        mutate(altered["aa1"])
        reject(key, lambda: r.chain(dev, altered, g))

    pin = cap["phases"]["ab0"]
    raw = r.read(f"{dev}/ab0.txt", pin["guard"])
    lines = raw.decode().splitlines()
    start = next(i for i, row in enumerate(lines) if "'event': 'start'" in row)
    for key, index, change in (
        ("busy NVIDIA", start, {"cuda": "26, 100, 9.0, 50"}),
        ("busy AMD", start, {"amd_busy": "26"}),
        ("compute before", start, {"compute": ["desktop"]}),
        ("compute after", -1, {"compute": ["desktop"]}),
        ("disk", start, {"free": 0}),
        ("ram", -1, {"minram": 1}),
        ("stall", start, {"psi": "avg10=2.0"}),
        ("swap", -1, {"swap": 1000}),
        ("return code", -1, {"rc": 75}),
        ("timeout", -1, {"elapsed": 85}),
    ):
        edited = lines.copy()
        edited[index] = repr(ast.literal_eval(lines[index]) | change)
        blob = ("\n".join(edited) + "\n").encode()
        reject(key, lambda: r.envelope(dev, "ab0", data["ab0"], pin, blob))
    reject(
        "receipt",
        lambda: r.envelope(
            dev, "ab0", data["ab0"], pin | {"original_json": "0" * 64}, raw
        ),
    )
    reject("compressed seal", lambda: r.unpack(f"{dev}/ab0.json.gz", "0" * 64))
    reject("JSON seal", lambda: r.unpack(f"{dev}/ab0.json.gz", pin["gzip"], "0" * 64))
    corrupted = deepcopy(g)
    corrupted["proof"]["aba-47"][1]["trials"][1]["p"][0] ^= 1
    corrupted["observed"] = dict.fromkeys(r.ARMS[dev], r.f.hashobj(corrupted["proof"]))
    reject("exact prefix after rehash", lambda: r.numerical(dev, corrupted))
    corrupted = deepcopy(g)
    corrupted["observed"]["off"] = "0" * 64
    reject("gate agreement", lambda: r.numerical(dev, corrupted))
    altered = deepcopy(m)
    altered["builds"][dev]["off"]["library"] = "0" * 64
    reject("image hash", lambda: r.sources(altered, dev, g))
    # Same length and positive, so the record still has a plausible shape.
    # The exact report must also detect a shift that changes a published tail.
    altered = deepcopy(data)
    row = altered["ab0"]["runs"]["balanced"]["blocks"][0]
    row[2][0][0][0] += 100_000_000
    row[1] += 100_000_000
    r.phase_check(m, dev, g, "ab0", altered["ab0"])
    old = r.paired.contrast(data, "balanced", 0, 1)
    new = r.paired.contrast(altered, "balanced", 0, 1)
    r.need(new["tail_ab"][0]["max_us"] > old["tail_ab"][0]["max_us"], "retained spike")
    r.need(new["tail_ab"][0]["count"] == 216, "all calls included")
    # Identical synthetic medians, controls, dispatch and tail conditions.
    for phase, d in altered.items():
        for block in d["runs"]["balanced"]["blocks"]:
            for i, worker in enumerate(block[2:]):
                x = 90000 if phase.startswith("ab") and i == 1 else 180000
                worker[0] = [[x, x // 2] for j in range(9)]

    def metric():
        return r.paired.contrast(altered, "balanced", 0, 1)

    r.need(metric()["screen"] == "gain" and metric()["ratio"] == 2, "gain control")
    for phase in r.paired.AB:
        for block in altered[phase]["runs"]["balanced"]["blocks"]:
            block[3][0] = [[360000, 180000] for j in range(9)]
    r.need(metric()["screen"] == "loss" and metric()["adverse"], "adverse control")
    for block in altered["aa0"]["runs"]["balanced"]["blocks"]:
        block[3][0] = [[450000, 225000] for j in range(9)]
    r.need(
        metric()["screen"] == "inconclusive" and not metric()["adverse"], "A/A envelope"
    )
    if dev == "cuda":
        # Each launch favors ON overall, but only when worker 0 goes first.
        for phase, doc in altered.items():
            for block in doc["runs"]["balanced"]["blocks"]:
                value = (
                    180000
                    if phase in r.paired.AA
                    else 200000
                    if block[0][0] == 1
                    else 90000
                )
                block[3][0] = [[value, value // 2] for _ in range(9)]
        rec = metric()
        r.need(
            min(rec["range"]) > rec["bound"]
            and rec["cpu_ratio"] > 1
            and rec["first"] == [2.0, 0.9]
            and rec["screen"] == "inconclusive",
            "relative-order veto",
        )
    if dev == "rocm":
        # One exact order reverses direction although relative order medians
        # and every phase still support a gain.
        for phase, doc in altered.items():
            for block in doc["runs"]["balanced"]["blocks"]:
                value = (
                    180000
                    if phase in r.paired.AA
                    else 210000
                    if block[0] == [2, 0, 1]
                    else 90000
                )
                block[3][0] = [[value, value // 2] for _ in range(9)]
        r.need(
            metric()["paired_screen"] == "gain"
            and metric()["screen"] == "inconclusive",
            "full-order veto",
        )
    for phase in r.PHASES:
        stream = list(r.schedule(dev, phase))
        n = len(r.ARMS[dev])
        r.need(
            sum(cmd == "time" for i, verb, cmd in stream) == n * 15 * 6
            and sum(cmd.startswith("warm ") for i, verb, cmd in stream) == n * 15,
            "handshake",
        )
    print(
        dev,
        len(seen),
        "rejected corruptions and gain, loss, spike, A/A controls passed",
    )


if __name__ == "__main__":
    r.replay(r.manifest)
    for dev in r.manifest["captures"]:
        check(dev)
