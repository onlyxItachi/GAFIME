"""In-memory rejection tests for the saved evidence. No benchmarks or archive edits."""

import contextlib
from io import StringIO
from pathlib import Path
import runpy
from unittest.mock import patch

R = runpy.run_path(str(Path(__file__).with_name("replay.py")))
raw = R["read"]("raw.json.xz")
scripts = R["read"]("runner.json.xz")
parse, compact, sha = R["parse"], R["compact"], R["sha"]
runs, identities = R["validate"](raw, scripts)


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def reject(label, fn):
    try:
        fn()
    except ValueError as exc:
        require(label in str(exc), str(exc))
        return
    raise RuntimeError("accepted " + label)


def change_row(tag, fn, reason):
    # Rehash both containing JSON records, exercising deeper validation.
    data = raw.copy()
    key, summary = tag + "/0-A.json", tag + "/summary.json"
    old = sha(data[key].encode())
    row, s = parse(data[key]), parse(data[summary])
    fn(row)
    data[key] = compact(row).decode()
    fresh = sha(data[key].encode())
    s["files"]["0-A.json"] = fresh
    data[summary] = compact(s).decode()
    for file in data:
        if file.startswith(tag + "/") and file.endswith(".log"):
            data[file] = data[file].replace(old, fresh)
    with patch.dict(R["RUNS"], {tag: sha(data[summary].encode())}):
        reject(reason, lambda: R["validate"](data, scripts))


def main():
    reject("duplicate key", lambda: parse('{"a":1,"a":2}'))
    reject("runner list", lambda: R["validate"](raw, {**scripts, "unknown.py": "pass"}))
    reject(
        "label tools",
        lambda: R["validate"](raw, {**scripts, "labels-live/worker.py": "pass"}),
    )
    reject(
        "summary digest",
        lambda: R["validate"]({**raw, "labels42/summary.json": "{}"}, scripts),
    )
    reject(
        "worker checksum",
        lambda: R["validate"]({**raw, "labels42/0-A.json": "{}"}, scripts),
    )
    reject(
        "worker list",
        lambda: R["validate"](
            {k: v for k, v in raw.items() if k != "labels43/1-C.json"}, scripts
        ),
    )
    change_row("labels42", lambda w: w["launcher"].update(sequence="BA"), "order")
    change_row("labels42", lambda w: w.update(finish_ns=w["spawn_ns"]), "interval")
    change_row("labels42", lambda w: w["artifact"].update(native="0" * 64), "artifact")
    change_row(
        "labels43",
        lambda w: w["cases"]["limit5"]["proof"]["matched"]["decision"].update(
            signal_detected=False
        ),
        "result drift",
    )
    change_row(
        "iteration44",
        lambda w: w["cases"]["large"]["ns"]["direct"].pop(),
        "raw samples",
    )
    change_row(
        "iteration44",
        lambda w: w["cases"]["large"]["ns"]["batch"].__setitem__(
            slice(None), [[1, 1]] * 6
        ),
        "guard row",
    )
    change_row(
        "iteration44",
        lambda w: w["cases"]["large"]["ns"]["direct"].__setitem__(
            slice(None), [[1, 1]] * 6
        ),
        "reported statistics",
    )

    proof = parse(raw["iteration44/summary.json"])["proof"]
    tiny = R["delivery"](proof)
    proof["large"]["shortlist"].reverse()
    reject("descriptor order", lambda: R["delivery"](proof))
    labels = parse(raw["labels42/summary.json"])["proof"]
    for c in ("uncap5", "limit5"):
        labels[c]["matched"]["tested"][0]["p_values"]["pearson"] = 0.31
    reject("p-value lane", lambda: R["warm"](labels, tiny, proof["tiny"]))
    for tag, s in runs.items():
        output = StringIO()
        with contextlib.redirect_stdout(output):
            R["display"]({tag: s})
        header = output.getvalue().splitlines()[1].split()
        for a in s["arms"]:
            require("wall_" + a in header and "process_" + a in header, tag)
            for b in s["arms"]:
                if a < b:
                    require(a + "/" + b in header, tag)
    print(
        "Verified all recorded arms and contrasts. Malformed and inconsistent receipts rejected."
    )


if __name__ == "__main__":
    main()
