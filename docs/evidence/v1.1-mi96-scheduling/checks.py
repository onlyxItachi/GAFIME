"""Negative controls and independent paired-statistics checks. All mutations are in memory."""

import json
from pathlib import Path
import runpy
from statistics import median
from types import SimpleNamespace

R = SimpleNamespace(
    **runpy.run_path(str(Path(__file__).resolve().with_name("replay.py")))
)


def main():
    rejects = []

    def reject(label, fn, *args):
        try:
            fn(*args)
        except ValueError as exc:
            R.check(str(exc) == label, f"wrong rejection {label}")
            rejects.append(label)
        else:
            raise ValueError(f"accepted {label}")

    blob = R.file("evidence.json.xz")
    reject("capsule digest", R.unpack, blob[:-1])
    d = R.unpack(blob)
    variants = R.regenerate(d)
    reject("build identity", R.seals, d, {**variants, "fold": variants["fold3"]})
    reject(
        "build pin",
        R.seals,
        {**d, "dense-y/build.json": d["dense-skip/build.json"]},
        variants,
    )
    reject(
        "driver seal", R.seals, {**d, "d29e1/seal.json": d["d29f1/seal.json"]}, variants
    )
    inspect = json.loads(d["inspection.json"])
    inspect["fold"]["sass"]["access.so"] = inspect["skip"]["sass"]["access.so"]
    reject(
        "SASS sidecar", R.seals, {**d, "inspection.json": json.dumps(inspect)}, variants
    )
    jobs = json.loads(d["jobs.json"])
    jobs["d29e1/check.json"]["rc"] = 1
    reject("guard receipt", R.trials, {**d, "jobs.json": json.dumps(jobs)})
    x = json.loads(d["d29f1/time-0-0.json"])
    args = ["time", "0", "0"]
    reject("receipt parent", R.envelope, x, "d29e1", args)
    reject("trial invocation", R.envelope, x, "d29f1", ["time", "1", "0"])
    reject("telemetry", R.envelope, {**x, "after": "bad"}, "d29f1", args)
    reject(
        "envelope",
        R.envelope,
        {**x, "rows": x["rows"].replace("arm 4 fold3", "arm 4 skip")},
        "d29f1",
        args,
    )
    rows = R.envelope(x, "d29f1", args)
    gates = R.envelope(json.loads(d["d29f1/check.json"]), "d29f1", ["check", "0", "0"])

    def change(data, index, field, val):
        a = data.copy()
        b = a[index].split()
        b[field] = val
        a[index] = " ".join(b)
        return a

    reject("gate size", R.gate_rows, gates[1:])
    reject("gate coordinates", R.gate_rows, change(gates, 0, 1, "3"))
    reject("host oracle", R.gate_rows, change(gates, 0, -2, "2.1e-13"))
    reject("host oracle", R.gate_rows, change(gates, 0, -2, "nan"))
    reject("host oracle", R.gate_rows, change(gates, 0, -3, "8"))
    reject("time size", R.batch, rows[:-1], 0, 0, {})
    reject("case coordinates", R.batch, rows, 1, 0, {})
    reject("case coordinates", R.batch, change(rows, 0, 7, "3"), 0, 0, {})
    reject("cycle order", R.batch, change(rows, 1, 3, "3"), 0, 0, {})
    reject("cycle order", R.batch, change(rows, 1, 2, "5"), 0, 0, {})
    reject("invalid interval", R.batch, change(rows, 1, 4, "nan"), 0, 0, {})
    reject("invalid interval", R.batch, change(rows, 1, 5, "0"), 0, 0, {})
    sig = {}
    R.batch(rows, 0, 0, sig)
    for field in range(8, 13):
        reject(
            "input or reference drift",
            R.batch,
            change(rows, 0, field, "f" * 16),
            0,
            0,
            sig,
        )
    # Independent adverse case. A ratio of pooled medians reverses the paired direction.
    x = (1, 2, 3, 1000, 1001, 1002)
    y = (2, 3, 4, 1001, 1, 1)
    turns = [{0: (a, b), 1: (b, a)} for a, b in zip(x, y, strict=True)]
    R.check(
        R.paired([turns], 0, 0, 1)[0] < 1 < median(x) / median(y), "paired reversal"
    )
    R.check(R.paired([turns], 1, 0, 1)[0] > 1, "axis separation")
    rows = [[1.0] * 4, [1.01] * 4, [1.03] * 4, [0.97] * 4, [1.1, 1.1, 1.1, 0.1]]
    R.check(
        R.metrics(rows)[:5] == (11, 2, 1, 1, 1),
        "strict ties, near-ties and a reversed launch",
    )
    real = R.trials(d)
    for trial, data in real.items():
        for axis in (0, 1):
            wins = losses = 0
            for arm in range(1, 6):
                for launches in data.values():
                    ratios = []
                    for turns in launches:
                        values = sorted(c[0][axis] / c[arm][axis] for c in turns)
                        ratios.append((values[2] + values[3]) / 2)
                    R.check(ratios == R.paired(launches, axis, 0, arm), "paired replay")
                    wins += min(ratios) > 1
                    losses += max(ratios) < 1
            R.check(wins and losses, "lost adverse cases")
            print(
                trial,
                ("event", "wall")[axis],
                wins,
                "unanimous gains,",
                losses,
                "unanimous losses vs native",
            )
    print("PASS", len(rejects), "rejections, pairing reversal, sensitivity controls")


if __name__ == "__main__":
    main()
