"""Replay the installed adaptive maxT receipts offline with the original comparator."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
DRIVER = HERE.parents[2] / "tests/release_measure/time_device_extrema.py"
IDENTITIES = "fa8af027e104ab7b77acd0dace587bd8c3a5bafe63760a65e214c47c53c02e38"
WORKERS = "532b2b4460646eb3777b538cc3998ea1478006c8e98682d95829081e7dfc72cd"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(data, digest, name):
    check(sha256(data).hexdigest() == digest, f"{name} digest")
    return data


def encode(obj):
    return (json.dumps(obj, allow_nan=False) + "\n").encode("ascii")


def expand(row, meta):
    """Recreate the worker's original JSON field order, separators and LF."""
    cell = meta["cells"][row["cell"]]
    record = dict(
        common=dict(cell["common"], single_only=row["mode"] == "isolated"),
        artifact=meta["artifacts"][row["arm"]],
        arm=row["arm"],
        pair=row["pair"],
        cases={
            name: dict(proof=cell["proof"][name], ns=ns)
            for name, ns in row["ns"].items()
        },
        pid=row["pid"],
        start_ns=row["start_ns"],
        end_ns=row["end_ns"],
        process_peak_kib=row["process_peak_kib"],
    )
    return checked(encode(record), row["sha256"], "worker")


def schedule():
    for mode in ("suite", "isolated"):
        for profile in ("mixed", "fp32", "fp64"):
            for pair in range(1, 5):
                backends = ("cuda", "rocm") if pair % 2 else ("rocm", "cuda")
                for backend in backends:
                    for arm in ("off", "on") if pair % 2 else ("on", "off"):
                        yield mode, f"{backend}-{profile}", pair, arm


def restore(meta, rows, driver):
    files, groups, pids = {}, {}, set()
    last = 0
    for row, step in zip(rows, schedule(), strict=True):
        mode, cell, pair, arm = step
        check(tuple(row[k] for k in ("mode", "cell", "pair", "arm")) == step, "order")
        guard = row["guard"]
        start, end = (
            datetime.fromisoformat(guard[t]).timestamp() for t in ("start", "finish")
        )
        check(
            guard["rc"] == 0
            and row["pid"] not in pids
            and last < row["start_ns"] < row["end_ns"]
            and start <= row["start_ns"] // 10**9 <= row["end_ns"] // 10**9 <= end,
            "worker window",
        )
        pids.add(row["pid"])
        last = row["end_ns"]
        stem = f"{mode}/{cell}/{pair}-{arm}"
        files[stem + ".time"] = row["time"].encode("ascii")
        files[stem + ".json"] = blob = expand(row, meta)
        groups.setdefault((mode, cell), []).append(json.loads(blob))

    reports = {}
    for (mode, cell), records in groups.items():
        result = driver["compare"](records)
        common = result["common"]
        check(cell == common["backend"] + "-" + common["precision"], "placement")
        check(common["runner"] == meta["runner_sha256"], "runner")
        for name, proof in result["proof"].items():
            arrays = driver["inputs"](name, common["precision"])
            checked(b"".join(a.tobytes() for a in arrays), proof["inputs"], "input")
        digest = meta["launches"][mode]["compare_sha256"][cell]
        files[f"{mode}/{cell}/compare-results"] = checked(
            encode(result), digest, "comparison"
        )
        reports[mode, cell] = result["off_over_on_wall"]
    return files, groups, reports


def read():
    meta = checked((HERE / "identities.json").read_bytes(), IDENTITIES, "identities")
    rows = checked((HERE / "workers.jsonl").read_bytes(), WORKERS, "workers")
    return restore(
        json.loads(meta),
        map(json.loads, rows.splitlines()),
        runpy.run_path(str(DRIVER)),
    )


def table(groups, reports):
    for (mode, cell), records in groups.items():
        for case, ratios in reports[mode, cell].items():
            ms = [
                median(
                    median(w for w, _ in r["cases"][case]["ns"]["warm"])
                    for r in records
                    if r["arm"] == arm
                )
                / 1e6
                for arm in ("off", "on")
            ]
            warm = ratios["warm"]
            pairs = ", ".join(f"{v:.3f}" for v in warm["pairs"])
            label = case if mode == "suite" else "isolated"
            yield f"| {cell} | {label} | {ms[0]:.3f} | {ms[1]:.3f} | {warm['median']:.3f} | {pairs} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore", type=Path, help="write all original bytes to a new directory"
    )
    args = parser.parse_args()
    files, groups, reports = read()
    if args.restore:
        args.restore.mkdir()
        for name, data in files.items():
            path = args.restore / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print(*table(groups, reports), sep="\n")


if __name__ == "__main__":
    main()
