"""CPU-only corruption and aggregation checks. Supply a complete check JSONL file."""

import json
from copy import deepcopy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_mi_tag_verify as v  # noqa: E402
import cuda_mi_tag_tables as tables  # noqa: E402


def encode(rows):
    return b"".join((json.dumps(r) + "\n").encode() for r in rows)


def fake(row, launch):
    data = {k: row[k] for k in v.BASE.split()}
    samples = []
    for i in range(8):
        order = ("0132", "1203", "2310", "3021")[(i + launch) % 4]
        scale = ((1, 2, 2, 4)[i % 4], (8, 1, 4, 1)[i % 4], 2, 2**launch)
        modes = ["resident", "transfer"]
        if bool(launch % 2) != (i >= 4):
            modes.reverse()
        for mode in modes:
            block = [mode]
            for a in map(int, order):
                host = scale[a] * (1000 if mode == "resident" else 10000)
                gpu, prep = (a + 1) * 125, 125 if a >= 2 else 0
                block.append([v.ARMS[a], host, gpu, prep, gpu - prep])
            samples.append(block)
    return dict(data, launch=launch, samples=samples)


def run(check, root):
    red = 0

    def reject(fn, *args):
        nonlocal red
        try:
            fn(*args)
        except ValueError:
            red += 1
            return
        raise AssertionError(f"negative control {red + 1} accepted")

    header, records, _ = v.check(check)
    bad = root / "bad"
    raw = encode([header, *records.values()])
    error_token = f'"max_error": {records["stale_range"]["max_error"]},'.encode()
    for corrupt in (
        raw[:-1],
        raw + b"{}\n",
        raw.replace(b"{", b'{"device":0,', 1),
        raw.replace(b"{", b'{"junk":NaN,', 1),
        raw[:-32] + b"\n",
        raw.replace(error_token, b'"max_error": 1e-999,', 1),
    ):
        bad.write_bytes(corrupt)
        reject(v.check, bad)
    for idx, key, value in (
        (1, "shape", [6, 1, True, 1, 5]),
        (2, "exceedances", [0]),
        (7, "exceedances", [0, 0]),
        (7, "score_bits", [True] * 8),
        (1, "max_error", 2.01e-13),
        (7, "scores_fnv", 1),
        (3, "histograms_fnv", 42),
        (5, "extra_bytes", 3637),
        (18, "routes", [0, 0, 372, 60, 0]),
        (6, "input_fnv", 123),
        (9, "case", "third"),
        (4, "max_error", float("inf")),
    ):
        rows = list(map(json.loads, raw.splitlines()))
        rows[idx][key] = value
        bad.write_bytes(encode(rows))
        reject(v.check, bad)
    # Rehash modified words. The last five preserve the recorded inclusive counts.
    for idx, position, word in (
        (7, 0, 0),
        (7, 0, 1 << 64),
        (1, 0, 1 << 63),
        (11, 0, 0x7FF8000000000000),
        (5, 10, 0),
        (10, 7, 0),
        (6, 4, 0),
        (2, 0, 0),
        (8, 8, 1),
    ):
        rows = list(map(json.loads, raw.splitlines()))
        bits = rows[idx]["score_bits"]
        bits[position] = word
        rows[idx]["scores_fnv"] = v.fnv(bits)
        bad.write_bytes(encode(rows))
        reject(v.check, bad)
    benches = root / "benches"
    benches.mkdir()
    reject(v.verify, check, benches)
    for name in v.TIMED:
        for k in range(4):
            (benches / f"bench-{k}-{name}.jsonl").write_bytes(encode([header, fake(records[name], k)]))
    report = v.verify(check, benches)
    assert len(report["bench_sha256"]) == 32 and report["arm_measurements"] == 2048
    for modes in report["timings"].values():
        for mode, data in modes.items():
            host = data["host_us"]
            assert host["absolute"]["native"]["median"] == (2000 if mode == "resident" else 20000)
            # Matched launch ratio 2/2.5 = 0.8. Pairing before taking medians gives 1.25.
            assert host["ratios"]["native/grid"] == {
                "launch_ratios": [0.8] * 4,
                "minimum": 0.8,
                "median": 0.8,
                "maximum": 0.8,
                "launches_above_one": 0,
            }
            assert host["ratios"]["grid/reuse"]["launch_ratios"] == [2.5, 1.25, 0.625, 0.3125]
            mix = host["ratios"]["recount/reuse"]
            # A tie is excluded from the strict count. Extrema are over launches.
            assert mix == {
                "launch_ratios": [2, 1, 0.5, 0.25],
                "minimum": 0.25,
                "median": 0.75,
                "maximum": 2,
                "launches_above_one": 1,
            }
            assert data["event_us"]["ratios"]["native/reuse"]["median"] == 0.25
    # Table generation must reject altered ratios, inclusive ties and changed control times.
    gate = report["check_sha256"]
    tables.write(report, root / "view", gate=gate)
    assert len((root / "view" / "absolute.csv").read_text().splitlines()) == 257
    assert len((root / "view" / "ratios.csv").read_text().splitlines()) == 161
    for contrast, field, val in (
        ("native/grid", "median", 1.25),
        ("recount/reuse", "launches_above_one", 2),
        ("grid/reuse", "maximum", 8),
    ):
        bad_report = deepcopy(report)
        bad_report["timings"]["u_tiny"]["resident"]["host_us"]["ratios"][contrast][field] = val
        reject(tables.collect, bad_report, None, gate)
    control = deepcopy(report)
    control["timings"]["u_tiny"]["resident"]["event_prepare_us"]["absolute"]["native"]["median"] = 1
    reject(tables.collect, report, control, gate)
    target = benches / "bench-0-u_tiny.jsonl"
    good = target.read_bytes()
    for chain, value in (
        ((0, "device"), False),
        ((0, "driver"), 17),
        ((1, "launch"), 1),
        ((1, "scores_fnv"), 0),
        ((1, "input_fnv"), 0),
        ((1, "samples", 8, 0), "resident"),
        ((1, "samples", 0, 1, 0), "grid"),
        ((1, "samples", 0, 1, 1), False),
        ((1, "samples", 0, 1, 2), 0),
        ((1, "samples", 0, 1, 4), 250),
        ((1, "samples", 0, 1, 3), -1),
        ((1, "samples", 0), []),
        ((1, "samples", 15, 4, 1), float("nan")),
    ):
        rows = list(map(json.loads, good.splitlines()))
        obj = rows
        for key in chain[:-1]:
            obj = obj[key]
        obj[chain[-1]] = value
        target.write_bytes(encode(rows))
        reject(v.bench, target, header, records["u_tiny"], 0)
    target.write_bytes(good)
    target.rename(benches / "unexpected.jsonl")
    reject(v.verify, check, benches)
    print(f"Rejected {red} corruptions and verified 32 synthetic process files")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]), Path(tmp))
