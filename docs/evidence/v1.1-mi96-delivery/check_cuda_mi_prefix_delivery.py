"""Run with the original TG33 check.jsonl. All timing data below are synthetic."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import runpy
from statistics import median
import sys
from types import SimpleNamespace

driver = Path(__file__).with_name("cuda_mi_prefix_delivery.py")
v = SimpleNamespace(**runpy.run_path(str(driver)))
DELTAS = (100, -80, 0, -60, 80, -40, 20, -10)


def reject(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("accepted a negative control")


def fixture(control, b, name):
    gpu, meta, panels = control
    body = deepcopy(panels[name])
    for s in body["states"]:
        for field in ("max_abs_host", "joint_fnv", "observed", "maxima", "nulls"):
            del s[field]
    samples = []
    for row in range(6):
        for col in range(3):
            i = (b // 2 + row + (col if row < 3 else 2 * col)) % 3
            for j in range(2):
                state = (b % 2) ^ j
                request = (2000, 2010, 2020, 2021, 2080, 2090)[row] + 100 * b + 31 * state
                request += (400, DELTAS[b], 0)[i]
                shuffle = (45, 56, 10, 16, 20, 30)[row]
                samples.append([("device", "copy", "mapped")[i], state, request, shuffle])
    return [gpu, dict(meta, mode="bench"), dict(body, launch=b, samples=samples)]


class Folder(dict):
    def is_dir(self):
        return True

    def is_symlink(self):
        return False

    def glob(self, pattern):
        return map(Path, self)

    def __truediv__(self, name):
        data = self[name]
        return SimpleNamespace(
            is_file=lambda: True,
            is_symlink=lambda: False,
            stat=lambda: SimpleNamespace(st_size=len(data)),
            read_bytes=lambda: data,
        )


def main():
    control = v.gate(Path(sys.argv[1]))
    folders = []
    for b in range(8):
        folder = Folder()
        for name in ("five_wide", "five_tall", "hidden", "five_hidden"):
            records = fixture(control, b, name)
            folder[f"bench-{b}-{name}.jsonl"] = b"".join(
                json.dumps(r).encode() + b"\n" for r in records
            )
        folders.append(folder)
    report = v.analyze(control, list(enumerate(folders)))
    assert len(report["workers"]) == 32 and len(report["summaries"]) == 72
    assert [w["panel"] for w in report["workers"][8:12]] == [
        "hidden",
        "five_tall",
        "five_wide",
        "five_hidden",
    ]
    assert not v.analyze(control, [(0, folders[0])])["summaries"]
    summaries = {
        (s["clock"], s["order"]): s
        for s in report["summaries"]
        if s["panel"] == "five_hidden" and s["target"] == "A"
    }
    primary = summaries["request", "all"]["pairs"]["copy/mapped"]
    assert primary["primary"]
    assert primary["deltas_us_by_block"] == [i / 1000 for i in DELTAS]
    assert primary["signs"] == "+-=-+-+-" and primary["delta_us"]["median"] == -0.005
    baseline = [4041 + 200 * b for b in range(8)]
    assert primary["ratio"]["median"] == float(
        median(Fraction(t + 2 * d, t) for t, d in zip(baseline, DELTAS, strict=True))
    )
    assert summaries["request", "AB"]["pairs"]["copy/mapped"]["signs"] == "+=++"
    assert summaries["request", "BA"]["pairs"]["copy/mapped"]["signs"] == "----"
    assert report["workers"][0]["absolute_us"]["mapped.A.remainder"]["median"] == 2.0075

    panel = control[2]["five_hidden"]
    for key in ("thresholds", "hits", "corrected", "maxima", "observed", "nulls"):
        bad = deepcopy(panel)
        bad["states"][0][key][0] ^= 1
        reject(v.decisions, bad, panel["shape"])
    records = fixture(control, 0, "five_hidden")
    for index, bad_value in [
        (0, "mapped"),
        (1, True),
        (1, 1),
        (2, 20),
        (2, 1.0),
        (2, 2**63),
        (3, 0),
        (3, float("nan")),
    ]:
        bad = deepcopy(records)
        bad[2]["samples"][0][index] = bad_value
        reject(v.worker, bad, control, 0, "five_hidden")
    for key in ("dso_forecast", "scores_fnv", "target_fnv", "hits", "corrected", "thresholds"):
        bad = deepcopy(records)
        bad[2]["states"][1][key] = None
        reject(v.worker, bad, control, 0, "five_hidden")
    for i, field in (
        (0, "device"),
        (1, "dso"),
        (2, "launch"),
        (2, "fnv"),
        (2, "private_device_bytes"),
    ):
        bad = deepcopy(records)
        bad[i][field] = False
        reject(v.worker, bad, control, 0, "five_hidden")
    records[2]["samples"].pop()
    reject(v.worker, records, control, 0, "five_hidden")
    reject(v.analyze, control, [(1, folders[0])])
    reject(v.analyze, control, [(0, folders[0])] * 8)
    reject(v.analyze, control, list(enumerate(folders[:-1])))
    folder = folders[0]
    leaf = "bench-0-hidden.jsonl"
    raw = folder.pop(leaf)
    reject(v.analyze, control, [(0, folder)])
    for data in (raw[:-1], raw + b"\n", raw.replace(b'{"cuda"', b'{"cuda": 0, "cuda"')):
        folder[leaf] = data
        reject(v.analyze, control, [(0, folder)])
    print("PASS TG33 synthetic schedules, paired medians and rejection controls")


if __name__ == "__main__":
    main()
