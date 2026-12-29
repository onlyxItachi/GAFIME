"""Verify archived installed Core maxT decisions. Never execute packed code."""

import csv
from datetime import datetime
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
PACKET = "5de6ac1e6d00d0debbf097372a10311b8e8434a74d77117398e138e9c9567edb"
PROBE = "7155ed3637148cc121e729d7c454c2d62cfb1643cd09d6e2338f1d4730f4027f"
INSTALLED = "9b123da2be8e52873d4a561c33f39ab58ed8a4366006af338d4cca1a81e9fc27"
DRIVER = "72bc57adb39509fefceaf1010e9c7d2557847dae82d25756fb966272dceceb8a"
FIXTURE = "1cc910042e9cc3f14cd32402e64a76670e294d1c08a950f9f7e9734b8ff8d48b"
RUNNER = "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f"
HELPER = "705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd"
N = 524291
X = N * (N * N - 1) // 3
Y = X - (N - 1)
CASES = ("strict", "tie", "positive")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def archive(path, pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "archive digest")
    return json.loads(lzma.decompress(raw))


def normalized(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def controls():
    probe = archive(EVIDENCE / "v1.1-opposed-rank/raw.json.xz", PROBE)
    installed = archive(EVIDENCE / "v1.1-compact-installed/workers.json.xz", INSTALLED)
    rows = {}
    for r in csv.reader(probe["files"]["raw.csv"].splitlines()):
        if r[0] == "row":
            # The last typed word in the third group is the AVX-512F score.
            key = {"50": "strict", "0": "tie"}[r[1]], int(r[2]), int(r[4])
            rows[key] = int(r[7]), struct.unpack(">d", bytes.fromhex(r[19]))[0].hex()
    check(len(rows) == 84, "historical controls")
    return installed["ids"], rows


def decisions(cases, prior):
    check(set(cases) == set(CASES), "fixture coverage")
    shared, result = {}, {}
    for case in CASES:
        c = cases[case]
        rows = c["rows"]
        check(
            len(rows) == 21
            and rows[0]["target"] == c["inputs"][1]
            and len({r["target"] for r in rows}) == 21,
            "target schedule",
        )
        norm = Y if case == "positive" else X
        cut = Y - (10000 if case == "strict" else 0)
        observed = float.fromhex(rows[0]["scores"][0])
        exact, replay = [], []
        for j, row in enumerate(rows, -1):
            cross, words = row["cross"], row["scores"]
            common = (row["target"], cross[1], words[1])
            check(
                j == row["draw"] and shared.setdefault(j, common) == common,
                "draw order or second column",
            )
            a, b = map(float.fromhex, words)
            for k, q in enumerate((norm, X)):
                check(
                    type(cross[k]) is int
                    and cross[k] ** 2 <= q * Y
                    and abs((a, b)[k] - cross[k] / math.sqrt(q * Y)) < 2e-10,
                    "moment sanity",
                )
                if case != "positive":
                    check((cross[k], words[k]) == prior[case, j, k], "historical score")
            if j < 0:
                check(
                    cross[0] == cut
                    and cross[1] ** 2 * norm < cut**2 * X
                    and a > abs(b)
                    and (case != "positive" or a == 1),
                    "shortlist",
                )
                continue
            # Cancel the common target norm before comparing squared magnitudes.
            delta = cross[1] ** 2 * norm - cut**2 * X
            if abs(cross[0]) >= cut or delta >= 0:
                exact.append(j)
            if max(abs(a), abs(b)) >= observed:
                replay.append(j)
            if j == 0:
                sign = {"strict": 1, "tie": 0, "positive": -1}[case]
                check(
                    cross[1] == -Y
                    and b < 0
                    and abs(a) < observed
                    and abs(cross[0]) < cut
                    and (delta > 0) - (delta < 0) == sign
                    and (-b > observed) - (-b < observed) == sign,
                    "draw zero",
                )
        check(exact == replay == ([] if case == "positive" else [0]), "hit set")
        p = (1 + len(replay)) / 21
        expected = dict(scores=rows[0]["scores"], p=p.hex(), signal=p <= 0.05)
        check(c["eager"] == c["compiled"] == expected, "installed decision")
        result[case] = dict(exact=exact, replay=replay, p=p, signal=p <= 0.05)
    return result


def verify(data):
    ids, prior = controls()
    scripts = ("witness.py", "run.sh", "env.sh", "guard.py", "batches.py")
    pin = "".join(data["scripts"][s] for s in scripts)
    check(sha256(pin.encode()).hexdigest() == DRIVER, "driver fingerprint")
    check(sha256(data["fixture"].encode()).hexdigest() == FIXTURE, "fixture source")
    jobs = data["jobs"]
    check(set(jobs) == {"mixed", "fp64"}, "profile coverage")
    refs, originals, previous = {}, set(), 0
    for profile in ("mixed", "fp64"):
        guard, workers = jobs[profile]["guard"], jobs[profile]["workers"]
        lo, hi = [
            int(datetime.fromisoformat(guard[k]).timestamp())
            for k in ("start", "finish")
        ]
        check(
            guard["rc"] == 0
            and guard["reason"] is None
            and 0 < guard["elapsed"] <= 110
            and abs(hi - lo - guard["elapsed"]) <= 1
            and set(workers) == {"PH", "E"},
            "guard or arms",
        )
        for arm in ("PH", "E"):
            worker = workers[arm]
            obj = worker["record"]
            check(normalized(obj) == worker["normalized_sha256"], "normalized worker")
            original = worker["original_sha256"]
            check(
                re.fullmatch("[a-f0-9]{64}", original) and original not in originals,
                "original digests",
            )
            originals.add(original)
            env, cases = obj["env"], obj["cases"]
            check(
                (obj["tag"], obj["arm"], obj["profile"], obj["pin"])
                == ("a", arm, profile, DRIVER)
                and obj["identity"][:4] == ids[arm]
                and [env["source"], env["wheel"], env["extension"]]
                == [ids[arm][i] for i in (0, 2, 3)],
                "installed bytes",
            )
            check(
                (env["rayon"], env["python"], env["numpy"]) == ("2", "3.15.3", "2.5.5")
                and env["cpu"] == [2, 3]
                and env["cache_size"] == "1"
                and env["runner"] == RUNNER
                and env["helper"] == HELPER,
                "environment",
            )
            start, end = obj["clock"]
            check(
                previous < start and lo * 10**9 <= start < end < (hi + 1) * 10**9,
                "clocks",
            )
            previous = end
            result = decisions(cases, prior)
            check(refs.setdefault(profile, cases) == cases, "PH/E mismatch")
            numeric = [
                (r["cross"], r["scores"]) for c in CASES for r in cases[c]["rows"]
            ]
            check(refs.setdefault("numeric", numeric) == numeric, "profile mismatch")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(archive(HERE / "workers.json.xz", PACKET)), indent=2))
